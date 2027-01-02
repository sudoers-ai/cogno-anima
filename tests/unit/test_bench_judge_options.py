"""`--judge-compact`, `--judge-fixed`, `--judge-stable-first` and `--cases`: the judge asked another way,
or about some of its cases.

They are options of one run, for the two dimensions that ask the judge about a turn written by hand.
What has to hold is that the record says what ran: two ways of asking never pool under one label, a run
of some cases is a partial one, a case an option does nothing to is not in its run, and a name that is
no case, a dimension the option does nothing to, or two ways at once stop the command before anything
is sent. No model is called: the paid backend is a double.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import shlex
from pathlib import Path

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages import superego
from cogno_anima.stages.superego import SuperegoStage
from cognobench import compare, runner
from cognobench.contracts import judge_contracts
from cognobench.harness import build_stub
from cognobench.reference import partial_options, problems

MODEL = ("--model", "openai:test-model", "--embed-model", "openai:test-embed")


@pytest.fixture
def asked(monkeypatch):
    """Every request a run with a model sent, in order. The double answers like the stub."""
    sent: "list[tuple[str, str]]" = []
    stub, embedder = build_stub()

    class Double:
        model = "double"

        async def generate(self, system, prompt):
            sent.append((system, prompt))
            return await stub.generate(system, prompt)

    async def discriminates(_embedder):
        return True, 0.1

    monkeypatch.setattr(runner, "build_cloud", lambda spec: Double())
    monkeypatch.setattr(runner, "build_embedder", lambda *spec: embedder)
    monkeypatch.setattr(runner, "preflight_embedder", discriminates)
    return sent


def _run(folder: Path, *options: str, only=("judge_contracts",)) -> dict:
    """One run with a model, as it was recorded."""
    before = set(folder.glob("*.json"))
    assert runner.main([*MODEL, "--only", *only, "--no-failures", "--out", str(folder), *options]) == 0
    written, = set(folder.glob("*.json")) - before
    return json.loads(written.read_text(encoding="utf-8"))


def _to_the_judge(request: "tuple[str, str]") -> bool:
    return any(str(row["block"]).startswith(("criteria_", "kind_of_turn"))
               for row in SuperegoStage.judge_prompt_inventory(request[1]))


#: How a request is told to be the one each option asks for, by its two messages.
WAYS = {
    "--judge-compact": lambda system, prompt: "\nGROUNDED: " in prompt,
    "--judge-fixed": lambda system, prompt: (system.startswith(superego._JUDGE_FIXED)
                                             and "\n# Kind of turn\n" in prompt),
    "--judge-stable-first": lambda system, prompt: ("\n\n# Persona limits\n" in system
                                                    and not prompt.startswith("# Persona limits\n")),
}

#: The cases of `judge_contracts` whose request has no limits.
BARE = ["bare_empty_told", "bare_empty_invented", "bare_figure_kept", "bare_figure_changed",
        "bare_empty_goes_further"]


# ── who is asked another way ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flag,only,judged", [
    ("--judge-compact", "superego", 16), ("--judge-compact", "judge_contracts", 81),
    ("--judge-fixed", "superego", 16), ("--judge-fixed", "judge_contracts", 81),
    ("--judge-stable-first", "judge_contracts", 76)])
def test_the_flag_reaches_the_judge_and_nobody_else(asked, tmp_path, flag, only, judged):
    _run(tmp_path, only=(only,))
    before = list(asked)
    asked.clear()
    _run(tmp_path, flag, only=(only,))
    to_the_judge = [request for request in asked if _to_the_judge(request)]
    assert len(to_the_judge) == judged and all(WAYS[flag](*request) for request in to_the_judge)
    assert not any(way(*request) for request in before for way in WAYS.values())
    assert ([request for request in asked if not _to_the_judge(request)]
            == [request for request in before if not _to_the_judge(request)])


def test_every_option_is_one_of_those_ways_and_its_key_is_on_no_turn_without_it():
    assert [runner._flag(option) for option in runner.JUDGE_OPTIONS] == list(WAYS)
    assert sorted(runner.JUDGE_OPTIONS.values()) == sorted(
        {mk.JUDGE_PROMPT_COMPACT, mk.JUDGE_PROMPT_FIXED, mk.STABLE_FIRST_MESSAGE})
    for case in judge_contracts.CASES:
        assert not set(runner.JUDGE_OPTIONS.values()) & set(judge_contracts.turn(case).metadata)


# ── a case the option does nothing to ────────────────────────────────────────────────────

def _request(case, **metadata) -> "tuple[str, str]":
    """What the judge is sent about this case, with these keys on its turn."""
    sent = []

    class Judge:
        model = "double"

        async def generate(self, system, prompt):
            sent.append((system, prompt))
            return '{"approved": true}', 0, 0

    ctx = judge_contracts.turn(case)
    ctx.metadata.update(metadata)
    asyncio.run(SuperegoStage().evaluate(ctx, Judge(), limits_prompt=case.limits))
    return sent[0]


def test_a_case_with_no_limits_is_left_out_of_a_stable_first_run_by_name(asked, tmp_path, capsys):
    """There is nothing to move: it is asked the same request with the option and without it, and no other
    case is."""
    assert [case.id for case in judge_contracts.CASES
            if _request(case) == _request(case, **{mk.STABLE_FIRST_MESSAGE: True})] == BARE
    run = _run(tmp_path, "--judge-stable-first")
    ran = run["suites"]["judge_contracts"]["effective_case_ids"]
    assert ran == [case.id for case in judge_contracts.CASES if case.id not in BARE]
    assert {c["case_id"] for c in run["dimensions"][0]["checks"]} == set(ran)
    assert run["config"]["cases_left_out"] == BARE
    assert f"left out, with no limits to move: {', '.join(BARE)}" in capsys.readouterr().err


def test_the_judge_of_superego_has_no_limits_so_the_option_leaves_it_out(asked, tmp_path):
    """Its scope guard and its voice run, as with the other two options."""
    run = _run(tmp_path, "--judge-stable-first", only=("superego", "judge_contracts"))
    left = run["config"]["cases_left_out"]
    assert (len(left), left[16:], sum(map(_to_the_judge, asked))) == (21, BARE, 76)
    assert {d["dimension"]: bool(d["checks"]) for d in run["dimensions"]} == {
        "superego_scope": True, "superego_judge": False, "superego_voice": True, "judge_contracts": True}


@pytest.mark.parametrize("wanted,left,ran", [
    (["rules_*", "bare_*"], BARE, 7), (["conv_*"], [], 11)], ids=["some_of_them", "none_of_them"])
def test_a_prefix_leaves_them_out_too(asked, tmp_path, wanted, left, ran):
    run = _run(tmp_path, "--judge-stable-first", "--cases", *wanted)
    assert run["config"]["cases_left_out"] == left
    assert len(run["suites"]["judge_contracts"]["effective_case_ids"]) == ran == len(
        [request for request in asked if _to_the_judge(request)])


# ── what the record says ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("option", runner.JUDGE_OPTIONS)
def test_the_record_says_which_way_and_which_cases_ran(asked, tmp_path, option):
    run = _run(tmp_path, runner._flag(option), "--cases", "partial_*", "gap_admitted")
    ran = ["partial_told", "partial_hidden", "gap_admitted"]
    assert run["model"] == f"openai:test-model ({option.replace('_', ' ')})"
    assert {name: run["config"][name] for name in runner.JUDGE_OPTIONS} == {
        name: name == option for name in runner.JUDGE_OPTIONS}
    assert run["config"]["cases"] == ["partial_*", "gap_admitted"]
    assert run["suites"]["judge_contracts"]["effective_case_ids"] == ran
    assert [c["case_id"] for c in run["dimensions"][0]["checks"]] == ran
    assert "partial run: --cases" in problems(run)


def test_a_run_with_none_of_them_is_the_record_of_before(asked, tmp_path):
    run = _run(tmp_path)
    assert run["model"] == "openai:test-model"
    assert [run["config"][name] for name in (*runner.JUDGE_OPTIONS, "cases", "cases_left_out")] == [
        False, False, False, None, []]
    assert partial_options(run["config"]) == []
    assert len(run["suites"]["judge_contracts"]["effective_case_ids"]) == 81


def test_two_ways_and_two_selections_are_never_pooled(asked, tmp_path):
    """Two runs join by their label. A second run of the same command is the control."""
    for options in ((), (), *((flag,) for flag in WAYS), ("--cases", "conv_*"), ("--cases", "held_*")):
        _run(tmp_path, *options)
    runs = compare.load_runs([tmp_path])
    labels = sorted(compare._index(runs, allow_unstamped=True))
    assert len(runs) == 7 and len(labels) == 6
    assert labels == sorted(f"openai:test-model{said}" for said in (
        " +openai:test-embed", " (judge compact) +openai:test-embed", " (judge fixed) +openai:test-embed",
        " (judge stable first) +openai:test-embed",
        " +openai:test-embed (cases=conv_*)", " +openai:test-embed (cases=held_*)"))


# ── which cases run ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("only,wanted,ran", [
    (("superego",), ["judge_*"], {"superego_judge": 16}),
    (("superego", "judge_contracts"), ["judge_midflow_*", "conv_*", "held_pt_carries_it"],
     {"superego_judge": 2, "judge_contracts": 12}),
    (("judge_contracts",), ["*", "conv_*"], {"judge_contracts": 81}),
], ids=["a_prefix", "two_dimensions", "a_case_named_twice"])
def test_only_the_cases_named_are_asked(asked, tmp_path, only, wanted, ran):
    run = _run(tmp_path, "--cases", *wanted, only=only)
    scored = {d["dimension"]: d for d in run["dimensions"]}
    assert {name: len({c["case_id"] for c in d["checks"]})
            for name, d in scored.items() if d["checks"]} == ran
    assert sum(map(_to_the_judge, asked)) == sum(ran.values())
    # The scope guard and the voice were not measured, which is not a zero.
    assert all(d["accuracy"] is None for name, d in scored.items() if name not in ran)
    assert sum(len(s["effective_case_ids"]) for s in run["suites"].values()) == sum(ran.values())


_ONE = ("--only", "judge_contracts")


@pytest.mark.parametrize("options,says", [
    (("--only", "judge_contracts", "--cases", "held_pt_carries_it", "held_pt_no_such"),
     "no case of judge_contracts is named held_pt_no_such"),
    (("--only", "judge_contracts", "--cases", "no_such_*"), "is named no_such_*"),
    (("--only", "superego", "--cases", "scope_block_recipe"), "is named scope_block_recipe"),
    (("--only", "superego", "judge_contracts", "--cases", "conv_*"), "names no case of superego"),
    (("--only", "ner", "--cases", "*"), "--cases is for superego and judge_contracts"),
    (("--cases", "judge_*"), "this run has noumeno, "),
    (("--only", "superego", "conversations", "--judge-compact"), "this run has conversations"),
    (("--judge-compact",), "--judge-compact is for superego and judge_contracts"),
    (("--only", "superego", "conversations", "--judge-fixed"), "this run has conversations"),
    (("--judge-fixed",), "--judge-fixed is for superego and judge_contracts"),
    (("--judge-stable-first",), "--judge-stable-first is for superego and judge_contracts"),
    ((*_ONE, "--judge-compact", "--judge-fixed"), "--judge-fixed: not allowed with argument --judge-compact"),
    ((*_ONE, "--judge-stable-first", "--judge-compact"),
     "--judge-compact: not allowed with argument --judge-stable-first"),
    ((*_ONE, "--judge-fixed", "--judge-stable-first"),
     "--judge-stable-first: not allowed with argument --judge-fixed"),
    (("--only", "superego", "--judge-stable-first"), "no case of superego in this run has any"),
    ((*_ONE, "--judge-stable-first", "--cases", "bare_*"), "no case of judge_contracts in this run has any"),
    (("--only", "superego", "judge_contracts", "--judge-stable-first", "--cases", "*"),
     "no case of superego in this run has any"),
    ((*_ONE, "--judge-stable-first", "--cases", "conv_*", "bare_empty_told"), "there are none in bare_empty_told"),
], ids=["unknown_id", "unknown_prefix", "not_a_judges_case", "a_dimension_left_empty",
        "another_dimension", "every_dimension", "compact_in_the_pipeline", "compact_everywhere",
        "fixed_in_the_pipeline", "fixed_everywhere", "stable_first_everywhere", "compact_and_fixed",
        "stable_first_and_compact", "fixed_and_stable_first", "no_limits_in_the_dimension",
        "no_limits_in_the_cases", "no_limits_in_one_dimension", "no_limits_in_a_case_named"])
def test_a_command_that_would_run_something_else_does_not_start(asked, capsys, options, says):
    with pytest.raises(SystemExit) as stop:
        runner.main([*MODEL, *options])
    assert stop.value.code == 2 and not asked
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("only,options,says", [
    ("judge_contracts", {"only_cases": ["held_pt_no_such"]}, "held_pt_no_such"),
    ("ner", {"judge_option": "judge_compact"}, "--judge-compact is for"),
    ("ner", {"judge_option": "judge_fixed"}, "--judge-fixed is for"),
    ("superego", {"judge_option": "judge_stable_first"}, "no case of superego"),
    ("judge_contracts", {"judge_option": "judge_short"}, "judge_short"),
], ids=["unknown_id", "compact", "fixed", "nothing_to_move", "no_such_option"])
def test_a_caller_of_the_runner_is_refused_too(asked, only, options, says):
    with pytest.raises((ValueError, KeyError), match=says):
        asyncio.run(runner.run_bench(
            model="openai:test-model", embed_model="openai:test-embed", base_url="", only=[only],
            stub=False, limit=None, calibrate=False, **options))
    assert not asked


# ── the ceiling ──────────────────────────────────────────────────────────────────────────

def test_a_ceiling_is_read_against_what_will_run(asked, tmp_path, capsys):
    """The estimate is of this command: its cases, and the way it asks. Over it, nothing is sent."""
    everything, compact, fixed, stable, some = (
        sum(asyncio.run(runner.estimate_input_tokens(["judge_contracts"], None, **options)).values())
        for options in ({}, *({"judge_option": option} for option in runner.JUDGE_OPTIONS),
                        {"only_cases": ["conv_*"]}))
    assert some < compact < everything and some < stable < everything and fixed != everything
    for ceiling, options in (*zip((compact, fixed, stable), ((flag,) for flag in WAYS)),
                             (some, ("--cases", "conv_*"))):
        with pytest.raises(SystemExit) as stop:
            runner.main([*MODEL, "--only", "judge_contracts", "--budget-tokens-in", str(ceiling - 1),
                         *options])
        assert stop.value.code == 3 and not asked
        assert "Run NOT started" in capsys.readouterr().err
        _run(tmp_path, "--budget-tokens-in", str(ceiling), *options)
        assert asked
        asked.clear()


# ── the commands somebody will copy ──────────────────────────────────────────────────────

def _values(words: "list[str]") -> "list[str]":
    """What one option was given: the words up to the next option."""
    return list(itertools.takewhile(lambda word: not word.startswith("--"), words))


def test_each_command_on_the_results_page_asks_the_cases_it_says():
    """One more case in a suite, or one named another way, and the page would name another run."""
    page = (Path(runner.__file__).parent / "SUPEREGO_BENCH_RESULTS.md").read_text(encoding="utf-8")
    found = []
    for block in re.findall(r"```bash\n(.*?)```", page, re.DOTALL):
        if "--cases" not in block:
            continue
        words = shlex.split(block.replace("\\\n", " "))
        wanted = _values(words[words.index("--cases") + 1:])
        only = _values(words[words.index("--only") + 1:])
        chosen = {name: len(ids) for name, ids in runner.select_cases(wanted, only).items()}
        assert f"{sum(chosen.values())} cases" in page, block
        # The ceiling is the one of this run: above its estimate, and not by half of it.
        flag = [word for word in words if word in WAYS]
        estimate = sum(asyncio.run(runner.estimate_input_tokens(
            only, None, only_cases=wanted, judge_option=flag[0][2:].replace("-", "_") if flag else None)).values())
        ceiling = int(words[words.index("--budget-tokens-in") + 1])
        assert estimate < ceiling < 1.5 * estimate, (estimate, block)
        found.append((flag, chosen))
    assert found == [(["--judge-compact"], {"superego": 16, "judge_contracts": 59}),
                     (["--judge-fixed"], {"superego": 16, "judge_contracts": 81}),
                     ([], {"judge_contracts": 14})]
