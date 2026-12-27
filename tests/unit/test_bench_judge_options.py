"""`--judge-compact` and `--cases`: the judge asked with another wording, or about some of its cases.

Both are options of one run, for the two dimensions that ask the judge about a turn written by hand.
What has to hold is that the record says what ran: two wordings never pool under one label, a run of
some cases is a partial one, and a name that is no case, or a dimension the option does nothing to,
stops the command before anything is sent. No model is called: the paid backend is a double.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import shlex
from pathlib import Path

import pytest

from cogno_anima.stages.superego import SuperegoStage
from cognobench import compare, runner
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
    return any(str(row["block"]).startswith("criteria_")
               for row in SuperegoStage.judge_prompt_inventory(request[1]))


# ── who is asked with the other wording ──────────────────────────────────────────────────

@pytest.mark.parametrize("only,judged", [("superego", 16), ("judge_contracts", 67)])
def test_the_flag_reaches_the_judge_and_nobody_else(asked, tmp_path, only, judged):
    _run(tmp_path, only=(only,))
    long = list(asked)
    asked.clear()
    _run(tmp_path, "--judge-compact", only=(only,))
    assert len(asked) == len(long) >= judged
    moved = [short for before, short in zip(long, asked) if before != short]
    assert len(moved) == sum(map(_to_the_judge, asked)) == judged
    for _, prompt in moved:
        assert _to_the_judge(("", prompt)) and "\nGROUNDED: " in prompt
    assert not any("\nGROUNDED: " in prompt for _, prompt in long)


# ── what the record says ─────────────────────────────────────────────────────────────────

def test_the_record_says_which_wording_and_which_cases_ran(asked, tmp_path):
    run = _run(tmp_path, "--judge-compact", "--cases", "partial_*", "gap_admitted")
    ran = ["partial_told", "partial_hidden", "gap_admitted"]
    assert run["model"] == "openai:test-model (judge compact)"
    assert (run["config"]["judge_compact"], run["config"]["cases"]) == (True, ["partial_*", "gap_admitted"])
    assert run["suites"]["judge_contracts"]["effective_case_ids"] == ran
    assert [c["case_id"] for c in run["dimensions"][0]["checks"]] == ran
    assert "partial run: --cases" in problems(run)


def test_a_run_with_neither_is_the_record_of_before(asked, tmp_path):
    run = _run(tmp_path)
    assert run["model"] == "openai:test-model"
    assert (run["config"]["judge_compact"], run["config"]["cases"]) == (False, None)
    assert partial_options(run["config"]) == []
    assert len(run["suites"]["judge_contracts"]["effective_case_ids"]) == 67


def test_two_wordings_and_two_selections_are_never_pooled(asked, tmp_path):
    """Two runs join by their label. A second run of the same command is the control."""
    for options in ((), (), ("--judge-compact",), ("--cases", "conv_*"), ("--cases", "held_*")):
        _run(tmp_path, *options)
    runs = compare.load_runs([tmp_path])
    labels = sorted(compare._index(runs, allow_unstamped=True))
    assert len(runs) == 5 and len(labels) == 4
    assert labels == sorted(f"openai:test-model{said}" for said in (
        " +openai:test-embed", " (judge compact) +openai:test-embed",
        " +openai:test-embed (cases=conv_*)", " +openai:test-embed (cases=held_*)"))


# ── which cases run ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("only,wanted,ran", [
    (("superego",), ["judge_*"], {"superego_judge": 16}),
    (("superego", "judge_contracts"), ["judge_midflow_*", "conv_*", "held_pt_carries_it"],
     {"superego_judge": 2, "judge_contracts": 12}),
    (("judge_contracts",), ["*", "conv_*"], {"judge_contracts": 67}),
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
], ids=["unknown_id", "unknown_prefix", "not_a_judges_case", "a_dimension_left_empty",
        "another_dimension", "every_dimension", "compact_in_the_pipeline", "compact_everywhere"])
def test_a_command_that_would_run_something_else_does_not_start(asked, capsys, options, says):
    with pytest.raises(SystemExit) as stop:
        runner.main([*MODEL, *options])
    assert stop.value.code == 2 and not asked
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("only,options", [
    ("judge_contracts", {"only_cases": ["held_pt_no_such"]}), ("ner", {"judge_compact": True})])
def test_a_caller_of_the_runner_is_refused_too(asked, only, options):
    with pytest.raises(ValueError, match="held_pt_no_such|--judge-compact is for"):
        asyncio.run(runner.run_bench(
            model="openai:test-model", embed_model="openai:test-embed", base_url="", only=[only],
            stub=False, limit=None, calibrate=False, **options))
    assert not asked


# ── the ceiling ──────────────────────────────────────────────────────────────────────────

def test_a_ceiling_is_read_against_what_will_run(asked, tmp_path, capsys):
    """The estimate is of this command: its cases, and its wording. Over it, nothing is sent."""
    everything, compact, some = (
        sum(asyncio.run(runner.estimate_input_tokens(["judge_contracts"], None, **options)).values())
        for options in ({}, {"judge_compact": True}, {"only_cases": ["conv_*"]}))
    assert some < compact < everything
    for ceiling, options in ((compact, ("--judge-compact",)), (some, ("--cases", "conv_*"))):
        with pytest.raises(SystemExit) as stop:
            runner.main([*MODEL, "--only", "judge_contracts", "--budget-tokens-in", str(ceiling - 1),
                         *options])
        assert stop.value.code == 3 and not asked
        assert "Run NOT started" in capsys.readouterr().err
        _run(tmp_path, "--budget-tokens-in", str(ceiling), *options)
        assert asked
        asked.clear()


# ── the command somebody will copy ───────────────────────────────────────────────────────

def _values(words: "list[str]") -> "list[str]":
    """What one option was given: the words up to the next option."""
    return list(itertools.takewhile(lambda word: not word.startswith("--"), words))


def test_the_command_on_the_results_page_asks_the_75_cases_it_says():
    page = (Path(runner.__file__).parent / "SUPEREGO_BENCH_RESULTS.md").read_text(encoding="utf-8")
    block, = [text for text in re.findall(r"```bash\n(.*?)```", page, re.DOTALL) if "--cases" in text]
    words = shlex.split(block.replace("\\\n", " "))
    wanted = _values(words[words.index("--cases") + 1:])
    only = _values(words[words.index("--only") + 1:])
    chosen = runner.select_cases(wanted, only)
    assert {name: len(ids) for name, ids in chosen.items()} == {"superego": 16, "judge_contracts": 59}
    assert "--judge-compact" in words and "--budget-tokens-in" in words
