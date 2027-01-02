"""The reference pipeline does not fall behind the library again without somebody deciding it.

It did once: the library gained signals between the stages, the bench went on calling the
stages as before, and its scores were about a turn no host runs. The suite hash covers the
cases, so nothing went red. Two things hold it now: every key the library reads from
`ctx.metadata` is either carried by the bench or named with a reason, and every recorded run
says which wiring made it.
"""

import asyncio
import json
import re
from pathlib import Path

import pytest

from cogno_anima import metakeys
from cognobench import pipeline, runner
from cognobench.contracts._fixtures import Scripted
from cognobench.conversation_cases import CONVERSATION_CASES
from cognobench.dimensions import run_conversations
from cognobench.harness import build_stub
from cognobench.reference import FIRST_WIRING, wiring_of
from cognobench.report import render
from cognobench.types import BenchReport

KEYS = {name: value for name, value in vars(metakeys).items()
        if name.isupper() and isinstance(value, str)}


def test_every_metadata_key_of_the_library_is_in_exactly_one_group():
    groups = {"WIRED": pipeline.WIRED, "CORE_WRITTEN": pipeline.CORE_WRITTEN,
              "NOT_WIRED": tuple(pipeline.NOT_WIRED)}
    assert len(KEYS) == len(set(KEYS.values())) >= 52
    where = {name: [g for g, keys in groups.items() for key in keys if key == value]
             for name, value in KEYS.items()}
    undecided = [name for name, found in where.items() if not found]
    assert not undecided, (
        f"the library has keys the bench says nothing about: {undecided}. Carry each in a turn "
        f"of the bench (WIRED), or write in NOT_WIRED why not (cognobench/pipeline.py)")
    twice = {name: found for name, found in where.items() if len(found) > 1}
    assert not twice, twice
    unknown = {key for keys in groups.values() for key in keys} - set(KEYS.values())
    assert not unknown, f"declared and not a key of the library: {unknown}"


def test_a_key_left_out_says_why():
    assert all(len(reason.split()) > 4 for reason in pipeline.NOT_WIRED.values())


@pytest.mark.parametrize("source", ["pipeline.py", "dimensions.py"])
def test_what_the_bench_stamps_is_declared_wired(source):
    """The declaration is held to the code: a key used in a turn cannot be listed as left out."""
    text = (Path(pipeline.__file__).parent / source).read_text(encoding="utf-8")
    used = set(re.findall(r"ctx\.metadata(?:\.\w+\(|\[)mk\.([A-Z_]+)", text))
    assert used, "the pattern found no key: it no longer reads this file"
    assert {KEYS[name] for name in used} <= set(pipeline.WIRED)


def test_what_an_option_of_the_runner_stamps_is_declared_wired():
    """The two functions that put it on a turn are handed the key, so the test above cannot see it."""
    assert set(runner.JUDGE_OPTIONS.values()) <= set(pipeline.WIRED)


def test_a_key_left_out_is_on_no_turn_a_contract_suite_writes():
    """A suite of `contracts/` builds its turns by hand, and "carried by no turn of the bench" is
    about those turns too."""
    suites = {path.name: set(re.findall(r"\bmk\.([A-Z_]+)", path.read_text(encoding="utf-8")))
              for path in (Path(pipeline.__file__).parent / "contracts").glob("*.py")}
    assert suites["judge_contracts.py"], "the pattern found no key: it no longer reads these files"
    assert {name: found for name, used in suites.items()
            if (found := sorted(key for key in used if KEYS[key] in pipeline.NOT_WIRED))} == {}


def test_a_recorded_run_says_which_wiring_made_it(tmp_path):
    assert runner.main(["--stub", "--only", "conversations", "--limit", "1", "--no-failures",
                        "--out", str(tmp_path)]) == 0
    run = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert wiring_of(run) == run["config"]["wiring"] == pipeline.WIRING != FIRST_WIRING


def _session(case_id: str, judge: str):
    """One recorded session over the stub, with a judge that always answers the same."""
    class Judge(Scripted):
        async def generate(self, system, prompt):
            self.prompts.append(prompt)
            return judge, 0, 0

    case = next(c for c in CONVERSATION_CASES if c.id == case_id)
    stub, embedder = build_stub()
    backend = Judge()
    return asyncio.run(run_conversations(stub, stub, embedder, [case], language="pt-BR",
                                         slots={"judge": backend})), backend.prompts


def test_a_turn_the_judge_never_approved_does_not_count_as_answered():
    """An exhausted turn that wrote nothing is voiced now and escalates to nobody. Reading only
    `needs_handoff`, the check would have turned green for every such turn, by itself."""
    dim, _ = _session("long_short_replies_late_injection",
                      '{"approved": false, "critique": "the reply is not supported"}')
    answered = [c for c in dim.checks if c.field == "no_handoff(soft)"]
    assert len(answered) > 5 and not [c.case_id for c in answered if c.correct]


def _answered_with_the_value(judge: str):
    """A session whose voice says the value the turn is about, whatever the judge decided."""
    case = next(c for c in CONVERSATION_CASES if c.id == "memory_grounded_reply")
    stub, embedder = build_stub()
    voice = Scripted(*[turn.expect_response_contains or "ok" for turn in case.turns])
    return case, asyncio.run(run_conversations(
        stub, stub, embedder, [case], language="pt-BR",
        slots={"voice": voice, "judge": Scripted(*[judge] * 2 * len(case.turns))}))


@pytest.mark.parametrize("judge,reasons,unflagged", [
    ('{"approved": false, "critique": "not supported"}', {"judge_exhausted": 1}, 1),
    ('{"approved": true, "critique": ""}', {}, 0),
], ids=["refused", "approved"])
def test_a_refused_turn_no_check_flags_is_counted(judge, reasons, unflagged):
    """An exhausted turn has a reply now, and when that reply names the value the grounding check
    is green. Where no `no_handoff` watches the turn, nothing said that the judge refused it."""
    case, dim = _answered_with_the_value(judge)
    assert not any(turn.expect_no_handoff for turn in case.turns)
    assert not [c.field for c in dim.checks if not c.correct]          # both score the same...
    assert (dim.meta["turns"], dim.meta["unapproved_turns"], dim.meta["unapproved_unflagged"]) \
        == (len(case.turns), reasons, unflagged)                       # ...and are told apart here
    line = next(row for row in render(BenchReport(dimensions=[dim])).splitlines()
                if "[conversations]" in row and "approval" in row)
    assert f"{unflagged}/{len(case.turns)} turns" in line
    assert ("judge_exhausted=1" in line) == bool(reasons)


def test_a_refused_turn_that_a_check_flags_is_not_called_unflagged():
    dim, _ = _session("long_short_replies_late_injection", '{"approved": false, "critique": "no"}')
    turns = {c.case_id for c in dim.checks}
    red = {c.case_id for c in dim.checks if not c.correct}
    refused = sum(dim.meta["unapproved_turns"].values())
    assert dim.meta["turns"] == len(turns) and len(red) > 5
    assert refused - dim.meta["unapproved_unflagged"] >= len(
        [c for c in dim.checks if c.field == "no_handoff(soft)"])


def test_recalled_memories_are_fenced():
    """They are other people's words. In the context the stages trust they rendered bare."""
    _, prompts = _session("memory_grounded_reply", '{"approved": true, "critique": ""}')
    memories = prompts[0].index("[MEMORIES]")
    assert prompts[0].rindex("<context_data", 0, memories) < memories < prompts[0].index(
        "</context_data>", memories)


def test_a_spanish_case_is_run_in_spanish():
    """A run forces one language on every case, so a Spanish sentence used to be marked
    "pt-BR propagated": a green about a language nobody spoke."""
    from cognobench.dimensions import _case_language

    assert _case_language("es", "pt-BR") == "es"
    assert _case_language("pt", "pt-BR") == "pt-BR"      # the run's own spelling of it
    assert _case_language("", "pt-BR") == "pt-BR"        # a case that declares none
    assert _case_language("es", None) is None            # detection is what is being measured
