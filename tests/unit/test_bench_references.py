"""A recorded run says where it came from, or it is on a closed list of the ones that do not.

`cognobench/results/` is public: its files are compared against, and quoted, by people who
never saw the machine that made them. `cognobench.reference.problems` names what is missing;
the runs recorded before the stamp existed are enumerated in :data:`LEGACY`, which can only
get shorter.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from cognobench import suites
from cognobench.reference import problems, stale

RESULTS = Path(suites.__file__).resolve().parent / "results"

# The runs of August 2026: none carries the tree that produced it. They stay as history, and
# they are labelled by being HERE. Never add to this list; a new reference is stamped.
LEGACY = frozenset({
    "20260807T023135040435-openai_gpt-4o-mini-r1.json",
    "20260807T025705849603-openai_gpt-4o-mini-r1.json",
    "20260807T031500802983-openai_gpt-4o-mini-r2.json",
    "20260807T032310608238-openai_gpt-4o-mini-r1.json",
    "20260807T032404075866-openai_gpt-4.1-nano-r1.json",
    "20260807T033201047086-openai_gpt-4o-mini-r3.json",
    "20260807T044637544270-qwen3_8b-r1.json",
    "20260807T055824902957-qwen3_8b-r2.json",
    "20260807T070724623485-qwen3_8b-r3.json",
    "20260807T154400758406-openai_gpt-4o-mini-r1.json",
    "20260807T160215753654-qwen3_8b-r1.json",
    "20260808T031610066679-qwen3_8b-r1.json",
    "20260808T045011580214-openai_gpt-4.1-nano-r1.json",
    "20260808T045744257483-openai_gpt-4o-mini-r1.json",
    "20260808T050613421469-openai_gpt-4.1-nano-r2.json",
    "20260808T052132174713-openai_gpt-4o-mini-r2.json",
    "20260808T052232334453-openai_gpt-4.1-nano-r3.json",
    "20260808T062123233649-openai_gpt-4o-mini-r3.json",
    "20260808T070720868446-qwen3_8b-r1.json",
    "20260824T201312497124-openai_gpt-4o-mini-r1.json",
    "20260824T201801926045-openai_gpt-4o-mini-r2.json",
    "20260824T202248525501-openai_gpt-4o-mini-r3.json",
    "20260824T202749344671-openai_gpt-4.1-nano-r1.json",
    "20260824T203342994422-openai_gpt-4.1-nano-r2.json",
    "20260824T203902273500-openai_gpt-4.1-nano-r3.json",
    "20260824T204423602134-openai_gpt-4o-mini-r1.json",
    "20260824T204846023239-openai_gpt-4o-mini-r2.json",
    "20260824T205321531630-openai_gpt-4o-mini-r3.json",
    "20260824T205720192892-openai_gpt-4.1-nano-r1.json",
    "20260824T210126009724-openai_gpt-4.1-nano-r2.json",
    "20260824T210530415278-openai_gpt-4.1-nano-r3.json",
    "20260824T211223104943-openai_gpt-4o-mini-r1.json",
    "20260824T211720522934-openai_gpt-4o-mini-r2.json",
    "20260824T212227910202-openai_gpt-4o-mini-r3.json",
    "20260824T212724134639-openai_gpt-4.1-nano-r1.json",
    "20260824T213132456202-openai_gpt-4.1-nano-r2.json",
    "20260824T213608598336-openai_gpt-4.1-nano-r3.json",
    # quarantine/: discarded runs, kept to show why
    "20260807T024349039634-openai_gpt-4o-mini-r2.json",
    "20260807T024631814182-openai_gpt-4o-mini-r3.json",
})


def recorded() -> "dict[str, dict]":
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.rglob("*.json")}


def test_every_recorded_run_says_where_it_came_from_or_is_on_the_closed_list():
    unexplained = {name: found for name, run in recorded().items()
                   if name not in LEGACY and (found := problems(run))}
    assert not unexplained, (
        f"{unexplained}\nA reference is made from a clean, committed tree with --out, on "
        f"whole suites. Re-record it; do not add it to LEGACY.")


def test_the_legacy_list_only_shrinks():
    runs = recorded()
    assert not LEGACY - set(runs), f"no longer recorded, drop them: {LEGACY - set(runs)}"
    assert len(LEGACY) <= 39, "the list of runs with no origin on record grew"
    healed = {name for name in LEGACY if not problems(runs[name])}
    assert not healed, f"these say where they came from now, drop them: {healed}"


# ── problems: one missing fact at a time ─────────────────────────────────────────────────

GOOD = {
    "model": "m",
    "config": {"tree": {"sha": "a" * 40, "subject": "s", "committed": "", "dirty": False,
                        "ruler": "b" * 40},
               "stub": False, "mutate": None, "calibrate": False, "limit": None,
               "wiring": "ref-9", "embed_model": "openai:text-embedding-3-small"},
    "suites": {"superego": {"suite_id": "superego-v1", "suite_hash": "1" * 16},
               "conversations": {"suite_id": "conversations-v2", "suite_hash": "2" * 16}},
    "dimensions": [{"dimension": "superego_judge"}, {"dimension": "conversations"}],
}


def changed(**config) -> dict:
    run = copy.deepcopy(GOOD)
    run["config"].update(config)
    return run


def test_a_stamped_whole_run_has_nothing_to_explain():
    assert problems(GOOD) == []


@pytest.mark.parametrize("config,names", [
    ({"tree": None}, "no tree sha"),
    ({"tree": {"sha": None}}, "no tree sha"),
    ({"tree": {"sha": "a" * 40, "dirty": True, "ruler": "r"}}, "dirty tree"),
    ({"tree": {"sha": "a" * 40, "dirty": False, "ruler": None}}, "no ruler"),
    ({"tree": {"sha": "a" * 40, "ruler": "r", "path": "/anywhere"}}, "local path"),
    ({"out": "/home/somebody/results"}, "local path"),
    ({"stub": True}, "--stub"), ({"mutate": "judge_approve"}, "--mutate"),
    ({"calibrate": True}, "--calibrate"), ({"limit": 3}, "--limit"),
    ({"wiring": None}, "no wiring stamp"),
])
def test_each_missing_fact_is_named_alone(config, names):
    found = problems(changed(**config))
    assert len(found) == 1 and names in found[0], found


def test_a_dimension_with_no_suite_hash_is_named():
    run = copy.deepcopy(GOOD)
    del run["suites"]["superego"]["suite_hash"]
    assert problems(run) == ["no suite hash for superego"]


def test_only_the_dimensions_that_run_the_pipeline_owe_a_wiring():
    run = changed(wiring=None)
    run["dimensions"] = [{"dimension": "superego_judge"}]
    assert problems(run) == []


def test_what_a_case_quotes_is_not_a_path_of_this_machine():
    """A check quotes the case and the model's reply: the measurement, not the machine."""
    run = copy.deepcopy(GOOD)
    run["dimensions"][0]["checks"] = [{"case_id": "c", "actual": "saved in /home/user/x"}]
    assert problems(run) == []
    run["dimensions"][0]["invalid_reason"] = "OSError('/home/user/x')"
    assert problems(run) == ["local path recorded in dimensions.invalid_reason"]


def test_a_run_on_an_older_suite_is_labelled_and_not_faulted():
    pins = {"superego": {"suite_hash": "1" * 16}, "conversations": {"suite_hash": "9" * 16}}
    assert stale(GOOD, pins) == ["conversations"]
    assert problems(GOOD) == []
    assert stale(GOOD, {}) == ["superego", "conversations"]


def test_a_stub_run_through_the_runner_owes_only_what_a_stub_owes(tmp_path):
    """The stamp the runner writes satisfies the reader of it: nothing but `--stub` itself,
    and the state of the working tree this suite happens to run in, stands in the way."""
    from cognobench.runner import main

    assert main(["--stub", "--only", "drift", "--out", str(tmp_path), "--no-failures"]) == 0
    run = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    run["config"]["tree"].update(dirty=False, ruler="r" * 40)
    assert problems(run) == ["partial run: --stub"]
