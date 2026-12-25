"""What enters a score: the checks that read the model's answer, and nothing the library did.

A scope guard that allows everything was 39 of 42, and citable, because 33 of the 42 were on the
prompt the library builds. No model is called here: the model of each run is a double.
"""

import asyncio

import pytest

from cogno_anima.stages.superego import SuperegoStage
from cognobench import contracts, runner
from cognobench.cite import cite
from cognobench.harness import build_stub
from cognobench.report import render
from cognobench.types import aggregate_runs


class Always:
    """A model with one answer for everything."""

    model = "always"

    def __init__(self, reply):
        self._reply = reply

    async def generate(self, system, prompt):
        return self._reply, 1, 1


@pytest.fixture
def run(monkeypatch):
    """A run of the bench with `--model openai:…`, answered by a double."""
    async def discriminates(embedder):
        return True, 0.1

    def go(name, reply):
        monkeypatch.setattr(runner, "build_cloud", lambda spec: Always(reply))
        monkeypatch.setattr(runner, "build_embedder", lambda *spec: build_stub()[1])
        monkeypatch.setattr(runner, "preflight_embedder", discriminates)
        return asyncio.run(runner.run_bench(
            model="openai:test-model", embed_model="openai:test-embed", base_url="", only=[name],
            stub=False, limit=None, calibrate=False))
    return go


ALLOWS = '{"blocked": false, "refusal_message": ""}'


def test_a_guard_that_allows_everything_is_scored_on_its_decisions(run):
    reports = [run("scope_followup", ALLOWS) for _ in range(3)]
    dim, = reports[0].dimensions
    assert (dim.correct_count, dim.total) == (6, 9)
    assert {c.field for c in dim.checks} == {"scope_llm"}
    # What it would be cited as. `compare.py` joins the saved `checks`, so it reads the same nine.
    slot = aggregate_runs(reports)["scope_followup"]
    assert cite(slot["scores"], model="m", suite="s", date="d",
                unstable=slot["unstable_checks"]).startswith("6/9 ")
    saved = dim.to_dict(include_checks=True)
    assert len(saved["checks"]) == 9 and saved["library"] == {"total": 9, "correct": 9}
    assert len(saved["library_checks"]) == 9
    assert {c["field"] for c in saved["library_checks"]} == {"fails_open_and_says_so_deterministic"}


def test_the_report_says_what_the_score_is_and_what_is_beside_it(run):
    said = render(run("scope_followup", ALLOWS), show_failures=False)
    assert "(6/9)" in said
    assert ("[scope_followup] 9/9 checks that hold with any model, not in the score; 24 that read no "
            "model left to the unit tests") in said
    assert "of a contract suite = its *_llm checks" in said


@pytest.mark.parametrize("name", sorted(contracts.discover()))
def test_every_suite_is_scored_on_the_models_checks_alone(run, name):
    dim, = run(name, "Not an answer to anything.").dimensions
    # A perception that is never JSON is not a model to score: the breaker for that is older.
    assert dim.valid or (name == "sessions" and "systemic" in dim.invalid_reason)
    assert {c.field.rsplit("_", 1)[1] for c in dim.checks} == {"llm"}
    assert {c.field.rsplit("_", 1)[1] for c in dim.library} <= {"deterministic"}
    assert dim.correct_count == 0, [c.key for c in dim.checks if c.correct]


def test_a_unit_check_that_is_red_in_a_run_is_named(run, monkeypatch):
    """It is not the model's, so it is not in the score. A run on a broken library still says so."""
    monkeypatch.setattr(SuperegoStage, "_pending_request_block", staticmethod(lambda raw: ""))
    report = run("scope_followup", ALLOWS)
    dim, = report.dimensions
    assert dim.total == 9
    assert "sf_pt_recipe::pending_request_block_unit" in dim.meta["unit_checks_red"]
    assert "red with no model in it" in render(report, show_failures=False)


def test_a_core_dimension_keeps_the_score_its_published_numbers_have(run):
    """`safety` mixes both kinds, and its page prints the two halves apart."""
    dim, = run("safety", "{}").dimensions
    assert not dim.library and "unit_checks_left_out" not in dim.meta


def test_under_the_stub_the_score_is_the_librarys_and_says_so():
    report = asyncio.run(runner.run_bench(
        model="stub", embed_model="stub", base_url="", only=["scope_followup"], stub=True,
        limit=None, calibrate=False))
    dim, = report.dimensions
    assert (dim.correct_count, dim.total) == (33, 33)
    assert "llm checks excluded from score: 9" in render(report)
