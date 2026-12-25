"""A spending ceiling that is code: `--budget-tokens-in N`.

It fails CLOSED in the three places a run can overspend: a run that is estimated above it does
not start, a run whose size nobody can tell does not start, and a run that reaches it stops with
its dimension INVALID. No model is called here: the "paid" backend is a double.
"""

import asyncio
import json

import pytest

from cogno_synapse.errors import SynapseError
from cognobench import runner
from cognobench.harness import (
    BudgetExceeded, InputBudget, TokenTally, build_stub, estimate_tokens,
)


class Paid:
    """A provider that answers like the stub and reports what it charged for the prompt."""

    model = "paid"

    def __init__(self, per_call=None):
        self._inner = build_stub()[0]
        self._per_call = per_call
        self.calls = 0

    async def generate(self, system, prompt):
        self.calls += 1
        text, _, out = await self._inner.generate(system, prompt)
        return text, estimate_tokens(len(system + prompt)) if self._per_call is None \
            else self._per_call, out


@pytest.fixture
def paid(monkeypatch):
    """Route `--model openai:…` to a double, and hand the test that double."""
    made = []

    def install(**kw) -> Paid:
        backend = Paid(**kw)
        monkeypatch.setattr(runner, "build_cloud", lambda spec: made.append(spec) or backend)
        monkeypatch.setattr(runner, "build_embedder", lambda *spec: build_stub()[1])

        async def discriminates(embedder):
            return True, 0.1
        monkeypatch.setattr(runner, "preflight_embedder", discriminates)
        backend.built = made
        return backend

    return install


def _run(budget, only=("ner",), limit=2):
    return asyncio.run(runner.run_bench(
        model="openai:test-model", embed_model="openai:test-embed", base_url="",
        only=list(only), stub=False, limit=limit, calibrate=False, budget_tokens_in=budget))


def _estimate(only=("ner",), limit=2) -> int:
    return sum(asyncio.run(runner.estimate_input_tokens(list(only), limit)).values())


# ── before the run ───────────────────────────────────────────────────────────

def test_a_run_estimated_above_the_ceiling_does_not_start(paid, capsys):
    backend = paid()
    with pytest.raises(SystemExit) as stop:
        _run(_estimate() - 1)
    assert stop.value.code == 3
    assert backend.calls == 0 and not backend.built       # not even constructed
    err = capsys.readouterr().err
    assert "Run NOT started" in err and "above the ceiling" in err


def test_a_run_nobody_can_estimate_does_not_start(paid, capsys, monkeypatch):
    """No estimate is not a small estimate. Three ways to have none: the stub run breaks, it
    comes back INVALID, and it sends no prompt."""
    backend = paid()

    async def breaks(*args, **kw):
        raise RuntimeError("the harness is broken")

    async def dead(*args, **kw):
        return runner.DimensionResult(name="ner", invalid_reason="transport: down")

    async def silent(*args, **kw):
        return runner.DimensionResult(name="ner", checks=[])

    for unestimated in (breaks, dead, silent):
        monkeypatch.setattr(runner, "run_ner", unestimated)
        with pytest.raises(SystemExit) as stop:
            _run(10**9)
        assert stop.value.code == 3, unestimated.__name__
        assert "cannot be estimated" in capsys.readouterr().err, unestimated.__name__
    assert backend.calls == 0 and not backend.built


def test_a_run_that_fits_runs_and_reports_what_it_spent(paid):
    backend = paid()
    estimate = _estimate()
    report = _run(estimate)
    assert [d.valid for d in report.dimensions] == [True]
    assert backend.calls == report.llm_calls > 0
    assert 0 < report.tokens_in <= estimate


# ── during the run ───────────────────────────────────────────────────────────

def test_a_run_that_reaches_the_ceiling_stops_there(paid):
    """The estimate is made over a stub, so a model can cost more than it. The dimension that
    crossed is INVALID, the ones after it are named as not run, and nothing more is sent."""
    ceiling = _estimate(("noumeno", "ner"))
    backend = paid(per_call=ceiling)
    report = _run(ceiling, ("noumeno", "ner"))
    noumeno, ner = report.dimensions
    assert not noumeno.valid and noumeno.invalid_reason.startswith("budget:")
    assert not ner.valid and ner.invalid_reason.startswith("not run (budget:")
    assert backend.calls == 1
    assert report.total == 0                               # an INVALID dimension never scores


def test_a_stage_that_answers_for_a_dead_backend_does_not_hide_the_ceiling(paid):
    """The scope guard fails open and the judge fails closed: both turn the refusal of a call
    into a verdict, so the ceiling is read from the budget and not from an exception."""
    ceiling = _estimate(("superego",))
    paid(per_call=ceiling // 3)
    report = _run(ceiling, ("superego",))
    assert len(report.dimensions) == 3
    assert all((d.invalid_reason or "").startswith("budget:") for d in report.dimensions)


def test_reaching_the_ceiling_exits_1_and_starts_no_other_repeat(paid, monkeypatch, tmp_path):
    """Exit 1 is a run that started and is not a measurement; 3 is one that did not start."""
    ceiling = _estimate()
    paid(per_call=ceiling)
    code = runner.main(["--only", "ner", "--limit", "2", "--model", "openai:test-model",
                        "--embed-model", "openai:test-embed", "--repeat", "3", "--no-failures",
                        "--budget-tokens-in", str(ceiling), "--out", str(tmp_path)])
    assert code == 1
    artifacts = list(tmp_path.glob("*.json"))
    assert len(artifacts) == 1
    recorded = json.loads(artifacts[0].read_text())
    assert recorded["config"]["budget_tokens_in"] == ceiling
    assert recorded["invalid_dimensions"] == ["ner"]


def test_every_call_is_checked_before_and_after():
    async def script():
        budget = InputBudget(100)
        cheap = TokenTally(Paid(per_call=60), budget)
        await cheap.generate("", "x" * 200)                # estimated 50, charged 60
        assert budget.spent == 60
        with pytest.raises(BudgetExceeded):                # 60 + 50 does not fit: not sent
            await cheap.generate("", "x" * 200)
        assert cheap._inner.calls == 1
        with pytest.raises(BudgetExceeded):                # …nor is a small one afterwards
            await cheap.generate("", "x")
        assert cheap._inner.calls == 1

        budget = InputBudget(100)
        with pytest.raises(BudgetExceeded):                # charged above what was estimated
            await TokenTally(Paid(per_call=101), budget).generate("", "x")
        assert budget.exceeded

    asyncio.run(script())


def test_usage_nobody_reported_is_charged_by_its_estimate():
    """A provider that reports zero, or a call that failed after the prompt was sent, would
    otherwise be free and the ceiling would never be reached."""
    class Broken(Paid):
        async def generate(self, system, prompt):
            raise ConnectionError("cut")

    async def script():
        budget = InputBudget(1000)
        await TokenTally(Paid(per_call=0), budget).generate("", "x" * 400)
        assert budget.spent == 100
        with pytest.raises(ConnectionError):
            await TokenTally(Broken(), budget).generate("", "x" * 400)
        assert budget.spent == 200

    asyncio.run(script())


# ── a paid run is not lost ───────────────────────────────────────────────────

@pytest.mark.parametrize("failure", [KeyError, SynapseError])
@pytest.mark.parametrize("breaks,marked", [
    ("run_ner", ["ner"]),
    ("run_superego", ["superego_scope", "superego_judge", "superego_voice"]),
])
def test_a_dimension_that_crashes_is_invalid_and_the_rest_is_written(
        paid, monkeypatch, tmp_path, capsys, failure, breaks, marked):
    """The model was paid for the dimensions before it, and an exception nobody expected threw
    them away with the run. The record says which class it was and never what it said: the text
    of an exception can quote a prompt, a reply or a key, and a recorded run is published."""
    paid()

    async def crash(*_args, **_kw):
        raise failure("words of a contact")

    monkeypatch.setattr(runner, breaks, crash)
    code = runner.main(["--only", "noumeno", breaks.removeprefix("run_"), "drift", "--limit", "2",
                        "--model", "openai:test-model", "--embed-model", "openai:test-embed",
                        "--out", str(tmp_path)])
    written = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    run = json.loads(written)
    assert code == 1 and run["invalid_dimensions"] == marked
    dims = {d["dimension"]: d for d in run["dimensions"]}
    assert list(dims) == ["noumeno", *marked, "drift"]
    assert all(dims[name]["invalid_reason"] == f"crashed: {failure.__name__}" for name in marked)
    assert dims["noumeno"]["checks"] and dims["drift"]["checks"]
    printed = capsys.readouterr()
    assert "words of a contact" not in written + printed.out + printed.err
    assert "test_bench_budget.py:" in printed.err            # where to look, for whoever ran it


# ── the estimate, and who sees it ────────────────────────────────────────────

def test_a_stub_run_prints_the_estimate_and_spends_nothing(capsys):
    assert runner.main(["--stub", "--only", "ner", "drift", "--limit", "2",
                        "--no-failures"]) == 0
    out = capsys.readouterr().out
    assert "input est." in out and "[ner]" in out and "[drift]" in out
    report = asyncio.run(runner.run_bench(
        model="stub", embed_model="stub", base_url="", only=["ner"], stub=True, limit=2,
        calibrate=False))
    assert report.tokens_in == report.llm_calls == 0
    assert report.meta["input_tokens_estimate"] == asyncio.run(
        runner.estimate_input_tokens(["ner"], 2))


@pytest.mark.parametrize("chars,tokens", [(0, 0), (1, 1), (4, 1), (5, 2), (400, 100)])
def test_four_characters_are_a_token_rounded_up(chars, tokens):
    assert estimate_tokens(chars) == tokens


def test_a_stub_takes_no_ceiling(capsys):
    """It would be accepted and mean nothing: a stub spends nothing."""
    with pytest.raises(SystemExit) as stop:
        runner.main(["--stub", "--budget-tokens-in", "10"])
    assert stop.value.code == 2
    assert "--budget-tokens-in needs a real run" in capsys.readouterr().err


# The provider failed (INVALID) in a core dimension, in one that probes its backends first, and in a
# suite whose stage answers for a call that failed. Or the model wrote garbage, which is a red check.
@pytest.mark.parametrize("answer,only,valid", [
    (SynapseError("words of a contact"), ["noumeno", "superego", "scope_followup"], False),
    ('{"words of a contact": ', ["noumeno"], True),
], ids=["the_call_fails", "the_reply_is_not_json"])
def test_what_a_case_raised_is_recorded_by_its_class(paid, monkeypatch, tmp_path, capsys, answer,
                                                     only, valid):
    """The same rule one level down, where a single case or call raises. A parse error quotes the
    reply it could not read, and a transport error what the provider answered."""
    backend = paid()

    async def breaks(system, prompt):
        if isinstance(answer, Exception):
            raise answer
        return answer, 1, 1

    monkeypatch.setattr(backend, "generate", breaks)
    assert runner.main(["--only", *only, "--limit", "1", "--model", "openai:test-model",
                        "--embed-model", "openai:test-embed", "--out", str(tmp_path)]) \
        == (0 if valid else 1)
    written = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    printed = capsys.readouterr()
    assert "words of a contact" not in written + printed.out + printed.err
    noumeno, *others = json.loads(written)["dimensions"]
    kind = "StageParseError" if valid else "SynapseError"
    assert [e["message"] for e in noumeno["error_detail"]] == [kind]
    if valid:
        assert [(c["field"], c["actual"]) for c in noumeno["checks"]] == [("case_error", kind)]
    else:
        assert all(d["invalid_reason"].endswith(f": {kind}") for d in (noumeno, *others))
