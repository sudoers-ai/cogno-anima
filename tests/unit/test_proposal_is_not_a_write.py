"""A call that only PROPOSES a write is not a write — one rule, read by everyone who records one.

A tool may run, read, commit nothing and ask first (``ToolResult.needs_confirmation``). What it
returns is a success that answers the call, so its dispatcher may well stamp ``ok`` and
``side_effect`` on it: both are true of the TOOL. The rule that it is not a commit lives in
``types.call_committed``, and these tests hold the readers of a raw result to it.

The shape is pinned as a literal (:data:`PROPOSAL`), so the rule is measured wherever this suite
runs. ``test_the_same_shape_from_a_real_skills_dispatcher`` measures it again over the object
``cogno-cortex`` builds, where that package is installed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cogno_anima.tools import (CommitRecordingDispatcher, IdempotentDispatcher,
                               InMemoryIdempotencyStore, PreJudgeDispatcher, PreJudgeSink,
                               PreJudgment, committed, new_sink)
from cogno_anima.types import (EgoResult, EgoStep, PipelineContext, StageMetrics, ToolExecution,
                               ToolResult, call_committed, committed_this_turn,
                               wrote_for_the_contact)

#: Everything a write says, plus "I did not do it — ask first".
PROPOSAL = {"output": "It starts in two hours. Cancel it?", "ok": True, "side_effect": True,
            "needs_confirmation": True}
#: The same call once the person said yes. The control of every test below.
WRITE = {**PROPOSAL, "output": "Cancelled.", "needs_confirmation": False}
_TOOL = "cancel_slot"


class _Source:
    def __init__(self, result) -> None:
        self.result = result
        self.calls = 0

    def tools_schema(self):
        return [{"type": "function", "function": {"name": _TOOL, "parameters": {}}}]

    async def execute(self, name, arguments):
        self.calls += 1
        return self.result

    def is_mutating(self, name):
        return True

    def requires_confirmation(self, name):
        return False


async def _approve(proposal):
    return PreJudgment("approved", None)


# ── the rule ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("side_effect", [True, False])
@pytest.mark.parametrize("asks", [True, False])
def test_a_commit_is_a_success_that_wrote_and_did_not_ask(ok, side_effect, asks):
    """The whole table: one row of the eight is a commit."""
    result = ToolResult(output="", ok=ok, side_effect=side_effect, needs_confirmation=asks)
    assert call_committed(result) is ((ok, side_effect, asks) == (True, True, False))


def test_a_record_that_has_no_such_field_is_read_by_the_other_two():
    """An executed call in the trace carries no ``needs_confirmation``: a held one is recorded
    ``ok=False``. Its absence must not read as "it asked"."""
    assert call_committed(ToolExecution(tool=_TOOL, ok=True, side_effect=True)) is True
    assert call_committed(ToolExecution(tool=_TOOL, ok=False, side_effect=True)) is False
    assert call_committed(SimpleNamespace(ok=True, side_effect=True)) is True
    assert call_committed(None) is False and call_committed(object()) is False


# ── who records a raw result ──────────────────────────────────────────────────────

@pytest.mark.parametrize("result, wrote", [(PROPOSAL, False), (WRITE, True)],
                         ids=["proposal", "write"])
async def test_the_commit_sink_records_the_write_and_not_the_proposal(result, wrote):
    sink = new_sink()
    source = _Source(ToolResult(**result))
    returned = await CommitRecordingDispatcher(source, sink).execute(_TOOL, {})
    assert committed(sink) is wrote
    assert returned is source.result, "the recorder must hand the result over untouched"


@pytest.mark.parametrize("enforced", [False, True], ids=["shadow", "enforced"])
@pytest.mark.parametrize("result, wrote", [(PROPOSAL, False), (WRITE, True)],
                         ids=["proposal", "write"])
async def test_the_pre_judge_files_a_proposal_as_not_committed(result, wrote, enforced):
    """Both paths to the record: beside the call, and after an enforced verdict let it run."""
    sink = PreJudgeSink()
    policy = {"enforce": lambda tool: True, "confirmed": lambda tool, args: False}
    dispatcher = PreJudgeDispatcher(_Source(ToolResult(**result)), judge=_approve, sink=sink,
                                    **(policy if enforced else {}))
    await dispatcher.execute(_TOOL, {})
    await sink.settle(grace_s=1.0)
    assert [(r["verdict"], r["committed"]) for r in sink.records] == [("approved", wrote)]


@pytest.mark.parametrize("result, runs", [(PROPOSAL, 2), (WRITE, 1)], ids=["proposal", "write"])
async def test_the_idempotency_guard_remembers_the_write_and_not_the_proposal(result, runs):
    """It always did; here so that the readers of the rule stay together."""
    source, store = _Source(ToolResult(**result)), InMemoryIdempotencyStore()
    for _ in range(2):
        await IdempotentDispatcher(source, store, scope="tenant:contact",
                                   rules={_TOOL: 600}).execute(_TOOL, {"id": "a7"})
    assert source.calls == runs


# ── who reads the turn's record ───────────────────────────────────────────────────

def _turn(*calls) -> PipelineContext:
    ctx = PipelineContext(user_input="cancel it")
    ctx.turn_executions = list(calls)
    return ctx


@pytest.mark.parametrize("predicate", [committed_this_turn, wrote_for_the_contact])
def test_a_leaner_record_that_kept_the_raw_result_is_read_the_same(predicate):
    """A host that accumulates its own records may keep the field the EGO already resolved."""
    record = {"tool": _TOOL, "ok": True, "side_effect": True}
    assert predicate(_turn(SimpleNamespace(**record, needs_confirmation=True))) is False
    assert predicate(_turn(SimpleNamespace(**record, needs_confirmation=False))) is True
    assert predicate(_turn(ToolExecution(**record))) is True


def test_the_executors_own_property_reads_the_same_rule():
    def _result(**call):
        return EgoResult(steps=[EgoStep(index=0, path="native",
                                        tool_calls=[ToolExecution(tool=_TOOL, **call)])],
                         metrics=StageMetrics(stage="ego", elapsed_ms=0.0, tokens_in=0,
                                              tokens_out=0, model="stub"))

    assert _result(ok=True, side_effect=True).has_side_effects is True
    assert _result(ok=False, side_effect=True, error="needs_confirmation").has_side_effects is False


# ── the other side of the contract ────────────────────────────────────────────────

async def test_the_same_shape_from_a_real_skills_dispatcher():
    """A mutating skill that asks, through ``cogno-cortex``'s own dispatcher, then confirmed.

    Skipped where that package is not installed (it depends on this one, so this suite does not
    require it); the literal above measures the same rule there."""
    cortex = pytest.importorskip("cogno_cortex")

    class _Cancel(cortex.BaseTool):
        @property
        def name(self):
            return _TOOL

        @property
        def description(self):
            return "cancel a slot"

        async def run(self, context):
            if context.metadata.get("confirmed"):
                return cortex.SkillResult(skill_name=self.name, payload="Cancelled.")
            return cortex.SkillResult(skill_name=self.name, payload=PROPOSAL["output"],
                                      needs_confirmation=True)

    manifest = cortex.SkillManifest(name=_TOOL, tool_class=_Cancel, mutating=True)
    for confirmed in (False, True):
        sink = new_sink()
        skills = cortex.build_dispatcher([manifest], metadata={"confirmed": confirmed})
        result = await CommitRecordingDispatcher(skills, sink).execute(_TOOL, {})
        assert result.ok is True and result.needs_confirmation is not confirmed
        assert committed(sink) is confirmed
