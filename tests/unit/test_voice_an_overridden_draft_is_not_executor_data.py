"""A draft an APPROVED run produced is not executor data when a host net overrode that run.

Sibling of ``test_voice_a_rejected_draft_is_not_executor_data``. That one closes the door for a
draft review REJECTED; this one closes the SAME door one case over — a run the judge APPROVED
that a host net the judge is not (a grounding or a read-only redo) caught and replaced with a
corrected branch.

## The shape

``SuperegoStage._tool_payload`` ends in a fallback: with no renderable tool record, the payload
used to become ``ctx.ego_result.draft``, rendered under ``# Data gathered by the executor
(ground figures/dates ONLY in this)``. A judge rejection already blanks that fallback. But an
APPROVAL does not mean the draft survived: a host net can replace the attempt the judge approved
with a corrected branch, and the surviving attempt then reaches the fallback with no record of
its own while the OVERRIDDEN run's performative draft is still sitting in ``draft``. Handing it
over lets the voice speak the data the redo already threw away.

The marker, read off the trace: a write was ATTEMPTED somewhere in the turn
(``write_attempted_this_turn``, over the shared source walk — a discarded attempt or the consult
counts) while the surviving attempt renders nothing. A write in the SURVIVING attempt renders —
a success as its result, a failure as ``FAILED``/``unavailable`` — so ``parts`` would not be
empty and the fallback is never reached; an empty ``parts`` beside an attempted write means the
write, and the draft that narrates it, belong to the branch the redo discarded.

## What stays exempt

A conversing turn that PROPOSED a course of action without writing (no attempted write) keeps its
draft — it is the turn's own answer, the "question-exemption" shape the unread-times net leaves
alone. The anti-repeat guard keeps its draft (it refused nothing). A judge rejection is blanked
by the earlier branch, unchanged. Each is pinned below.

Deterministic: every assertion is on the RENDERED voice prompt, never on a model's reply. The
tool NAMES and figures are synthetic stand-ins.
"""

from __future__ import annotations

import hashlib

from cogno_anima import metakeys as mk
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.types import EgoResult, EgoStep, ToolExecution

from tests.unit.test_superego import _ctx, _m

# A performative draft: it narrates an action as done.
PERFORMATIVE = "Pronto! Agendei sua consulta para amanhã às 14h."
# A read the CORRECTED branch ran — the final branch's data.
READ_RESULT = "check_calendar: tomorrow has openings at 14h and 16h"

DATA_HEADER = "# Data gathered by the executor"


def _surviving_no_record(draft: str = PERFORMATIVE) -> EgoResult:
    """The surviving attempt: a draft, and NOT one renderable tool record of its own."""
    return EgoResult(
        steps=[EgoStep(index=0, path="native", assistant_text=draft, tool_calls=[])],
        metrics=_m("ego"))


def _overridden_write() -> ToolExecution:
    """The write the OVERRIDDEN attempt landed — gone from the surviving attempt, still on the
    turn (``ctx.turn_executions``), which is where ``write_attempted_this_turn`` finds it."""
    return ToolExecution(tool="book_appointment", arguments={"when": "14h"},
                         result="Booked", ok=True, side_effect=True, tool_mutating=True)


def _turn(*, approved: bool = True, wrote: bool = True,
          surviving: "EgoResult | None" = None) -> "object":
    """A judge-APPROVED turn whose performative draft a host redo overrode."""
    ctx = _ctx(user="agenda pra amanhã às 14h", with_ego=False)
    ctx.ego_result = surviving if surviving is not None else _surviving_no_record()
    if wrote:
        ctx.turn_executions = [_overridden_write()]
    if approved:
        ctx.metadata[mk.JUDGE_VERDICT] = {"approved": True, "attempts": 2}
    return ctx


# ── the control: the scaffold CAN show the draft inside the executor data ──
#
# A test that asserts an ABSENCE has to prove it can produce the PRESENCE, or the absence may
# belong to the fixture. The SAME surviving attempt with NO attempted write is a conversing
# proposal, and the fallback hands its draft over exactly as before.

def test_the_scaffold_CAN_show_the_draft_when_no_write_was_attempted():
    ctx = _turn(wrote=False)
    assert SuperegoStage._tool_payload(ctx) == PERFORMATIVE, (
        "the fallback did not hand the draft over on the no-write fixture — the twin below "
        "would be asserting an absence the scaffold could never have produced")
    prompt = SuperegoStage()._build_voice_prompt(
        ctx, SuperegoStage._tool_payload(ctx), ["general:review"])
    assert PERFORMATIVE in SuperegoStage.voice_prompt_block(prompt, "executor_data")


# ── GÉMEO 1: the overridden draft is not executor data ───────────────

def test_an_overridden_draft_does_not_become_the_executor_data():
    """The defect. A write was attempted, the judge approved, and the surviving attempt shows
    nothing — the draft belongs to the branch the redo discarded.

    Mutation: drop the ``write_attempted_this_turn`` branch from ``_tool_payload`` and this
    dies — the overridden performative draft becomes the executor data again.
    """
    ctx = _turn()
    assert SuperegoStage._tool_payload(ctx) == "(no data)", (
        "the overridden draft is still the executor data")
    prompt = SuperegoStage()._build_voice_prompt(
        ctx, SuperegoStage._tool_payload(ctx), ["general:review"])
    data = SuperegoStage.voice_prompt_block(prompt, "executor_data")
    assert data.startswith(DATA_HEADER)
    assert PERFORMATIVE not in prompt, (
        "the overridden run's performative text reached the voice as ground truth")


# ── GÉMEO 2: the voice gets the FINAL branch's data, not the overridden run's ──

def test_the_final_branch_data_is_rendered_not_the_overridden_draft():
    """When the CORRECTED branch ran a read, that read is the executor data — the surviving
    attempt's record renders and the fallback is never reached, so the overridden draft is
    nowhere. (The redo producing a read-only corrected branch is the readonly-redo shape.)"""
    corrected = EgoResult(
        steps=[EgoStep(index=0, path="native", assistant_text="amanhã há horários livres",
                       tool_calls=[ToolExecution(tool="check_calendar", arguments={},
                                                 result="tomorrow has openings at 14h and 16h",
                                                 ok=True, side_effect=False,
                                                 tool_mutating=False)])],
        metrics=_m("ego"))
    ctx = _turn(surviving=corrected)
    payload = SuperegoStage._tool_payload(ctx)
    assert payload == READ_RESULT, "the final branch's read is not the executor data"
    assert PERFORMATIVE not in payload


def test_an_overridden_run_with_an_empty_final_branch_yields_no_data():
    """And when the corrected branch read nothing either, the data is "(no data)" — the voice
    renders the final branch (here, none), never the overridden draft."""
    assert SuperegoStage._tool_payload(_turn()) == "(no data)"


# ── GÉMEO 3: the question-exemption stays green ──────────────────────

def test_a_conversing_proposal_without_a_write_keeps_its_draft():
    """A judge-approved turn that PROPOSED without writing is the turn's own answer. No write
    was attempted, so the overridden-draft branch does not fire and the draft is kept — the
    same shape the unread-times net leaves alone.

    Mutation: gate the new branch on ``_judge_approved`` ALONE (drop
    ``write_attempted_this_turn``) and this dies — the proposal's draft is wrongly blanked.
    """
    ctx = _turn(wrote=False)
    assert SuperegoStage._tool_payload(ctx) == PERFORMATIVE


def test_a_conversational_turn_keeps_its_draft():
    """A conversational turn (host signal) is its own answer; the branch is off there even when
    a write is somehow on the turn, so its draft is never blanked by this change."""
    ctx = _turn()
    ctx.metadata[mk.JUDGE_CONVERSATIONAL] = True
    assert SuperegoStage._tool_payload(ctx) == PERFORMATIVE


def test_the_anti_repeat_guard_still_gets_the_draft():
    """``repeated_reply`` refused nothing — its draft is the executor's NEW answer. ``_rejection``
    is non-None there, so the overridden-draft branch (which requires ``_rejection is None``)
    stays off and the draft is kept even if a write rode the turn."""
    ctx = _turn()
    ctx.metadata[mk.VOICE_CORRECTION] = {"kind": "repeated_reply",
                                         "reason": "byte-identical to the previous reply"}
    assert SuperegoStage._tool_payload(ctx) == PERFORMATIVE


# ── GÉMEO 4: a judge rejection is unchanged ──────────────────────────

def test_a_judge_rejection_is_still_blanked_by_the_earlier_branch():
    """The rejection branch runs first and already yields "(no data)"; this change does not
    touch it, whether or not a write was attempted."""
    for wrote in (True, False):
        ctx = _turn(wrote=wrote, approved=False)
        ctx.metadata[mk.VOICE_CORRECTION] = {"kind": "unverified_claim",
                                             "reason": "a critique"}
        assert SuperegoStage._tool_payload(ctx) == "(no data)"


# ── the boundary: a judge-approved turn with no verdict carrier and no write is byte-neutral ──
#
# The one case this change touches is judge-approved + non-conversational + a write that did not
# survive. The no-write control renders byte for byte as before: its digest is the SAME prompt
# the base produced, recomputed here as a control (the OLD bytes). A move here means the change
# reached a turn it is not about.

def test_the_no_write_rendering_matches_its_own_control():
    """The no-write fixture (draft kept) and the with-write fixture (draft blanked) differ ONLY
    in the executor data block — proof the change is confined to that one case."""
    kept = SuperegoStage()._build_voice_prompt(
        _turn(wrote=False), SuperegoStage._tool_payload(_turn(wrote=False)), ["general:review"])
    blanked = SuperegoStage()._build_voice_prompt(
        _turn(), SuperegoStage._tool_payload(_turn()), ["general:review"])
    assert hashlib.sha256(kept.encode()).hexdigest() != hashlib.sha256(blanked.encode()).hexdigest()
    assert PERFORMATIVE in kept and PERFORMATIVE not in blanked
    # everything outside the executor data block is identical
    kept_outside = kept.replace(
        SuperegoStage.voice_prompt_block(kept, "executor_data"), "")
    blanked_outside = blanked.replace(
        SuperegoStage.voice_prompt_block(blanked, "executor_data"), "")
    assert kept_outside == blanked_outside
