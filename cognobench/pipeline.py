"""
cognobench.pipeline — a REFERENCE orchestrator wiring all stages end-to-end.

This is the "host glue" the cogno-anima library deliberately does NOT ship:
orchestration (control flow + the correction loop + signal handling + atomicity
hooks) is the host's job. It lives in cognobench (decoupled, not in the wheel) as
an **executable spec** of how a host composes the stages, and so the e2e tests
can exercise the seams (routing, EGO↔SUPEREGO correction loop, retry_metrics,
signals) that per-stage tests cannot.

Atomicity is represented by ``on_rollback``/``on_commit`` hooks (no-ops here);
a real host opens a DB tx / write-behind buffer / outbox there.

``WIRING`` is the version of what this file does between the stages. The suite hash covers the
cases and not the wiring, so a recorded run carries it (``config["wiring"]``) and ``compare.py``
never joins two of them.

Left out on purpose, each a host's own pass over the same stages: the extra attempt after a
refusal, the fast judge, the scope selector, and turning an exhausted judge into a
clarification. ``run_conversations`` also carries no transcript and no ``last_context_turn``:
either would move the prompt of every turn of a suite that has published numbers.
``NOT_WIRED`` names the ``ctx.metadata`` keys no turn of the bench carries, and why.
"""

from __future__ import annotations

from typing import Callable, Optional

from cogno_anima import metakeys as mk
from cogno_anima.stages.noumeno import Noumeno
from cogno_anima.stages.ner import IntentAnalyzer
from cogno_anima.stages.id import IDStage
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.tools import ToolDispatcher
from cogno_synapse import LLMBackend, Embedder
from cogno_anima.types import (
    PipelineContext, StageMetrics, SuperegoResult, held_delivered_texts, wrote_for_the_contact,
)

WIRING = "ref-2"      # a recorded run with no `config["wiring"]` is "ref-1"

# Every key of `cogno_anima.metakeys` is in exactly one of the three groups below, and
# `tests/unit/test_bench_wiring.py` fails when the library gains one that is in none: the
# bench stopped following the library once, and nothing said so.

#: Reaches the stages in a turn of this pipeline: stamped here, by `run_conversations`, or by
#: whoever builds the turn's `ctx` before `run_turn`.
WIRED = (
    mk.EGO_CONTEXT, mk.EGO_CONTEXT_UNTRUSTED, mk.EGO_READONLY, mk.EGO_CONFIRMED,
    mk.EGO_CONFIRMED_CALLS, mk.EGO_CORRECTION, mk.HELD_DELIVERED_TEXT, mk.HELD_RECORDED_ASK,
    mk.VOICE_CORRECTION, mk.JUDGE_CONVERSATIONAL, mk.JUDGE_VERDICT, mk.CONTACT_STATE,
    mk.VOICE_TRAITS, mk.SCOPE_PENDING_REQUEST, mk.ID_STATE, mk.TURN_NUMBER, mk.LAST_REWRITTEN,
    mk.LAST_CONTEXT_TURN, mk.LAST_GOAL, mk.ACTIVE_DOMAINS, mk.CONVERSATION_HISTORY,
    mk.ACTIVE_PERSONA_ID, mk.ACTIVE_MCP_MODULE,
    # On turns written by hand, which do not come through this pipeline: `judge_contracts` has cases
    # about the first two, and an option of the runner puts one of the others on every turn the judge's
    # suites ask (`runner.JUDGE_OPTIONS`).
    mk.PERSONA_RULES, mk.UNAVAILABLE_CAPABILITIES, mk.JUDGE_PROMPT_COMPACT, mk.JUDGE_PROMPT_FIXED,
    mk.STABLE_FIRST_MESSAGE,
)

#: Written by the stages themselves, as a record of what they did.
CORE_WRITTEN = (
    mk.PROMPT_SHAS, mk.SCOPE_PROMPT_BLOCKS, mk.SCOPE_PROMPT_SHA, mk.SCOPE_VERDICT_READ,
    mk.SCOPE_REPAIRS,
)

_EXTRA_PASS = "belongs to an extra pass of an orchestrator, which this pipeline does not make"
_LIMIT_OR_LABEL = "a limit or a label of the host; the default is what is measured"
_CATALOGUE = "comes from a host's catalogue of personas, tools or contacts; the bench has none"
_OUTPUT_PII = "decides what personal data a reply may carry; the bench's data is invented"
_IN_THE_CONTEXT = "a host's own block about the turn; the cases of the bench write theirs in the context"

#: Carried by no turn of the bench. Each one has unit tests of its own in the library.
NOT_WIRED = {
    mk.EGO_FORCE_TOOL: _EXTRA_PASS,
    mk.SOURCE_READS: _EXTRA_PASS,
    mk.PRIOR_ATTEMPT_COMMITTED: _EXTRA_PASS,
    mk.ROUTING_ONLY_TOOLS: _EXTRA_PASS,
    mk.CIRCLING_STREAK: _EXTRA_PASS,
    mk.JUDGE_ATTEMPTS: _EXTRA_PASS,
    mk.JUDGE_STANCE_FOLLOWS_BRANCH: _EXTRA_PASS,
    mk.EGO_MAX_STEPS: _LIMIT_OR_LABEL,
    mk.EGO_PERSONA: _LIMIT_OR_LABEL,
    mk.PERSONA_DECLARED_VALUES: _CATALOGUE,
    mk.CONTACT_MEMO: _CATALOGUE,
    mk.CONTACT_AFFINITY: _CATALOGUE,
    mk.CONTACT_AFFINITY_INITIATED: _CATALOGUE,
    mk.NOUMENO_GLOSSARY: _CATALOGUE,
    mk.ATTENTION_CANDIDATES: _CATALOGUE,
    mk.SCOPE_OPTIONS_SELECTION: _CATALOGUE,
    mk.REPLY_MODALITY: _CATALOGUE,
    mk.EMOTIONAL_OVERRIDE: _CATALOGUE,
    mk.PII_OUTPUT_ALLOWLIST: _OUTPUT_PII,
    mk.PII_READER_ROLE: _OUTPUT_PII,
    mk.PII_OUTPUT_MODE: _OUTPUT_PII,
    mk.PII_SESSION_HINT: _OUTPUT_PII,
    mk.JUDGE_ENVIRONMENT: _IN_THE_CONTEXT,
}


class ReferencePipeline:
    """NOUMENO → NER → ID → [guard] → EGO ⇄ SUPEREGO(judge) → SUPEREGO(voice) → Drift."""

    def __init__(self, *, prompts_dir, embedder: Embedder, slangs=None) -> None:
        self._embedder = embedder
        self._noumeno = Noumeno(embedder=embedder, prompts_dir=prompts_dir, slangs=slangs or {})
        self._ner = IntentAnalyzer(prompts_dir=prompts_dir)
        self._id = IDStage()
        self._ego = EgoStage()
        self._superego = SuperegoStage()

    async def run_turn(
        self,
        ctx: PipelineContext,
        *,
        gen_backend: LLMBackend,        # NOUMENO/NER/scope/judge (JSON-capable)
        ego_backend: LLMBackend,        # EGO executor (FC or text fallback)
        dispatcher: ToolDispatcher,
        ego_prompt: str,
        scope_prompt: str = "",
        limits_prompt: str = "",
        voice_prompt: str = "",
        voice_backend: Optional[LLMBackend] = None,
        # Per-slot overrides (plan 0.10) — production routes each stage
        # independently (tenant model_routing), so the e2e must be able to run a
        # per-slot combination; every one defaults to gen_backend.
        noumeno_backend: Optional[LLMBackend] = None,
        ner_backend: Optional[LLMBackend] = None,
        scope_backend: Optional[LLMBackend] = None,
        judge_backend: Optional[LLMBackend] = None,
        max_corrections: int = 2,
        # Whether the judge reads the turn as a conversation; None = "the persona was offered
        # no tool", which is the library's own rule.
        conversational: Optional[bool] = None,
        # Gate A: hide the writing tools when the contact sounds tentative. OFF unless the
        # caller asks, because the library leaves it to the host.
        readonly_on_tentative: bool = False,
        on_rollback: Optional[Callable[[PipelineContext], None]] = None,
        on_commit: Optional[Callable[[PipelineContext], None]] = None,
    ) -> PipelineContext:
        voice_backend = voice_backend or ego_backend
        noumeno_backend = noumeno_backend or gen_backend
        ner_backend = ner_backend or gen_backend
        scope_backend = scope_backend or gen_backend
        judge_backend = judge_backend or gen_backend

        # ── perception + routing ──────────────────────────────────────
        ctx = await self._noumeno.process(ctx, noumeno_backend)
        ctx = await self._ner.process(ctx, ner_backend)
        ctx = await self._id.process(ctx, self._embedder)

        # ── PII-CRITICAL gate (from ID) ───────────────────────────────
        if ctx.id_result and ctx.id_result.blocked:
            ctx.superego_result = self._superego._blocked_response(ctx)
            ctx.stop_reason = "pii_blocked"
            return ctx

        # ── Early scope guard (optional) ──────────────────────────────
        if scope_prompt:
            scope = await self._superego.check_input_scope(ctx, scope_backend, scope_prompt=scope_prompt)
            ctx.retry_metrics.append(scope.metrics)
            if scope.blocked:
                ctx.superego_result = SuperegoResult(
                    response=scope.refusal_message, blocked=True,
                    metrics=StageMetrics(stage="superego_voice", elapsed_ms=0.0,
                                         tokens_in=0, tokens_out=0, model="none"))
                ctx.stop_reason = "scope_blocked"
                return ctx

        # ── What the turn is, told to the stages that ask ──────────────
        # A persona that was OFFERED no tool is judged as a conversation: with nothing to
        # execute, "did the execution accomplish the goal" has no execution to read.
        if conversational if conversational is not None else not dispatcher.tools_schema():
            ctx.metadata[mk.JUDGE_CONVERSATIONAL] = True
        if readonly_on_tentative and ctx.id_result and ctx.id_result.needs_confirmation:
            ctx.metadata[mk.EGO_READONLY] = True

        # ── EGO route: execute + correction loop ──────────────────────
        # The turn of the contact's "yes" runs the calls it confirmed whatever ID made of a
        # one-word message.
        replay = bool(ctx.metadata.get(mk.EGO_CONFIRMED)
                      and ctx.metadata.get(mk.EGO_CONFIRMED_CALLS))
        if replay or (ctx.id_result and ctx.id_result.triad_route == "EGO"):
            attempt, judged, approved, critique = 1, False, True, ""
            while True:
                ctx = await self._ego.process(ctx, ego_backend, dispatcher, system_prompt=ego_prompt)
                ctx.turn_executions.extend(ctx.ego_result.tools_executed)
                if ctx.ego_result.pending_confirmation and not held_delivered_texts(ctx):
                    # Nothing ran, and no held text will be sent to anyone as it is. A refusal
                    # before this one was about an attempt that is gone: the turn ends on the hold.
                    judged, approved = False, True
                    break
                judge = await self._superego.evaluate(ctx, judge_backend, limits_prompt=limits_prompt)
                ctx.retry_metrics.append(judge.metrics)   # judge never the "main" superego (voice is)
                judged, approved, critique = True, judge.approved, judge.critique
                if approved or attempt >= max_corrections:
                    break
                # rejected → this EGO attempt becomes retry history; feed critique back
                ctx.retry_metrics.append(ctx.ego_result.metrics)
                if on_rollback:
                    on_rollback(ctx)
                attempt += 1
                ctx.metadata[mk.EGO_CORRECTION] = {"reason": critique, "attempt": attempt}
                ctx.metadata.pop(mk.EGO_CONFIRMED_CALLS, None)   # a retry decides again

            # The voice reads the approved answer only under this stamp. A hold nobody judged
            # leaves none: an approval that was never asked for is not one.
            if judged:
                ctx.metadata[mk.JUDGE_VERDICT] = {"approved": approved, "attempts": attempt}
            if approved:
                if on_commit:
                    on_commit(ctx)
            elif wrote_for_the_contact(ctx):
                # Something is already done and was judged wrong: a person has to look at it.
                ctx.needs_handoff = True
                ctx.stop_reason = "human_handoff"
                return ctx
            else:
                # Nothing was written, so there is nothing to undo: the voice says what is
                # known and what was not done.
                ctx.stop_reason = "judge_exhausted"
                ctx.metadata[mk.VOICE_CORRECTION] = {
                    "reason": (critique or "").strip()
                              or "the execution did not accomplish the user's goal",
                    "kind": "not_executed" if ctx.turn_executions else "unverified_claim"}

        # ── voice (writes the final response; for EGO and non-task paths) ──
        ctx.superego_result = await self._superego.voice(ctx, voice_backend, voice_prompt=voice_prompt)
        return ctx
