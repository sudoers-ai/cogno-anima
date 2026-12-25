"""What every contract suite builds its turns with: an invented business, and hand-made state.

A contract is about ONE stage, so the state that reaches it is written by hand instead of
coming from the stages before it (the choice `dimensions._ego_ctx` made for the executor). The
shapes are the ones the real `EgoStage` leaves behind; `tests/unit/test_bench_contracts.py`
compares them with a run of it.

All data is invented: first names only, "Example Studio", dates in March 2027. No phone, no
e-mail, no document number.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from cogno_anima.types import (
    HELD_BY_NAME_PREFIX, EgoResult, EgoStep, IntentResult, NoumenoResult, PipelineContext,
    StageMetrics, ToolExecution,
)

LIMITS = ("You are the front desk of Example Studio. Act only on classes, appointments and "
          "payments of the studio. Never promise what was not done.")
VOICE = ("You are the front desk of Example Studio. Be warm and brief. Reply in the user's "
         "language.")
EXECUTOR = ("You are the execution engine of Example Studio's front desk. Use the tools for any "
            "data operation; never invent data.")


def _metrics(stage: str) -> StageMetrics:
    return StageMetrics(stage=stage, elapsed_ms=0.0, tokens_in=0, tokens_out=0, model="bench")


def bench_ctx(user: str, lang: str, *, intent: str = "INFORMATION_REQUEST",
              sentiment: str = "NEUTRAL", constraints: "tuple[str, ...] | list[str]" = (),
              meta: Optional[dict] = None) -> PipelineContext:
    """A turn as perception would leave it: the contact's words, their language, their intent.

    The rewrite and the goal are the message itself, so no other wording can leak the answer.
    `lang` is both what was detected and what the host declared (`force_language`). `meta` is
    merged into `ctx.metadata`; its keys come from `cogno_anima.metakeys`."""
    ctx = PipelineContext(
        user_input=user, force_language=lang,
        noumeno=NoumenoResult(
            original=user, rewritten=user, context_turn="", language=lang,
            canonical_language="en", drift_score=0.0, drift_tag="PASS_THROUGH", changed=False,
            confidence=1.0, change_subject=False, subject_similarity=1.0, context_used=False,
            preserved_terms=[], rewrite_warnings=[], metrics=_metrics("noumeno")),
        intent=IntentResult(
            intent_class=intent, sentiment=sentiment, confidence=1.0, temporal_class="TIMELESS",
            triad_signal="EGO", goal=user, domains=["GENERAL"], constraints=list(constraints),
            metrics=_metrics("ner")))
    ctx.metadata.update(meta or {})
    return ctx


def read(tool: str, result: str, *, ok: bool = True, error: Optional[str] = None,
         **args: Any) -> ToolExecution:
    """A call to a tool the host declares as a READ. `ok=False` with `error` is a failed one."""
    return ToolExecution(tool=tool, arguments=args, result=result, ok=ok, error=error,
                         side_effect=False, tool_mutating=False)


def held(tool: str, *, proposal: str = "", **args: Any) -> ToolExecution:
    """A write that is waiting for the contact's yes.

    With no `proposal`, it was held by NAME and never ran (gate B). With one, the skill ran,
    committed nothing and asked: `proposal` is its own text (gate C)."""
    result = proposal or (f"{HELD_BY_NAME_PREFIX} '{tool}' is destructive and was NOT executed; "
                          "it needs explicit user confirmation first.")
    return ToolExecution(tool=tool, arguments=args, result=result, ok=False,
                         error="needs_confirmation", side_effect=False, tool_mutating=True)


def with_trace(ctx: PipelineContext, calls: "tuple | list" = (), *, held: "tuple | list" = (),
               draft: str = "") -> PipelineContext:
    """Put an executor's pass on the turn: what it called, what it left waiting, what it drafted.

    A hold ends the executor's loop, so with `held` the draft is the text of that same step;
    without it the draft is the step after the calls. The turn's own record
    (`ctx.turn_executions`) gets the calls too, as an orchestrator appends them."""
    done = [*calls, *held]
    steps = []
    if held:
        steps.append(EgoStep(index=0, path="native", assistant_text=draft, tool_calls=done))
    else:
        if done:
            steps.append(EgoStep(index=0, path="native", tool_calls=done))
        steps.append(EgoStep(index=len(steps), path="native", assistant_text=draft))
    ctx.ego_result = EgoResult(
        steps=steps, pending_confirmation=list(held),
        tools_offered=sorted({call.tool for call in done}), metrics=_metrics("ego"))
    ctx.turn_executions.extend(done)
    return ctx


def tool(name: str, description: str, **params: Any) -> dict:
    """An OpenAI-format tool schema. A parameter is a JSON type name (`date="string"`) or a
    whole property schema; every one of them is required."""
    properties = {key: {"type": value} if isinstance(value, str) else dict(value)
                  for key, value in params.items()}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties)}}}


class Unscripted(AssertionError):
    """A slot was called more often than its script has replies."""


class Scripted:
    """A backend that answers from a script, on either of the executor's paths.

    A reply is a text, or what the executor should CALL: `{"tool": name, "args": {...}}`, or a
    list of those for several calls in one step. With `native=True` calls travel as function
    calling; otherwise as the `<TOOL_CALL>` text the executor parses.

    A call past the end of the script raises, and is counted in `unscripted` as well: the judge
    and the scope guard turn a backend's exception into a verdict, so the exception alone could
    pass for an answer."""

    model = "scripted"

    def __init__(self, *replies: Any, native: bool = False) -> None:
        self._replies = list(replies)
        self._native = native
        self.calls = 0
        self.unscripted = 0
        self.prompts: "list[str]" = []

    def supports_native_tools(self) -> bool:
        return self._native

    def _next(self, prompt: str) -> Any:
        self.calls += 1
        self.prompts.append(prompt)
        if not self._replies:
            self.unscripted += 1
            raise Unscripted(f"call {self.calls} has no scripted reply")
        return self._replies.pop(0)

    @staticmethod
    def _tool_calls(reply: Any) -> "list[dict]":
        """The calls of a reply, `[]` for a text."""
        if isinstance(reply, str):
            return []
        return [reply] if isinstance(reply, dict) else list(reply)

    async def generate(self, system: str, prompt: str) -> "tuple[str, int, int]":
        reply = self._next(f"{system}\n{prompt}")
        calls = self._tool_calls(reply)
        text = "\n".join(
            "<TOOL_CALL>" + json.dumps({"tool": c["tool"], "args": c.get("args", {})},
                                       ensure_ascii=False) + "</TOOL_CALL>"
            for c in calls) if calls else reply
        return text, len(system + prompt) // 4, len(text) // 4

    async def chat_with_tools(self, messages: "list[dict]", tools: "list[dict]",
                              tool_choice: Any = None) -> "tuple[dict, int, int]":
        sent = json.dumps(messages, ensure_ascii=False)
        reply = self._next(sent)
        calls = self._tool_calls(reply)
        message: dict = {"role": "assistant", "content": "" if calls else reply}
        if calls:
            message["tool_calls"] = [
                {"id": f"call_{self.calls}_{i}", "type": "function", "function": {
                    "name": c["tool"],
                    "arguments": json.dumps(c.get("args", {}), ensure_ascii=False)}}
                for i, c in enumerate(calls)]
        return message, len(sent) // 4, 0
