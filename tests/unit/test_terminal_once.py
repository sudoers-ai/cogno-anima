"""`tools.terminal_once`: a terminal tool runs at most once per turn, whatever its arguments.

The loop's guards compare the arguments too, so every repeat here is written in other words. The
tools and texts are invented.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima.tools import ToolPolicyDispatcher
from cogno_anima.tools.terminal_once import (
    ALREADY_TRIED,
    TERMINAL_ALREADY_TRIED,
    TERMINAL_OUTCOME_UNKNOWN,
    TerminalOnceDispatcher,
)
from cogno_anima.types import ToolResult

RING = "ring_the_warden"


class _Source:
    """Answers each call with the next of ``answers``; an exception among them is raised."""

    tide = "an attribute of the source"

    def __init__(self, *answers: Any) -> None:
        self.calls: "list[tuple[str, Any]]" = []
        self._answers = list(answers)

    def tools_schema(self) -> "list[dict]":
        return [{"type": "function", "function": {"name": RING}}]

    async def execute(self, name: str, arguments: Any) -> Any:
        self.calls.append((name, arguments))
        answer = self._answers.pop(0) if self._answers else _said("default")
        await asyncio.sleep(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class _SourceWithPolicy(_Source):
    def is_mutating(self, name: str) -> bool:
        return True

    def requires_confirmation(self, name: str) -> bool:
        return False


def _said(text: str, *, ok: bool = True) -> ToolResult:
    return ToolResult(output=text, ok=ok, side_effect=ok)


def _once(source: Any, **options: Any) -> TerminalOnceDispatcher:
    return TerminalOnceDispatcher(source, terminal_tools={RING}, **options)


def _run(gate: Any, *calls: "tuple[str, Any]") -> "list[Any]":
    async def _all() -> "list[Any]":
        out: "list[Any]" = []
        for name, arguments in calls:
            try:
                out.append(await gate.execute(name, arguments))
            except RuntimeError as exc:
                out.append(exc)
        return out
    return asyncio.run(_all())


@pytest.mark.parametrize("ok", [True, False], ids=["it_worked", "it_failed"])
def test_the_first_call_runs_and_its_outcome_answers_the_repeat(ok):
    outcome = _said("the warden heard the bell", ok=ok)
    source = _Source(outcome)
    gate = _once(source)
    first, repeat = _run(gate, (RING, {"why": "fog"}), (RING, {"why": "a boat adrift"}))
    assert first is outcome and source.calls == [(RING, {"why": "fog"})] and gate.blocked == 1
    assert (repeat.ok, repeat.side_effect, repeat.needs_confirmation) == (False, False, False)
    assert repeat.output == (f"{ALREADY_TRIED} '{RING}' {TERMINAL_ALREADY_TRIED}\n\n"
                             "First outcome: the warden heard the bell")
    assert repeat.error == f"{ALREADY_TRIED} {RING} already attempted this turn"


@pytest.mark.parametrize("outcome", [ToolResult(output=""), SimpleNamespace(output=None), object()],
                         ids=["empty", "null", "no_output"])
def test_a_first_outcome_with_no_text_adds_none(outcome):
    repeat = _run(_once(_Source(outcome)), (RING, {}), (RING, {}))[1]
    assert repeat.output == f"{ALREADY_TRIED} '{RING}' {TERMINAL_ALREADY_TRIED}"


def test_a_tool_that_is_not_terminal_runs_every_time():
    source = _Source()
    gate = _once(source)
    _run(gate, ("read_tides", {}), ("read_tides", {}))
    assert len(source.calls) == 2 and gate.blocked == 0


def test_another_write_still_runs_after_a_terminal_call():
    source = _Source()
    gate = _once(source)
    _run(gate, (RING, {}), ("sell_kayak", {}), (RING, {}))
    assert source.calls == [(RING, {}), ("sell_kayak", {})] and gate.blocked == 1


def test_two_terminal_tools_do_not_block_each_other():
    source = _Source()
    gate = TerminalOnceDispatcher(source, terminal_tools=[RING, "close_the_gate"])
    _run(gate, (RING, {}), ("close_the_gate", {}), (RING, {}), ("close_the_gate", {}))
    assert [name for name, _a in source.calls] == [RING, "close_the_gate"] and gate.blocked == 2


def test_a_new_instance_is_a_new_turn():
    source = _Source()
    _run(_once(source), (RING, {}))
    _run(_once(source), (RING, {}))
    assert len(source.calls) == 2


# ── an attempt counts when it starts ────────────────────────────────────────────────────────

@pytest.mark.parametrize("answer", [RuntimeError("line cut"), None], ids=["raised", "none"])
def test_a_first_call_with_no_outcome_is_not_repeated(answer):
    source = _Source(answer)
    first, repeat = _run(_once(source), (RING, {}), (RING, {"why": "again"}))
    assert first is answer and len(source.calls) == 1
    assert repeat.output == f"{ALREADY_TRIED} '{RING}' {TERMINAL_OUTCOME_UNKNOWN}"
    assert "line cut" not in repeat.output + repeat.error


def test_two_calls_at_the_same_time_run_one():
    async def _together(gate: Any) -> "list[Any]":
        return await asyncio.gather(gate.execute(RING, {"n": 1}), gate.execute(RING, {"n": 2}))

    source = _Source()
    results = asyncio.run(_together(_once(source)))
    assert len(source.calls) == 1 and [r.ok for r in results] == [True, False]
    loose = _Source()
    asyncio.run(_together(_once(loose, repeat_when_unknown=True)))
    assert len(loose.calls) == 2


@pytest.mark.parametrize("answer", [RuntimeError("line cut"), None], ids=["raised", "none"])
def test_repeat_when_unknown_runs_it_again_until_there_is_an_outcome(answer):
    source = _Source(answer, _said("heard"))
    gate = _once(source, repeat_when_unknown=True)
    _first, second, third = _run(gate, (RING, {}), (RING, {}), (RING, {}))
    assert second.output == "heard" and len(source.calls) == 2 and not third.ok


@pytest.mark.parametrize("switch", [False, None, 1, "true"], ids=repr)
def test_only_the_literal_true_arms_it(switch):
    source = _Source(None)
    _run(_once(source, repeat_when_unknown=switch), (RING, {}), (RING, {}))
    assert len(source.calls) == 1


# ── what the caller brings ──────────────────────────────────────────────────────────────────

def test_the_terminal_tools_have_no_default():
    with pytest.raises(TypeError):
        TerminalOnceDispatcher(_Source())      # type: ignore[call-arg]


def test_a_bare_text_is_one_name():
    source = _Source()
    _run(TerminalOnceDispatcher(source, terminal_tools=RING), (RING, {}), (RING, {}))
    assert len(source.calls) == 1


def test_the_sentences_are_the_callers_when_it_brings_them():
    known, unknown = _once(_Source(), notice="settled"), _once(_Source(None),
                                                               unknown_notice="no word")
    assert "'ring_the_warden' settled\n" in _run(known, (RING, {}), (RING, {}))[1].output
    assert _run(unknown, (RING, {}), (RING, {}))[1].output.endswith("no word")


# ── a wrapper like the others ───────────────────────────────────────────────────────────────

def test_the_policy_is_the_sources_and_absent_when_the_source_has_none():
    gate = _once(_SourceWithPolicy())
    assert isinstance(gate, ToolPolicyDispatcher) and gate.is_mutating(RING)
    for member in ("is_mutating", "requires_confirmation"):      # as Python 3.12 probes them
        assert inspect.getattr_static(gate, member)
    assert not isinstance(_once(_Source()), ToolPolicyDispatcher)


def test_the_surface_and_every_other_attribute_are_the_sources():
    gate = _once(_Source())
    assert gate.tools_schema() == _Source().tools_schema()
    assert gate.tide == "an attribute of the source"
    with pytest.raises(AttributeError):
        TerminalOnceDispatcher.__new__(TerminalOnceDispatcher).tide


def test_the_log_line_names_the_tool_and_nothing_else(caplog):
    caplog.set_level(logging.DEBUG)
    _run(_once(_Source(_said("a secret"))), (RING, {"why": "fog"}), (RING, {"why": "fog"}))
    assert [r.getMessage() for r in caplog.records if r.name.startswith("cogno_anima")] == [
        f"event=terminal_repeat_blocked tool={RING}"]
