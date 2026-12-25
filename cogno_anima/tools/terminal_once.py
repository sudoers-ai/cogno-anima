"""
cogno_anima.tools.terminal_once — a terminal tool runs at most once per turn.

Some tools settle the turn by running: one that passes the conversation to a person, for example.
Whether it succeeded or failed, its outcome is the turn's outcome for that matter. The executor's
loop does not stop on it, and the loop's own guards do not cover a repeat. They compare the tool
AND its arguments, so a second call with other words is a new call to them; and an idempotency
window (:mod:`cogno_anima.tools.idempotency`) covers only a call that is the same.

:class:`TerminalOnceDispatcher` compares the NAME. The first call of a declared tool runs. Any
later call to it on the same turn does not: it is answered with the first call's output behind the
marker :data:`ALREADY_TRIED`, as a recoverable refusal (``ok=False``, no side effect), so the
executor reads that the attempt was made and closes its answer.

**It stops the repeat of the same tool and nothing else.** It does not end the turn: a call to any
other tool, a write included, still runs after a terminal one. What must not run after it is the
host's to refuse.

**An attempt counts when it starts, not when it ends well.** A first call that raised, or that
returned nothing, may have reached the person before it broke. The repeat is refused then too, and
is told that the outcome is unknown.

Build a fresh instance per turn: on the next turn the world may have changed, and the tool may run
again. It goes below the recorders, so that they see a blocked repeat as a call that did nothing.
Which tools are terminal is the caller's catalog, and it has no default.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Union

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = [
    "ALREADY_TRIED",
    "TERMINAL_ALREADY_TRIED",
    "TERMINAL_OUTCOME_UNKNOWN",
    "TerminalOnceDispatcher",
]

#: The marker a blocked repeat opens with, in its output and in its error.
ALREADY_TRIED = "[ALREADY TRIED]"

#: What follows the marker and the tool's name when the first call left an outcome. That outcome
#: comes after it, in the first call's own words.
TERMINAL_ALREADY_TRIED = (
    "ran earlier on this turn, and what it returned then is the answer: it is repeated below. "
    "This second call did nothing. Close your reply with that outcome, without calling the tool "
    "a third time.")

#: The same, when the first call raised or returned nothing.
TERMINAL_OUTCOME_UNKNOWN = (
    "was started earlier on this turn and its outcome is not known: it may have taken effect. "
    "This second call did nothing. Do not call it again on this turn, and do not say that it "
    "worked or that it failed.")


class TerminalOnceDispatcher:
    """A declared terminal tool runs at most once in the life of this instance (one turn).

    ``terminal_tools`` are the names, as one name or as a collection of them.

    ``repeat_when_unknown=True`` lets the tool run again while its first call has left no outcome:
    it raised, it returned ``None``, or it has not come back yet. It is the unsafe choice, because
    the first call may have taken effect, and a terminal effect would then happen twice. Only the
    literal ``True`` arms it.

    It changes no surface and claims no policy the source does not have
    (:func:`~cogno_anima.tools.binding.bind_delegated`).
    """

    def __init__(
        self,
        inner: Any,
        *,
        terminal_tools: "Union[str, Iterable[str]]",
        notice: str = TERMINAL_ALREADY_TRIED,
        unknown_notice: str = TERMINAL_OUTCOME_UNKNOWN,
        repeat_when_unknown: bool = False,
    ) -> None:
        self._inner = inner
        # A bare text is ONE name: iterated, it would be its letters, and hold nothing.
        self._terminal = frozenset(
            (terminal_tools,) if isinstance(terminal_tools, str) else terminal_tools)
        self._notice = notice
        self._unknown_notice = unknown_notice
        self._repeat_when_unknown = repeat_when_unknown is True
        #: tool -> the first call's result on this turn; ``None`` while there is none to read.
        self._first: "dict[str, Any]" = {}
        #: How many repeats this instance blocked.
        self.blocked = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        if name not in self._terminal:
            return await self._inner.execute(name, arguments)
        if name in self._first:
            self.blocked += 1
            log.info("event=terminal_repeat_blocked tool=%s", name)
            return self._blocked_repeat(name, self._first[name])
        if not self._repeat_when_unknown:
            self._first[name] = None      # before the await: from here on, it was attempted
        result = await self._inner.execute(name, arguments)
        if result is not None:
            self._first[name] = result
        return result

    def _blocked_repeat(self, name: str, first: Any) -> ToolResult:
        notice = self._unknown_notice if first is None else self._notice
        output = f"{ALREADY_TRIED} '{name}' {notice}"
        said = str(getattr(first, "output", "") or "")
        if said:
            output = f"{output}\n\nFirst outcome: {said}"
        return ToolResult(output=output, ok=False, side_effect=False,
                          error=f"{ALREADY_TRIED} {name} already attempted this turn")

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
