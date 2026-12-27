"""
cogno_anima.tools.hidden_tools — some tools are off the table for one turn.

What a persona may use is decided before the turn. Some turns allow less: a job that runs with nobody
watching must not schedule another job, a person who moves through a fixed sequence of steps must not
be moved by a free jump. An instruction in the prompt is not a guarantee, so the tool is taken away.

:class:`HiddenToolsDispatcher` takes it away in both places. **The schema** loses the entry, so nothing
that is built from it names the tool: the native tool list, the list written into the prompt of the
text path, ``EgoResult.tools_offered``, the scope guard's table. **The call** is refused, because a
model can write the name of a tool that nobody offered.

**Who reads the refusal.** Not the model under :class:`~cogno_anima.stages.ego.EgoStage`: the EGO runs no
name that is not in the schema it was given, so a hidden call never gets this far. With native function
calling it answers ``unknown tool`` and records the call. On the text path its parser does not read such
a call as one: nothing runs, nothing is answered, and the words stay in the draft. The refusal is for
whatever else calls ``execute``, a host's own loop or a step that calls a tool by name.

**What this does not reach.** Text that somebody else wrote and that names the tool: the persona's
prompt, the description of another tool, the history of the conversation.

It goes around the COMPOSED dispatcher. Around one source inside the router, a second source with a
tool of the same name would take its place. Above the gates and below the recorders, which then see a
refused call as one that did nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Mapping, Optional, Union

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.scoped import _tools
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = ["HiddenToolsDispatcher"]


def _name_in(entry: Any) -> Any:
    """The name a schema entry gives its tool, or ``None`` when it has none that can be read."""
    function = entry.get("function") if isinstance(entry, Mapping) else None
    return function.get("name") if isinstance(function, Mapping) else None


class HiddenToolsDispatcher:
    """The tools in ``names`` are neither offered nor run while this instance is ``active``.

    ``names`` is one name or a collection of them, compared exactly. A bare text is ONE name, never its
    letters. A name the source does not have hides nothing, and an empty collection hides nothing.
    What is not a collection of names raises :class:`ValueError`: read wrong, it would hide nothing.

    ``refusal`` is what the caller of a hidden tool reads. It has no default, because only the host
    knows what this turn can do instead, and a blank one raises :class:`ValueError`.

    ``active=False`` is the inner dispatcher, unchanged: its own schema object and every call. Only the
    literal ``False`` switches the wrapper off, so a host whose answer went missing (``None``) hides.

    ``on_hidden(phase, count)`` is for the host's own record: ``"schema"`` and how many entries were
    taken out, or ``"execute"`` and 1. It is a plain function, called only when something was hidden,
    and an exception in it is logged by its class and never reaches the turn.

    **A hidden tool keeps its policy.** ``is_mutating`` and ``requires_confirmation`` answer what the
    inner answers, and are absent when it has none (:func:`~cogno_anima.tools.binding.bind_delegated`):
    a wrapper that lost them would switch off the confirmation of every tool it did NOT hide."""

    def __init__(self, inner: Any, names: "Union[str, Iterable[str]]", *, refusal: str,
                 active: bool = True,
                 on_hidden: "Optional[Callable[[str, int], Any]]" = None) -> None:
        if not isinstance(refusal, str) or not refusal.strip():
            raise ValueError("refusal must say what this turn can do instead of the hidden tool")
        self._inner = inner
        self._hides = _tools(names, "names")
        self._refusal = refusal
        self._active = active is not False
        self._on_hidden = on_hidden
        #: How many entries the last ``tools_schema()`` took out.
        self.hidden = 0
        #: How many calls this instance refused.
        self.refused = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def _is_hidden(self, name: Any) -> bool:
        return isinstance(name, str) and name in self._hides

    def tools_schema(self) -> "list[dict]":
        schema = self._inner.tools_schema()
        if not self._active:
            return schema
        # An entry whose name cannot be read stays: this wrapper hides what it knows.
        kept = [entry for entry in schema if not self._is_hidden(_name_in(entry))]
        self.hidden = len(schema) - len(kept)
        if self.hidden:
            self._tell("schema", self.hidden)
        return kept

    async def execute(self, name: str, arguments: Any) -> Any:
        if not (self._active and self._is_hidden(name)):
            return await self._inner.execute(name, arguments)
        self.refused += 1
        self._tell("execute", 1)
        return ToolResult(output="", ok=False, side_effect=False, error=self._refusal)

    def _tell(self, phase: str, count: int) -> None:
        # No tool name: at ``execute`` it is text the model wrote.
        log.info("event=tools_hidden phase=%s count=%d", phase, count)
        if self._on_hidden is None:
            return
        try:
            self._on_hidden(phase, count)
        except Exception as exc:      # noqa: BLE001 — a record of the turn must not cost the turn
            log.warning("event=tools_hidden_hook_failed phase=%s error=%s", phase, type(exc).__name__)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
