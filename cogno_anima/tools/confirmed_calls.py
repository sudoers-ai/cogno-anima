"""
cogno_anima.tools.confirmed_calls — a yes runs the call it was given to, once.

A confirmation opens gate B by tool NAME: ``mk.EGO_CONFIRMED`` lists the held tools, and
:meth:`EgoStage._is_confirmed` then answers yes for that tool for the whole turn. The replay of
the held call is deterministic and sends what the person was shown. The MODEL, inside the loop of
that same turn, can call the same tool again with other arguments, and by name alone that call is
confirmed too. What it writes was never shown to anybody.

:class:`ConfirmedCallDispatcher` closes the turn to that. On a turn that carries confirmed calls
(``mk.EGO_CONFIRMED_CALLS``), a call to one of THOSE tools reaches the source only when its tool
and arguments are one of the confirmed rows, and each row is good for ONE call. Anything else to
the same tool, other arguments or the same call again, is refused recoverably: ``ok=False``, no
side effect, and a reason the executor can act on.

**It stops no OTHER tool.** A tool that no row names passes through here, whatever it writes. What
holds it is gate B, and only when ``mk.EGO_CONFIRMED`` lists the confirmed names: with ``True`` in it
gate B is open for every tool of the turn, and a write nobody was asked about runs. A host that wants
one yes to run one call gives gate B the names, or leaves the key out, and never ``True``.

**The comparison is exact and never by likeness.** :func:`canonical_arguments` writes the
arguments as JSON with sorted keys, so the order of the keys does not count and the spelling of a
value does: ``"15:00"`` is not ``"15h"``, and ``400`` is not ``400.0``. A near call is refused.
Arguments that cannot be written that way match nothing, themselves included.

**Where it goes in the stack.** Above whatever injects the caller's own ids into the arguments,
because the held rows were recorded without them, and below the recorders, so that they see a
refusal as what it is. Rows are read once, when the wrapper is built, and stay spent across the
correction attempts of the turn: build a fresh instance per turn, not per attempt. A row spent by
a call that failed is not given back.

:func:`confirmed_rows` and :func:`take_confirmed` are the rule itself, exported so that another
wrapper that must let a confirmed call through (:mod:`cogno_anima.tools.asked_clock`) asks the
same question instead of a second one.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any, Callable, Iterable, Optional

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.call_facts import CallFacts
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = [
    "NOT_THE_CONFIRMED_CALL",
    "Canonical",
    "canonical_arguments",
    "confirmed_rows",
    "take_confirmed",
    "ConfirmedCallDispatcher",
]

#: What the executor reads when it calls a confirmed tool with anything but the confirmed call.
NOT_THE_CONFIRMED_CALL = (
    "NOT EXECUTED: the user agreed to one exact call of this tool, and this is a different one, "
    "or that call has already run. Nothing changed. Do not send it again on this turn. Report "
    "what was done, and if something else is needed, propose it and wait for the user's answer.")

#: The written identity of a call's arguments, or ``None`` when they have none.
Canonical = Callable[[Any], Optional[str]]


def canonical_arguments(arguments: Any) -> Optional[str]:
    """The arguments as JSON with sorted keys, or ``None`` when they are not plain JSON.

    ``None`` is for everything JSON would have to change to write: a key that is not text, a
    tuple, a ``NaN``, an object. Two different arguments must never share one text here, because
    sharing it is what makes a yes to one call release the other.
    """
    try:
        plain = dict(arguments)
        text = json.dumps(plain, sort_keys=True, ensure_ascii=False)
        return text if json.loads(text) == plain else None
    except Exception:      # noqa: BLE001 — what cannot be written matches nothing
        return None


def _identity(arguments: Any, canonical: Canonical) -> Optional[str]:
    """``canonical(arguments)`` when it is a usable text. A form that raises, or answers nothing,
    gives the call no identity, and a call with no identity is never a confirmed one."""
    if not isinstance(arguments, Mapping):
        return None
    try:
        text = canonical(arguments)
    except Exception:      # noqa: BLE001
        return None
    return text if isinstance(text, str) and text else None


def _row_of(row: Any) -> "tuple[str, Any]":
    """``(tool, arguments)`` of one confirmed call, read as the executor's replay reads it: a
    mapping by key, anything else by attribute, and absent arguments as an empty set of them."""
    try:
        if isinstance(row, Mapping):
            tool, arguments = row.get("tool"), row.get("arguments")
        else:
            tool, arguments = getattr(row, "tool", None), getattr(row, "arguments", None)
        return str(tool or ""), arguments or {}
    except Exception:      # noqa: BLE001 — a row nobody can read names no tool
        return "", {}


def _left_to_another(facts: Optional[CallFacts], tool: str) -> bool:
    try:
        return facts is not None and facts.third_party(tool) is True
    except Exception:      # noqa: BLE001 — a catalog that cannot answer leaves nothing out
        return False


def confirmed_rows(
    confirmed_calls: "Optional[Iterable[Any]]",
    *,
    canonical: Canonical = canonical_arguments,
    facts: Optional[CallFacts] = None,
    leave_third_party: bool = False,
) -> "list[tuple[str, Optional[str]]]":
    """The calls a person said yes to, as ``(tool, identity of its arguments)``.

    ``confirmed_calls`` is ``mk.EGO_CONFIRMED_CALLS``, in the shape
    :func:`~cogno_anima.tools.confirm_args.held_calls` returns. A row that names no tool is no
    row. A row whose arguments have no identity keeps its tool with ``None``: the tool stays held
    and no call satisfies it.

    ``leave_third_party=True`` leaves out the tools ``facts`` declares as delivering a text to
    another person. Those calls are then NOT held to this rule here, so it is only right in a
    stack where another wrapper holds them to the same one. It takes the literal ``True``.
    """
    rows: "list[tuple[str, Optional[str]]]" = []
    for row in confirmed_calls or ():
        tool, arguments = _row_of(row)
        if not tool or (leave_third_party is True and _left_to_another(facts, tool)):
            continue
        rows.append((tool, _identity(arguments, canonical)))
    return rows


def take_confirmed(rows: "list[tuple[str, Optional[str]]]", tool: str, arguments: Any, *,
                   canonical: Canonical = canonical_arguments) -> bool:
    """Is ``tool(arguments)`` one of ``rows``? If it is, the row is SPENT: it is removed from the
    list, and the same call asked about again is no longer confirmed."""
    identity = _identity(arguments, canonical)
    if identity is None or (tool, identity) not in rows:
        return False
    rows.remove((tool, identity))
    return True


class ConfirmedCallDispatcher:
    """On the confirmation turn, a confirmed tool runs only the confirmed call, once.

    It only tightens: a call it refuses never reached the source, and one it passes is handed over
    unchanged. It changes no surface and claims no policy the source does not have
    (:func:`~cogno_anima.tools.binding.bind_delegated`).

    ``confirmed_calls`` has no default. A stack that forgot it would look the same and hold
    nothing, so a caller with none to pass says so.

    ``canonical`` is the written identity two calls are compared by. A form that writes two
    different arguments as the same text makes a yes to one release the other; the default
    writes none. ``facts`` and ``leave_third_party`` are :func:`confirmed_rows`'s.
    """

    def __init__(
        self,
        inner: Any,
        *,
        confirmed_calls: "Optional[Iterable[Any]]",
        canonical: Canonical = canonical_arguments,
        facts: Optional[CallFacts] = None,
        leave_third_party: bool = False,
        refusal: str = NOT_THE_CONFIRMED_CALL,
    ) -> None:
        self._inner = inner
        self._canonical = canonical
        self._refusal = refusal
        self._rows = confirmed_rows(confirmed_calls, canonical=canonical, facts=facts,
                                    leave_third_party=leave_third_party)
        self._tools = frozenset(tool for tool, _identity_of_it in self._rows)
        #: How many calls this instance refused.
        self.refused = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        if name in self._tools and not take_confirmed(self._rows, name, arguments,
                                                      canonical=self._canonical):
            self.refused += 1
            log.info("event=confirmed_call_refused tool=%s reason=not_the_confirmed_call", name)
            return ToolResult(output="", ok=False, side_effect=False, error=self._refusal)
        return await self._inner.execute(name, arguments)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
