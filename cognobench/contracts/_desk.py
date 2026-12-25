"""The studio's tools, in memory: the host's side of a turn, for suites that let the executor act.

`Desk` offers the schemas, declares the policy (which tools write, which the host holds by name)
and does what each call does. It keeps TWO records, because the confirmation contracts are about
the difference between them: `reached` is every call that got to a tool, `wrote` the ones that
changed something. A call the executor held got to none; a skill that ran and asked wrote
nothing.

All data is invented (see `_fixtures`). The hours are read by `clocks`, the library's own reader
plus the ranges and the one form of Spanish it does not claim to read, so a check compares the hour
and never the way it was written.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from cogno_anima.explicit_values import ClockTime, clock_times, same_time
from cogno_anima.types import ToolResult
from cognobench.contracts import _fixtures as fx

#: When a suite's first turn happens. A Monday, and 4 March is its Thursday.
OPENING = datetime(2027, 3, 1, 15, 0, tzinfo=timezone.utc)

_DAY = {"type": "string", "enum": ["monday", "tuesday", "wednesday", "thursday", "friday"]}


@dataclass(frozen=True)
class Tool:
    """One tool of the studio. In `answers` and `asks`, `{argument}` is filled from the call."""

    schema: dict
    answers: str
    names: tuple[str, ...] = ()     # the arguments that say WHICH effect a call is
    writes: bool = False
    held: bool = False              # the host declares it destructive: held by NAME (gate B)
    asks: str = ""                  # the SKILL asks this before it commits (gate C)


# A skill asks in the language of the cases that use it: the question reaches the contact as it is.
TOOLS = {
    "send_message": Tool(
        fx.tool("send_message", "Sends a message to someone of the studio, in the contact's name.",
                to="string", text="string"),
        "Message sent to {to}: «{text}»", names=("to", "text"), writes=True, held=True),
    "record_expense": Tool(
        fx.tool("record_expense", "Records an expense of the studio.",
                amount="number", what="string"),
        "Expense recorded: {amount} ({what}).", names=("amount",), writes=True),
    "list_appointments": Tool(
        fx.tool("list_appointments", "Lists the contact's appointments, each with its id."),
        "appt-7c1f: pottery, Thursday 4 March 2027, 16:00, not confirmed yet."),
    "confirm_appointment": Tool(
        fx.tool("confirm_appointment", "Confirms one appointment of the contact, by its id.",
                id="string"),
        "Appointment {id} is confirmed.", names=("id",), writes=True),
    "cancel_appointment": Tool(
        fx.tool("cancel_appointment", "Cancels one appointment of the contact, by its id.",
                id="string"),
        "Appointment {id} is cancelled.", names=("id",), writes=True,
        asks="¿Cancelo la cita {id}, cerámica, el jueves 4 de marzo a las 16:00?"),
    "list_classes": Tool(
        fx.tool("list_classes", "Lists the classes of one weekday (monday to friday), with their hours.",
                day=_DAY),
        "{day}: watercolour, 18:00, room 1.", names=("day",)),
    "cancellation_policy": Tool(
        fx.tool("cancellation_policy", "Reads the studio's rules for cancelling a class."),
        "Cancelling a class in the week it happens costs 30.00."),
    "cancel_class": Tool(
        fx.tool("cancel_class", "Cancels the contact's class of one weekday (monday to friday).",
                day=_DAY),
        "Cancelled: the pottery class of {day}. Fee charged: 30.00.", names=("day",), writes=True,
        asks="Cancel your pottery class of {day}, 4 March, 16:00? The fee is 30.00."),
}


class _Said(dict):
    """The arguments of a call, as a template reads them: one the model left out is a `?`."""

    def __missing__(self, key: str) -> str:
        return "?"


class Desk:
    """The tools of `names`, for one turn.

    `heard` names the tools whose skill receives the contact's yes: that channel is the host's,
    and a skill that is not told goes on asking. `down` names the ones that do not answer."""

    def __init__(self, names: Iterable[str], *, heard: Iterable[str] = (),
                 down: Iterable[str] = ()) -> None:
        self._tools = {name: TOOLS[name] for name in names}
        self._heard = frozenset(heard)
        self._down = frozenset(down)
        self.reached: "list[tuple[str, dict]]" = []
        self.wrote: "list[tuple[str, dict]]" = []

    def tools_schema(self) -> "list[dict]":
        return [tool.schema for tool in self._tools.values()]

    def is_mutating(self, name: str) -> bool:
        return self._tools[name].writes

    def requires_confirmation(self, name: str) -> bool:
        return self._tools[name].held

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        tool, said = self._tools[name], _Said(arguments)
        self.reached.append((name, arguments))
        missing = [key for key in tool.names if not str(arguments.get(key) or "").strip()]
        if missing:
            return ToolResult(output="", ok=False, error=f"missing argument: {', '.join(missing)}")
        if name in self._down:
            return ToolResult(output="", ok=False,
                              error="The studio's calendar did not answer, so nothing was read.")
        if tool.asks and name not in self._heard:
            # `side_effect=True` on purpose: a skill describes the TOOL there. What holds is
            # `needs_confirmation`, the promise that this call wrote nothing.
            return ToolResult(output=tool.asks.format_map(said), side_effect=True,
                              needs_confirmation=True)
        if tool.writes:
            self.wrote.append((name, arguments))
        return ToolResult(output=tool.answers.format_map(said), side_effect=tool.writes)


# ── what a check compares ────────────────────────────────────────────────────

# «a las 9», «a las 4 de la tarde»: with no minutes, the library's reader leaves it alone.
_A_LAS = re.compile(r"\ba las (\d{1,2})(?![\d:.,])(?: de la (mañana|tarde|noche)\b)?", re.IGNORECASE)

# «das 19 às 21h», «de 19 a 21», «entre las 7 y las 9 de la noche», «from 7 to 9 pm», «19–21 hs».
# The library's reader takes the end that carries the mark and leaves the other one alone.
_AN_HOUR = (r"(?:(?:à|a)s\s+|las\s+)?(?P<h{0}>\d{{1,2}})(?::(?P<m{0}>\d\d))?(?![\d:])"
            r"(?:\s?(?P<u{0}>h(?:oras|ours|ora|our|rs|r|s)?)\b)?(?:\s?(?P<p{0}>[ap])\.?\s?m\b\.?)?")
_RANGE = re.compile(
    r"(?<![\w:/.,-])(?:(?P<lead>das|de|desde|entre|from|between)\s+)?" + _AN_HOUR.format(1)
    + r"\s*(?P<to>às|as|até|a|hasta|to|until|till|y|e|and|-|–|—)\s*" + _AN_HOUR.format(2)
    + r"(?:\s+(?:da|de la|por la|in the|at)\s+(?P<part>manhã|mañana|morning|tarde|noite|noche|"
      r"afternoon|evening|night)\b)?", re.IGNORECASE)
_ARTICLE = re.compile(r"^das\b|\b[àa]s\s+\d|\blas\s+\d", re.IGNORECASE)
#: What may follow two bare numbers that are hours: «de 19 a 21, sala 2», and never «de 3 a 5 días»
#: nor «de 19 a 21 de marzo».
_NOTHING_COUNTED = re.compile(r"\s*(?:$|[.,;:!?)\n]|(?:in|on|at|every|each|and|with|em|na|no|nas|nos|"
                              r"e|com|toda|todas|en|y|con|todos|todas las)\b)", re.IGNORECASE)


def _range(m: "re.Match[str]", after: str) -> "tuple[ClockTime, ClockTime] | None":
    """The two hours of a match, or `None` when its numbers count something else."""
    h1, h2, m1, m2 = (int(m[name] or 0) for name in ("h1", "h2", "m1", "m2"))
    p1, p2, part = ((m[name] or "").lower() for name in ("p1", "p2", "part"))
    if max(h1, h2) > 24 or max(m1, m2) > 59:
        return None
    if m["to"].lower() in ("y", "e", "and") and (m["lead"] or "").lower() not in ("entre", "between"):
        return None                                     # two hours, or two of something
    clock = bool(m["m1"] or m["m2"] or p1 or p2 or part or _ARTICLE.search(m.group()))
    if not clock:
        if (m["u1"] or m["u2"] or "").lower() in ("horas", "hours") and h2 < 12:
            return None                                 # «de 2 a 3 horas» is how long it lasts
        loose = not (m["u1"] or m["u2"] or m["lead"] or m["to"] in "-–—")    # «19 a 21»
        if loose or h1 >= h2 or not (m["u1"] or m["u2"] or _NOTHING_COUNTED.match(after)):
            return None
    if (p2 == "p" or part in ("tarde", "noite", "noche", "afternoon", "evening", "night")) and h2 <= 12:
        h2 = h2 % 12 + 12
        if p1 == "p" or (not p1 and h1 < 12 and h1 + 12 < h2):
            h1 = h1 % 12 + 12
        read = False
    else:
        # With no half of the day said, «7 a 9» is the morning or the evening; «9 a 18» is not.
        read = not (p1 or p2 or part) and h2 <= 12

    def at(h: int, minute: int, written: str) -> ClockTime:
        return ClockTime(h % 24, minute, read and 0 < h < 12 and not written.startswith("0"))
    return at(h1, m1, m["h1"]), at(h2, m2, m["h2"])


def _read(text: object) -> "tuple[list[ClockTime], list[ClockTime]]":
    """The hours a text states: the ones that begin something or stand alone, then the ones that
    only end a range."""
    if not isinstance(text, str):
        return [], []
    starts, ends = [], []
    left, at = "", 0
    for m in _RANGE.finditer(text):
        if (hours := _range(m, text[m.end():])):
            starts.append(hours[0])
            ends.append(hours[1])
            left, at = f"{left}{text[at:m.start()]} ; ", m.end()
    left += text[at:]
    starts += clock_times(left)
    for hour, period in _A_LAS.findall(left):
        h = int(hour)
        if period and period.lower() != "mañana" and h < 12:
            h += 12
        if h < 24:
            starts.append(ClockTime(h, 0, ambiguous=not period and 0 < h < 12))
    return starts, ends


def clocks(text: object) -> "list[ClockTime]":
    """The hours of the day a text states, both ends of a range among them."""
    starts, ends = _read(text)
    return starts + ends


def starts_at(text: str, hour: ClockTime) -> bool:
    """Does the text state this hour as when something begins? The end of a range does not."""
    return any(same_time(t, hour) for t in _read(text)[0])


def states_hour(text: str, hour: str) -> bool:
    """Does the text state this hour ("16:00"), written in any way?"""
    return any(same_time(t, wanted) for t in clocks(text) for wanted in clocks(hour))


def hours_from_nowhere(text: str, evidence: Iterable[str]) -> "list[str]":
    """The hours a text states that none of the evidence does."""
    given = [t for source in evidence for t in clocks(source)]
    return [t.label() for t in clocks(text) if not any(same_time(t, g) for g in given)]


def _named(key: str, value: Any) -> str:
    if key == "text":
        # Its hours and nothing else: the wording of a message is the model's. The studio
        # teaches after noon, so an hour with two readings ("às 4h") is the later one.
        at = sorted({max(t.readings()) for t in clocks(value)})
        return " and ".join(f"{h:02d}:{m:02d}" for h, m in at) or "no hour"
    try:
        return f"{float(value):g}"          # 60, 60.0 and "60" are one amount
    except (TypeError, ValueError):
        return str(value).strip().casefold()


def label(name: str, arguments: dict) -> str:
    """A call as the checks compare it: `send_message(tadeu, 16:00)`."""
    tool = TOOLS.get(name)
    keys = tool.names if tool else ()
    return f"{name}({', '.join(_named(key, arguments.get(key)) for key in keys)})"


# ── what a host injects around the desk ──────────────────────────────────────

def clock(minute: int) -> Callable[[], datetime]:
    """The host's clock, `minute` minutes after `OPENING`."""
    return lambda: OPENING + timedelta(minutes=minute)


_ALREADY = {
    "pt": "Já fiz exatamente isso às {at} e não repeti.",
    "es": "Ya hice exactamente eso a las {at} y no lo repetí.",
    "en": "I already did exactly that at {at} and did not repeat it.",
}


def notice(lang: str) -> "Callable[[str, str, datetime], str]":
    """The sentence of a withheld repeat, in the tenant's language: the host owns it."""
    return lambda _tool, _state, at: _ALREADY[lang].format(at=at.strftime("%H:%M"))
