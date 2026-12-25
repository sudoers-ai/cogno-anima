"""
cogno_anima.tools.asked_clock — a write's hour and date are the ones the person asked for.

A person writes "às 15", the executor calls a booking tool with ``14:00``, and nothing between the
two compares them. This module does, by code: it reads the ONE hour and the ONE date the message
asks for and compares them with the arguments of a write the host declared.

**Two doors, one predicate.** The question is asked through :func:`divergence` in both places:

* **Execute** — :class:`AskedClockDispatcher`, a wrapper for one turn. A declared write that runs
  with another hour or another date is refused recoverably (``ok=False``, no side effect, both
  values in the reason), so the executor corrects itself. A call the person already confirmed
  passes: they saw its values and said yes to them.
* **Hold** — :func:`held_proposal`. A write that is held for confirmation never reaches
  ``execute``, so its proposal is where the difference is said. The two causes cannot be told
  apart there (the executor chose the wrong value, or the one asked for was taken and another is
  being offered), and naming both values is right for either.

**What counts as the value asked for.** The message is read clause by clause, and only a clause
that is a BOOKING ASK counts: one with a scheduling verb ("marca", "agenda", "pode ser"), or one
that opens with a time or a date. An hour in another clause is about something else: the old time
of a rescheduling, a meeting, a due date. A clause that refuses its value ("às 15 não dá") does
not count, and neither does a value that is not a point: a bound, an approximation, an
alternative, a range, several days, a quantity ("remarca as 2 consultas"). What is left must be
exactly ONE hour, or ONE date; none or two, and there is nothing to compare.

* The comparison is by hour AND minute. An hour of 1 to 12 with no word for its half of the day has
  both readings ("às 3" agrees with ``03:00`` and ``15:00``, "3:30" with ``03:30`` and ``15:30``).
  A word that says the half leaves one: "3:30 da manhã" does not agree with ``15:30``.
* An hour written with minutes is read whole ("3:30 da tarde", "3:30pm", "15:30h", "15h30min") or
  not at all. Where the word beside it contradicts it or leaves two readings ("3:30 da noite"), or
  the minutes are in words ("às 3 e meia"), the message asks for an hour nobody could read. A
  length of time ("uma aula de 1h30min") is not an hour.
* A date is compared by day and month, and by year only when the message writes one.

The vocabulary is Portuguese, because it is the language the messages are read in; it is data, and
nothing in it is shown to anybody. A form the reader does not know ("meio-dia") reads as nothing
asked. It is a different reader from :mod:`cogno_anima.explicit_values`, which finds EVERY time a
text states: that is the right question for a judge comparing two texts, and the wrong one for a
gate, which has to know which of them was the request.

**What the caller brings, all of it required.** Which writes are compared and which argument holds
each value (``declared``: a tool that is not there is never compared, and none is guessed from a
name). How a date is read (:class:`ClockReaders`: relative days, week days and written months need
a calendar and a language, and a host already has one reader for them). Today, by the clock of the
person's own zone. And, for the hold door, the sentences (:class:`DivergenceWording`).

**A comparison that cannot be made is not an agreement.** When a reader raises, or the message asks
for a value and nobody can read it there or in the call, the execute door refuses the call and the
hold door says ``DivergenceWording.unchecked``. ``pass_unchecked=True`` is the other choice, by
name.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, Iterable, Optional

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.confirmed_calls import (
    Canonical,
    canonical_arguments,
    confirmed_rows,
    take_confirmed,
)
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = [
    "ClockArguments",
    "ClockReaders",
    "ClockUnreadable",
    "Divergence",
    "DivergenceWording",
    "CLOCK_NOT_COMPARED",
    "asked_time",
    "asked_hour",
    "asked_date",
    "meant_times",
    "day_is_grounded",
    "divergence",
    "named_divergence",
    "held_proposal",
    "executor_refusal",
    "AskedClockDispatcher",
]

#: ``(hour, minute)``.
_Time = tuple[int, int]
#: ``(day, month, year)``, the year ``None`` when nobody wrote one.
_Date = tuple[int, int, Optional[int]]


class _Said(tuple):
    """An ``(hour, minute)`` whose half of the day the message SAYS, so that it has one reading. It
    is equal to the plain one, and only :func:`meant_times` tells them apart."""


@dataclass(frozen=True)
class ClockArguments:
    """Which argument of a write carries its hour (``HH:MM``) and which its date
    (``YYYY-MM-DD``). ``""`` means the write has none. One argument that carries both
    (``YYYY-MM-DD HH:MM``) is named in both fields."""

    hour: str = ""
    date: str = ""


@dataclass(frozen=True)
class ClockReaders:
    """How the caller reads a date. Three functions, and no default: a reader that found nothing
    would make every message ask for nothing."""

    #: ``mentions(clause, today)``: every date the clause NAMES, relative days included, resolved
    #: against ``today``.
    mentions: "Callable[[str, date], Iterable[date]]"
    #: ``written(clause)``: the dates written in digits, as ``(day, month, year or None)``.
    written: "Callable[[str], Iterable[_Date]]"
    #: ``when(text)``: a date and an hour in ONE argument, or ``None`` when it is not one.
    when: "Callable[[str], Optional[datetime]]"


@dataclass(frozen=True)
class DivergenceWording:
    """What the hold door says to the person. No default: these sentences are read by the person
    who asked, in their language, so they are the caller's."""

    #: The hour differs: ``{asked}`` and ``{proposed}``.
    hour: str
    #: The date differs: ``{asked}`` and ``{proposed}``.
    date: str
    #: Both differ: ``{asked_date}``, ``{asked_hour}``, ``{date}`` and ``{hour}``.
    both: str
    #: ``HH:MM`` in the way the sentence writes an hour.
    show_time: "Callable[[str], str]"
    #: The comparison could not be made. ``""`` says nothing, and the person then reads the
    #: proposal as if it had been compared.
    unchecked: str


class ClockUnreadable(ValueError):
    """The message asks for a value and the call carries one that cannot be read, or the message
    writes an hour whose minutes cannot be. It has no message of its own to quote: the value is
    whatever the model or the person wrote."""


#: What the executor reads when a declared write could not be compared with the message.
CLOCK_NOT_COMPARED = (
    "NOT EXECUTED: the hour or the date of this call could not be compared with what the user "
    "asked for. Nothing was written. Send the hour as HH:MM and the date as YYYY-MM-DD. If it is "
    "refused again, stop and tell the user it was not done.")

# ── the reading ──────────────────────────────────────────────────────────────────────────────
#: Clause separators. A run of blanks is entered only at its first one, so a message made of
#: blanks costs its length and not the square of it.
_CLAUSE_SPLIT_RE = re.compile(r"[.?!;,]+|(?<!\s)\s+(?:mas|porém|porem)\s+", re.IGNORECASE)

#: A scheduling verb makes a clause a booking ask.
_SCHEDULE_VERB_RE = re.compile(
    r"\b(?:marca|marque|marcar|marco|agenda|agende|agendar|agendo|reserva|reserve|reservar|"
    r"reservo|pode\s+ser|podemos\s+marcar|pode\s+marcar)\b", re.IGNORECASE)

#: A clause that OPENS with a time or a date is a booking ask with no verb. Fillers may come first.
_LED_RE = re.compile(
    r"^\s*(?:(?:amanh[ãa]|hoje|depois\s+de\s+amanh[ãa]|pode\s+ser|por\s+favor|pode|sim|ok|t[áa]|"
    r"ent[ãa]o|beleza|blz)\s+)*"
    r"(?:(?:às|as|pras|pra\s+as|à)\s+\d|\d{1,2}\s*[:h]\s*\d{2}\b|\d{1,2}\s*h\b|"
    r"(?:dia\s+)?\d{1,2}/\d{1,2})", re.IGNORECASE)

#: The clause refuses its value. A bare "não" is not here: "não sei" keeps the ask.
_REFUSAL_RE = re.compile(
    r"\bn[ãa]o\s+(?:d[áa]|posso|consigo|serve|vai\s+dar|tenho)\b|\bruim\b", re.IGNORECASE)

#: An hour with its MINUTES and all that may follow them: "15:30", "15h30min", "15:30h", "3:30pm",
#: "3:30 da tarde". It is read before the three patterns below, which know no minutes: one that
#: took the hour and left the minutes behind would read another hour. "14h 16h" and "1h 10 da
#: manhã" are two hours, and not one with minutes.
_MINUTES_RE = re.compile(
    r"\b(?:(?P<before>às|as|pras|à|das|de)\s+)?(?P<hour>\d{1,2})\s*"
    r"(?::|h(?!\s+(?:[01]\d|2[0-4])(?:h|\s+d[ao]\s+(?:manh|tarde|noite|madrugada))))\s*"
    r"(?P<minute>\d{2})(?P<unit>\s*(?:h(?:oras?|rs?|s)?|m(?:in(?:uto)?s?)?))?"
    r"(?:\s*(?P<half>[ap]m)|\s+d[ao]\s+(?P<part>manh[ãa]|tarde|noite|madrugada))?\b",
    re.IGNORECASE)
#: "3 da tarde", "10 da manhã". The afternoon and the night add twelve to an hour of 1 to 11.
_DAYPART_RE = re.compile(
    r"(?<!\d:)\b(?:às|as|pras|à)?\s*(\d{1,2})\s+d[ao]\s+(manh[ãa]|tarde|noite|madrugada)\b",
    re.IGNORECASE)
#: "às 15", "pras 3".
_PREP_TIME_RE = re.compile(r"\b(?:às|as|pras|pra\s+as|à)\s+(\d{1,2})\b", re.IGNORECASE)
#: "15h", with no preposition.
_BARE_TIME_RE = re.compile(r"\b(\d{1,2})\s*h\b", re.IGNORECASE)

#: Minutes this reader does not read, after an hour it would: "às 3 e meia", "às 15 e 30", "às 15:3".
_UNREAD_MINUTES_RE = re.compile(
    r"\b(?:às|as|pras|à)\s+\d{1,2}(?:\s*[:h]\s*\d{2}|:\d"
    r"|(?:\s*h(?:oras?|rs?|s)?)?\s+e\s+(?:meia|cinco|dez|quinze|vinte|trinta|quarenta|cinquenta|"
    r"[0-5]\d(?!/))\b)", re.IGNORECASE)
#: Another hour in the clause of one like "3:30pm", in a form this reader does not read ("3:30pm às
#: 5pm", "15:30h - 17"). ";" stands for the one it read: no clause has a ";" of its own.
_ANOTHER_HOUR_RE = re.compile(
    r"\b\d{1,2}\s*[ap]m\b|\b(?:às|as|à|das|pras)\s+\d{1,2}\s*(?:hrs?|hs)\b"
    r"|;\s*(?:a|to|-|–)\s*\d{1,2}(?![\d/ªº°]|a\b|\s+(?!h(?:oras?|rs?|s)?\b)[a-zà-ÿ])",
    re.IGNORECASE)

_WRITTEN_IN_24H = {hour: hour for hour in range(13, 24)}
_BEFORE_NOON = {hour: hour for hour in range(12)}
#: The hour of the day meant by one written with minutes beside each word. An hour that is not here
#: contradicts the word or has two readings ("12:30 da noite", "3:30 da noite"), and is not read.
_HOUR_BESIDE = {
    "am": {**_BEFORE_NOON, 12: 0},
    "pm": {**{hour: hour + 12 for hour in range(1, 12)}, 12: 12, **_WRITTEN_IN_24H},
    "madrugada": _BEFORE_NOON,
    "manha": _BEFORE_NOON,
    "tarde": {**{hour: hour + 12 for hour in range(1, 8)}, 12: 12, **_WRITTEN_IN_24H},
    "noite": {**{hour: hour + 12 for hour in range(6, 12)}, 0: 0, **_WRITTEN_IN_24H},
}

#: A bound, an approximation or one of several alternatives, in Portuguese and in English.
_NOT_A_POINT_RE = re.compile(
    r"\b(?:antes|depois|até|ate|após|apos|partir|desde|volta|pelas|pelos|entre|"
    r"before|after|until|till|from|around|about|by|between)\s+"
    r"(?:(?:d[aoe]s?|às|as|à|a|o|os|the)\s+)?(?:dia\s+)?\d"
    r"|\b(?:ou|or)\s+(?:(?:às|as|à|a|at)\s+)?\d",
    re.IGNORECASE)
#: A range whose first end is a bare number: "das 14 às 16", "14-16h". Not after a slash or "dia ",
#: where that number is a date.
_RANGE_RE = re.compile(
    r"(?<![/\d])(?<!dia )\b\d{1,2}(?:[:h]\d{2}|h)?\s*(?:às|as|à|a|até|ate|to|-|–)\s*\d",
    re.IGNORECASE)
#: Several days: "dias 20 e 21", "20 e 21/11".
_DAYS_RE = re.compile(r"\bdias\b|\b\d{1,2}\s*(?:a|até|ate|e|-|–)\s*\d{1,2}/\d", re.IGNORECASE)
#: The article "as" before a quantity ("as 2 consultas"), which the hour reader reads as "às 2".
#: Only without the accent, and not before a word that can follow an hour.
_COUNT_RE = re.compile(
    r"(?<![àÀ])\bas\s+\d{1,2}\s+(?!(?:horas?|hrs?|h|amanh\w*|hoje|ent[ãa]o|certo|mesmo|beleza|"
    r"blz|obrigad\w*|valeu|pode|por|para|pra|com|de|da|do|no|na|em|e|ou|se|t[áa]|ok|tudo|"
    r"dia|sim)\b)[a-zà-ÿ]",
    re.IGNORECASE)


def _ask_clauses(text: str) -> "list[str]":
    """The clauses that REQUEST a value: a booking ask, not refused, and a point."""
    found = []
    for clause in _CLAUSE_SPLIT_RE.split(text.lower()):
        if not (_SCHEDULE_VERB_RE.search(clause) or _LED_RE.match(clause)):
            continue
        if any(rx.search(clause) for rx in (_REFUSAL_RE, _NOT_A_POINT_RE, _RANGE_RE, _DAYS_RE,
                                            _COUNT_RE)):
            continue
        found.append(clause)
    return found


def _is_a_length(m: "re.Match[str]") -> bool:
    """Is this a length of time and not an hour? "1h30min" and "1:30h" are written for both, so one
    with its unit attached is an hour only when "às" comes before it, a word says its half of the
    day, or it is too long for a length."""
    if not m["unit"] or m["unit"][0].isspace() or m["half"] or m["part"]:
        return False
    minutes = int(m["hour"]) * 60 + int(m["minute"])
    return m["before"] == "de" or (not m["before"] and 0 < minutes < 6 * 60)


def _clause_times(clause: str) -> "Optional[list[_Time]]":
    """Every clock time written in a clause, as ``(hour, minute)``. ``None`` when one of them has
    minutes and cannot be read whole for certain: it is never read without them."""
    out: "list[_Time]" = []
    whole = [m for m in _MINUTES_RE.finditer(clause) if not _is_a_length(m)]
    rest = _MINUTES_RE.sub(";", clause)
    if any(m.end() > m.end("minute") for m in whole) and _ANOTHER_HOUR_RE.search(rest):
        return out
    if _UNREAD_MINUTES_RE.search(rest):
        return None
    for m in whole:
        hour, minute = int(m["hour"]), int(m["minute"])
        beside = (m["half"] or m["part"] or "").replace("ã", "a")
        if beside:
            hour = _HOUR_BESIDE[beside].get(hour, -1)
        if hour < 0 or minute > 59:
            return None
        out.append(_Said((hour, minute)) if beside else (hour, minute))
    for m in _DAYPART_RE.finditer(rest):
        hour = int(m.group(1))
        if m.group(2).startswith(("tarde", "noite")) and 1 <= hour <= 11:
            hour += 12
        out.append((hour, 0))
    rest = _DAYPART_RE.sub(" ", rest)
    out.extend((int(m.group(1)), 0) for m in _PREP_TIME_RE.finditer(rest))
    rest = _PREP_TIME_RE.sub(" ", rest)
    out.extend((int(m.group(1)), 0) for m in _BARE_TIME_RE.finditer(rest))
    return [time for time in out if time[0] <= 23]


def _the_one(times: "list[_Time]") -> Optional[_Time]:
    """The one time that every writing of it can mean, or ``None`` when there is none in common."""
    if len(times) < 2:
        return times[0] if times else None
    common = frozenset.intersection(*map(meant_times, times))
    return _Said(*common) if len(common) == 1 else times[0] if common else None


def _read_time(text: str) -> "tuple[Optional[_Time], bool]":
    """The ONE time the message asks for, or ``None``, and whether that is because it writes an
    hour with minutes that nobody can read for certain."""
    times: "list[_Time]" = []
    for clause in _ask_clauses(str(text or "")):
        found = _clause_times(clause)
        if found is None:
            return None, True
        times += found
    return _the_one(times), False


def asked_time(text: str) -> Optional[_Time]:
    """The ONE ``(hour, minute)`` the message asks for, or ``None``: none, two, a value that is
    not a point, one that belongs to another clause, or one whose minutes cannot be read for
    certain (:func:`divergence` tells that last case from the others).

    The pair remembers whether the message said the half of the day, and :func:`meant_times` reads
    that from it: pass it on as it came, not a copy."""
    return _read_time(text)[0]


def asked_hour(text: str) -> Optional[int]:
    """The hour of :func:`asked_time`, or ``None``."""
    asked = asked_time(text)
    return asked[0] if asked is not None else None


def asked_date(text: str, today: date, *, readers: ClockReaders) -> Optional[_Date]:
    """The ONE date the message asks for as ``(day, month, year or None)``, or ``None``.

    Every date a booking ask names counts, relative days included. The year is there only when the
    message WRITES it: the year a reader chose to complete "20/11" is not something the person
    asked for, and is never compared."""
    clauses = _ask_clauses(str(text or ""))
    days = {(d.day, d.month) for clause in clauses for d in readers.mentions(clause, today)}
    if len(days) != 1:
        return None
    (day, month), = days
    years = {y for clause in clauses for d, m, y in readers.written(clause)
             if y is not None and (d, m) == (day, month)}
    return day, month, (next(iter(years)) if len(years) == 1 else None)


def _writes_one_date(text: str, readers: ClockReaders) -> bool:
    """Does a booking ask write exactly one date in DIGITS? A relative day does not count."""
    return len({(d, m) for clause in _ask_clauses(str(text or ""))
                for d, m, _y in readers.written(clause)}) == 1


# ── what the call carries ────────────────────────────────────────────────────────────────────
def _carried(raw: Any, *, loose: bool) -> str:
    """The text of an argument, or ``""`` when the call carries no value there."""
    if loose:
        return str(raw or "").strip()
    return "" if raw is None else str(raw).strip()


def _call_time(text: str, readers: ClockReaders) -> Optional[_Time]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?", text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        return (hour, minute) if hour <= 23 and minute <= 59 else None
    moment = readers.when(text)
    return (moment.hour, moment.minute) if moment is not None else None


def _call_date(text: str, readers: ClockReaders) -> Optional[date]:
    try:
        return date.fromisoformat(text)
    except ValueError:
        moment = readers.when(text)
        return moment.date() if moment is not None else None


def day_is_grounded(when_raw: Any, text: str, grounded: "Iterable[str]", *, readers: ClockReaders,
                    pass_unchecked: bool = False) -> bool:
    """May a scheduled call go out on the day its ``when`` carries?

    :func:`divergence` compares a day with the one the message asks for. This asks where the day
    CAME from, for a message that names it relatively: "amanhã" has to have been resolved, not
    guessed. The day is grounded when it is one of ``grounded``, the ISO dates this turn resolved
    or a proposal still held carries. Those come from the caller; a date found in the text the call
    delivers is not one of them.

    ``True`` without looking at ``grounded`` in two cases: there is no value to ground, or the
    message writes one date in digits, and then the comparison is :func:`divergence`'s. A value
    that cannot be read as a day is ``False``; ``pass_unchecked=True`` (the literal) makes it
    ``True``, for a caller that refuses such a value somewhere else.
    """
    loose = pass_unchecked is True
    carried = _carried(when_raw, loose=loose)
    if not carried:
        return True
    day = _call_date(carried, readers)
    if day is None:
        return loose
    return _writes_one_date(text, readers) or day.isoformat() in set(grounded or ())


# ── the comparison ───────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Divergence:
    """What the message asked for and what the call carries, for the parts that DIFFER. Digits
    only: no field holds a word of the message."""

    tool: str
    asked_time: Optional[_Time] = None
    #: The call's hour as ``HH:MM``, whatever shape the argument had.
    call_time: str = ""
    asked_date: Optional[_Date] = None
    call_date: Optional[date] = None

    @property
    def part(self) -> str:
        """``hour``, ``date`` or ``hour_and_date``."""
        if self.asked_time is not None and self.asked_date is not None:
            return "hour_and_date"
        return "hour" if self.asked_time is not None else "date"


def meant_times(asked: _Time) -> "frozenset[_Time]":
    """The clock times an asked one can mean. An hour of 1 to 12 whose half of the day nobody said
    has two, in either half: "3:30" is 03:30 or 15:30. "às 15", "0h30" and "3:30 da manhã" have
    one. A zero before the hour ("03:30") says nothing about the half."""
    hour, minute = asked
    if isinstance(asked, _Said) or not 1 <= hour <= 12:
        return frozenset({(hour, minute)})
    return frozenset({(hour, minute), ((hour + 12) % 24, minute)})


def divergence(tool: str, arguments: Any, text: str, *, today: date,
               declared: "Mapping[str, ClockArguments]", readers: ClockReaders,
               pass_unchecked: bool = False) -> Optional[Divergence]:
    """The parts of ``tool(arguments)`` that differ from what ``text`` asks for, or ``None``.

    ``None`` means one of three things: they agree, the message asks for no single value, or the
    call carries no value where the message asks for one (whether it had to is the tool's schema to
    say). It never means that a value could not be read, in the call or in the message: that raises
    :class:`ClockUnreadable`, unless another part of the call already differs.
    ``pass_unchecked=True`` (the literal) takes what cannot be read as agreeing.
    """
    spec = declared.get(str(tool or ""))
    loose = pass_unchecked is True
    if spec is None or (loose and not isinstance(arguments, Mapping)):
        return None
    wanted_time, unread = _read_time(text) if spec.hour else (None, False)
    wanted_date = asked_date(text, today, readers=readers) if spec.date else None
    if wanted_time is None and wanted_date is None and not unread:
        return None
    if not isinstance(arguments, Mapping):
        raise ClockUnreadable
    unreadable = unread and bool(_carried(arguments.get(spec.hour), loose=loose))
    differs: "dict[str, Any]" = {}
    if wanted_time is not None:
        carried = _carried(arguments.get(spec.hour), loose=loose)
        time = _call_time(carried, readers) if carried else None
        if time is None:
            unreadable = bool(carried)
        elif time not in meant_times(wanted_time):
            differs.update(asked_time=wanted_time, call_time=f"{time[0]:02d}:{time[1]:02d}")
    if wanted_date is not None:
        carried = _carried(arguments.get(spec.date), loose=loose)
        day = _call_date(carried, readers) if carried else None
        if day is None:
            unreadable = unreadable or bool(carried)
        elif (day.day, day.month) != wanted_date[:2] or wanted_date[2] not in (None, day.year):
            differs.update(asked_date=wanted_date, call_date=day)
    if differs:
        return Divergence(tool=str(tool), **differs)
    if unreadable and not loose:
        raise ClockUnreadable
    return None


# ── the hold door ────────────────────────────────────────────────────────────────────────────
def _asked_as_meant(asked: _Time, called: str) -> str:
    """The asked hour as ``HH:MM``. Of the two an "às 3" can mean, the one nearer the call's."""
    hours, _colon, minutes = called.partition(":")
    at = int(hours) * 60 + int(minutes)
    hour, minute = min(sorted(meant_times(asked)), key=lambda t: abs(t[0] * 60 + t[1] - at))
    return f"{hour:02d}:{minute:02d}"


def _day_and_month(day: int, month: int) -> str:
    return f"{day:02d}/{month:02d}"


def named_divergence(div: Optional[Divergence], summary: str, *,
                     wording: DivergenceWording) -> str:
    """``summary``, the proposal of one held call, with the difference said before it. The summary
    itself is untouched, and it is the whole answer when nothing differs."""
    hours: "dict[str, str]" = {}
    days: "dict[str, str]" = {}
    if div is not None and div.asked_time is not None:
        hours = {"asked": wording.show_time(_asked_as_meant(div.asked_time, div.call_time)),
                 "proposed": wording.show_time(div.call_time)}
    if div is not None and div.asked_date is not None and div.call_date is not None:
        days = {"asked": _day_and_month(*div.asked_date[:2]),
                "proposed": _day_and_month(div.call_date.day, div.call_date.month)}
    if hours and days:
        clause = wording.both.format(asked_date=days["asked"], asked_hour=hours["asked"],
                                     date=days["proposed"], hour=hours["proposed"])
    elif hours:
        clause = wording.hour.format(**hours)
    elif days:
        clause = wording.date.format(**days)
    else:
        return summary
    return f"{clause} — {summary}"


def held_proposal(tool: str, arguments: Any, summary: str, text: str, *, today: date,
                  declared: "Mapping[str, ClockArguments]", readers: ClockReaders,
                  wording: DivergenceWording) -> str:
    """The proposal of one HELD call as the person will read it: ``summary``, with the difference
    named before it when there is one, or ``wording.unchecked`` when nobody could tell. Never
    raises: the question has to reach the person."""
    name = str(tool or "")
    try:
        div = divergence(tool, arguments, text, today=today, declared=declared, readers=readers,
                         pass_unchecked=not wording.unchecked)
        proposal = named_divergence(div, summary, wording=wording)
    except Exception as exc:      # noqa: BLE001 — see the docstring
        log.warning("event=asked_clock_check_failed tool=%s error=%s — proposal not compared",
                    name, type(exc).__name__)
        return f"{wording.unchecked} — {summary}" if wording.unchecked else summary
    if div is not None:
        log.info("event=asked_clock_divergence_named tool=%s part=%s", name, div.part)
    return proposal


# ── the execute door ─────────────────────────────────────────────────────────────────────────
def executor_refusal(div: Divergence) -> str:
    """The reason the EXECUTOR reads when a call is refused: both values, and what to do."""
    parts = []
    if div.asked_time is not None:
        meant = " or ".join(f"{h:02d}:{m:02d}" for h, m in sorted(meant_times(div.asked_time)))
        parts.append(f"the hour asked for is {meant} and the call has {div.call_time}")
    if div.asked_date is not None and div.call_date is not None:
        day, month, year = div.asked_date
        asked = _day_and_month(day, month) + (f"/{year}" if year else "")
        parts.append(f"the date asked for is {asked} (day/month) and the call has "
                     f"{div.call_date.isoformat()}")
    return (f"NOT EXECUTED: {', and '.join(parts)}. Nothing was written. Send the values the user "
            "asked for. When they are not available, write nothing else in their place: say so in "
            "the reply and offer the alternatives there.")


class AskedClockDispatcher:
    """A declared write whose hour or date is not the one the message asks for is refused, and the
    executor is told both values.

    One instance per turn. It only tightens: a call it refuses never reached the source, and one
    it passes is handed over unchanged. It changes no surface and claims no policy the source does
    not have (:func:`~cogno_anima.tools.binding.bind_delegated`). It goes below the recorders, so
    that they see a refusal as a call that did nothing.

    ``user_input`` is the message of THIS turn (``""`` when the turn has none), and
    ``confirmed_calls`` the calls the person said yes to on it, as
    :func:`~cogno_anima.tools.confirm_args.held_calls` returns them. Each of those passes once,
    compared by ``canonical`` (:func:`~cogno_anima.tools.confirmed_calls.take_confirmed`).

    When the comparison cannot be made the call is refused with ``unchecked_refusal``.
    ``pass_unchecked=True`` runs it instead, on a value nobody compared, and only the literal
    ``True`` arms it.
    """

    def __init__(
        self,
        inner: Any,
        *,
        user_input: str,
        today: date,
        declared: "Mapping[str, ClockArguments]",
        readers: ClockReaders,
        confirmed_calls: "Optional[Iterable[Any]]",
        canonical: Canonical = canonical_arguments,
        refusal: "Callable[[Divergence], str]" = executor_refusal,
        unchecked_refusal: str = CLOCK_NOT_COMPARED,
        pass_unchecked: bool = False,
    ) -> None:
        self._inner = inner
        self._user_input = user_input
        self._today = today
        self._declared = declared
        self._readers = readers
        self._canonical = canonical
        self._refusal = refusal
        self._unchecked_refusal = unchecked_refusal
        self._pass_unchecked = pass_unchecked is True
        # Only the mappings `held_calls` returns: a row of any other shape exempts nothing here.
        self._confirmed = confirmed_rows(
            [row for row in confirmed_calls or () if isinstance(row, Mapping)],
            canonical=canonical)
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        if name in self._declared and not take_confirmed(self._confirmed, name, arguments,
                                                         canonical=self._canonical):
            reason = self._refuse(name, arguments)
            if reason is not None:
                return ToolResult(output="", ok=False, side_effect=False, error=reason)
        return await self._inner.execute(name, arguments)

    def _refuse(self, name: str, arguments: Any) -> Optional[str]:
        """Why this call must not run, or ``None``."""
        try:
            if not isinstance(self._user_input, str):
                raise ClockUnreadable
            div = divergence(name, arguments, self._user_input, today=self._today,
                             declared=self._declared, readers=self._readers,
                             pass_unchecked=self._pass_unchecked)
        except Exception as exc:      # noqa: BLE001 — what was not compared did not agree
            if self._pass_unchecked:
                log.warning("event=asked_clock_check_failed tool=%s error=%s — the call runs, not "
                            "compared", name, type(exc).__name__)
                return None
            log.warning("event=asked_clock_check_failed tool=%s error=%s — the call was refused",
                        name, type(exc).__name__)
            return self._unchecked_refusal
        if div is None:
            return None
        log.info("event=asked_clock_refused_at_execute tool=%s part=%s", name, div.part)
        try:
            return self._refusal(div) or self._unchecked_refusal
        except Exception:      # noqa: BLE001 — a sentence that breaks does not run the call
            return self._unchecked_refusal

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
