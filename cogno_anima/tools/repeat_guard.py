"""
cogno_anima.tools.repeat_guard — a confirmed errand is carried out once, or the wiring fails.

:mod:`~cogno_anima.tools.idempotency` holds the mechanism: claim, run, mark. What it leaves to the
caller is whether the guard is there at all, and there an absence is silent: an empty scope, no rule
or a store that does not answer lets every write through. :class:`RepeatGuard` is the same mechanism
with the caller's half checked first.

**It is built whole or not at all.** :class:`RepeatGuard` raises :class:`RepeatGuardNotBuilt` for no
store, a store that lacks a method, a blank company or actor, no rule, an unusable window, a clock
that is not a callable. A host that must go on without it wraps its tools in
:class:`WritesRefusedDispatcher`: reads run, and no write does except the ones the host names there.
Nothing here returns a dispatcher with the guard left out.

**Who and what the key covers.** The company, the actor, the tool, and the arguments the caller
declares to be the ERRAND (:class:`RepeatRule`). An argument declared ``aside`` makes no difference
between two calls. An argument in neither list refuses the call (:data:`UNDECLARED_ARGUMENT`): it
might be the one that changes to send the same thing twice, or the one that makes two errands
different, and nobody said which.

**What is not a difference between two calls.** Characters no screen shows
(:mod:`cogno_anima.security.visible_text`). A blank argument: it is the same as one that is left out.
The spelling of a whole date and hour: ``2031-05-04T16:30``, ``2031-05-04 16:30:00`` and the same
instant with a zone are one time, in the guard's ``tz``. A model writes the same message in all of
these ways, and each way with a key of its own is one more time the message goes out.

**One guard, two doors.**

* :meth:`RepeatGuard.over` wraps the dispatcher. A twin of a call that went through is not run, and
  a store that cannot answer refuses the call. No rule runs it all the same.
* :meth:`RepeatGuard.delivered` asks BEFORE a held call is proposed whether it already went out. Its
  answers are typed (:class:`DeliveredCheck`) and a read that failed is :data:`UNREADABLE`: never
  :data:`NEW`, which is the only answer a proposal may go on.

**A crash between the run and the mark** leaves the claim without an outcome. That is
:data:`UNKNOWN`: it MAY have gone out. It is not run again inside the window and is never reported as
not sent. The window has to be longer than the slowest run: a claim that expires while its call is
still running protects nothing.

**An undo un-remembers.** When a tool in ``undoes`` commits, the rows of the writes it reverses are
forgotten for the whole company, not only for the actor: a colleague may cancel what somebody else
booked. Forgetting too much costs one repeat; forgetting too little says "already done" about
something that was cancelled. Only an undo that runs through this dispatcher is seen.

**A message that was scheduled can be cancelled, and one that went out cannot.** A rule that names its
``when`` keeps the two apart. A call that carries a time is of another family (:func:`scheduled`), and
that is the one an undo names: the guard is not built with an undo of what the tool sends at once. The
cancellation forgets it here, or from outside a conversation with :func:`forget_scheduled`, and the
same message can then be scheduled again. A repeat is told as what it was, :data:`SENT` or
:data:`SCHEDULED`, with the instant it goes out at. No row holds any of this: a twin has the same
arguments, so the time of the earlier call is the one in the call at hand.

Instants come from the caller's ``clock``. The store is a port (:class:`RepeatStore`), and
:class:`InMemoryRepeatStore` is its double for one process: bounded, and full it raises instead of
dropping a live row.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from functools import partial
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Protocol, Union, runtime_checkable

from cogno_anima.errors import CognoError
from cogno_anima.security.visible_text import visible
from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.confirmed_calls import _row_of, canonical_arguments
from cogno_anima.tools.idempotency import (
    DONE,
    PENDING,
    Claim,
    IdempotencyRule,
    IdempotencyStore,
    IdempotentDispatcher,
    InMemoryIdempotencyStore,
    Notice,
    _aware,
    default_closed_notice,
    default_notice,
    idempotency_key,
)
from cogno_anima.tools.write_policy import _answers, _names
from cogno_anima.types import ToolResult, call_committed

log = logging.getLogger(__name__)

__all__ = [
    "DELIVERED",
    "EVERY_ARGUMENT",
    "MAX_HELD_CALLS",
    "MAX_WINDOW_S",
    "NEW",
    "NO_ERRAND",
    "PARTLY",
    "REPEAT_REFUSALS",
    "SCHEDULED",
    "SENT",
    "UNDECLARED_ARGUMENT",
    "UNGUARDED",
    "UNKNOWN",
    "UNREADABLE",
    "UNREADABLE_ARGUMENTS",
    "WRITES_REFUSED",
    "CallCheck",
    "DeliveredCheck",
    "InMemoryRepeatStore",
    "RepeatGuard",
    "RepeatGuardDispatcher",
    "RepeatGuardNotBuilt",
    "RepeatRule",
    "RepeatStore",
    "RepeatStoreFull",
    "WritesRefusedDispatcher",
    "actor_scope",
    "default_scheduled_notice",
    "expiry_sweeper",
    "family_key",
    "forget_scheduled",
    "scheduled",
]

#: ``errand=EVERY_ARGUMENT``: every argument makes the key. It takes no list, and it is the weaker
#: reading: an argument that says nothing about the errand can be changed to send it twice.
EVERY_ARGUMENT = "every_argument"

#: The longest window a rule may ask for, in seconds (one year).
MAX_WINDOW_S = 366 * 86_400

#: How many held calls :meth:`RepeatGuard.delivered` looks up. More than this is not a proposal a
#: person reads, and it is answered :data:`UNREADABLE` without a lookup.
MAX_HELD_CALLS = 64

# ── why a call was refused before the store was asked ────────────────────────────────────────
#: The call carries an argument its rule names neither in ``errand`` nor in ``aside``.
UNDECLARED_ARGUMENT = "undeclared_argument"
#: The arguments are not plain JSON, so nobody can say which call this is.
UNREADABLE_ARGUMENTS = "unreadable_arguments"
#: None of the arguments that make the errand is there.
NO_ERRAND = "no_errand"

#: What the executor reads for each of them. Replace one with ``refusals=``.
REPEAT_REFUSALS: "Mapping[str, str]" = {
    UNDECLARED_ARGUMENT: (
        "NOT EXECUTED: this call carries an argument that the check against doing the same thing "
        "twice does not know. Nothing changed. Call the tool again with only the arguments it "
        "documents."),
    UNREADABLE_ARGUMENTS: (
        "NOT EXECUTED: the arguments of this call could not be read, so nobody can tell whether it "
        "was already done. Nothing changed. Call the tool again with a plain JSON object."),
    NO_ERRAND: (
        "NOT EXECUTED: this call does not say what to do, because none of the arguments that say it "
        "is there. Nothing changed. Call the tool again with them."),
}

#: What the executor reads from :class:`WritesRefusedDispatcher`.
WRITES_REFUSED = (
    "NOT EXECUTED: the check against doing the same thing twice is not available, and without it "
    "nothing is written. Nothing changed. Do not call it again on this turn. Tell the user plainly "
    "that it was not done and that they can ask again later.")

# ── what the lookup says ─────────────────────────────────────────────────────────────────────
#: No live record of this call: it may be proposed.
NEW = "new"
#: The same call already went through inside its window.
DELIVERED = "delivered"
#: The same call was started inside its window and left no outcome: it MAY have gone through.
UNKNOWN = "unknown"
#: Some of the held calls are twins of one that went through or may have, and some are new.
PARTLY = "partly"
#: The record could not be read. Nobody knows, so nothing is proposed.
UNREADABLE = "unreadable"
#: The tool has no rule, so it was not looked up. Only a call has this state, never the whole check.
UNGUARDED = "unguarded"

#: How a :data:`DELIVERED` call went through: it left at once, or it was scheduled for a time.
SENT = "sent"
SCHEDULED = "scheduled"

#: ``(tool, at, when) -> sentence``, about a message that was scheduled: when it was asked for, and the
#: instant it goes out at, both in the guard's zone. The second is ``None`` when nobody can read it, and
#: may be in the past.
ScheduledNotice = Callable[[str, datetime, Optional[datetime]], str]


class RepeatGuardNotBuilt(CognoError, ValueError):
    """The guard cannot be built from what it was given. ``reason`` is a closed word:

    ``no_store``, ``store_incomplete``, ``bad_company``, ``bad_actor``, ``no_rules``, ``bad_rule``,
    ``bad_window``, ``bad_errand``, ``bad_undo``, ``bad_clock``, ``bad_zone``, ``bad_notice`` or
    ``bad_size``.

    ``tool`` is the declared tool the reason is about, or ``""``. No value of a company, an actor or
    a call is in it."""

    def __init__(self, reason: str, tool: str = "") -> None:
        self.reason = reason
        self.tool = tool
        super().__init__(f"the repeat guard was not built: {reason}" + (f" ({tool})" if tool else ""))


class RepeatStoreFull(CognoError, RuntimeError):
    """:class:`InMemoryRepeatStore` holds its maximum of live rows and takes no new claim."""

    def __init__(self) -> None:
        super().__init__("the repeat store is full of live rows")


def _name(value: Any) -> bool:
    """A declared name: a text that is not blank."""
    return isinstance(value, str) and bool(value.strip())


def _names_of(value: Any) -> "Optional[tuple[str, ...]]":
    """A list of argument or tool names, or ``None``. A bare text is NOT a list of one: iterated it
    would be its letters, and here a list that names nothing real leaves a call unnamed."""
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        names = tuple(value)
    except TypeError:
        return None
    return names if all(_name(n) for n in names) and len(set(names)) == len(names) else None


@dataclass(frozen=True)
class RepeatRule:
    """One guarded tool: how long, and which arguments are the errand.

    ``errand`` are the arguments that make two calls the same or different; ``aside`` are the ones
    that do not. An argument in neither refuses the call. :data:`EVERY_ARGUMENT` puts them all in the
    key and refuses none.

    ``when`` is the argument with the time a message goes out at, for a tool that sends at once
    without it. It is one of the errand: the same message at another time is another one. Without a
    ``when`` here, a tool that schedules is told as one that sent, and an undo of it forgets what it
    sent as well."""

    window_s: float
    errand: "Union[str, tuple[str, ...]]"
    aside: "tuple[str, ...]" = ()
    when: str = ""

    def __post_init__(self) -> None:
        window = self.window_s
        # A NaN is inside no range, so the comparison refuses it too.
        if (isinstance(window, bool) or not isinstance(window, (int, float))
                or not 0 < window <= MAX_WINDOW_S):
            raise RepeatGuardNotBuilt("bad_window")
        aside = _names_of(self.aside)
        if self.errand == EVERY_ARGUMENT:
            errand: "Union[str, tuple[str, ...]]" = EVERY_ARGUMENT
            if aside != ():             # every argument is in the key: none can be left aside
                raise RepeatGuardNotBuilt("bad_errand")
        else:
            named = _names_of(self.errand)
            if not named or aside is None or set(named) & set(aside):
                raise RepeatGuardNotBuilt("bad_errand")
            errand = named
        if self.when != "" and not (_name(self.when) and (errand == EVERY_ARGUMENT or self.when in errand)):
            raise RepeatGuardNotBuilt("bad_errand")
        object.__setattr__(self, "errand", errand)
        object.__setattr__(self, "aside", aside)


@runtime_checkable
class RepeatStore(IdempotencyStore, Protocol):
    """The record the guard keeps: :class:`~cogno_anima.tools.idempotency.IdempotencyStore`, a read
    that claims nothing, and the families an undo forgets by. Every instant is the caller's ``now``,
    and a row whose window has passed at ``now`` does not exist, for every method."""

    async def peek(self, key: str, *, now: datetime) -> Optional[Claim]:
        """The live row of ``key`` (``DONE`` or ``PENDING``, with its instant), or ``None`` when there
        is none. It writes nothing. A store that cannot tell RAISES: ``None`` is the statement that
        the call never went out."""
        ...

    async def set_family(self, key: str, family: str) -> None:
        """Label the row of ``key``, if there is one."""
        ...

    async def forget_family(self, family: str) -> None:
        """Erase every row with this label, whatever its state."""
        ...

    async def sweep_expired(self, *, now: datetime) -> int:
        """Erase the rows whose window has passed; how many. For a periodic job: a store that only
        erases on a claim keeps the last rows of a company that went quiet."""
        ...


class InMemoryRepeatStore(InMemoryIdempotencyStore):
    """:class:`RepeatStore` for ONE process, and the double for tests. Several workers need a shared
    one.

    At ``max_rows`` live rows a new claim raises :class:`RepeatStoreFull`, and the guard then refuses
    the call. Dropping the oldest row instead would let that call go out twice. Rows expire by the
    ``now`` they are read with, and never by a clock of this class."""

    def __init__(self, *, max_rows: int = 10_000) -> None:
        super().__init__()
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
            raise RepeatGuardNotBuilt("bad_size")
        self._max_rows = max_rows
        self._families: "dict[str, str]" = {}

    def __len__(self) -> int:
        return len(self._rows)

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Claim:
        # As in the parent, no ``await`` that yields between the read and the write.
        await self.sweep_expired(now=now)
        if key not in self._rows and len(self._rows) >= self._max_rows:
            raise RepeatStoreFull()
        return await super().claim(key, now=now, window_s=window_s)

    async def release(self, key: str) -> None:
        await super().release(key)
        if key not in self._rows:
            self._families.pop(key, None)

    async def forget(self, key: str) -> None:
        await super().forget(key)
        self._families.pop(key, None)

    async def peek(self, key: str, *, now: datetime) -> Optional[Claim]:
        row = self._rows.get(key)
        return None if row is None or row[2] <= now else Claim(state=row[0], at=row[1])

    async def set_family(self, key: str, family: str) -> None:
        if key in self._rows:
            self._families[key] = family

    async def forget_family(self, family: str) -> None:
        for key in [k for k, f in self._families.items() if f == family]:
            await self.forget(key)

    async def sweep_expired(self, *, now: datetime) -> int:
        gone = [k for k, row in self._rows.items() if row[2] <= now]
        for key in gone:
            del self._rows[key]
            self._families.pop(key, None)
        return len(gone)


def _identifier(value: Any) -> bool:
    """An id that can stand in a scope: a text, with no blank around it and no control character in
    it. The scope puts a control character between the two ids, so an id that carried one could spell
    another company's scope."""
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value))


def actor_scope(company: str, actor: str) -> str:
    """WHO is asking, in which company: the scope of every key. Raises :class:`RepeatGuardNotBuilt`
    for an id that is missing or cannot be told from another one."""
    if not _identifier(company):
        raise RepeatGuardNotBuilt("bad_company")
    if not _identifier(actor):
        raise RepeatGuardNotBuilt("bad_actor")
    return f"{company}\x1f{actor}"


def family_key(company: str, tool: str) -> str:
    """The label of every row ``tool`` wrote in ``company``, as a digest. The family is the
    company's and not the actor's (see the module docstring)."""
    return hashlib.sha256(f"{company}\x1f{tool}".encode("utf-8")).hexdigest()


def scheduled(tool: str) -> str:
    """The calls of ``tool`` that carry a time, as ``undoes`` and :func:`family_key` name them."""
    return f"{tool}:schedule"


# ── one spelling for what says the same ──────────────────────────────────────────────────────
#: A text that is a whole date and hour and nothing else.
_WHOLE_TIME = re.compile(
    r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[Tt]|\s+)(\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:[.,](\d{1,6})\d*)?)?"
    r"\s*(?:([Zz])|([+-])(\d{2}):?(\d{2}))?")


def _on_the_clock(text: str, tz: tzinfo) -> Optional[datetime]:
    """The date and hour that ``text`` is, on the clock of ``tz`` and without the zone. A time with no
    zone is on that clock already. ``None`` for any other text, and for a date that is not in the
    calendar."""
    found = _WHOLE_TIME.fullmatch(text.strip())
    if found is None:
        return None
    *numbers, second, fraction, utc, sign, hours, minutes = found.groups()
    try:
        year, month, day, hour, minute = map(int, numbers)
        moment = datetime(year, month, day, hour, minute, int(second or 0), int((fraction or "0").ljust(6, "0")))
        if utc or sign:
            ahead = timedelta(hours=int(hours or 0), minutes=int(minutes or 0))
            zone = timezone(-ahead if sign == "-" else ahead)
            moment = moment.replace(tzinfo=zone).astimezone(tz).replace(tzinfo=None)
    except (ValueError, OverflowError):
        return None
    return moment


def _time_in_one_spelling(text: str, tz: tzinfo) -> str:
    """``YYYY-MM-DD HH:MM`` on the clock of ``tz`` for a text that is a whole date and hour, with the
    seconds only when there are any. Any other text comes back as it is."""
    moment = _on_the_clock(text, tz)
    if moment is None:
        return text
    whole = not (moment.second or moment.microsecond)
    return moment.isoformat(sep=" ", timespec="minutes" if whole else "auto")


def _as_it_says(value: Any, tz: tzinfo) -> Any:
    """A visible JSON value without what makes no difference: the blanks of its objects, and the way
    a time is written."""
    if isinstance(value, str):
        return _time_in_one_spelling(value, tz) if value.strip() else ""
    if isinstance(value, dict):
        said = {k: _as_it_says(v, tz) for k, v in value.items()}
        return {k: v for k, v in said.items() if v is not None and v != ""}
    if isinstance(value, list):
        return [_as_it_says(v, tz) for v in value]
    return value


# ── the check before the proposal ────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CallCheck:
    """One held call: :data:`NEW`, :data:`DELIVERED`, :data:`UNKNOWN`, :data:`UNREADABLE` or
    :data:`UNGUARDED`, and when the earlier one was recorded, in the guard's zone.

    ``how`` is :data:`SENT` or :data:`SCHEDULED` for a :data:`DELIVERED` call of a tool whose rule names
    its ``when``, and ``""`` for any other. ``when`` is the instant a scheduled one goes out at, ``None``
    when nobody can read it. An :data:`UNKNOWN` call has neither: whether it went through is the
    question."""

    tool: str
    state: str
    at: Optional[datetime] = None
    how: str = ""
    when: Optional[datetime] = None


@dataclass(frozen=True)
class DeliveredCheck:
    """What :meth:`RepeatGuard.delivered` found about the held calls as a whole.

    ``state`` is :data:`NEW`, :data:`DELIVERED`, :data:`UNKNOWN`, :data:`PARTLY` or
    :data:`UNREADABLE`. One call that cannot be read makes the whole check unreadable. ``reason`` is a
    closed word when it is (``no_calls``, ``call_limit``, ``unreadable_call``, one of the three
    refusals above, ``clock`` or ``store``), else ``""``. ``calls`` has one entry per call that was
    looked up, in order. ``sentence`` is what the caller's notice says about it, ``""`` for
    :data:`NEW` and :data:`PARTLY`."""

    state: str
    reason: str = ""
    calls: "tuple[CallCheck, ...]" = ()
    sentence: str = ""

    @property
    def clear(self) -> bool:
        """May the held calls be proposed as they are? Only when every one was looked up and is new,
        or has no rule (``calls`` says which)."""
        return self.state == NEW


class _Unreadable(Exception):
    """A held call that cannot be looked up, with its closed reason."""


def _instant(now: Any) -> datetime:
    """The clock's answer as an aware instant. Anything else raises, and what reads it refuses."""
    if not isinstance(now, datetime):
        raise TypeError("the clock did not return a datetime")
    return _aware(now)


class _ReadStore:
    """The caller's store with ``claim`` read whole: a twin whose instant cannot be said is not an
    answer, so it raises here and the call is refused, as after any other failure."""

    def __init__(self, store: Any, tz: tzinfo) -> None:
        self._store = store
        self._tz = tz

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Claim:
        return self.read(await self._store.claim(key, now=now, window_s=window_s), now)

    def read(self, answer: Any, now: datetime) -> Claim:
        state = getattr(answer, "state", None)
        if state not in (DONE, PENDING):
            return answer
        at = getattr(answer, "at", None)
        return Claim(state=state, at=_instant(now if at is None else at).astimezone(self._tz))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def default_scheduled_notice(tool: str, at_local: datetime, when_local: Optional[datetime], *,
                             waits: bool = False) -> str:
    """The English, tool-agnostic fallback of :data:`ScheduledNotice`. It never says that the message was sent.

    ``waits`` is for whoever read a clock and saw that the hour is still to come. The sentence then says that
    it was not sent yet and when it leaves, and ``at_local``, when it was asked for, is not in it: of two
    hours, the person may be told the wrong one. Without it nobody knows whether it has left, and the sentence
    says only what was asked for, and when."""
    out = f"on {when_local:%Y-%m-%d} at {when_local:%H:%M}" if when_local else "later"
    if waits:
        return (f"NOT SENT YET, and nothing was added now: this same message is already scheduled and leaves by "
                f"itself {out}. To change it, or to send one more, tell me what changes.")
    return (f"You had already asked me for exactly this at {at_local:%H:%M}, to go out {out} — I did not "
            f"repeat it. If you want another one, tell me what changes.")


class _ThisCall:
    """The one call behind a claim. The guard names it by its errand and it runs with the arguments
    it was made with, whatever they are."""

    def __init__(self, inner: Any, arguments: Any) -> None:
        self._inner = inner
        self._arguments = arguments

    async def execute(self, name: str, _errand: Any) -> Any:
        return await self._inner.execute(name, self._arguments)


class RepeatGuard:
    """What both doors of one turn read: the store, who is asking, the rules and the clock.

    ``rules`` is ``{tool: RepeatRule}``. A tool that is not in it is never looked up, and which tools
    those are is the caller's catalog. ``undoes`` is ``{tool: the tools whose writes it reverses}``. A
    tool whose rule names its ``when`` is named there as :func:`scheduled`, and no other way.
    ``clock`` returns the current instant; a naive one is read as UTC. ``tz`` is the person's zone: the
    one of the hour the sentences say, and of a time in the arguments that carries none.

    ``notice`` and ``closed_notice`` are :class:`~cogno_anima.tools.idempotency.IdempotentDispatcher`'s:
    the sentence about a repeat, and the one about a store that did not answer. ``scheduled_notice`` is
    :data:`ScheduledNotice`, for a repeat of a message that was scheduled. ``notice`` would say that it
    was sent, so a caller that brings one and has a rule with a ``when`` brings the other too. One that
    raises, or returns no text, is replaced by the library's. ``on_unavailable`` is called with the step
    at which the store failed. Build one per turn."""

    def __init__(
        self,
        store: Any,
        *,
        company: str,
        actor: str,
        rules: "Mapping[str, RepeatRule]",
        clock: "Callable[[], datetime]",
        undoes: "Optional[Mapping[str, Iterable[str]]]" = None,
        tz: tzinfo = timezone.utc,
        notice: Optional[Notice] = None,
        scheduled_notice: Optional[ScheduledNotice] = None,
        closed_notice: "Optional[Callable[[str], str]]" = None,
        on_unavailable: "Optional[Callable[[str], None]]" = None,
        refusals: "Optional[Mapping[str, str]]" = None,
    ) -> None:
        if store is None:
            raise RepeatGuardNotBuilt("no_store")
        self._scope = actor_scope(company, actor)
        self._company = company
        if not isinstance(rules, Mapping) or not rules:
            raise RepeatGuardNotBuilt("no_rules")
        for tool, rule in rules.items():
            if not _name(tool) or not isinstance(rule, RepeatRule):
                raise RepeatGuardNotBuilt("bad_rule", tool if _name(tool) else "")
        self._rules = dict(rules)
        self._undoes = self._undo_table(undoes, self._rules)
        wanted = ["claim", "complete", "release", "peek"]
        wanted += ["set_family", "forget_family"] if self._undoes else []
        if not all(callable(getattr(store, method, None)) for method in wanted):
            raise RepeatGuardNotBuilt("store_incomplete")
        if not callable(clock):
            raise RepeatGuardNotBuilt("bad_clock")
        if not isinstance(tz, tzinfo):
            raise RepeatGuardNotBuilt("bad_zone")
        for sentence in (notice, scheduled_notice, closed_notice, on_unavailable):
            if sentence is not None and not callable(sentence):
                raise RepeatGuardNotBuilt("bad_notice")
        if notice is not None and scheduled_notice is None:
            for tool, rule in self._rules.items():
                if rule.when:
                    raise RepeatGuardNotBuilt("bad_notice", tool)
        self._raw_store = store
        self._store = _ReadStore(store, tz)
        self._clock = clock
        self._tz = tz
        self._notice = notice
        self._scheduled_notice = scheduled_notice
        self._closed_notice = closed_notice
        self._on_unavailable = on_unavailable
        self._refusals = {**REPEAT_REFUSALS, **dict(refusals or {})}

    @staticmethod
    def _undo_table(undoes: Any, rules: "Mapping[str, RepeatRule]") -> "dict[str, tuple[str, ...]]":
        if undoes is None:
            return {}
        if not isinstance(undoes, Mapping):
            raise RepeatGuardNotBuilt("bad_undo")
        # What went out at once cannot be undone, and only a rule with a ``when`` has scheduled calls.
        never = {tool if rule.when else scheduled(tool) for tool, rule in rules.items()}
        table: "dict[str, tuple[str, ...]]" = {}
        for tool, writes in undoes.items():
            names = _names_of(writes)
            # A tool that reverses ITSELF would erase the row it has just written.
            if not _name(tool) or not names or {tool, scheduled(tool)} & set(names) or never & set(names):
                raise RepeatGuardNotBuilt("bad_undo", tool if _name(tool) else "")
            table[tool] = names
        return table

    # ── what both doors share ─────────────────────────────────────────────────────────────
    def now(self) -> datetime:
        return _instant(self._clock())

    def errand(self, tool: str, arguments: Any) -> "tuple[Optional[dict[str, Any]], str]":
        """The arguments that name this call, or ``None`` with the reason nobody can name it. Two calls
        that say the same have the same ones (see the module docstring)."""
        rule = self._rules[tool]
        if not isinstance(arguments, Mapping) or canonical_arguments(arguments) is None:
            return None, UNREADABLE_ARGUMENTS
        said = {k: visible(v) for k, v in arguments.items() if v is not None}
        if rule.errand == EVERY_ARGUMENT:
            errand = _as_it_says(said, self._tz)
        else:
            # A blank one that nobody declared is refused as any other: it is a name nobody knows.
            if set(said) - set(rule.errand) - set(rule.aside):
                return None, UNDECLARED_ARGUMENT
            errand = _as_it_says({k: v for k, v in said.items() if k in rule.errand}, self._tz)
            if not errand:
                return None, NO_ERRAND
        try:
            idempotency_key(self._scope, tool, errand)
        except Exception:      # noqa: BLE001 — a text that cannot be encoded names no call
            return None, UNREADABLE_ARGUMENTS
        return errand, ""

    def key(self, tool: str, errand: "Mapping[str, Any]") -> str:
        """The store's key of a call, from the ``errand`` :meth:`errand` returned."""
        return idempotency_key(self._scope, tool, errand)

    def how(self, tool: str, errand: "Mapping[str, Any]") -> "tuple[str, Optional[datetime]]":
        """Does the call of this ``errand`` leave at once (:data:`SENT`), or is it :data:`SCHEDULED`, and
        for when? ``("", None)`` for a tool whose rule names no ``when``. A time nobody can read is still
        one: the call schedules, and its instant is ``None``."""
        name = self._rules[tool].when
        said = errand.get(name) if name else None
        if not str(said or "").strip():
            return (SENT if name else ""), None
        moment = _on_the_clock(said, self._tz) if isinstance(said, str) else None
        return SCHEDULED, moment.replace(tzinfo=self._tz) if moment is not None else None

    def family(self, tool: str, errand: "Mapping[str, Any]") -> str:
        """The label of the row of this call: the tool's, or the one of its scheduled calls."""
        return family_key(self._company, scheduled(tool) if self.how(tool, errand)[0] == SCHEDULED else tool)

    def sentence(self, tool: str, state: str, at: datetime, errand: "Mapping[str, Any]") -> str:
        """The caller's notice about a repeat of this ``errand``, or the library's when that one gives no
        text. A message that was scheduled has its own, and one that left no outcome does not: nobody
        knows that it was."""
        how, when = self.how(tool, errand)
        if how == SCHEDULED and state == DONE:
            return self._text(self._scheduled_notice, partial(default_scheduled_notice, waits=self._waits(when)),
                              tool, at, when)
        return self._text(self._notice, default_notice, tool, state, at)

    def _waits(self, when: Optional[datetime]) -> bool:
        """Is the hour of a scheduled message still to come? An hour or a clock that nobody can read does not
        say so, and the repeat is refused all the same."""
        try:
            return when is not None and when.timestamp() > self.now().timestamp()
        except Exception:      # noqa: BLE001 — a sentence never decides a write
            return False

    def closed_sentence(self, tool: str) -> str:
        """The same, about a store that gave no answer."""
        return self._text(self._closed_notice, default_closed_notice, tool)

    @staticmethod
    def _text(said: Any, otherwise: "Callable[..., str]", *about: Any) -> str:
        if said is not None:
            try:
                text = said(*about)
                if isinstance(text, str) and text.strip():
                    return text
            except Exception as exc:      # noqa: BLE001 — a sentence never decides a write
                log.warning("event=repeat_notice_failed error=%s", type(exc).__name__)
        return otherwise(*about)

    # ── the two doors ─────────────────────────────────────────────────────────────────────
    def over(self, inner: Any) -> "RepeatGuardDispatcher":
        """``inner`` with every guarded tool behind the claim. It goes above the gates that may refuse
        a call and below the recorders."""
        return RepeatGuardDispatcher(inner, self)

    async def delivered(self, held: "Optional[Iterable[Any]]") -> DeliveredCheck:
        """Did these held calls already go out? Asked with the keys the dispatcher will use, before
        any of them is proposed.

        ``held`` are the calls as the turn holds them, or as rows with ``tool`` and ``arguments``.
        ``None`` is not "nothing held": a carrier that is not there is :data:`UNREADABLE`. It never
        raises for a store, a clock or a call that cannot be read. A cancelled task stays cancelled."""
        try:
            if held is None:
                raise _Unreadable("no_calls")
            rows = [_row_of(row) for _, row in zip(range(MAX_HELD_CALLS + 1), held)]
            if len(rows) > MAX_HELD_CALLS:
                raise _Unreadable("call_limit")
        except _Unreadable as why:
            return self._unreadable(str(why), ())
        except Exception:      # noqa: BLE001 — a carrier that cannot be walked holds no known call
            return self._unreadable("unreadable_call", ())
        checks: "list[CallCheck]" = []
        errands: "list[Mapping[str, Any]]" = []
        reason = ""
        for tool, arguments in rows:
            check, why_not, errand = await self._check(tool, arguments)
            checks.append(check)
            errands.append(errand)
            reason = reason or why_not
        if reason:
            return self._unreadable(reason, checks)
        twins = [c for c in checks if c.state in (DELIVERED, UNKNOWN)]
        if not twins:
            return DeliveredCheck(NEW, calls=tuple(checks))
        if len(twins) < len(checks):
            return DeliveredCheck(PARTLY, calls=tuple(checks))
        # One that MAY have gone out is said before those that did: it is the one to look into.
        place = max((i for i, c in enumerate(checks) if c.state == UNKNOWN), default=len(checks) - 1)
        told = checks[place]
        state = PENDING if told.state == UNKNOWN else DONE
        assert told.at is not None
        return DeliveredCheck(told.state, calls=tuple(checks),
                              sentence=self.sentence(told.tool, state, told.at, errands[place]))

    async def _check(self, tool: str, arguments: Any) -> "tuple[CallCheck, str, Mapping[str, Any]]":
        """What the store says of one call, why it could not be asked, and the errand it was asked about."""
        if not tool:
            return CallCheck("", UNREADABLE), "unreadable_call", {}
        if tool not in self._rules:
            return CallCheck(tool, UNGUARDED), "", {}
        errand, why = self.errand(tool, arguments)
        if errand is None:
            return CallCheck(tool, UNREADABLE), why, {}
        try:
            now = self.now()
        except Exception:      # noqa: BLE001 — without an instant no row can be read
            return CallCheck(tool, UNREADABLE), "clock", errand
        try:
            answer = await self._raw_store.peek(self.key(tool, errand), now=now)
            if answer is None:
                return CallCheck(tool, NEW), "", errand
            claim = self._store.read(answer, now)
            state = {DONE: DELIVERED, PENDING: UNKNOWN}[claim.state]
        except Exception as exc:      # noqa: BLE001 — a failed read is never "not sent"
            log.warning("event=repeat_lookup_failed tool=%s error=%s — the held call is not proposed",
                        tool, type(exc).__name__)
            return CallCheck(tool, UNREADABLE), "store", errand
        how, when = self.how(tool, errand) if state == DELIVERED else ("", None)
        return CallCheck(tool, state, claim.at, how, when), "", errand

    def _unreadable(self, reason: str, checks: "Iterable[CallCheck]") -> DeliveredCheck:
        calls = tuple(checks)
        log.info("event=repeat_check_unreadable reason=%s", reason)
        tool = next((c.tool for c in calls if c.state == UNREADABLE), "")
        return DeliveredCheck(UNREADABLE, reason=reason, calls=calls,
                              sentence=self.closed_sentence(tool))


async def _bookkeeping(name: str, reason: str, write: Any, *values: str) -> bool:
    """Write to the families, and say whether it was written. It never raises for the store: the call has
    run, and what is written about it undoes nothing."""
    try:
        await write(*values)
        return True
    except Exception as exc:      # noqa: BLE001 — see above
        log.warning("event=repeat_family_failed tool=%s reason=%s error=%s", name, reason, type(exc).__name__)
        return False


async def forget_scheduled(store: Any, *, company: str, tools: "Iterable[str]") -> bool:
    """A scheduled message was cancelled from outside a conversation, where no dispatcher of this module
    sees it: forget what its cancellation forgets inside one, the scheduled calls of ``tools`` in
    ``company``. Without it, whoever asks for that message again hears that it is scheduled, and nothing is.

    Call it after the cancellation. ``True`` when every one was forgotten. A store that does not answer is
    logged, and the answer is ``False``: the message is cancelled all the same. What can never forget
    anything (no store, one without ``forget_family``, a blank company, a bare name for ``tools``) raises
    :class:`RepeatGuardNotBuilt`."""
    if store is None:
        raise RepeatGuardNotBuilt("no_store")
    if not callable(getattr(store, "forget_family", None)):
        raise RepeatGuardNotBuilt("store_incomplete")
    if not _identifier(company):
        raise RepeatGuardNotBuilt("bad_company")
    names = _names_of(tools)
    if not names:
        raise RepeatGuardNotBuilt("bad_undo")
    done = [await _bookkeeping(tool, "forget", store.forget_family, family_key(company, scheduled(tool)))
            for tool in names]
    return all(done)


class RepeatGuardDispatcher:
    """:meth:`RepeatGuard.over`: a guarded call is claimed, run and marked, and an undo forgets.

    The claim, the run and the mark are
    :class:`~cogno_anima.tools.idempotency.IdempotentDispatcher`'s, whose result is returned as it
    is. The family bookkeeping never raises: at worst a missed label leaves an "already done" about
    something that was cancelled. It changes no surface and claims no policy the source does not have
    (:func:`~cogno_anima.tools.binding.bind_delegated`)."""

    def __init__(self, inner: Any, guard: RepeatGuard) -> None:
        self._inner = inner
        self._guard = guard
        #: Per turn: twins not run, store failures, calls refused because nobody could name them.
        self.repeats_withheld = 0
        self.store_unavailable = 0
        self.unnamed_refused = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        guard = self._guard
        rule = guard._rules.get(name)
        if rule is None:
            result = await self._inner.execute(name, arguments)
        else:
            # Named before anything below may write into ``arguments``.
            errand, why = guard.errand(name, arguments)
            if errand is None:
                self.unnamed_refused += 1
                log.info("event=repeat_guard_refused tool=%s reason=%s", name, why)
                return ToolResult(output="", ok=False, side_effect=False, error=guard._refusals[why])
            this_one: "dict[str, Any]" = errand
            label = (name, guard.key(name, errand), guard.family(name, errand))
            once = IdempotentDispatcher(
                _ThisCall(self._inner, arguments), guard._store, scope=guard._scope,
                rules={name: IdempotencyRule(rule.window_s, fail_closed=True)},
                clock=guard.now, tz=guard._tz,
                notice=lambda tool, state, at: guard.sentence(tool, state, at, this_one),
                closed_notice=guard.closed_sentence, on_unavailable=guard._on_unavailable)
            try:
                result = await once.execute(name, errand)
            except BaseException:
                # The outcome is unknown and the claim stays. Labelled, so a later undo finds it.
                await self._label(*label)
                raise
            finally:
                self.repeats_withheld += once.repeats_withheld
                self.store_unavailable += once.store_unavailable
        if call_committed(result):
            if rule is not None:
                await self._label(*label)
            for undone in guard._undoes.get(name, ()):
                await _bookkeeping(name, "forget", guard._raw_store.forget_family,
                                   family_key(guard._company, undone))
        return result

    async def _label(self, name: str, key: str, family: str) -> None:
        write = getattr(self._guard._raw_store, "set_family", None)
        if callable(write):      # a store without families is only accepted when nothing undoes
            await _bookkeeping(name, "label", write, key, family)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


class WritesRefusedDispatcher:
    """Every write of ``inner`` refused, for a host that has to go on without a guard.

    A tool runs only when the source answers ``is_mutating(name)`` with ``False``. A source that has
    no policy, raises or answers anything else runs nothing. The surface is unchanged, so the executor
    reads why instead of not finding the tool.

    ``allow`` names the tools that run all the same, by their exact name: the way out to a human being,
    which a turn that can do nothing else needs most. Nothing keeps such a call from running twice, so
    name only what does no harm repeated. The default allows none."""

    def __init__(self, inner: Any, *, allow: "Iterable[str]" = (), refusal: str = WRITES_REFUSED) -> None:
        self._inner = inner
        self._allow = _names(allow)
        self._refusal = refusal
        #: How many calls this instance refused.
        self.refused = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        asked = getattr(self._inner, "is_mutating", None)
        if name in self._allow or (asked is not None and _answers(asked, name, False)):
            return await self._inner.execute(name, arguments)
        self.refused += 1
        # The executor writes the name and no catalog was asked for it, so it is not in the line.
        log.info("event=write_refused_unguarded")
        return ToolResult(output="", ok=False, side_effect=False, error=self._refusal)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


def expiry_sweeper(store: Any) -> "Callable[[float], Awaitable[int]]":
    """``sweep(now_s) -> rows erased``, for the host's periodic job. ``now_s`` is in epoch seconds.
    A store that cannot sweep raises :class:`RepeatGuardNotBuilt` here and not in the job."""
    if not callable(getattr(store, "sweep_expired", None)):
        raise RepeatGuardNotBuilt("store_incomplete")

    async def sweep(now_s: float) -> int:
        return int(await store.sweep_expired(now=datetime.fromtimestamp(now_s, timezone.utc)))

    return sweep
