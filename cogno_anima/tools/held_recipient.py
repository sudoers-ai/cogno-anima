"""
cogno_anima.tools.held_recipient — a held message goes to exactly one person, or it is not proposed.

The executor writes the recipient of a message as a NAME, often one it translated, completed or
copied from somewhere. A yes to a proposal with the wrong name on it cannot be taken back. So the
name is resolved BEFORE the proposal is written, against the people the sender may write to, and
:func:`resolve_recipient` has one answer that lets it go on (:data:`ONE`) and seven that do not. None
of the seven is a guess.

**The company comes first.** Every entry of the directory carries its company, and only the sender's
own is searched. Somebody of another company is :data:`OTHER_COMPANY`: a fact for the caller's log
and its counters. No name of theirs is in the answer, and what the sender is told is what they would
be told about a name that does not exist.

**The sender is not a recipient.** They are taken out of the search by id, and a name that is theirs
and nobody else's is :data:`SELF`.

**How near two names have to be is not decided here.** ``search_name`` is the caller's rule, called as
``search_name(query, [(id, label), …], said=...)`` where ``said`` is what the person typed. Its answer
is read by attribute: ``.outcome`` (``"sure"``, ``"ask"`` or ``"none"``), ``.chosen`` and ``.options``,
each entry with an ``.id`` and a ``.score``; a score of 1 says that every word looked for is in that
name. With ``search_name=None`` only an equal name counts and nothing is suggested. A rule that raises,
or that answers with an id it was not given, answered nothing, and that is :data:`UNREADABLE`: never
the next best name.

**Two people registered under one name** cannot be told apart by it, whatever the rule says, so they
are :data:`SEVERAL`. The argument of the call is a name, and the send would have to choose. One name is
what a person SEES as one: a character no screen shows makes no second name
(:mod:`cogno_anima.security.visible_text`).

:func:`align_held_recipients` does it for the calls a turn holds, and writes the REGISTERED name into
the argument, so that the name in the proposal is the one the send finds.
:func:`split_unresolved` separates the calls that can be proposed, with their records, from those to
ask about.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.call_facts import CallFacts
from cogno_anima.tools.confirmed_calls import _row_of

log = logging.getLogger(__name__)

__all__ = [
    "MAX_NAME_CHARS",
    "MAX_OPTIONS",
    "MAX_PEOPLE",
    "NOBODY",
    "ONE",
    "OTHER_COMPANY",
    "RECIPIENT_OUTCOMES",
    "SELF",
    "SEVERAL",
    "TOO_MANY",
    "UNREADABLE",
    "DeclaredMessage",
    "HeldRecipient",
    "Person",
    "Recipient",
    "SearchName",
    "SplitHeld",
    "align_held_recipients",
    "declared_message",
    "resolve_recipient",
    "split_unresolved",
]

#: Exactly one person: the only outcome a proposal may go on.
ONE = "one"
#: The name fits several people, and ``options`` says who.
SEVERAL = "several"
#: It fits more than a question can list. No name is given: a part of the directory is no question.
TOO_MANY = "too_many"
#: Nobody has that name. ``near`` may hold what the caller's rule would ask about.
NOBODY = "nobody"
#: It names the sender.
SELF = "self"
#: It names somebody of another company, and nobody of the sender's.
OTHER_COMPANY = "other_company"
#: The directory, the name or the rule's answer could not be read. ``reason`` says which.
UNREADABLE = "unreadable"

RECIPIENT_OUTCOMES = frozenset({ONE, SEVERAL, TOO_MANY, NOBODY, SELF, OTHER_COMPANY, UNREADABLE})

#: The outcomes a question to the sender can settle, apart from the calls that did resolve.
_TO_ASK = frozenset({SEVERAL, TOO_MANY, NOBODY, OTHER_COMPANY})

#: How many names a question may list.
MAX_OPTIONS = 4
#: The longest name looked for, and the largest directory read. Past either the answer is
#: :data:`UNREADABLE`: a directory cut short may hide the second person of the same name.
MAX_NAME_CHARS = 200
MAX_PEOPLE = 20_000

SearchName = Callable[..., Any]


class Person(NamedTuple):
    """One entry of the directory. Somebody with two names is listed once under each, the registered
    one first."""

    id: str
    label: str
    company: str


@dataclass(frozen=True)
class Recipient:
    """Who a name is. ``person`` is set for :data:`ONE` alone, ``options`` for :data:`SEVERAL`,
    ``near`` for :data:`NOBODY`, ``reason`` for :data:`UNREADABLE` (``no_directory``,
    ``bad_directory``, ``bad_name``, ``rule_failed``, ``catalog`` or ``bad_call``).

    Whether the sender may be shown a name of ``options`` or ``near`` is the caller's to decide. The
    names are not in the ``repr``."""

    outcome: str
    person: Optional[Person] = field(default=None, repr=False)
    options: "tuple[Person, ...]" = field(default=(), repr=False)
    near: "tuple[Person, ...]" = field(default=(), repr=False)
    reason: str = ""


class _NoAnswer(Exception):
    """The caller's rule gave nothing that can be read as an answer."""


def _written(label: str) -> str:
    """A label as two registrations of the same name would share it: as a person sees it, whatever its
    case, its blanks and the way its accents are composed."""
    return " ".join(unicodedata.normalize("NFC", visible_text(label)).casefold().split())


class _Found(NamedTuple):
    one: Optional[Person] = None
    whole: bool = False                      # every word looked for is in that name
    several: "tuple[Person, ...]" = ()
    near: "tuple[Person, ...]" = ()


def _fits_whole(option: Any) -> bool:
    score = getattr(option, "score", None)
    return isinstance(score, (int, float)) and not isinstance(score, bool) and score >= 1


def _search(name: str, people: "Sequence[Person]", rule: Optional[SearchName], said: str) -> _Found:
    """Who among ``people`` the name is, by the caller's rule or by an equal name."""
    if not people:
        return _Found()
    listed: "dict[str, Person]" = {}
    for person in people:
        listed.setdefault(person.id, person)
    if rule is None:
        same = {p.id: listed[p.id] for p in people if p.label.strip() == name}
        if len(same) > 1:
            return _Found(several=tuple(same.values()))
        return _Found(one=next(iter(same.values())), whole=True) if same else _Found()
    try:
        answer = rule(name, [(p.id, p.label) for p in people], said=said)
        outcome = answer.outcome
        if outcome == "none":
            offered: "list[Any]" = list(getattr(answer, "options", None) or ())
        elif outcome == "ask":
            offered = list(answer.options)
        elif outcome == "sure":
            return _Found(one=listed[answer.chosen.id], whole=_fits_whole(answer.chosen))
        else:
            raise _NoAnswer
        options = {o.id: (listed[o.id], _fits_whole(o)) for o in offered}
    except Exception as exc:      # noqa: BLE001 — a rule that broke did not say who it is
        log.warning("event=recipient_rule_failed error=%s — nobody is written to on a rule that gave "
                    "no answer", type(exc).__name__)
        raise _NoAnswer from None
    whole = tuple(p for p, fits in options.values() if fits)
    if outcome == "ask" and len(whole) > 1:
        return _Found(several=whole)
    return _Found(near=tuple(p for p, _fits in options.values()))


def _directory(people: Any) -> "Optional[list[Person]]":
    """The directory's entries, or ``None`` when one of them cannot be read. An entry with a blank
    label is left out: no name can reach it."""
    out: "list[Person]" = []
    try:
        for entry in people:
            person = Person(*entry)
            if not all(isinstance(part, str) for part in person) or not person.id.strip():
                return None
            if len(out) >= MAX_PEOPLE:
                return None
            if person.label.strip():
                out.append(person)
    except Exception:      # noqa: BLE001 — a directory that breaks half-way is not a shorter one
        return None
    return out


def resolve_recipient(
    name: Any,
    *,
    people: "Optional[Iterable[Any]]",
    sender: Person,
    search_name: Optional[SearchName] = None,
    said: str = "",
) -> Recipient:
    """Who ``name`` is among ``people``, for a message of ``sender``.

    ``people`` are :class:`Person` entries, or triples in that order: whom the sender may write to.
    ``None`` is a directory that could not be read, and it is not an empty one. ``sender`` is the entry
    of the person the turn belongs to, and their company is the only one searched. Both have no
    default. ``said`` is handed to the rule and read nowhere else."""
    sender = Person(*sender)
    if not all(isinstance(part, str) for part in sender) or not (sender.id.strip()
                                                                and sender.company.strip()):
        raise ValueError("the sender has to be a Person with an id and a company")
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME_CHARS:
        return Recipient(UNREADABLE, reason="bad_name")
    wanted = name.strip()
    try:
        own = _search(wanted, [sender] if sender.label.strip() else [], search_name, said).one
        if people is None:
            return Recipient(SELF) if own else Recipient(UNREADABLE, reason="no_directory")
        entries = _directory(people)
        if entries is None:
            return Recipient(UNREADABLE, reason="bad_directory")
        others = [p for p in entries if p.id != sender.id]
        here = [p for p in others if p.company == sender.company]
        found = _search(wanted, here, search_name, said)
        # The name is the sender's too. Another person keeps it only when the whole of it is theirs.
        if own and not found.several and not (found.one and found.whole):
            return Recipient(SELF)
        if found.one:
            namesakes = {p.id: p for p in here if _written(p.label) == _written(found.one.label)}
            if len(namesakes) == 1:
                return Recipient(ONE, person=found.one)
            return _several(tuple(namesakes.values()))
        if found.several:
            return _several(found.several)
        elsewhere = _search(wanted, [p for p in others if p.company != sender.company],
                            search_name, said)
        if elsewhere.one or elsewhere.several:
            return Recipient(OTHER_COMPANY)
        return Recipient(NOBODY, near=found.near if len(found.near) <= MAX_OPTIONS else ())
    except _NoAnswer:
        return Recipient(UNREADABLE, reason="rule_failed")


def _several(people: "tuple[Person, ...]") -> Recipient:
    if len(people) > MAX_OPTIONS:
        return Recipient(TOO_MANY)
    return Recipient(SEVERAL, options=tuple(sorted(people, key=lambda p: (p.label, p.id))))


# ── what the catalog says about a tool, read once and strictly ───────────────────────────────
@dataclass(frozen=True)
class DeclaredMessage:
    """The arguments of one tool that a held message is checked by, as the host's
    :class:`~cogno_anima.tools.call_facts.CallFacts` name them, ``""`` for none.

    ``third_party`` is ``False`` only when the catalog says ``False``. ``readable`` is ``False`` when it
    raised or gave something else than a name: the tool then counts as one that writes to somebody, and
    no call of it is proposed or sent."""

    tool: str
    third_party: bool
    text: str = ""
    recipient: str = ""
    when: str = ""
    composed: str = ""
    readable: bool = True


def declared_message(facts: CallFacts, tool: str) -> DeclaredMessage:
    """What ``facts`` declares about ``tool``, or an unreadable third-party message."""
    try:
        third_party = facts.third_party(tool)
        names = [facts.delivered_text(tool), facts.recipient_name(tool), facts.schedule_when(tool),
                 facts.composed_when(tool)]
        if not isinstance(third_party, bool) or not all(isinstance(n, str) for n in names):
            raise TypeError("a catalog answers with a boolean and with names")
        text, recipient, when, composed = names
        return DeclaredMessage(tool, third_party, text, recipient, when, composed)
    except Exception as exc:      # noqa: BLE001 — a catalog that cannot answer declares nothing safe
        log.warning("event=call_facts_unreadable error=%s", type(exc).__name__)
    return DeclaredMessage(tool, True, readable=False)


# ── the held calls of a turn ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class HeldRecipient:
    """The recipient of one held call: ``index`` is its place among the held calls, ``name`` what the
    executor wrote."""

    index: int
    tool: str
    recipient: Recipient
    name: str = field(default="", repr=False)


def align_held_recipients(
    held: "Sequence[Any]",
    *,
    facts: CallFacts,
    people: "Optional[Iterable[Any]]",
    sender: Person,
    search_name: Optional[SearchName] = None,
    said: str = "",
    write_label: bool = True,
) -> "list[HeldRecipient]":
    """One record for each held call whose tool declares a recipient's name, in order.

    When the name is one person, the registered label is written into the call's own argument.
    ``write_label=False`` (the literal) leaves the argument as the executor wrote it, and the send may
    then read that name differently from what was checked here. A call that names no recipient where
    its tool declares one has a record too, :data:`UNREADABLE`."""
    directory: "Optional[list[Any]]" = None
    if people is not None:
        try:
            directory = list(islice(people, MAX_PEOPLE + 1))
        except Exception:      # noqa: BLE001 — read as an entry nobody can read, never as no entry
            directory = [None]
    records: "list[HeldRecipient]" = []
    for index, call in enumerate(held or ()):
        tool, arguments = _row_of(call)
        declared = declared_message(facts, tool)
        if not declared.recipient and declared.readable:
            continue
        name = arguments.get(declared.recipient) if isinstance(arguments, Mapping) else None
        if not declared.readable:
            who = Recipient(UNREADABLE, reason="catalog")
        elif not isinstance(arguments, dict):
            who = Recipient(UNREADABLE, reason="bad_call")
        else:
            who = resolve_recipient(name, people=directory, sender=sender, search_name=search_name,
                                    said=said)
            if who.person is not None and write_label is not False:
                arguments[declared.recipient] = who.person.label
        if who.outcome != ONE:
            log.info("event=held_recipient_unresolved outcome=%s", who.outcome)
        records.append(HeldRecipient(index, tool, who, name if isinstance(name, str) else ""))
    return records


class SplitHeld(NamedTuple):
    """``kept`` can be proposed as they are, with ``records`` as THEIR records: the place of each one is
    its place in ``kept``, which is what the check before the proposal reads. ``apart`` are the calls to
    ask about, each with its record as it was."""

    kept: "list[Any]"
    apart: "list[tuple[Any, HeldRecipient]]"
    records: "list[HeldRecipient]"


def split_unresolved(held: "Sequence[Any]", records: Any) -> Optional[SplitHeld]:
    """The held calls to ask about, apart from the rest; or ``None`` when the whole batch has to be
    refused.

    ``None`` is for records that are not the ones of these calls, and for a batch with a call to the
    sender or one that could not be read: neither is a question about a name."""
    calls = list(held or ())
    if not isinstance(records, list) or not all(isinstance(r, HeldRecipient) for r in records):
        return None
    of = {r.index: r for r in records}
    if len(of) != len(records) or not all(
            0 <= r.index < len(calls) and _row_of(calls[r.index])[0] == r.tool for r in records):
        return None
    if any(r.recipient.outcome not in _TO_ASK | {ONE} for r in records):
        return None
    apart = [(call, of[i]) for i, call in enumerate(calls)
             if i in of and of[i].recipient.outcome != ONE]
    places = [i for i in range(len(calls)) if i not in of or of[i].recipient.outcome == ONE]
    return SplitHeld([calls[i] for i in places], apart,
                     [replace(of[i], index=now) for now, i in enumerate(places) if i in of])
