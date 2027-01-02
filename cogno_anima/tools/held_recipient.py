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
and nobody else's is :data:`SELF`. A caller that lists the sender among the people has a name read with them
there too: one that fits the sender as well as somebody else is a question between the two, and nothing is held
for the other one. Whoever leaves the sender out says that the name can only be the other person's.

**How near two names have to be is not decided here.** ``search_name`` is the caller's rule, called as
``search_name(query, [(id, label), …], said=...)`` where ``said`` is what the person typed. (Each of the
names that one text joins is asked about twice: with nothing typed, and as if the person had typed that name
and nothing else.) Its answer is read by attribute: ``.outcome`` (``"sure"``, ``"ask"`` or ``"none"``),
``.chosen`` and ``.options``, each entry with an ``.id`` and a ``.score``; a score of 1 says that every word
looked for is in that name. With ``search_name=None`` only an equal name counts and nothing is suggested. A
rule that raises, or that answers with an id it was not given, answered nothing, and that is
:data:`UNREADABLE`: never the next best name.

**Two people registered under one name** cannot be told apart by it, whatever the rule says, so they
are :data:`SEVERAL`. The argument of the call is a name, and the send would have to choose. One name is
what a person SEES as one: a character no screen shows makes no second name
(:mod:`cogno_anima.security.visible_text`).

**One text that joins two names** ("Wren and Isko") is :data:`JOINED`. Held for one of them, the other
would be dropped and nobody told. What joins is a sign (``&``, ``+``, a comma, a semicolon, a bar, a new
line, a slash) or a word, and the words are the caller's (:class:`JoinedNames`). Two things make two
names ONE all the same: somebody is registered with that very join ("Reed and Sons"), or it is "Surname,
First" of one person and of nobody else. Any other two are a question, on purpose: "Ilka and Maren" and
"Ilka, Maren" are not Ilka Maren, who would receive what nobody asked to send her. So is the name of one
person joined by a word to a name nobody has, or beside one in a list when the person wrote that one
too. What is nobody's after a slash, or a role in a list, is no second name ("Wren Oduya / shed 4").

**The send has the last word.** It reads the name again when the message leaves, after the yes. So the
name about to be written into the call is put to the send's own resolver first (``sends_to``), and never
to a second reading of it here. A name the send would refuse, or give to somebody else, is not held.

**A yes is to the person who was shown, or to nobody.** People are registered, renamed and removed between
a proposal and its yes, and looked for by name once more the name on the proposal can be somebody else's.
So the hold keeps WHO was shown, as a mark of their id (:func:`stamp_recipients`), and the send of a
confirmed message asks for that person (:func:`person_shown`) and for no name: the same id, still called
what the proposal said. A message without a mark goes to nobody, and a hold that was written before there
were marks is one of those.

:func:`align_held_recipients` does all of it for the calls a turn holds, and writes the REGISTERED name
into the argument, so that the name in the proposal is the one the send finds.
:func:`split_unresolved` separates the calls that can be proposed, with their records, from those to
ask about, and :func:`one_call_each` says when the executor can put a joined name right by itself.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.call_facts import CallFacts
from cogno_anima.tools.confirmed_calls import _row_of

log = logging.getLogger(__name__)

__all__ = [
    "JOINED",
    "MAX_JOINED",
    "MAX_NAME_CHARS",
    "MAX_OPTIONS",
    "MAX_PEOPLE",
    "NOBODY",
    "ONE",
    "OTHER_COMPANY",
    "RECIPIENT_OUTCOMES",
    "SELF",
    "SEVERAL",
    "SHOWN_RECIPIENT",
    "TOO_MANY",
    "UNREADABLE",
    "DeclaredMessage",
    "HeldRecipient",
    "JoinedNames",
    "Person",
    "Recipient",
    "SearchName",
    "SplitHeld",
    "align_held_recipients",
    "as_written",
    "declared_message",
    "one_call_each",
    "person_shown",
    "recipient_mark",
    "resolve_recipient",
    "shown_recipients",
    "split_unresolved",
    "stamp_recipients",
]

#: Exactly one person: the only outcome a proposal may go on.
ONE = "one"
#: The name fits several people, and ``options`` says who.
SEVERAL = "several"
#: It is more than one name, joined in one text. ``options`` says whose, when each of them is one person.
JOINED = "joined"
#: It fits more than a question can list. No name is given: a part of the directory is no question.
TOO_MANY = "too_many"
#: Nobody has that name. ``near`` may hold what the caller's rule would ask about.
NOBODY = "nobody"
#: It names the sender.
SELF = "self"
#: It names somebody of another company, and nobody of the sender's.
OTHER_COMPANY = "other_company"
#: The directory, the name, the rule's answer or the send's could not be read. ``reason`` says which.
UNREADABLE = "unreadable"

RECIPIENT_OUTCOMES = frozenset({ONE, SEVERAL, JOINED, TOO_MANY, NOBODY, SELF, OTHER_COMPANY, UNREADABLE})

#: The outcomes a question to the sender can settle, apart from the calls that did resolve.
_TO_ASK = frozenset({SEVERAL, JOINED, TOO_MANY, NOBODY, OTHER_COMPANY})

#: How many names a question may list.
MAX_OPTIONS = 4
#: The longest name looked for, and the largest directory read. Past either the answer is
#: :data:`UNREADABLE`: a directory cut short may hide the second person of the same name.
MAX_NAME_CHARS = 200
MAX_PEOPLE = 20_000
#: How many names one text may join before nobody is looked for: past it the answer is :data:`JOINED`.
MAX_JOINED = 20

SearchName = Callable[..., Any]
SendsTo = Callable[[str], "Recipient"]


class Person(NamedTuple):
    """One entry of the directory. Somebody with two names is listed once under each, the registered
    one first."""

    id: str
    label: str
    company: str


@dataclass(frozen=True)
class Recipient:
    """Who a name is. ``person`` is set for :data:`ONE` alone, ``options`` for :data:`SEVERAL` and
    :data:`JOINED`, ``near`` for :data:`NOBODY`, ``reason`` for :data:`UNREADABLE` (``no_directory``,
    ``bad_directory``, ``bad_name``, ``rule_failed``, ``catalog``, ``bad_call``, ``send_failed`` or
    ``send_disagrees``). ``one_call_each`` is for :data:`JOINED`: the executor may be told to call once
    for each person. When it is false the person is asked. ``everyone`` is for :data:`JOINED` too: whoever one
    of its names may be, also when ``options`` lists nobody. It is for the door, which writes to none of them
    while the question stands, and two answers that differ in it alone are equal.

    Whether the sender may be shown a name of ``options`` or ``near`` is the caller's to decide. The
    names are not in the ``repr``."""

    outcome: str
    person: Optional[Person] = field(default=None, repr=False)
    options: "tuple[Person, ...]" = field(default=(), repr=False)
    near: "tuple[Person, ...]" = field(default=(), repr=False)
    reason: str = ""
    one_call_each: bool = False
    everyone: "tuple[Person, ...]" = field(default=(), repr=False, compare=False)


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


# ── one text, more than one name ─────────────────────────────────────────────────────────────
#: The signs that join two names in any language, and the wide form of each: those that join as a word
#: does, those between the items of a list, and the slash, which may also stand before a room.
_SIGN = r"\s*[&+\uff06\uff0b]\s*"
_LISTED = re.compile(r"\s*[,;|\uff0c\u3001\uff1b\uff5c\n\r\v\f\x85\u2028\u2029]\s*")
_SLASH = r"\s*[/\uff0f]\s*"
_LETTER = re.compile(r"[^\W\d_]")
_WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class JoinedNames:
    """How the caller's languages join two names in one text. The signs are read without it.

    * ``words``: the words that join ("and", "e", "y"), with a blank on each side.
    * ``before``: the words that may stand before a name and are no part of it ("the", "to", "o", "a").
    * ``fold(text)``: the text as two spellings of one name share it, in its case and its accents.
    * ``typed(part, said)``: did the person write ``part`` as the name of somebody? It is asked about a
      name nobody has, beside one that somebody has, in a list: a role or a subject is written there too.
      Only ``False`` says no, and with nothing in ``said`` it is not asked.
    * ``first_name(label)``: what a registered person is called by. Without it the executor is never
      told to call once for each person.
    * ``bare(name)``: the name without what the caller writes after it to tell namesakes apart, such as a
      channel in brackets."""

    words: "tuple[str, ...]"
    before: "tuple[str, ...]"
    fold: "Callable[[str], str]"
    typed: "Callable[[str, str], Any]"
    first_name: "Optional[Callable[[str], str]]" = None
    bare: "Optional[Callable[[str], str]]" = None
    _by_word: "re.Pattern[str]" = field(init=False, repr=False, compare=False)
    _any: "re.Pattern[str]" = field(init=False, repr=False, compare=False)
    _lead: "re.Pattern[str]" = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lists = {"words": self.words, "before": self.before}
        for name, given in lists.items():
            if isinstance(given, str) or not all(isinstance(w, str) and w.strip() for w in given):
                raise TypeError(f"{name} is a collection of words")
            object.__setattr__(self, name, tuple(w.strip() for w in given))
        if not (callable(self.fold) and callable(self.typed)) or not all(
                f is None or callable(f) for f in (self.first_name, self.bare)):
            raise TypeError("fold and typed are functions, and so are first_name and bare when they are given")
        words = "|".join(map(re.escape, self.words))
        by_word = (rf"\s+(?:{words})\s+|" if words else "") + _SIGN
        lead = "|".join(map(re.escape, (*self.before, *self.words)))
        for name, pattern in (("_by_word", by_word), ("_any", f"({by_word}|{_LISTED.pattern}|{_SLASH})"),
                              ("_lead", rf"^(?:(?:{lead})\s+)+" if lead else r"(?!)")):
            object.__setattr__(self, name, re.compile(pattern, re.IGNORECASE))


class _Names(NamedTuple):
    """A written name, read for what it joins. ``parts`` are the names, ``numbers`` the parts that have no
    letter and name nobody, and ``seams`` the last word of a name, how it is joined to the next one, and
    the first word of that."""

    text: str
    parts: "tuple[str, ...]"
    numbers: "frozenset[str]"
    seams: "frozenset[tuple[str, str, str]]"
    by_word: bool
    listed: bool


def _words(text: str, joins: JoinedNames) -> "list[str]":
    return _WORD.findall(joins.fold(visible_text(text)))


def _names_in(name: str, joins: JoinedNames) -> _Names:
    """What ``name`` joins, without the words that stand before a name."""
    text = visible_text(name).strip()
    text = joins._lead.sub("", (joins.bare(text) if joins.bare else text).strip())
    parts: "list[str]" = []
    numbers: "set[str]" = set()
    seams: "set[tuple[str, str, str]]" = set()
    signs = ""                               # between the last name and the next one
    for place, piece in enumerate(joins._any.split(text)):
        if place % 2:                        # what joins comes between the parts
            signs += "/" if re.fullmatch(_SLASH, piece) else "," if _LISTED.fullmatch(piece) else "&"
            continue
        part = joins._lead.sub("", piece.strip())
        if _LETTER.search(part):
            if parts:
                seams.add((_words(parts[-1], joins)[-1], signs, _words(part, joins)[0]))
            parts.append(part)
            signs = ""
        elif part:
            numbers.add(part)
    return _Names(text, tuple(parts), frozenset(numbers), frozenset(seams),
                  bool(seams and joins._by_word.search(text)), bool(seams and _LISTED.search(text)))


def _registered_so(names: _Names, fits: "Sequence[Person]", found: "Sequence[tuple[Person, ...]]",
                   people: "Sequence[Person]", joins: JoinedNames) -> bool:
    """Is it ONE name, because somebody is registered with that very join ("Reed and Sons")?

    The whole of that name is it. A piece of it is not when each part of the piece is also somebody else.
    A text with more in it ("Reed and Sons Ltd") is that name too, unless two of its parts are names by
    themselves, a second name of the directory is whole in it (a "Sons Ltd"; one word is no such name), or
    the name is whole in one part of it, and the rest is something else."""
    def joined_so(label: str) -> bool:
        its = _names_in(label, joins)
        return names.seams <= its.seams and names.numbers <= its.numbers

    text = _words(names.text, joins)
    so = [_words(person.label, joins) for person in fits if joined_so(person.label)]
    if text in so:
        return True
    if any(not Counter(text) - Counter(label) for label in so):
        return not all(any(person not in fits for person in who) for who in found)
    labels = {joins.fold(visible_text(person.label)): _words(person.label, joins) for person in people}
    whole = [label for label in labels.values() if len(set(label)) > 1 and set(label) <= set(text)]
    return len(whole) == 1 and whole[0] in so and sum(map(bool, found)) < 2 and not any(
        set(whole[0]) <= set(_words(part, joins)) for part in names.parts)


def _surname_first(names: _Names, fits: "Sequence[Person]", every_word: bool,
                   found: "Sequence[tuple[Person, ...]]", joins: JoinedNames) -> bool:
    """Is it ONE name written the other way round ("Surname, First")? Every word of it is in that name, for
    the rule and for us, and no part of it is anybody else, or one alone of the people who share the name."""
    if names.by_word or not every_word or any(who and set(who) != set(fits) for who in found):
        return False
    text = set(_words(names.text, joins))
    return all(text <= set(label) and label.index(left) > label.index(right)
               for label in (_words(person.label, joins) for person in fits) for left, _signs, right in names.seams)


def _each_alone(names: _Names, people: "Sequence[Person]",
                rule: Optional[SearchName]) -> "list[list[tuple[Person, ...]]]":
    """Who each name is, in the two ways the rule is asked: with nothing typed, and as if that name were all
    the person typed. It is never told the whole of it: a name they wrote in full would answer for the one
    beside it."""
    return [[(who.one,) if who.one else who.several
             for who in (_search(part, people, rule, part if told else "") for part in names.parts)]
            for told in (False, True)]


def _seen(person: Person) -> Person:
    """``person`` under the name anybody sees: a character that no screen shows is no part of it."""
    return person._replace(label=visible_text(person.label).strip() or person.label)


def _joined(names: _Names, here: "Sequence[Person]", sender: Person, joins: JoinedNames,
            rule: Optional[SearchName], said: str) -> Optional[Recipient]:
    """:data:`JOINED` when ``names`` are the names of more than one person, ``None`` when they are one
    name, or nobody's.

    The sender is somebody too: "me and Wren" names two people. A name is somebody's when either way of
    asking says so. And whether the words are those of ONE name is read here as well as by the rule, which
    may offer the two people that a list names as if each had all of them."""
    if len(names.parts) > MAX_JOINED:
        return Recipient(JOINED)
    # The names are read as they are seen, and so are the people and the sender.
    here, sender = [_seen(person) for person in here], _seen(sender)
    people = [*here, sender] if sender.label.strip() else here
    whole = _search(names.text, people, rule, names.text)
    fits = (whole.one,) if whole.one else whole.several
    every_word = whole.whole or bool(whole.several)
    readings = _each_alone(names, people, rule)
    found = [untold or told for untold, told in zip(*readings)]
    if _registered_so(names, fits, found, people, joins) or _surname_first(names, fits, every_word, found, joins):
        return None
    known = sum(map(bool, found))
    if known < 2 and not (known and (names.by_word or names.listed and any(
            _was_written(part, joins, said) for part, who in zip(names.parts, found) if not who))):
        return None
    # The people are listed when each name is one of them: a list without the others would be read as the
    # whole of it. The executor is told to call for each when no reading is against it, and one of them is
    # what those calls will find, where the sender is nobody.
    each = [who[0] for who in found if len(who) == 1]
    named = tuple(dict.fromkeys(each)) if len(each) == len(found) else ()
    readings += _each_alone(names, here, rule)
    may_be = dict.fromkeys([*fits, *(person for reading in readings for who in reading for person in who)])
    return Recipient(JOINED, options=named if len(named) > 1 else (), everyone=tuple(may_be),
                     one_call_each=all(_by_first_names(names, reading, joins) for reading in readings))


def _was_written(part: str, joins: JoinedNames, said: str) -> bool:
    """Did the person write ``part`` as somebody's name? Yes, when nobody can say that they did not."""
    return not said.strip() or joins.typed(part, said) is not False


def _drops_a_name(names: _Names, found: Person, joins: JoinedNames, said: str) -> bool:
    """Would a message held for ``found`` drop another name of the text? They were found by the whole of it,
    or by what the person typed, when no part of it alone was theirs."""
    if names.by_word and not _names_in(found.label, joins).by_word:
        return True
    theirs = set(_words(found.label, joins))
    return (names.by_word or names.listed) and any(
        not theirs & set(_words(part, joins)) and _was_written(part, joins, said) for part in names.parts)


def _by_first_names(names: _Names, found: "Sequence[tuple[Person, ...]]", joins: JoinedNames) -> bool:
    """Does each name that is somebody's carry their FIRST name, and nobody come twice?

    A surname with a joining word in it, of which only a half is registered, reads as two names. Split
    into two calls, the second half reaches whoever has that surname, and nobody named them. A name
    nobody has is no obstacle beside a joining word: its own call finds nobody. In a list it may be a
    role, and the executor is not told that it is a person."""
    if joins.first_name is None or not (names.by_word or sum(map(bool, found)) > 1):
        return False
    seen: "set[str]" = set()
    for part, who in zip(names.parts, found):
        written = set(_words(part, joins))
        firsts = [set(_words(joins.first_name(person.label), joins)) for person in who]
        if who and not any(first and first <= written for first in firsts):
            return False
        if len(who) == 1:
            if who[0].id in seen:
                return False
            seen.add(who[0].id)
    return True


def _directory(people: Any, *, nameless: bool = False) -> "Optional[list[Person]]":
    """The directory's entries, or ``None`` when one of them cannot be read. An entry with a blank
    label is left out, unless the ``nameless`` are asked for: no name can reach it."""
    out: "list[Person]" = []
    try:
        for entry in people:
            person = Person(*entry)
            if not all(isinstance(part, str) for part in person) or not person.id.strip():
                return None
            if len(out) >= MAX_PEOPLE:
                return None
            if nameless or person.label.strip():
                out.append(person)
    except Exception:      # noqa: BLE001 — a directory that breaks half-way is not a shorter one
        return None
    return out


def resolve_recipient(
    name: Any,
    *,
    people: "Optional[Iterable[Any]]",
    sender: Person,
    joins: JoinedNames,
    search_name: Optional[SearchName] = None,
    said: str = "",
) -> Recipient:
    """Who ``name`` is among ``people``, for a message of ``sender``.

    ``people`` are :class:`Person` entries, or triples in that order: whom the sender may write to.
    ``None`` is a directory that could not be read, and it is not an empty one. With the sender in it, a name is
    somebody's only when it still is with both of them there. ``sender`` is the entry
    of the person the turn belongs to, and their company is the only one searched. ``joins`` is how a
    text joins two names, read before anything else about it. None of the three has a default. ``said``
    is what the person typed: it is handed to the rule and to ``joins.typed``, and read nowhere else.

    A text that joins two names by a word is nobody whose registered name has none, whatever the rule
    finds in ``said``: the executor may have translated both names, and only one of them is there. And no
    text is somebody while it has another name in it that the person wrote."""
    if not isinstance(joins, JoinedNames):
        raise TypeError("joins is a JoinedNames")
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
        listed = [p for p in entries if p.company == sender.company]      # and the sender, when the caller has them there
        names = _names_in(wanted, joins)
        more = _joined(names, here, sender, joins, search_name, said) if len(names.parts) > 1 else None
        if more is not None:
            return more
        found = _search(wanted, here, search_name, said)
        if found.one and _drops_a_name(names, found.one, joins, said):
            # Not to be split: each half would find the same person.
            return Recipient(JOINED, everyone=(found.one,))
        # The name is the sender's too. Another person keeps it only when the whole of it is theirs.
        if own and not found.several and not (found.one and found.whole):
            return Recipient(SELF)
        if found.one and len(listed) > len(here):
            both = _search(wanted, listed, search_name, said)
            if both.one is None or both.one.id != found.one.id:
                return _with_the_sender(both, found.one, sender)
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
    except Exception as exc:      # noqa: BLE001 — a name nobody could read for a join is nobody's
        log.warning("event=recipient_join_failed error=%s — nobody is written to on a name that could "
                    "not be read", type(exc).__name__)
        return Recipient(UNREADABLE, reason="rule_failed")


def _with_the_sender(both: _Found, other: Person, sender: Person) -> Recipient:
    """The answer to a name that is ``other``'s alone while the sender is out of the list, and is not when they
    are in it."""
    if both.several:
        return _several(both.several)
    if both.one is None:
        near = tuple(p for p in both.near if p.id != sender.id)
        return Recipient(NOBODY, near=near if len(near) <= MAX_OPTIONS else ())
    return Recipient(SELF) if both.one.id == sender.id else _several((both.one, other))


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


def _as_the_send_reads(who: Recipient, name: str, sender: Person, sends_to: SendsTo) -> Recipient:
    """``who``, when the send reads ``name`` as the same person. Otherwise what the send says of it."""
    try:
        sent = sends_to(name)
        if not isinstance(sent, Recipient) or sent.outcome not in RECIPIENT_OUTCOMES:
            raise TypeError("the send answers with a Recipient")
        if sent.outcome != ONE:
            return sent
        picked, meant = Person(*(sent.person or ())), Person(*(who.person or ()))
    except Exception as exc:      # noqa: BLE001 — nobody knows whom the send would pick
        log.warning("event=recipient_send_unread error=%s — nothing is held for a name the send did not "
                    "answer about", type(exc).__name__)
        return Recipient(UNREADABLE, reason="send_failed")
    if picked.id == sender.id:
        return Recipient(SELF)
    if picked.id != meant.id:
        log.warning("event=recipient_send_disagrees — the send would pick somebody else, and nothing is "
                    "held")
        return Recipient(UNREADABLE, reason="send_disagrees")
    return who


def align_held_recipients(
    held: "Sequence[Any]",
    *,
    facts: CallFacts,
    people: "Optional[Iterable[Any]]",
    sender: Person,
    joins: JoinedNames,
    sends_to: SendsTo,
    search_name: Optional[SearchName] = None,
    said: str = "",
    write_label: bool = True,
) -> "list[HeldRecipient]":
    """One record for each held call whose tool declares a recipient's name, in order.

    When the name is one person, the registered label is written into the call's own argument.
    ``write_label=False`` (the literal) leaves the argument as the executor wrote it.

    ``sends_to(name)`` is the send's OWN resolver, asked about the name the call is going to carry, for a
    name that is one person here: whom would the send pick? It answers with a :class:`Recipient` whose
    ``person`` is the entry of ``people``, by its id. The sender is :data:`SELF`, somebody else is
    ``send_disagrees``, and any other outcome takes the place of ours. The argument is then left as the
    executor wrote it. It has no default: without it a yes is spent on a name the send refuses.

    A call that names no recipient where its tool declares one has a record too, :data:`UNREADABLE`. A
    tool that may write to several people at once declares no recipient's name in the catalog."""
    if not callable(sends_to):
        raise TypeError("sends_to is the send's resolver")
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
            who = resolve_recipient(name, people=directory, sender=sender, joins=joins,
                                    search_name=search_name, said=said)
            if who.person is not None and isinstance(name, str):
                sent = name if write_label is False else who.person.label
                who = _as_the_send_reads(who, sent, Person(*sender), sends_to)
                if who.outcome == ONE:
                    arguments[declared.recipient] = sent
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


def one_call_each(held: "Sequence[Any]", records: Any) -> bool:
    """May the executor be told to call again, once for each person? The other answer to a name that is
    several is to ask the sender.

    Only when every joined name of the batch can be split, no name of it is a tie, and no call of it can
    be proposed as it is: another pass could lose that one, so the question goes apart from it
    (:func:`split_unresolved`). Which pass this is, the caller knows. To an executor that was told and
    joined the names again there is nothing more to say, and the person is asked."""
    split = split_unresolved(held, records)
    if split is None or split.kept:
        return False
    outcomes = [record.recipient for _call, record in split.apart]
    joined = [who for who in outcomes if who.outcome == JOINED]
    return bool(joined) and all(who.one_call_each is True for who in joined) and not any(
        who.outcome == SEVERAL for who in outcomes)


# ── who was shown, and the yes ───────────────────────────────────────────────────────────────
#: The key of a hold row that says who its proposal showed, beside the arguments:
#: ``{"id": <the mark>, "written": <the name as it was written>}``.
SHOWN_RECIPIENT = "shown_recipient"

_MARK = re.compile(r"[0-9a-f]{16}")


def recipient_mark(person_id: Any) -> str:
    """What stands for a person in the state of a hold: the first 16 hex digits of the SHA-256 of their id,
    or ``""`` for an id that is blank or no text.

    It is NOT a secret. Whoever has a list of ids has their marks, and an id that is a phone number is found
    again from its mark by trying them all. So it stays in the state, and is written in no log line and in no
    prompt."""
    if not isinstance(person_id, str) or not person_id.strip():
        return ""
    return hashlib.sha256(person_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _named(row: Any, facts: CallFacts) -> "tuple[DeclaredMessage, str]":
    """What the tool of a row declares, and the name in the argument of its recipient, ``""`` for none."""
    tool, arguments = _row_of(row)
    declared = declared_message(facts, tool)
    name = arguments.get(declared.recipient) if declared.recipient and isinstance(arguments, Mapping) else None
    return declared, name.strip() if isinstance(name, str) else ""


def _shown_in(row: Any) -> "Mapping[str, Any]":
    """What a row says of who was shown, and nothing when it says nothing that can be read."""
    stamp = row.get(SHOWN_RECIPIENT) if isinstance(row, Mapping) else None
    return stamp if isinstance(stamp, Mapping) else {}


def stamp_recipients(rows: "Optional[Iterable[Any]]", shown: "Optional[Iterable[Any]]", *,
                     facts: CallFacts) -> "list[Any]":
    """The rows of a hold, where each message that is one of ``shown`` says who the proposal showed, under
    :data:`SHOWN_RECIPIENT`. It adds that key and changes nothing else.

    ``shown`` are ``(tool, the name in the argument, the person's id, the name as it was written)``, one for
    each message that was proposed, in their order. The name that was written is in the row when it is
    another one than the name in the argument.

    One name of one tool that is two people, or somebody with no id, marks nobody: which row is whose
    cannot be told. Neither can it when more rows without the key have the name than were shown: one of them
    is a message of an earlier turn, which may have been to somebody else. A row that has the key keeps it,
    from the turn that showed it."""
    people: "dict[tuple[str, str], list[dict[str, str]]]" = {}
    for tool, name, person_id, written in shown or ():
        if isinstance(name, str) and name.strip():
            stamp = {"id": recipient_mark(person_id)}
            if isinstance(written, str) and written.strip() not in ("", name.strip()):
                stamp["written"] = written
            people.setdefault((tool, name.strip()), []).append(stamp)
    out = list(rows or ())
    waiting: "dict[tuple[str, str], list[int]]" = {}      # the rows with no key, by tool and name
    for at, row in enumerate(out if people else ()):
        if isinstance(row, Mapping) and SHOWN_RECIPIENT not in row:
            declared, name = _named(row, facts)
            waiting.setdefault((declared.tool, name), []).append(at)
    for who, stamps in people.items():
        places = waiting.get(who, ())
        if len({stamp["id"] for stamp in stamps}) == 1 and stamps[0]["id"] and len(places) <= len(stamps):
            for at, stamp in zip(places, stamps):
                out[at] = {**out[at], SHOWN_RECIPIENT: stamp}
    return out


def shown_recipients(confirmed_calls: "Optional[Iterable[Any]]", *, tool: str, facts: CallFacts) -> "dict[str, str]":
    """Who the messages of a yes that ``tool`` sends were shown to be for: ``{the name in the argument: the
    mark}``, for its confirmed rows. The name is without the blanks around it.

    ``""`` is a row with no mark, or with one nobody can read, and its message goes to nobody. So does a name
    with two marks. The message of ANOTHER tool has no say in who this one writes to: its mark is not read,
    and a name that only it has is ``""``. A row whose tool cannot be asked about, or that names nobody, is
    there under the name ``""``: an empty answer always says that no such call was confirmed."""
    out: "dict[str, str]" = {}
    others: "set[str]" = set()
    for row in confirmed_calls or ():
        declared, name = _named(row, facts)
        if declared.readable and not declared.recipient:
            continue
        if declared.tool != tool:
            others.add(name)
        else:
            mark = _shown_in(row).get("id")
            mark = mark if name and isinstance(mark, str) and _MARK.fullmatch(mark) else ""
            out[name] = mark if out.get(name, mark) == mark else ""
    return {**dict.fromkeys(others, ""), **out}


def person_shown(people: "Optional[Iterable[Any]]", mark: Any, *, sender: Person,
                 still_called: "Callable[[Person], Any]") -> Optional[Person]:
    """The person that the proposal showed, if they are still there to be written to; or ``None``.

    It is the entry of ``people`` with this ``mark`` (:func:`recipient_mark`), of the sender's company, while
    ``still_called(entry) is True``. That function is the caller's: is the name on the proposal still one this
    person is called by? An id that changed hands has the same mark and another name. Somebody with two names is
    asked about under each. ``people`` and ``sender`` are those of :func:`resolve_recipient`.

    ``None`` is everything else: no mark, nobody with it, the sender, a directory that could not be read, a
    function that raised or gave something else than ``True``. Nothing is sent then, and the person is told.
    It takes no name, so it cannot look for one. It writes no log line either: the caller knows which yes
    found nobody."""
    if not isinstance(mark, str) or not _MARK.fullmatch(mark):
        return None
    try:
        own = Person(*sender)
        if not (own.id.strip() and own.company.strip()):
            return None
        marked = [p for p in _directory(people, nameless=True) or ()
                  if p.company == own.company and recipient_mark(p.id) == mark]
        if len({p.id for p in marked}) != 1 or marked[0].id == own.id:
            return None
        return next((p for p in marked if still_called(p) is True), None)
    except Exception:      # noqa: BLE001 — nobody is written to on an answer that did not come
        return None


def as_written(rows: "Optional[Iterable[Any]]", *, facts: CallFacts) -> "list[Any]":
    """The same rows, in order, with the name as it was WRITTEN in the argument of those that have one.

    They are for COMPARING: a later call may bring the message again under the name that was typed, and an
    answer may repeat it. They are NEVER executed: the yes was to the name that was shown. The rows that are
    given are not changed."""
    out: "list[Any]" = []
    for row in rows or ():
        written = _shown_in(row).get("written")
        if isinstance(written, str) and written.strip():
            declared, name = _named(row, facts)
            if name:
                row = {**row, "arguments": {**_row_of(row)[1], declared.recipient: written}}
        out.append(row)
    return out
