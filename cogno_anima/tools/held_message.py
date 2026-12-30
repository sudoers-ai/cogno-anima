"""
cogno_anima.tools.held_message — a message to another person is checked before anybody says yes to it.

The person who asked reads a proposal and confirms it. What they confirm has to be what leaves, whole,
to the right person, at a time that exists. So each held message goes through one list of checks
BEFORE it is proposed, and the first thing that is wrong refuses it with a closed code:

1. **the recipient** (:mod:`cogno_anima.tools.held_recipient`): exactly one person, or no proposal;
2. **the text** (:func:`message_problem`): there is one, it is the one that will be sent, it carries no
   personal data, the caller's ``guard`` leaves it as it is, and it is not too long. The length comes
   last because a text that is only too long may be shown to the person;
3. **the time** (same function): a call that carries a time carries one the caller can read and the
   scheduler accepts. A time that is wrong is never a message without a time;
4. **the caller's own checks**: its ``findings`` about the words, then ``each`` and ``whole`` of
   :func:`held_message_refusal`;
5. **the judge**: it read this attempt and approved it (:func:`judge_read_it`). A review that left no
   evidence did not happen.

**A check that breaks has not passed.** A reader that raises, a catalog that cannot answer, a rule
that returns something else: each is a refusal (:data:`CHECK_FAILED`), and nothing is sent.

**Nothing is corrected.** A text the guard would change is refused, not changed: the person would
otherwise confirm words they were not shown. The library returns codes. The sentence the person reads
is the caller's, and so is the decision to show them the text. So are the ones the executor reads around a
reason (:class:`ExecutorWording`).

The same list runs in three places, so that no door is looser than another:

* :func:`held_message_refusal`, before the proposal;
* :class:`PresendJudge`, in front of the judge, so that the executor can write the message again
  inside the loop;
* :class:`ThirdPartyMessageDispatcher`, at the execution, for a call that no gate held. On the turn of
  a yes it is stricter than the list: only the confirmed call runs, once.

What a message may say is a matter of language and of the product, so every pattern and word is the
caller's data. :func:`text_findings` is the reading of them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from cogno_anima import metakeys as mk
from cogno_anima.security.detector import PiiDetector, default_detector
from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.asked_clock import ClockReaders, day_is_grounded
from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.call_facts import CallFacts
from cogno_anima.tools.confirmed_calls import _row_of, confirmed_rows, take_confirmed
from cogno_anima.tools.held_recipient import (
    JOINED,
    NOBODY,
    ONE,
    OTHER_COMPANY,
    SELF,
    SEVERAL,
    TOO_MANY,
    UNREADABLE,
    DeclaredMessage,
    HeldRecipient,
    Recipient,
    declared_message,
    one_call_each,
)
from cogno_anima.types import StageMetrics, SuperegoResult, ToolResult, executions_of

log = logging.getLogger(__name__)

__all__ = [
    "CHECK_FAILED",
    "COMPOSED_AT_SEND",
    "EXECUTOR_REASONS",
    "GUARDED",
    "JUDGE_NOT_RUN",
    "JUDGE_REJECTED",
    "MESSAGE_EMPTY",
    "MESSAGE_PII",
    "MESSAGE_TOO_LONG",
    "MESSAGE_UNREADABLE",
    "ONE_CALL_EACH",
    "RECIPIENT_NOT_CHECKED",
    "WHEN_INCOMPLETE",
    "WHEN_IN_TEXT",
    "WHEN_NOT_ACCEPTED",
    "WHEN_UNGROUNDED",
    "ExecutorWording",
    "HeldMessageRefusal",
    "MessageProblem",
    "MessageRules",
    "PresendJudge",
    "TextPatterns",
    "ThirdPartyMessageDispatcher",
    "TurnSaid",
    "approval_stamps",
    "grounded_dates",
    "held_messages",
    "held_message_refusal",
    "held_proposal_dates",
    "hour_forms",
    "judge_read_it",
    "message_problem",
    "stamp_the_hold",
    "text_findings",
]

# ── the closed codes ─────────────────────────────────────────────────────────────────────────
#: The tool would compose the words at the moment of the send, so nobody can be shown them.
COMPOSED_AT_SEND = "composed_at_send"
#: There is no text to read in the call: other arguments, or something that is not a text.
MESSAGE_UNREADABLE = "unreadable"
MESSAGE_EMPTY = "empty"
MESSAGE_TOO_LONG = "too_long"
#: It carries personal data (:mod:`cogno_anima.security.detector`).
MESSAGE_PII = "pii"
#: The caller's guard would have changed it.
GUARDED = "guarded"
#: The hour of the send is written in the words, and the person never wrote it.
WHEN_IN_TEXT = "when_in_text"
#: The call carries a time and it is not a whole date and hour.
WHEN_INCOMPLETE = "when_incomplete"
#: The day of the send is not one that was resolved.
WHEN_UNGROUNDED = "when_day_ungrounded"
#: The scheduler does not take this time.
WHEN_NOT_ACCEPTED = "when_not_accepted"
#: A check raised, or answered with something that is not an answer.
CHECK_FAILED = "check_failed"
#: No record says that the recipient of this call was resolved, or the call has changed since.
RECIPIENT_NOT_CHECKED = "recipient_not_checked"
#: The recipient is more than one name, and the executor can put it right: one call for each person.
ONE_CALL_EACH = "recipient_one_call_each"
JUDGE_NOT_RUN = "judge_not_run"
JUDGE_REJECTED = "judge_rejected"

#: What the EXECUTOR reads for each code, inside the caller's :class:`ExecutorWording`: ``{flag}`` is
#: the argument that composes at the send and ``{arg}`` the one that holds the text. Replace any of
#: them, and name the codes of your own checks, with ``reasons=``.
EXECUTOR_REASONS: "Mapping[str, str]" = {
    COMPOSED_AT_SEND: (
        "the mode that composes the text only at the moment of the send (`{flag}`) cannot be used, "
        "because the user could not see the words before they leave. Call again without it, with the "
        "whole text in `{arg}`"),
    MESSAGE_UNREADABLE: "the text to send could not be read",
    MESSAGE_EMPTY: "the message is empty",
    MESSAGE_TOO_LONG: "the message is too long to be shown to the user whole; write a shorter one",
    MESSAGE_PII: (
        "the message carries personal data (a phone, an e-mail, a document) that cannot be shown to "
        "the user before it leaves. Write it without that data, or tell the user it was not sent"),
    GUARDED: "the message carries a text that is not allowed to leave; write it without that text",
    WHEN_IN_TEXT: (
        "the hour of the send is written in the words of the message. It belongs in its own "
        "argument, not in what the recipient reads; take it out of the message"),
    WHEN_INCOMPLETE: (
        "the time of the send is not a whole date and hour. Resolve the date and add the hour the "
        "user gave, or ask the user for the part that is missing. Never assume one"),
    WHEN_UNGROUNDED: (
        "the date of the send is not one that was resolved for this request. Resolve the day the "
        "user asked for and use the date that comes back. Never assume the day"),
    WHEN_NOT_ACCEPTED: (
        "the time of the send is not one that can be scheduled. Ask the user for another one, and do "
        "not send the message without a time"),
    CHECK_FAILED: (
        "a check that the message has to pass before it leaves did not work. Tell the user plainly "
        "that it was not sent and that they can ask again"),
    f"recipient_{SEVERAL}": "the recipient's name fits more than one person; ask the user which one",
    f"recipient_{JOINED}": (
        "the recipient reads as more than one person; ask the user for the name of each one"),
    ONE_CALL_EACH: (
        "the recipient names more than one person; call the tool once per person, each call with ONE "
        "name as the user wrote it"),
    f"recipient_{TOO_MANY}": (
        "the recipient's name fits many people; ask the user for the full name"),
    f"recipient_{NOBODY}": (
        "nobody the user may write to has the recipient's name; ask the user for the name"),
    f"recipient_{OTHER_COMPANY}": (
        "nobody the user may write to has the recipient's name; ask the user for the name"),
    f"recipient_{SELF}": "the recipient is the user themself, and nobody sends themself a message",
    f"recipient_{UNREADABLE}": "who the recipient is could not be checked",
    RECIPIENT_NOT_CHECKED: "who the recipient is could not be checked",
    "truncated": "the message ends cut off",
    "executor_instruction": (
        "the message contains an order about what to write, instead of the words for the recipient"),
    "announces_without_content": (
        "the message announces content (a summary, the details) that is not in it; put the content "
        "itself in the text"),
    "questions_without_content": (
        "the message asks the recipient questions and carries no fact; it reads like the user's own "
        "question, passed on"),
    "wrong_language": "the message is not in the language of this conversation",
    "internal_jargon": "the message carries internal markers or names of tools",
}


@dataclass(frozen=True)
class ExecutorWording:
    """The sentences the EXECUTOR reads around a reason. No default: a model reads them, so they are the
    caller's, to the byte. ``{why}`` is where the reasons go, one for each code, joined by ``"; "``; a
    frame without it is not built, because the executor would not learn what to correct."""

    #: At the execution, around the reasons of a message that did not pass.
    refused: str
    #: At the execution, whole, when a check could not be made. Nothing was sent.
    check_broke: str
    #: On the turn of a yes, whole, for any other call to the confirmed tool and for a second one.
    not_confirmed: str
    #: What stands for a code that has no reason in ``reasons=``.
    no_reason: str
    #: In front of the judge, for ONE held message. ``{tool}`` is its tool.
    rejected: str
    #: In front of the judge, around all of them. Whoever reads the judge's ledger has this frame to tell
    #: the critique from a model's.
    critique: str

    def __post_init__(self) -> None:
        for sentence in fields(self):
            text = getattr(self, sentence.name)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{sentence.name} is a sentence")
            if sentence.name in ("refused", "rejected", "critique") and "{why}" not in text:
                raise ValueError(f"{sentence.name} has a place for the reason, {{why}}")


#: A code is a word of ours or the caller's. Whatever else a caller's check answers is a check that
#: did not work, and its text is written nowhere.
_CODE = re.compile(r"[a-z][a-z0-9_]{0,47}")


def _codes(answer: Any) -> "list[str]":
    """A check's answer as a list of codes, ``[]`` for nothing wrong. Raises on anything else."""
    codes = [answer] if isinstance(answer, str) and answer else list(answer or ())
    if (isinstance(answer, bool) or answer is None
            or not all(isinstance(c, str) and _CODE.fullmatch(c) for c in codes)):
        raise TypeError("a check answers with codes")
    return codes


@dataclass(frozen=True)
class TurnSaid:
    """What the turn is, for the checks: the person's own ``words``, the ``language`` the message has
    to be in, the ``tools`` offered on this turn, and the ISO ``dates`` that were resolved for it.

    ``dates=None`` says that nobody collected them. It counts as none resolved."""

    words: str = ""
    language: str = ""
    tools: "tuple[str, ...]" = ()
    dates: "Optional[frozenset[str]]" = None


def hour_forms(hour: int, minute: int) -> "frozenset[str]":
    """The ways ``hour:minute`` is written in digits: ``9h``, ``9h00``, ``09:00``, ``9:00``."""
    hours = {str(hour), f"{hour:02d}"}
    if minute == 0:
        return frozenset({f"{h}{end}" for h in hours for end in ("h", "h00", ":00")})
    return frozenset({f"{h}{end}" for h in hours
                      for end in (f"h{minute:02d}", f":{minute:02d}", f"h{minute}")})


@dataclass(frozen=True)
class MessageRules:
    """The caller's half of the checks. What decides whether a message leaves has no default.

    * ``facts``: which tools write to another person, and with which arguments.
    * ``readers``: how a date is read. ``readers.when`` reads the time of the send.
    * ``accepts_when(moment)``: does the scheduler take this time? Only ``True`` says yes. The caller
      knows its clock, its horizon and its limits; answer for the moment of the proposal.
    * ``guard(text)``: the text as the caller's guard lets it through. Anything but the same text
      refuses the message.
    * ``findings(text, said)``: the caller's codes against the text, ``()`` for none. See
      :func:`text_findings`.
    * ``max_chars``: the longest text a person is asked to confirm.
    * ``addressed_elsewhere``: the tools that write to somebody and declare no recipient's name,
      because the caller resolves the address in another place. Any other tool without one is refused.
    * ``detector``: the personal data that never leaves in a message.
    * ``hours``: how an hour is written in digits, to find the one of the send inside the text.
    """

    facts: CallFacts
    readers: ClockReaders
    accepts_when: "Callable[[datetime], Any]"
    guard: "Callable[[str], Any]"
    findings: "Callable[[str, TurnSaid], Iterable[str]]"
    max_chars: int
    addressed_elsewhere: "frozenset[str]" = frozenset()
    detector: PiiDetector = field(default_factory=default_detector)
    hours: "Callable[[int, int], Iterable[str]]" = hour_forms

    def __post_init__(self) -> None:
        if not all(callable(f) for f in (self.accepts_when, self.guard, self.findings, self.hours)):
            raise TypeError("accepts_when, guard, findings and hours are functions")
        size = self.max_chars
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("max_chars is a positive number of characters")
        if isinstance(self.addressed_elsewhere, str):
            raise TypeError("addressed_elsewhere is a collection of names")
        object.__setattr__(self, "addressed_elsewhere", frozenset(self.addressed_elsewhere))


@dataclass(frozen=True)
class MessageProblem:
    """``codes`` is empty when the text and the time may go on. ``text`` is the message without the
    blanks around it; whether it may be shown depends on the codes (one with :data:`MESSAGE_PII` may
    not). ``when`` is the time of the send, ``None`` when the call carries none."""

    codes: "tuple[str, ...]"
    text: str = field(default="", repr=False)
    when: Optional[datetime] = None


# ── one message ──────────────────────────────────────────────────────────────────────────────
def message_problem(tool: str, arguments: Any, *, rules: MessageRules, said: TurnSaid,
                    check_day: bool = True) -> MessageProblem:
    """What is wrong with the text and the time of ONE call, in the order of the list. The codes are
    the first thing that is wrong, or every finding of ``rules.findings`` when nothing else is.

    ``check_day=False`` (the literal) does not ask whether the day of the send was resolved. It is for
    a door that has no record of the dates; the message can then go out on a day the model guessed.

    It never raises: a check that broke is :data:`CHECK_FAILED`."""
    declared = declared_message(rules.facts, tool)
    if not declared.readable:
        return MessageProblem((CHECK_FAILED,))
    try:
        return _problem(declared, arguments, rules, said, check_day)
    except Exception as exc:      # noqa: BLE001 — a check that breaks sends nothing
        log.warning("event=message_check_failed tool=%s error=%s — the message does not leave",
                    tool, type(exc).__name__)
        return MessageProblem((CHECK_FAILED,))


def _problem(declared: DeclaredMessage, arguments: Any, rules: MessageRules, said: TurnSaid,
             check_day: bool) -> MessageProblem:
    if not isinstance(arguments, Mapping) or not declared.text:
        return MessageProblem((MESSAGE_UNREADABLE,))
    # Any value but an absent or a false one is the mode: a model sends "true", 1, and "false" too.
    flag = arguments.get(declared.composed) if declared.composed else None
    if flag is not None and flag is not False:
        return MessageProblem((COMPOSED_AT_SEND,))
    raw = arguments.get(declared.text)
    if raw is not None and not isinstance(raw, str):
        return MessageProblem((MESSAGE_UNREADABLE,))
    text = (raw or "").strip()
    seen = visible_text(text)
    if not seen.strip():
        return MessageProblem((MESSAGE_EMPTY,))
    if rules.detector.detect(text) or rules.detector.detect(seen):
        return MessageProblem((MESSAGE_PII,), text)
    if rules.guard(text) != text:
        return MessageProblem((GUARDED,), text)
    if len(text) > rules.max_chars:
        return MessageProblem((MESSAGE_TOO_LONG,), text)
    when, wrong = _when(declared, arguments, seen, rules, said, check_day)
    if wrong:
        return MessageProblem((wrong,), text, when)
    return MessageProblem(tuple(_codes(rules.findings(seen, said))), text, when)


def _when(declared: DeclaredMessage, arguments: "Mapping[Any, Any]", seen: str, rules: MessageRules,
          said: TurnSaid, check_day: bool) -> "tuple[Optional[datetime], str]":
    """The time of the send and what is wrong with it. No time at all is ``(None, "")``: the call
    leaves the argument out, or gives it as null or blank. Anything else is a time, and one that
    cannot be read is never taken for none."""
    raw = arguments.get(declared.when) if declared.when else None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, ""
    moment = rules.readers.when(raw.strip()) if isinstance(raw, str) else None
    if moment is None:
        return None, WHEN_INCOMPLETE
    if not isinstance(moment, datetime):
        raise TypeError("readers.when answers with a datetime")
    forms = tuple(rules.hours(moment.hour, moment.minute))
    if _writes_one_of(seen, forms) and not _writes_one_of(said.words, forms):
        return moment, WHEN_IN_TEXT
    if check_day is not False and not day_is_grounded(raw, said.words, said.dates or (),
                                                      readers=rules.readers):
        return moment, WHEN_UNGROUNDED
    return moment, "" if rules.accepts_when(moment) is True else WHEN_NOT_ACCEPTED


def _writes_one_of(text: str, forms: "Iterable[str]") -> bool:
    """Is one of ``forms`` in ``text``, and not as a part of a longer number?"""
    low = text.lower()
    return any(re.search(rf"(?<!\d){re.escape(f)}(?!\d)", low) for f in forms)


# ── the held messages of a turn ──────────────────────────────────────────────────────────────
def held_messages(held: "Optional[Iterable[Any]]", *, facts: CallFacts
                  ) -> "list[tuple[int, Any, DeclaredMessage]]":
    """``(place, call, what its tool declares)`` for every held call that writes to another person. A
    tool the catalog cannot answer about is one of them."""
    out: "list[tuple[int, Any, DeclaredMessage]]" = []
    for place, call in enumerate(held or ()):
        declared = declared_message(facts, _row_of(call)[0])
        if declared.third_party:
            out.append((place, call, declared))
    return out


def judge_read_it(metadata: "Mapping[str, Any]") -> Optional[bool]:
    """Did the judge read the attempt that SURVIVED, and what did it say?

    ``True`` approved, ``False`` rejected, ``None`` when there is no evidence that it ran on it. The
    evidence is one row per judged attempt (``mk.JUDGE_ATTEMPTS``) against the verdict
    (``mk.JUDGE_VERDICT``, whose ``attempts`` is the attempt that survived): an orchestrator that
    skips the judge on a hold writes a verdict and no row."""
    verdict = metadata.get(mk.JUDGE_VERDICT) if isinstance(metadata, Mapping) else None
    ledger = metadata.get(mk.JUDGE_ATTEMPTS) if isinstance(metadata, Mapping) else None
    if not isinstance(verdict, Mapping) or not isinstance(ledger, list) or not ledger:
        return None
    last, survived = ledger[-1], verdict.get("attempts")
    if (not isinstance(last, Mapping) or survived is None or isinstance(survived, bool)
            or last.get("attempt") != survived):
        return None
    return last.get("approved") is True and verdict.get("approved") is True


@dataclass(frozen=True)
class HeldMessageRefusal:
    """Why the held messages are not proposed. ``code`` is the reason, and ``codes`` all of them when
    the text has several. ``place`` is the held call it is about, ``-1`` for the whole proposal.
    ``text`` is the message (``""`` when it may not be shown) and ``recipient`` the record, when the
    reason is who it goes to."""

    code: str
    codes: "tuple[str, ...]"
    place: int = -1
    text: str = field(default="", repr=False)
    recipient: Optional[Recipient] = None


#: The order in which several unresolved recipients are told: one of them is the reason.
_RECIPIENT_ORDER = (SELF, UNREADABLE, SEVERAL, JOINED, TOO_MANY, NOBODY, OTHER_COMPANY)
#: The codes whose text may not be shown to the person: it is personal data, or nobody could say.
_NOT_SHOWN = frozenset({MESSAGE_PII, GUARDED, CHECK_FAILED})


def held_message_refusal(
    held: "Optional[Sequence[Any]]",
    *,
    rules: MessageRules,
    said: TurnSaid,
    recipients: "Optional[Sequence[HeldRecipient]]",
    judged: Optional[bool],
    each: "Optional[Callable[[Any, str], Any]]" = None,
    whole: "Optional[Callable[[Sequence[str]], Any]]" = None,
) -> Optional[HeldMessageRefusal]:
    """Why these held calls may NOT be proposed, or ``None`` when they may.

    ``recipients`` are the records of :func:`~cogno_anima.tools.held_recipient.align_held_recipients`
    for these calls, and ``judged`` is :func:`judge_read_it`'s answer. Neither has a default: ``None``
    says that it was not done, and refuses. ``each(call, text)`` and ``whole(texts)`` are the caller's
    own checks, asked for a code or ``""`` after the ones of the text and before the judge.

    A turn that holds no message to another person has nothing to refuse here."""
    try:
        messages = held_messages(held, facts=rules.facts)
        if not messages:
            return None
        wrong = _recipient_refusal(messages, recipients, rules)
        if wrong is not None:
            return _refused(wrong)
        texts: "list[str]" = []
        for place, call, declared in messages:
            problem = message_problem(declared.tool, _row_of(call)[1], rules=rules, said=said)
            codes = problem.codes or tuple(_codes(each(call, problem.text)) if each else ())
            if codes:
                shown = "" if _NOT_SHOWN & set(codes) else problem.text
                return _refused(HeldMessageRefusal(codes[0], codes, place, shown))
            texts.append(problem.text)
        late = tuple(_codes(whole(tuple(texts)))) if whole else ()
        if late:
            return _refused(HeldMessageRefusal(late[0], late))
        if judged is not True:
            code = JUDGE_REJECTED if judged is False else JUDGE_NOT_RUN
            return _refused(HeldMessageRefusal(code, (code,), messages[-1][0], texts[-1]))
        return None
    except Exception as exc:      # noqa: BLE001 — a check that breaks proposes nothing
        log.warning("event=held_message_check_failed error=%s — nothing is proposed",
                    type(exc).__name__)
        return _refused(HeldMessageRefusal(CHECK_FAILED, (CHECK_FAILED,)))


def _refused(refusal: HeldMessageRefusal) -> HeldMessageRefusal:
    log.info("event=held_message_refused reason=%s", refusal.code)
    return refusal


def _recipient_refusal(messages: "Sequence[tuple[int, Any, DeclaredMessage]]", recipients: Any,
                       rules: MessageRules) -> Optional[HeldMessageRefusal]:
    """The first reason a held message has no recipient that was resolved. The records of other calls
    in the batch count too: the proposal is one."""
    records = list(recipients or ())
    if not all(isinstance(r, HeldRecipient) for r in records):
        raise TypeError("recipients are the records of align_held_recipients")
    for outcome in _RECIPIENT_ORDER:
        for record in records:
            if record.recipient.outcome == outcome:
                code = f"recipient_{outcome}"
                return HeldMessageRefusal(code, (code,), record.index, recipient=record.recipient)
    of = {r.index: r for r in records}
    for place, call, declared in messages:
        if not declared.recipient and declared.tool in rules.addressed_elsewhere:
            continue
        known, arguments = of.get(place), _row_of(call)[1]
        person = known.recipient.person if known is not None else None
        if (known is None or person is None or known.recipient.outcome != ONE
                or known.tool != declared.tool or not isinstance(arguments, Mapping)
                or arguments.get(declared.recipient) not in (person.label, known.name)):
            return HeldMessageRefusal(RECIPIENT_NOT_CHECKED, (RECIPIENT_NOT_CHECKED,), place)
    return None


# ── the dates ────────────────────────────────────────────────────────────────────────────────
def held_proposal_dates(held: "Optional[Iterable[Any]]", *, facts: CallFacts,
                        read_when: "Callable[[str], Optional[datetime]]") -> "tuple[str, ...]":
    """The ISO dates that the held proposals carry in their own time argument, once each, in order. A
    later message that only moves the hour is about these days. A time that cannot be read gives
    none."""
    out: "dict[str, None]" = {}
    for call in held or ():
        tool, arguments = _row_of(call)
        declared = declared_message(facts, tool)
        raw = arguments.get(declared.when) if declared.when and isinstance(arguments, Mapping) else None
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            moment = read_when(raw.strip())
            if moment is not None:
                out[moment.date().isoformat()] = None
        except Exception as exc:      # noqa: BLE001 — a day nobody could read is not a known day
            log.warning("event=held_date_unreadable error=%s", type(exc).__name__)
    return tuple(out)


def _iso_day(value: Any) -> str:
    """The ISO date ``value`` opens with, or ``""``. A date that is not in the calendar is none."""
    opening = str(value if value is not None else "").strip()[:10]
    try:
        return opening if date.fromisoformat(opening).isoformat() == opening else ""
    except ValueError:
        return ""


def grounded_dates(ctx: Any, *, date_tools: "Union[str, Iterable[str]]",
                   proposed: "Iterable[str]" = ()) -> "frozenset[str]":
    """The ISO dates a message may be scheduled on this turn.

    They are what a tool of ``date_tools`` returned, when it ran well (its answer opens with the date),
    and ``proposed``: the days of the proposals an earlier turn left held (:func:`held_proposal_dates`).
    No date is read from a text that somebody wrote."""
    names = {date_tools} if isinstance(date_tools, str) else set(date_tools)
    days = {_iso_day(day) for day in proposed or ()}
    try:
        days |= {_iso_day(getattr(ran, "result", "")) for ran in executions_of(ctx)
                 if getattr(ran, "tool", None) in names and getattr(ran, "ok", False) is True}
    except Exception as exc:      # noqa: BLE001 — a turn that will not read resolved nothing
        log.warning("event=grounded_dates_unreadable error=%s", type(exc).__name__)
    return frozenset(days - {""})


# ── the approval that travels to the turn of the yes ─────────────────────────────────────────
def approval_stamps(held: "Optional[Iterable[Any]]", *, facts: CallFacts, judged: Optional[bool],
                    digest: "Callable[[Any], str]") -> "list[list[str]]":
    """``[tool, digest]`` of every held message, when the judge read them and approved; else ``[]``.

    ``digest`` is the one the reader of the stamp compares with. It is taken over the argument as it
    is, which is what the yes will send."""
    if judged is not True:
        return []
    stamps = ((declared.tool, _stamp(call, declared, digest))
              for _place, call, declared in held_messages(held, facts=facts))
    return [[tool, stamp] for tool, stamp in stamps if stamp]


def _stamp(call: Any, declared: DeclaredMessage, digest: "Callable[[Any], str]") -> str:
    """The digest of a call's text, or ``""``: a message without a stamp is judged on its yes."""
    arguments = _row_of(call)[1]
    if not declared.text or not isinstance(arguments, Mapping):
        return ""
    try:
        stamp = digest(arguments.get(declared.text))
        return stamp if isinstance(stamp, str) else ""
    except Exception as exc:      # noqa: BLE001 — an approval that cannot be written is not carried
        log.warning("event=approval_stamp_failed error=%s", type(exc).__name__)
        return ""


def stamp_the_hold(rows: "Optional[Iterable[Any]]", stamps: Any, *, facts: CallFacts, key: str,
                   digest: "Callable[[Any], str]") -> "list[Any]":
    """The rows of a hold, where each message whose text is one of the approved ones carries its digest
    under ``key``. It adds that key and changes nothing else. A row whose text is another one is left
    as it is, and its yes is judged."""
    approved = {(pair[0], pair[1]) for pair in (stamps if isinstance(stamps, (list, tuple)) else ())
                if isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(isinstance(part, str) and part for part in pair)}
    out: "list[Any]" = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            out.append(row)      # not ours to read, and not ours to drop
            continue
        stamped = dict(row)
        for _place, call, declared in held_messages([row] if approved else [], facts=facts):
            stamp = _stamp(call, declared, digest)
            if stamp and (declared.tool, stamp) in approved:
                stamped[key] = stamp
        out.append(stamped)
    return out


# ── the same checks at the execution ─────────────────────────────────────────────────────────
def _whole(wording: Any) -> ExecutorWording:
    """The wording, checked where the door is built: at the refusal nobody is there to correct it."""
    if not isinstance(wording, ExecutorWording):
        raise TypeError("wording is an ExecutorWording")
    return wording


def _why(codes: "Sequence[str]", declared: DeclaredMessage, reasons: "Mapping[str, str]",
         wording: ExecutorWording) -> str:
    return "; ".join(reasons.get(c, wording.no_reason).replace("{flag}", declared.composed)
                     .replace("{arg}", declared.text) for c in codes)


class ThirdPartyMessageDispatcher:
    """A message to another person that reaches the execution goes through the same checks there.

    A call that a gate held was shown and approved. One that no gate held was not, so it is checked
    here and refused as a recoverable failure the executor can read.

    **On the turn of a yes it is stricter.** The yes opens the gate for the tool's NAME. Only the call
    that was confirmed runs, with the same arguments, and once; any other call to that tool is refused,
    whatever it says, because nobody was shown it.

    **What broke decides what is said.** A check that raises ran before the send, so nothing left, and
    the call is refused. An exception of the TOOL may come after the send, so it goes up untouched: a
    repeat guard above has to see it to keep the claim.

    ``confirmed_calls`` is ``mk.EGO_CONFIRMED_CALLS``. ``recipient(name)`` returns the
    :class:`~cogno_anima.tools.held_recipient.Recipient` of a name, for the calls nobody confirmed.
    ``wording`` is what the executor reads. None of them has a default. ``recipient=None`` says that the send itself refuses a name that is not one
    person; where it does not, a message can reach the wrong one. ``check_day`` is
    :func:`message_problem`'s."""

    def __init__(
        self,
        inner: Any,
        *,
        rules: MessageRules,
        said: TurnSaid,
        wording: ExecutorWording,
        confirmed_calls: "Optional[Iterable[Any]]",
        recipient: "Optional[Callable[[Any], Recipient]]",
        check_day: bool = True,
        reasons: "Optional[Mapping[str, str]]" = None,
    ) -> None:
        self._inner = inner
        self._rules = rules
        self._said = said
        self._rows = confirmed_rows(confirmed_calls)
        self._confirmed_tools = frozenset(tool for tool, _identity in self._rows)
        self._recipient = recipient
        self._check_day = check_day
        self._reasons = {**EXECUTOR_REASONS, **dict(reasons or {})}
        self._wording = _whole(wording)
        #: How many calls this instance refused.
        self.refused = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        declared = declared_message(self._rules.facts, name)
        if declared.third_party:
            try:
                error = self._error(declared, arguments)
            except Exception as exc:      # noqa: BLE001 — it broke before the send: nothing left
                log.warning("event=message_door_failed tool=%s error=%s — the message does not leave",
                            name, type(exc).__name__)
                error = self._wording.check_broke
            if error:
                self.refused += 1
                return ToolResult(output="", ok=False, side_effect=False, error=error)
        return await self._inner.execute(name, arguments)

    def _error(self, declared: DeclaredMessage, arguments: Any) -> str:
        """Why this call does not leave, or ``""``. Everything here runs before the send."""
        if declared.tool in self._confirmed_tools:
            if take_confirmed(self._rows, declared.tool, arguments):
                return ""
            why, error = "not_the_confirmed_message", self._wording.not_confirmed
        else:
            codes = message_problem(declared.tool, arguments, rules=self._rules, said=self._said,
                                    check_day=self._check_day).codes or self._who(declared, arguments)
            if not codes:
                return ""
            why, error = codes[0], self._wording.check_broke if CHECK_FAILED in codes else (
                self._wording.refused.replace("{why}", _why(codes, declared, self._reasons, self._wording)))
        log.info("event=message_refused_at_execute reason=%s", why)
        return error

    def _who(self, declared: DeclaredMessage, arguments: "Mapping[str, Any]") -> "tuple[str, ...]":
        if self._recipient is None or (not declared.recipient
                                       and declared.tool in self._rules.addressed_elsewhere):
            return ()
        if not declared.recipient:
            return (RECIPIENT_NOT_CHECKED,)
        try:
            who = self._recipient(arguments.get(declared.recipient))
            outcome, each = who.outcome, who.one_call_each
        except Exception as exc:      # noqa: BLE001 — nobody could say who it is
            log.warning("event=recipient_check_failed error=%s", type(exc).__name__)
            return (CHECK_FAILED,)
        if outcome == ONE:
            return ()
        if outcome == JOINED and each is True:
            return (ONE_CALL_EACH,)
        return (f"recipient_{outcome}" if outcome in _RECIPIENT_ORDER else CHECK_FAILED,)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


# ── the same checks in front of the judge ────────────────────────────────────────────────────
def _verdict(approved: bool, critique: str = "") -> SuperegoResult:
    """A verdict that no model gave, with the metrics a stage without a model has."""
    return SuperegoResult(
        response="", approved=approved, critique=critique,
        metrics=StageMetrics(stage="superego_judge", model="heuristic", elapsed_ms=0, tokens_in=0,
                             tokens_out=0))


def _confirmed_tools(meta: "Mapping[str, Any]") -> "frozenset[str]":
    """The tools the person said yes to on this turn. ``mk.EGO_CONFIRMED`` names them, in one of the
    collections gate B reads. ``True`` opens that gate for every tool and names none, so there they are
    the ones of ``mk.EGO_CONFIRMED_CALLS``, and anything else confirms nothing."""
    yes = meta.get(mk.EGO_CONFIRMED)
    if yes is True:
        return frozenset(tool for tool, _identity in confirmed_rows(meta.get(mk.EGO_CONFIRMED_CALLS)))
    names = yes if isinstance(yes, (list, set, tuple)) else ()
    return frozenset(name for name in names if isinstance(name, str))


class PresendJudge:
    """The SUPEREGO stage with the checks of a held message in front of its judge.

    A refusal of :func:`message_problem` that only the gate after the loop sees comes too late: no pass
    is left to write the message again. Here it is a REJECTION, made without a model (its metrics say
    ``heuristic``), whose critique is the reason for the executor, in the caller's ``wording``. A turn whose held messages pass, or that holds none, goes to the
    judge underneath as it came. So does everything else the stage does.

    **A yes waives the checks of the tool it was given to, and of no other.** That message was checked
    when it was proposed, and :class:`ThirdPartyMessageDispatcher` lets no other call to its tool
    through. One that is held after a yes to something else is new, and is checked like any other.

    **A recipient that is two people** can be put right here as well, by one call for each of them.
    ``recipients(ctx)`` gives the records of
    :func:`~cogno_anima.tools.held_recipient.align_held_recipients` for the calls held now, and when
    :func:`~cogno_anima.tools.held_recipient.one_call_each` agrees the reason is :data:`ONE_CALL_EACH`.
    Without it, or when it does not agree, the executor is told nothing about the name: the gate after
    the loop refuses the call, and the person is asked.

    ``said(ctx)`` gives the turn's :class:`TurnSaid`; one that raises rejects, and so does a
    ``recipients`` that raises. ``approve(ctx)`` is asked when every held message passed and there is at
    least one, and the literal ``True`` approves them WITHOUT the judge. It is for a message with nothing
    in it that a model wrote. ``None``, the default, always asks the judge, and so does the turn of a
    yes."""

    def __init__(
        self,
        inner: Any,
        *,
        rules: MessageRules,
        said: "Callable[[Any], TurnSaid]",
        wording: ExecutorWording,
        approve: "Optional[Callable[[Any], Any]]" = None,
        recipients: "Optional[Callable[[Any], Optional[Sequence[HeldRecipient]]]]" = None,
        reasons: "Optional[Mapping[str, str]]" = None,
    ) -> None:
        self._inner = inner
        self._rules = rules
        self._said = said
        self._approve = approve
        self._recipients = recipients
        self._reasons = {**EXECUTOR_REASONS, **dict(reasons or {})}
        self._wording = _whole(wording)
        self.name = getattr(inner, "name", "superego")

    async def evaluate(self, ctx: Any, backend: Any, *, limits_prompt: str) -> Any:
        ego = getattr(ctx, "ego_result", None)
        meta = getattr(ctx, "metadata", None) or {}
        held = getattr(ego, "pending_confirmation", None)
        if held:
            critique, any_message = self._critique(ctx, held, _confirmed_tools(meta))
            if critique:
                return _verdict(False, critique)
            if any_message and not meta.get(mk.EGO_CONFIRMED) and self._approves(ctx):
                log.info("event=presend_approved_without_judge")
                return _verdict(True)
        return await self._inner.evaluate(ctx, backend, limits_prompt=limits_prompt)

    def _critique(self, ctx: Any, held: Any, confirmed: "frozenset[str]") -> "tuple[str, bool]":
        """The reason to write the held messages again, ``""`` for none, and whether there are any."""
        messages = [message for message in held_messages(held, facts=self._rules.facts)
                    if message[2].tool not in confirmed]
        if not messages:
            return "", False
        joined: "dict[int, str]" = {}
        try:
            said = self._said(ctx)
            if not isinstance(said, TurnSaid):
                raise TypeError("said answers with a TurnSaid")
            records = self._recipients(ctx) if self._recipients is not None else None
            if records and one_call_each(held, records):
                joined = {r.index: r.name for r in records if r.recipient.outcome == JOINED}
        except Exception as exc:      # noqa: BLE001 — what the turn is could not be read
            log.warning("event=presend_turn_unreadable error=%s", type(exc).__name__)
            said = None
        parts: "list[str]" = []
        for place, call, declared in messages:
            arguments = _row_of(call)[1]
            codes = (CHECK_FAILED,) if said is None else message_problem(
                declared.tool, arguments, rules=self._rules, said=said).codes
            # A record of another pass says nothing about a call that carries another name.
            if (place in joined and isinstance(arguments, Mapping)
                    and arguments.get(declared.recipient) == joined[place]):
                codes = (ONE_CALL_EACH, *codes)
            if codes:
                parts.append(self._wording.rejected.replace("{tool}", declared.tool).replace(
                    "{why}", _why(codes, declared, self._reasons, self._wording)))
                log.info("event=presend_rejected reason=%s", codes[0])
        if not parts:
            return "", True
        return self._wording.critique.replace("{why}", "; ".join(parts)), True

    def _approves(self, ctx: Any) -> bool:
        if self._approve is None:
            return False
        try:
            return self._approve(ctx) is True
        except Exception as exc:      # noqa: BLE001 — then the judge reads it
            log.warning("event=presend_approve_failed error=%s", type(exc).__name__)
            return False

    def __getattr__(self, name: str) -> Any:
        """Every other operation of the stage is the inner's: the scope, the voice, the refusals."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


# ── the reading of a text, over the caller's words ───────────────────────────────────────────
_SENTENCE_CUT = re.compile(r"([.!?…;:\n—])")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
#: The markers the pipeline writes for the executor ("[PENDING CONFIRMATION]"): never words for a
#: person.
_MARKER = re.compile(r"\[[A-ZÀ-Ý][A-ZÀ-Ý _]{2,}[^\]\n]{0,40}\]")


@dataclass(frozen=True)
class TextPatterns:
    """The words of one language, for :func:`text_findings`. All of them are the caller's.

    * ``instruction``: an order about how to WRITE the message, which is meant for the executor.
    * ``announces``: the message says that some content comes with it.
    * ``content``: a figure, an hour, a list: content that is there.
    * ``about``: the nouns of what is announced. A sentence that names them points at the content.
    * ``courtesy``: greeting and closing words, as ``fold`` writes them.
    * ``verbs`` and ``verb_ending``: what makes a sentence say something.
    * ``question_word`` with ``question_leads`` before it, or ``question_verbs`` up to
      ``question_reach`` words after it: a question inside a sentence.
    * ``min_words``: how many words outside the courtesy a sentence needs to be content.
    """

    instruction: "re.Pattern[str]"
    announces: "re.Pattern[str]"
    content: "re.Pattern[str]"
    about: "re.Pattern[str]"
    courtesy: "frozenset[str]"
    verbs: "frozenset[str]"
    verb_ending: "re.Pattern[str]"
    question_word: str
    question_leads: "frozenset[str]"
    question_verbs: "frozenset[str]"
    fold: "Callable[[str], str]"
    question_reach: int = 3
    min_words: int = 3


def text_findings(text: str, said: TurnSaid, *, patterns: TextPatterns,
                  same_language: "Callable[[str, TurnSaid], Any]") -> "list[str]":
    """What is wrong with a text somebody else is going to read, as codes in a fixed order:

    ``truncated`` (it ends cut), ``executor_instruction``, ``announces_without_content`` (it says that
    something comes with it and brings nothing), ``questions_without_content`` (two questions or more
    and no fact: the person's own question, passed on), ``wrong_language`` and ``internal_jargon`` (a
    marker of the pipeline, or the name of a tool of this turn).

    ``[]`` says that none of these was found, not that the message is right. ``same_language`` answers
    ``True`` for a text in the language of the turn; anything else is the wrong one."""
    found: "list[str]" = []
    if text.rstrip().endswith(("…", "...")):
        found.append("truncated")
    if patterns.instruction.search(text):
        found.append("executor_instruction")
    has_content = bool(patterns.content.search(text))
    if patterns.announces.search(text) and not has_content and not _says_it_after(text, patterns):
        found.append("announces_without_content")
    if text.count("?") >= 2 and not has_content:
        found.append("questions_without_content")
    if same_language(text, said) is not True:
        found.append("wrong_language")
    names = [n for n in said.tools if n and "_" in n]
    if _MARKER.search(text) or any(re.search(rf"\b{re.escape(n)}\b", text) for n in names):
        found.append("internal_jargon")
    return found


def _says_it_after(text: str, patterns: TextPatterns) -> bool:
    """Does content follow the LAST announcement? A sentence of ``min_words`` words that are not
    courtesy, which asks something or has a verb, and does not point at the content instead."""
    *_earlier, last = patterns.announces.finditer(text)      # the caller has found one
    # [the rest of the announcing sentence, cut, sentence, cut, sentence, …]
    parts = _SENTENCE_CUT.split(text[last.end():])
    if not patterns.about.search(parts[0]) and _asks_inside(_words(parts[0]), patterns):
        return True
    for i in range(2, len(parts), 2):
        cut = parts[i + 1] if i + 1 < len(parts) else ""
        if patterns.about.search(parts[i]):
            continue
        words = _words(parts[i])
        own = [w for w in words if patterns.fold(w) not in patterns.courtesy]
        if len(own) >= patterns.min_words and (
                cut == "?" or any(w in patterns.verbs or patterns.verb_ending.match(w) for w in own)
                or _asks_inside(words, patterns)):
            return True
    return False


def _words(sentence: str) -> "list[str]":
    return [w.lower() for w in _WORD.findall(sentence)]


def _asks_inside(words: "Sequence[str]", patterns: TextPatterns) -> bool:
    """Is there a question inside the sentence ("... and ask whether you are coming")?"""
    for i, word in enumerate(words):
        if word != patterns.question_word:
            continue
        after = words[i + 1:]
        led = i > 0 and words[i - 1] in patterns.question_leads
        verb = any(w in patterns.question_verbs for w in after[:patterns.question_reach + 1])
        own = sum(patterns.fold(w) not in patterns.courtesy for w in after)
        if (led or verb) and own >= patterns.min_words:
            return True
    return False
