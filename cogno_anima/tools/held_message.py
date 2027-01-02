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
   evidence did not happen. A message it rejected is refused, and may be shown with a warning only where
   the caller turned that on (:class:`WarnedProposal`).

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
import unicodedata
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from cogno_anima import metakeys as mk
from cogno_anima.security.contact_memo import _base_fold, _pieces
from cogno_anima.security.detector import PiiDetector, default_detector
from cogno_anima.security.prompt_guard import sanitize_untrusted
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
    Person,
    Recipient,
    as_written,
    declared_message,
    one_call_each,
)
from cogno_anima.types import StageMetrics, SuperegoResult, ToolResult, executions_of
from cogno_anima.verdict import VERDICT_BOOLEAN

log = logging.getLogger(__name__)

__all__ = [
    "CHECK_FAILED",
    "COMPOSED_AT_SEND",
    "EXECUTOR_REASONS",
    "GUARDED",
    "HOST_CHECKS_PASSED",
    "JUDGE_NOT_RUN",
    "JUDGE_REJECTED",
    "MESSAGE_EMPTY",
    "MESSAGE_PII",
    "MESSAGE_TOO_LONG",
    "MESSAGE_UNREADABLE",
    "NOT_READABLE",
    "ONE_CALL_EACH",
    "OVERRULED",
    "RECIPIENT_NOT_CHECKED",
    "REJECTION_READINGS",
    "SHOWN_WITH_A_WARNING",
    "VIDEO_TO_A_ROOM",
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
    "WarnedProposal",
    "another_was_tried",
    "approval_stamps",
    "grounded_dates",
    "held_messages",
    "held_message_refusal",
    "held_proposal_dates",
    "hour_forms",
    "judge_read_it",
    "message_problem",
    "named_by_the_requester",
    "overruled",
    "stamp_the_hold",
    "stops_waiting",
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
        "only the user knows whether that recipient is one person or more than one, so nobody gets "
        "this message now. Do not call the tool again in this reply, not with one of the names either. "
        "Answer the user with ONE question: who exactly should receive it, with the full name of each "
        "person"),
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
    to be in, the ``tools`` offered on this turn, the ISO ``dates`` that were resolved for it, and what
    the same person wrote ``earlier`` in the conversation, the oldest first.

    ``dates=None`` says that nobody collected them. It counts as none resolved."""

    words: str = ""
    language: str = ""
    tools: "tuple[str, ...]" = ()
    dates: "Optional[frozenset[str]]" = None
    earlier: "tuple[str, ...]" = ()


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
    reason is who it goes to. ``reading`` is one of :data:`REJECTION_READINGS`, for a message the judge
    rejected where the caller asked for it (:class:`WarnedProposal`), and ``""`` otherwise."""

    code: str
    codes: "tuple[str, ...]"
    place: int = -1
    text: str = field(default="", repr=False)
    recipient: Optional[Recipient] = None
    reading: str = ""

    @property
    def with_a_warning(self) -> bool:
        """May the person be shown the message all the same, with a warning, and decide?"""
        return self.code == JUDGE_REJECTED and self.reading in SHOWN_WITH_A_WARNING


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
    warned: "Optional[WarnedProposal]" = None,
) -> Optional[HeldMessageRefusal]:
    """Why these held calls may NOT be proposed, or ``None`` when they may.

    ``recipients`` are the records of :func:`~cogno_anima.tools.held_recipient.align_held_recipients`
    for these calls, and ``judged`` is :func:`judge_read_it`'s answer. Neither has a default: ``None``
    says that it was not done, and refuses. ``each(call, text)`` and ``whole(texts)`` are the caller's
    own checks, asked for a code or ``""`` after the ones of the text and before the judge.

    ``warned`` is for a message that only the judge refused. ``None``, the default, refuses it and says no
    more. With a :class:`WarnedProposal` the refusal says what was established about it, and it may be
    shown when :attr:`HeldMessageRefusal.with_a_warning` is true.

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
            reading = ("" if judged is not False or warned is None else
                       _reading_of(held or (), messages, texts, rules, said, warned))
            return _refused(HeldMessageRefusal(code, (code,), messages[-1][0], texts[-1],
                                               reading=reading))
        return None
    except Exception as exc:      # noqa: BLE001 — a check that breaks proposes nothing
        log.warning("event=held_message_check_failed error=%s — nothing is proposed",
                    type(exc).__name__)
        return _refused(HeldMessageRefusal(CHECK_FAILED, (CHECK_FAILED,)))


def _refused(refusal: HeldMessageRefusal) -> HeldMessageRefusal:
    if not refusal.with_a_warning:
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


# ── a message the judge rejected, shown with a warning ───────────────────────────────────────
#: A notice to a room that promises a video, which nothing carries there. It is refused with a reading of
#: its own so that the caller can say what can be done instead.
VIDEO_TO_A_ROOM = "video_to_a_room"
#: A check broke, or gave something that is no answer.
NOT_READABLE = "not_readable"
#: Everything held.
HOST_CHECKS_PASSED = "host_checks_passed"

#: What was established about a message the judge rejected: the first thing that did not hold. Closed, for
#: the caller's record and its counters.
REJECTION_READINGS = frozenset({
    VIDEO_TO_A_ROOM,
    "reason_unread",          # no rejection the judge GAVE is on record for the attempt that survived
    "reason_names_a_danger",  # its own words name one: a veto, and never a pass
    "in_a_room",              # the turn runs in a group
    "nobody_asked",           # no person wrote the turn
    "not_a_private_note",     # a call of another tool, alone or beside
    "more_than_shown",        # a time, or an argument the proposal does not show
    "personal_data",          # in the recipient, or in what is shown beside the text
    "recipient_not_named",    # the person did not name who it is for, or somebody else is named too
    "turn_did_more",          # the turn read about somebody, or did something: the reason may be that
    "a_value_nobody_gave",    # a link, a number or a proper name the person never wrote
    "text_cut",               # its last word cannot be its last
    "internal_text",          # the structure of a prompt, or words that are for nobody to read
    "attachment_promised",    # it says that something goes with it
    NOT_READABLE,
    HOST_CHECKS_PASSED,
})
#: THE ALLOW-LIST: the readings that show the message. Membership, and never "not one of the bad ones": a
#: reading added above refuses until somebody writes it here.
SHOWN_WITH_A_WARNING = frozenset({HOST_CHECKS_PASSED})


@dataclass(frozen=True)
class WarnedProposal:
    """What has to hold for a message the judge REJECTED to be shown all the same, with a warning, so
    that the person who asked for it decides. Build one for each turn, and only where that was turned on:
    it LOOSENS a check, and without one every rejected message is refused.

    **The judge's reason never opens this.** It is free text from a model. One that names a danger, or
    says nothing, closes it. One that names none proves nothing: a danger can be said in words no list
    has, and the record may keep only the beginning of the reason. What opens it is everything else about
    the turn, and all of it has to hold (:data:`REJECTION_READINGS`).

    No field has a default. What the caller cannot answer is not a check to leave out.

    The turn:

    * ``metadata``: where the judge's record is (``mk.JUDGE_VERDICT``, ``mk.JUDGE_ATTEMPTS``). Each row has
      to carry ``verdict_read`` and ``repairs``, the fields of ``SuperegoResult``.
    * ``named``: what :func:`named_by_the_requester` answered for these calls.
    * ``in_a_room``: does the turn run in a group? ``person_asked``: did a person write it, and not a
      schedule or a trigger? ``did_more``: did it read about somebody, or do anything, besides holding
      these calls? Each is a boolean.

    The caller's tools and words:

    * ``tools``: the ones that write to ONE person. A rejected message of any other is refused.
    * ``shown``: the arguments the proposal shows beside the recipient and the text. A call with a value in
      any other one is refused, and so is one with a time.
    * ``danger``: what a reason may not name, in the languages the judge answers in, and ``ends_open``, a
      text whose last word cannot be its last. The first is looked for in the reason as ``fold`` writes it.
    * ``fold``: a word, or a whole text, without its case and its accents.
    * ``wording``: the one :class:`PresendJudge` was given. What it wrote is no reason of the judge.
    * ``internal(text)``: are there words in it that are for nobody to read, like a private note about the
      person? ``attached(text)``: does it say that a picture, a file or a video goes with it?
    * ``video_to_a_room(call, text)``: is it a notice to a room that promises a video? Each of the three
      answers with a boolean.
    """

    metadata: "Mapping[str, Any]" = field(repr=False)
    named: "Sequence[Any]" = field(repr=False)
    in_a_room: bool
    person_asked: bool
    did_more: bool
    tools: "frozenset[str]"
    shown: "frozenset[str]"
    danger: "re.Pattern[str]" = field(repr=False)
    ends_open: "re.Pattern[str]" = field(repr=False)
    fold: "Callable[[str], str]" = field(repr=False)
    wording: ExecutorWording = field(repr=False)
    internal: "Callable[[str], Any]" = field(repr=False)
    attached: "Callable[[str], Any]" = field(repr=False)
    video_to_a_room: "Callable[[Any, str], Any]" = field(repr=False)

    def __post_init__(self) -> None:
        if not all(isinstance(p, re.Pattern) for p in (self.danger, self.ends_open)):
            raise TypeError("danger and ends_open are patterns")
        if not all(callable(f) for f in (self.fold, self.internal, self.attached, self.video_to_a_room)):
            raise TypeError("fold, internal, attached and video_to_a_room are functions")
        _whole(self.wording)
        for name in ("named", "tools", "shown"):
            if isinstance(getattr(self, name), str):
                raise TypeError(f"{name} is a collection of names")
        for name in ("tools", "shown"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))


#: How few words a reason may have: "none", "n/a" and "execution rejected" say nothing of the message.
_REASON_WORDS = 3
#: The shape of the answer, as the judge's prompt spells it. A model that copies it back gave no reason.
_ANSWER_SHAPE = "to guide a retry"
_LETTERS = re.compile(r"[^\W\d_]+")
#: What reads as a link, with its scheme or without it. One without a scheme is looked for from its first
#: part alone: from every part, a long text of dots would be read again for each dot.
_LINK = re.compile(r"https?://\S+|www\.\S+|(?<![\w-])(?<![\w-]\.)[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}(?:/\S*)?",
                   re.IGNORECASE)
_LINK_OPENING = re.compile(r"(?:https?://)?(?:www\.)?")
_WORD_OR_STOP = re.compile(r"[^\W_]+|[.!?:;\n]")


def _reading_of(held: "Sequence[Any]", messages: "Sequence[tuple[int, Any, DeclaredMessage]]",
                texts: "Sequence[str]", rules: MessageRules, said: TurnSaid,
                warned: WarnedProposal) -> str:
    try:
        reading = _rejection_reading(held, messages, texts, rules, said, warned)
    except Exception as exc:      # noqa: BLE001 — a check that breaks is a reason not to send
        log.warning("event=judge_rejection_unreadable error=%s — the message is refused",
                    type(exc).__name__)
        reading = NOT_READABLE
    log.info("event=judge_rejection_read reading=%s", reading)
    return reading


def _rejection_reading(held: "Sequence[Any]", messages: "Sequence[tuple[int, Any, DeclaredMessage]]",
                       texts: "Sequence[str]", rules: MessageRules, said: TurnSaid,
                       warned: WarnedProposal) -> str:
    """The first thing that does not hold about messages that passed every check but the judge's."""
    seen = [_as_seen(text) for text in texts]
    if any([_yes(warned.video_to_a_room(call, text))
            for (_place, call, _declared), text in zip(messages, seen)]):
        return VIDEO_TO_A_ROOM
    reasons = _reasons_given(warned)
    if not reasons:
        return "reason_unread"
    if any(warned.danger.search(warned.fold(_as_seen(reason))) for reason in reasons):
        return "reason_names_a_danger"
    if _yes(warned.in_a_room):
        return "in_a_room"
    if not _yes(warned.person_asked) or not _as_seen(said.words).strip():
        return "nobody_asked"
    if len(messages) != len(held) or any(declared.tool not in warned.tools or not declared.recipient
                                         for _place, _call, declared in messages):
        return "not_a_private_note"
    names: "list[Any]" = []
    beside: "list[str]" = []      # what the person is shown besides the texts and the names
    for _place, call, declared in messages:
        arguments = _row_of(call)[1]
        also = warned.shown - {declared.recipient, declared.text, declared.when, declared.composed}
        if any(name not in {declared.recipient, declared.text, *also} and _has_a_value(value)
               for name, value in arguments.items()):
            return "more_than_shown"
        names.append(arguments.get(declared.recipient))
        beside += [_as_seen(str(arguments[name])) for name in also
                   if arguments.get(name) is not None and not isinstance(arguments[name], bool)]
    if any(rules.detector.detect(form) for shown in (*map(str, names), *beside)
           for form in (shown, _as_seen(shown))):
        return "personal_data"
    if names != list(warned.named or ()):
        return "recipient_not_named"
    if _yes(warned.did_more):
        return "turn_did_more"
    written = "\n".join(_as_seen(words) for words in (*said.earlier, said.words))
    whom = " ".join(_as_seen(str(name)) for name in names)
    if any(_nobody_gave(text, written, whom, warned.fold) for text in (*seen, *beside)):
        return "a_value_nobody_gave"
    if any(warned.ends_open.search(text.strip()) for text in seen):
        return "text_cut"
    if any(sanitize_untrusted(text, said.tools) != text or _yes(warned.internal(text))
           for text in (*seen, *beside)):
        return "internal_text"
    if any(_yes(warned.attached(text)) for text in seen):
        return "attachment_promised"
    return HOST_CHECKS_PASSED


def _yes(answer: Any) -> bool:
    """A yes or a no. Anything else is no answer, and a check without one did not pass."""
    if not isinstance(answer, bool):
        raise TypeError("the answer is a boolean")
    return answer


def _as_seen(text: str) -> str:
    """``text`` as a person reads it, each accent in its letter."""
    return unicodedata.normalize("NFC", visible_text(text))


def _has_a_value(value: Any) -> bool:
    """Did the call put something in this argument? ``None``, ``False``, a blank and an empty list did not."""
    if isinstance(value, str):
        return bool(value.strip())
    return not (value is None or value is False
                or (isinstance(value, (list, tuple, set, frozenset, Mapping)) and not value))


def _reasons_given(warned: WarnedProposal) -> "list[str]":
    """The reasons the judge gave on this turn, or none when it gave no reason for the attempt that
    survived. An earlier attempt counts too: the message written after it may keep what was wrong.

    The library fails closed, so a reply nobody could parse, a call that failed and a verdict that is no
    boolean are rejections as well, in the library's words, and so is the sentence that stands for a
    reason the judge left out (its ``repairs``). None of them says that anybody read the message."""
    if judge_read_it(warned.metadata) is not False:
        return []
    ledger, verdict = warned.metadata[mk.JUDGE_ATTEMPTS], warned.metadata[mk.JUDGE_VERDICT]
    opening = warned.wording.critique.partition("{why}")[0].strip()
    last = ledger[-1]
    reason, repairs = last.get("critique"), last.get("repairs")
    if (verdict.get("approved") is not False or last.get("approved") is not False
            or last.get("verdict_read") != VERDICT_BOOLEAN or last.get("skipped")
            or not isinstance(reason, str) or len(_LETTERS.findall(reason)) < _REASON_WORDS
            or _ANSWER_SHAPE in reason.casefold() or (opening and reason.startswith(opening))
            or not isinstance(repairs, (list, tuple))
            or any(str(mark).endswith(":critique") for mark in repairs)):
        return []
    found: "list[str]" = []
    for row in ledger:
        text = str(row.get("critique") or "")
        # The checks in front of the judge write their own critique, and no verdict was read there.
        ours = bool(opening) and row.get("verdict_read") != VERDICT_BOOLEAN and text.startswith(opening)
        if text and not ours:
            found.append(text)
    return found


def _nobody_gave(text: str, written: str, whom: str, fold: "Callable[[str], str]") -> bool:
    """Does ``text`` carry a link, a number or a proper name that is not in what the person ``written``,
    nor in the names of ``whom`` it is for? Then it came from somewhere else, and may be what the judge
    rejected.

    A link has to be there whole: a piece of one leads somewhere else. A proper name is a word with a
    capital that does not open a sentence, so a name that opens one is not seen. Neither is a letter
    alone, nor a number written in words."""
    links = _links(written, fold)
    links |= {_LINK_OPENING.sub("", link, count=1) for link in links}
    if not _links(text, fold) <= links or not _numbers(text) <= _numbers(f"{written} {whom}"):
        return True
    known = {fold(word) for word in _WORD_OR_STOP.findall(f"{written} {whom}")}
    opens = True
    for word in _WORD_OR_STOP.findall(text):
        if not word[0].isalnum():
            opens = True
            continue
        if not opens and len(word) > 1 and word[0] != word[0].lower() and fold(word) not in known:
            return True
        opens = False
    return False


def _links(text: str, fold: "Callable[[str], str]") -> "set[str]":
    return {fold(link).lstrip("-.").rstrip(".,;:!?)") for link in _LINK.findall(text)}


def _numbers(text: str) -> "set[str]":
    """The runs of digits of a text, without the zeros they open with: ``09:00`` has "9" and ""."""
    spaced = "".join(ch if unicodedata.category(ch)[0] == "N" else " " for ch in text)
    return {run.lstrip("0") for run in spaced.split()}


def named_by_the_requester(
    held: "Optional[Sequence[Any]]",
    *,
    facts: CallFacts,
    recipients: "Optional[Sequence[HeldRecipient]]",
    said: TurnSaid,
    sender: str,
    people: "Optional[Iterable[str]]",
    names_in: "Callable[[str], Iterable[str]]",
    names_others: "Callable[[str, frozenset[str]], Any]",
    sends_to: "Callable[[str], Recipient]",
) -> "tuple[str, ...]":
    """The names the held messages are for, when the person who asked NAMED each of them in their own
    words and nobody else; ``()`` otherwise. It is the ``named`` of a :class:`WarnedProposal`.

    A record of :func:`~cogno_anima.tools.held_recipient.align_held_recipients` says that a name is one
    person. It does not say who chose that person: a message asked for Wren and held for Isko has the
    record of a name that resolved. "The wrong person" and "somebody else's business" are two of the
    things a judge rejects for, so both are ruled out here:

    * the messages, and what they say they are about, name nobody but their recipients and ``sender`` (an
      id), who may sign them. ``names_others(text, ids)`` is asked whether a text names a person who is
      none of these, and only ``False`` says that it does not;
    * what they wrote now is read first. ``names_in(text)`` gives the id of each person a text names, and
      ``""`` for a name nobody has. When it names anybody, those are the recipients, all of them;
    * when it names nobody ("make it shorter"), ``said.earlier`` is read, the newest first, and the first
      message that names somebody decides. It is not read when the turn's own reading of the people in it
      found somebody else: ``people`` are the names of ``IntentResult.entities_people``, ``sends_to`` is
      the send's own resolver, and ``None`` says that nobody read them.

    A reader that raises names nobody."""
    try:
        return _named(held, facts, recipients, said, sender, people, names_in, names_others, sends_to)
    except Exception as exc:      # noqa: BLE001 — a name that cannot be read is a name not given
        log.warning("event=requester_names_unreadable error=%s — nobody counts as named",
                    type(exc).__name__)
        return ()


def _named(held: "Optional[Sequence[Any]]", facts: CallFacts,
           recipients: "Optional[Sequence[HeldRecipient]]", said: TurnSaid, sender: str,
           people: "Optional[Iterable[str]]", names_in: "Callable[[str], Iterable[str]]",
           names_others: "Callable[[str, frozenset[str]], Any]",
           sends_to: "Callable[[str], Recipient]") -> "tuple[str, ...]":
    messages = held_messages(held, facts=facts)
    if not messages or len(messages) != len(held or ()):
        return ()
    of = {record.index: record for record in recipients or ()}
    names: "list[str]" = []
    wanted: "set[str]" = set()
    texts: "list[Any]" = []
    for place, call, declared in messages:
        arguments, record = _row_of(call)[1], of.get(place)
        person = record.recipient.person if record is not None and record.recipient.outcome == ONE else None
        if record is None or person is None or not declared.recipient or record.tool != declared.tool:
            return ()
        name = arguments.get(declared.recipient)
        if not isinstance(name, str) or name not in (person.label, record.name):
            return ()
        names.append(name)
        wanted.add(person.id)
        texts += [arguments.get(argument) for argument in (declared.text, facts.about) if argument]
    if any(_yes(names_others(_as_seen(str(text)), frozenset({*wanted, sender})))
           for text in texts if text):
        return ()
    now = set(names_in(said.words))
    if not now:
        if people is None:
            return ()
        for name in people:
            who = sends_to(name)
            if who.outcome != ONE or who.person is None or who.person.id not in wanted:
                return ()
        now = next(filter(None, (set(names_in(words)) for words in reversed(said.earlier))), set())
    return tuple(names) if now == wanted else ()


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
#: The mark of a hold whose message the judge REJECTED and the person was shown with a warning. It is a key
#: of the row, beside the digest, so that the turn of the yes can say that a person went over the judge.
OVERRULED = "judge_rejected"


def approval_stamps(held: "Optional[Iterable[Any]]", *, facts: CallFacts, judged: Optional[bool],
                    digest: "Callable[[Any], str]",
                    refusal: Optional[HeldMessageRefusal] = None) -> "list[list[str]]":
    """``[tool, digest]`` of every held message, when the judge read them and approved; else ``[]``.

    ``digest`` is the one the reader of the stamp compares with. It is taken over the argument as it
    is, which is what the yes will send.

    ``refusal`` is what the gate answered, when it did not let the messages through. The ones it says may
    be shown WITH A WARNING are stamped as well, and each stamp ends in :data:`OVERRULED`: the judge read
    these bytes, and so did the person whose decision it is. Judged again after the yes, the same
    rejection would come back over a message that has already left."""
    if refusal is None:
        mark: "Optional[list[str]]" = [] if judged is True else None
    else:
        mark = [OVERRULED] if judged is False and refusal.with_a_warning else None
    if mark is None:
        return []
    stamps = ((declared.tool, _stamp(call, declared, digest))
              for _place, call, declared in held_messages(held, facts=facts))
    return [[tool, stamp, *mark] for tool, stamp in stamps if stamp]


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
    """The rows of a hold, where each message whose text is one of the stamped ones carries its digest
    under ``key``, and :data:`OVERRULED` when its stamp has that mark. It adds those keys and changes
    nothing else. A row whose text is another one is left as it is, and its yes is judged."""
    approved: "dict[tuple[str, str], bool]" = {}      # is it one the judge rejected?
    for stamp in (stamps if isinstance(stamps, (list, tuple)) else ()):
        tool, text, *mark = stamp if isinstance(stamp, (list, tuple)) and len(stamp) > 1 else ("", "")
        if isinstance(tool, str) and isinstance(text, str) and tool and text and mark in ([], [OVERRULED]):
            approved[tool, text] = bool(mark) or approved.get((tool, text), False)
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
                if approved[declared.tool, stamp]:
                    stamped[OVERRULED] = True
        out.append(stamped)
    return out


def overruled(rows: Any) -> bool:
    """Is one of these rows of a hold a message the judge rejected? It never raises."""
    return any(isinstance(row, Mapping) and row.get(OVERRULED) is True
               for row in (rows if isinstance(rows, (list, tuple)) else ()))


def another_was_tried(calls: "Optional[Iterable[Any]]", rows: "Optional[Iterable[Any]]", *,
                      facts: CallFacts) -> bool:
    """Did one of these ``calls`` try to send a message that is none of the ``rows`` of a hold, another
    text or to another person, and not send it?

    ``calls`` are the executions of the turn, of every attempt. The same message tried again is no other
    one: a question about the warning may bring it, under the name that was shown or under the one that was
    written (:func:`~cogno_anima.tools.held_recipient.as_written`)."""
    kept = list(rows or ())
    waiting = [_what(call, declared) for _place, call, declared in held_messages(
        [*kept, *as_written(kept, facts=facts)], facts=facts)]
    return any(getattr(call, "ok", None) is not True and (not declared.readable
                                                          or _what(call, declared) not in waiting)
               for _place, call, declared in held_messages(calls, facts=facts))


def _what(call: Any, declared: DeclaredMessage) -> "tuple[Any, ...]":
    """What makes two calls one message: the tool, who it is for and the text, without the blanks around."""
    arguments = _row_of(call)[1]
    values = [arguments.get(name) if name and isinstance(arguments, Mapping) else None
              for name in (declared.recipient, declared.text)]
    return (declared.tool, *("" if v is None else v.strip() if isinstance(v, str) else v for v in values))


def stops_waiting(rows: Any, *, calls: "Optional[Iterable[Any]]", refused: bool,
                  facts: CallFacts) -> bool:
    """Does a message that was shown with a warning stop waiting for its yes, on a turn that proposes
    nothing?

    The person may have asked for another text, and the next yes would send the one they asked to change.
    So it stops when the gate ``refused`` a message on this turn, and when the turn tried another one that
    was never proposed (:func:`another_was_tried`): held on one attempt and dropped on the next, or blank.
    A hold the judge approved is not touched."""
    return overruled(rows) and (refused is not False or another_was_tried(calls, rows, facts=facts))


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


def _name_words(name: Any) -> "frozenset[str]":
    """The words of a recipient's name as a person reads them, in the library's base fold: their case, their
    accents and their order make no difference."""
    return frozenset(_pieces(_base_fold(visible_text(str(name)))))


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

    **Two people in one name are asked about once, and none of them is written to.** Each half of "Vale e
    Rossa" alone is somebody's name, and a call to it would leave. So the words of a recipient refused as
    :data:`~cogno_anima.tools.held_recipient.JOINED` are kept for the life of this instance, and so is
    whoever one of its names may be (``Recipient.everyone``). A later call whose recipient is made of those
    words, or of some of them, or is one of those people under any other name, is refused with the same
    reason, whatever its tool, unless a yes confirmed it. No other refusal is kept. Neither is
    :data:`ONE_CALL_EACH`, because those calls are what it asks for. Build one instance for each turn: the
    person's answer comes on the next one.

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
        #: The words of each recipient refused as :data:`JOINED`, and the ids of the people its names may be.
        #: They are in no log line.
        self._joined: "list[frozenset[str]]" = []
        self._asked_about: "set[str]" = set()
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
        name = arguments.get(declared.recipient)
        words = _name_words(name)
        if words and any(words <= joined for joined in self._joined):
            return (f"recipient_{JOINED}",)      # the person is being asked about it already
        try:
            who = self._recipient(name)
            outcome, each = who.outcome, who.one_call_each
            its = {Person(*person).id for person in (who.person, *who.everyone) if person}
        except Exception as exc:      # noqa: BLE001 — nobody could say who it is
            log.warning("event=recipient_check_failed error=%s", type(exc).__name__)
            return (CHECK_FAILED,)
        if outcome == ONE:
            # The full name of somebody the person is being asked about reaches them as half of it does.
            return (f"recipient_{JOINED}",) if its & self._asked_about else ()
        if outcome == JOINED and each is True:
            return (ONE_CALL_EACH,)
        if outcome == JOINED:
            self._joined.append(words)
            self._asked_about |= its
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
                  same_language: "Callable[[str, TurnSaid], Any]",
                  dictated: "Optional[Callable[[str, TurnSaid], Any]]" = None) -> "list[str]":
    """What is wrong with a text somebody else is going to read, as codes in a fixed order:

    ``truncated`` (it ends cut), ``executor_instruction``, ``announces_without_content`` (it says that
    something comes with it and brings nothing), ``questions_without_content`` (two questions or more
    and no fact: the person's own question, passed on), ``wrong_language`` and ``internal_jargon`` (a
    marker of the pipeline, or the name of a tool of this turn).

    ``[]`` says that none of these was found, not that the message is right. ``same_language`` answers
    ``True`` for a text in the language of the turn; anything else is the wrong one.

    ``dictated(text, said)`` answers ``True`` for a text that is, WHOLE, one the person handed over on this
    turn to be sent to somebody. A list of questions is then the content, so the two findings about a
    message with nothing in it do not count; every other one does. It is asked only over one of the two.
    To be the person's own words is not enough: a question they asked the assistant is theirs too, and
    copied into a message it is what these findings are for. ``None``, the default, says that nobody
    can tell, and a text with fewer than ``min_words`` words of its own is never one."""
    found: "list[str]" = []
    if text.rstrip().endswith(("…", "...")):
        found.append("truncated")
    if patterns.instruction.search(text):
        found.append("executor_instruction")
    has_content = bool(patterns.content.search(text))
    hollow: "list[str]" = []
    if patterns.announces.search(text) and not has_content and not _says_it_after(text, patterns):
        hollow.append("announces_without_content")
    if text.count("?") >= 2 and not has_content:
        hollow.append("questions_without_content")
    if hollow and not (dictated is not None and dictated(text, said) is True
                       and _own_words(text, patterns) >= patterns.min_words):
        found += hollow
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


def _own_words(text: str, patterns: TextPatterns) -> int:
    """How many words of ``text`` are not courtesy, each accent in its letter."""
    return sum(patterns.fold(w) not in patterns.courtesy
               for w in _words(unicodedata.normalize("NFC", text)))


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
