"""`tools.held_message`: a message to another person is checked before anybody says yes to it.

One list of checks and three doors that run it: before the proposal, in front of the judge, and at the
execution. The people, tools, words and hours are invented; the patterns are a small English set, and
stand for the ones a host brings.
"""

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import replace
from datetime import datetime, time
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.security.detector import PiiDetector
from cogno_anima.tools import ToolPolicyDispatcher
from cogno_anima.tools.asked_clock import ClockReaders
from cogno_anima.tools.held_message import (
    CHECK_FAILED,
    COMPOSED_AT_SEND,
    EXECUTOR_REASONS,
    GUARDED,
    JUDGE_NOT_RUN,
    JUDGE_REJECTED,
    MESSAGE_EMPTY,
    MESSAGE_PII,
    MESSAGE_TOO_LONG,
    MESSAGE_UNREADABLE,
    ONE_CALL_EACH,
    RECIPIENT_NOT_CHECKED,
    WHEN_IN_TEXT,
    WHEN_INCOMPLETE,
    WHEN_NOT_ACCEPTED,
    WHEN_UNGROUNDED,
    ExecutorWording,
    HeldMessageRefusal,
    MessageProblem,
    MessageRules,
    PresendJudge,
    TextPatterns,
    ThirdPartyMessageDispatcher,
    TurnSaid,
    another_was_tried,
    approval_stamps,
    grounded_dates,
    held_message_refusal,
    held_messages,
    held_proposal_dates,
    hour_forms,
    judge_read_it,
    message_problem,
    stamp_the_hold,
    text_findings,
)
from cogno_anima.tools.held_recipient import (
    JOINED,
    NOBODY,
    ONE,
    OTHER_COMPANY,
    SELF,
    SEVERAL,
    TOO_MANY,
    UNREADABLE,
    HeldRecipient,
    Person,
    Recipient,
    align_held_recipients,
    split_unresolved,
    stamp_recipients,
)
from cogno_anima.types import StageMetrics, SuperegoResult, ToolResult
from tests.unit.test_held_recipient import (
    GROUP_TOOL,
    JOINS,
    ME,
    PEOPLE,
    PLAIN_TOOL,
    TEXT_TOOL,
    Facts,
    the_send,
)

TEXT = "The tide is in and the kites are dry."
PHONE = "Call me on (11) 98765-4321 tonight."
SECRET = "zzkestrelzz"
WREN = Person("p1", "Wren Oduya", "harbour")


def _when(text: str) -> "datetime | None":
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def _written(clause: str) -> "list[Any]":
    return [(int(d), int(m), None) for d, m in re.findall(r"\b(\d{1,2})/(\d{1,2})\b", clause)]


READERS = ClockReaders(mentions=lambda clause, today: [], written=_written, when=_when)


def _raises(*_: Any, **__: Any) -> Any:
    raise RuntimeError(SECRET)


def _rules(**over: Any) -> MessageRules:
    given: "dict[str, Any]" = {"facts": Facts(), "readers": READERS, "accepts_when": lambda moment: True,
                               "guard": lambda text: text, "findings": lambda text, said: (),
                               "max_chars": 200, **over}
    return MessageRules(**given)


SAID = TurnSaid(words="tell Wren the tide is in", dates=frozenset({"2031-05-04"}))


def _args(**over: Any) -> "dict[str, Any]":
    return {"to": "Wren Oduya", "text": TEXT, **over}


def _problem(arguments: Any, tool: str = TEXT_TOOL, said: TurnSaid = SAID, check_day: Any = True,
             **over: Any) -> MessageProblem:
    return message_problem(tool, arguments, rules=_rules(**over), said=said, check_day=check_day)


# ── the rules are whole ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("missing", ["facts", "readers", "accepts_when", "guard", "findings",
                                     "max_chars"])
def test_what_decides_has_no_default(missing):
    given = {"facts": Facts(), "readers": READERS, "accepts_when": bool, "guard": str,
             "findings": list, "max_chars": 9}
    given.pop(missing)
    with pytest.raises(TypeError):
        MessageRules(**given)


@pytest.mark.parametrize("over", [
    {"accepts_when": True}, {"guard": None}, {"findings": ()}, {"hours": "9h"},
    {"addressed_elsewhere": GROUP_TOOL}, {"max_chars": 0}, {"max_chars": True}, {"max_chars": None},
    {"max_chars": 1.5}], ids=["accepts", "guard", "findings", "hours", "bare_text", "zero", "true",
                              "none", "float"])
def test_rules_nobody_can_use_are_not_built(over):
    with pytest.raises((TypeError, ValueError)):
        _rules(**over)


# ── the text ─────────────────────────────────────────────────────────────────────────────────

def test_a_message_with_nothing_wrong():
    assert _problem(_args(text=f"  {TEXT}\n")) == MessageProblem((), TEXT, None)


@pytest.mark.parametrize("arguments, code", [
    (None, MESSAGE_UNREADABLE), ("text", MESSAGE_UNREADABLE), ([("text", TEXT)], MESSAGE_UNREADABLE),
    (_args(text=7), MESSAGE_UNREADABLE), (_args(text=0), MESSAGE_UNREADABLE), (_args(text=[TEXT]), MESSAGE_UNREADABLE),
    ({"to": "Wren Oduya"}, MESSAGE_EMPTY), (_args(text=None), MESSAGE_EMPTY),
    (_args(text=" \n "), MESSAGE_EMPTY), (_args(text="\u200b\u2060"), MESSAGE_EMPTY),
    (_args(text="\u3164"), MESSAGE_EMPTY),
    (_args(as_poem=True), COMPOSED_AT_SEND), (_args(as_poem="false"), COMPOSED_AT_SEND),
    (_args(as_poem=0), COMPOSED_AT_SEND), (_args(as_poem=""), COMPOSED_AT_SEND)],
    ids=["null", "text", "pairs", "number", "zero", "list", "absent", "null_text", "blank", "zero_width",
         "filler", "mode_true", "mode_text", "mode_zero", "mode_blank"])
def test_a_text_nobody_can_confirm(arguments, code):
    assert _problem(arguments).codes == (code,)


@pytest.mark.parametrize("flag", [None, False], ids=["none", "false"])
def test_the_mode_that_is_off_is_no_mode(flag):
    assert _problem(_args(as_poem=flag)).codes == ()


def test_a_tool_that_declares_no_text_has_none_to_read():
    facts = Facts()
    facts.delivered_text = lambda tool: ""      # type: ignore[method-assign]
    assert _problem(_args(), facts=facts).codes == (MESSAGE_UNREADABLE,)


def test_the_longest_text_goes_and_one_more_does_not():
    assert _problem(_args(text="w" * 200)).codes == ()
    long = _problem(_args(text="w" * 201), findings=_raises)
    assert long.codes == (MESSAGE_TOO_LONG,) and long.text == "w" * 201
    assert _problem(_args(text="w"), max_chars=1).codes == ()


def test_an_argument_with_no_name_is_not_what_the_tool_did_not_declare():
    nameless = {"text": TEXT, "": "2031-05-09 08:00"}
    assert _problem(nameless, tool=GROUP_TOOL) == MessageProblem((), TEXT, None)
    held = [SimpleNamespace(tool=GROUP_TOOL, arguments=nameless)]
    assert held_proposal_dates(held, facts=Facts(), read_when=_when) == ()


@pytest.mark.parametrize("text", [PHONE, PHONE.replace("98765", "98\u200b765"),
                                  "Write to wren@example.com"], ids=["phone", "split", "mail"])
def test_personal_data_never_leaves(text):
    assert _problem(_args(text=text)).codes == (MESSAGE_PII,)


def test_the_detector_is_the_callers_when_it_brings_one():
    assert _problem(_args(text=PHONE), detector=PiiDetector([])).codes == ()
    raw_only = SimpleNamespace(detect=lambda text: ["mark"] if "\u200b" in text else [])
    assert _problem(_args(text="The\u200b tide"), detector=raw_only).codes == (MESSAGE_PII,)


@pytest.mark.parametrize("guard", [lambda text: text.replace("tide", "****"), lambda text: "",
                                   lambda text: None, lambda text: True, lambda text: text + " "],
                         ids=["changed", "emptied", "none", "true", "space"])
def test_a_text_the_guard_would_change_is_refused_and_not_changed(guard):
    arguments = _args()
    assert _problem(arguments, guard=guard).codes == (GUARDED,)
    assert arguments == _args()


def test_the_callers_findings_are_the_codes():
    seen = []

    def findings(text: str, said: TurnSaid) -> "list[str]":
        seen.append((text, said))
        return ["truncated", "wrong_language"]

    assert _problem(_args(text="The\u200b tide"), findings=findings).codes == (
        "truncated", "wrong_language")
    assert seen == [("The tide", SAID)]


@pytest.mark.parametrize("over", [
    {"guard": _raises}, {"findings": _raises}, {"accepts_when": _raises}, {"hours": _raises},
    {"detector": SimpleNamespace(detect=_raises)},
    {"readers": ClockReaders(READERS.mentions, READERS.written, _raises)},
    {"readers": ClockReaders(READERS.mentions, READERS.written, lambda text: "soon")},
    {"findings": lambda text, said: None}, {"findings": lambda text, said: False}, {"findings": lambda text, said: True},
    {"findings": lambda text, said: [f"It says {SECRET}"]}, {"findings": lambda text, said: [7]},
    {"findings": lambda text, said: ["a" * 49]}],
    ids=["guard", "findings", "accepts", "hours", "detector", "when", "when_text", "codes_none",
         "codes_false", "codes_true", "codes_prose", "codes_number", "code_long"])
def test_a_check_that_breaks_has_not_passed(over, caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    problem = _problem(_args(at="2031-05-04 16:30"), **over)
    assert problem == MessageProblem((CHECK_FAILED,))
    assert SECRET not in caplog.text and "event=message_check_failed" in caplog.text


@pytest.mark.parametrize("member", ["third_party", "schedule_when"])
def test_a_catalog_that_breaks_has_not_passed(member):
    facts = Facts()
    setattr(facts, member, _raises)
    assert _problem(_args(), facts=facts).codes == (CHECK_FAILED,)


def test_the_words_are_not_in_the_repr():
    assert TEXT not in repr(_problem(_args()))
    assert TEXT not in repr(HeldMessageRefusal("empty", ("empty",), 0, TEXT))


# ── the time ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", [None, "", "  "], ids=["null", "empty", "blank"])
def test_no_time_is_a_message_for_now(raw):
    assert _problem(_args(at=raw), accepts_when=_raises) == MessageProblem((), TEXT, None)


@pytest.mark.parametrize("raw", ["tomorrow", "2031-05-04", "16:30", 0, 0.0, False, True, [], {}, 1630,
                                 "2031-02-30 09:00"],
                         ids=["word", "day", "hour", "zero", "zero_float", "false", "true", "list",
                              "object", "number", "no_such_day"])
def test_a_time_nobody_can_read_is_never_a_message_for_now(raw):
    problem = _problem(_args(at=raw))
    assert problem.codes == (WHEN_INCOMPLETE,) and problem.when is None


@pytest.mark.parametrize("answer", [False, None, 1, "yes"], ids=["false", "none", "one", "text"])
def test_only_true_accepts_the_time(answer):
    asked = []
    problem = _problem(_args(at=" 2031-05-04 16:30 "),
                       accepts_when=lambda moment: asked.append(moment) or answer)
    assert problem.codes == (WHEN_NOT_ACCEPTED,)
    assert asked == [problem.when] == [datetime(2031, 5, 4, 16, 30)]


def test_a_time_that_is_accepted_is_said_with_the_text():
    assert _problem(_args(at="2031-05-04 16:30")) == MessageProblem(
        (), TEXT, datetime(2031, 5, 4, 16, 30))


@pytest.mark.parametrize("dates", [None, frozenset(), frozenset({"2031-05-05"})],
                         ids=["not_collected", "none", "another"])
def test_a_day_nobody_resolved_is_refused(dates):
    said = TurnSaid(words="tell Wren tomorrow", dates=dates)
    assert _problem(_args(at="2031-05-04 16:30"), said=said).codes == (WHEN_UNGROUNDED,)


def test_a_day_the_person_wrote_in_digits_needs_no_resolving():
    said = TurnSaid(words="4/5", dates=None)
    assert _problem(_args(at="2031-05-04 16:30"), said=said).codes == ()


def test_a_reader_that_answers_with_another_type_has_not_read_the_time():
    clock_only = ClockReaders(READERS.mentions, READERS.written, lambda text: time(16, 30))
    problem = _problem(_args(at="2031-05-04 16:30"), readers=clock_only, check_day=False)
    assert problem.codes == (CHECK_FAILED,)


@pytest.mark.parametrize("switch, codes", [(False, ()), (0, (WHEN_UNGROUNDED,)),
                                           (None, (WHEN_UNGROUNDED,))], ids=["false", "zero", "none"])
def test_only_the_literal_false_skips_the_day(switch, codes):
    said = TurnSaid(words="tell Wren tomorrow")
    assert _problem(_args(at="2031-05-04 16:30"), said=said, check_day=switch).codes == codes


@pytest.mark.parametrize("text, words, codes", [
    ("Come at 9h.", "tell Wren to come", (WHEN_IN_TEXT,)),
    ("Come at 09:00.", "tell Wren to come", (WHEN_IN_TEXT,)),
    ("Come at 9H00.", "tell Wren to come", (WHEN_IN_TEXT,)),
    ("Come at 9\u200bh.", "tell Wren to come", (WHEN_IN_TEXT,)),
    ("The meeting is at 9h.", "the meeting is at 09:00, tell Wren", ()),
    ("Come at 19h.", "tell Wren to come", ()), ("Bring 9 hooks.", "tell Wren", ()),
    ("Come at 09:001.", "tell Wren", ())],
    ids=["hour", "minutes", "case", "split", "the_persons_own", "another_hour", "a_figure", "longer"])
def test_the_hour_of_the_send_is_not_in_the_words(text, words, codes):
    said = TurnSaid(words=words, dates=frozenset({"2031-05-04"}))
    assert _problem(_args(text=text, at="2031-05-04 09:00"), said=said).codes == codes


def test_the_hours_a_text_can_write():
    assert hour_forms(9, 0) == {"9h", "09h", "9h00", "09h00", "9:00", "09:00"}
    assert hour_forms(14, 5) == {"14h05", "14:05", "14h5"}


def test_a_tool_that_declares_no_time_carries_none():
    assert _problem({"text": TEXT, "at": "whenever"}, tool=GROUP_TOOL).codes == ()


# ── which held calls are messages ────────────────────────────────────────────────────────────

def _call(tool: str = TEXT_TOOL, **over: Any) -> Any:
    return SimpleNamespace(tool=tool, arguments=_args(**over))


def test_the_messages_are_the_calls_that_write_to_somebody():
    held = [_call(PLAIN_TOOL), _call(), {"tool": GROUP_TOOL, "arguments": {"text": TEXT}}]
    assert [(place, call) for place, call, _d in held_messages(held, facts=Facts())] == [
        (1, held[1]), (2, held[2])]
    assert held_messages(None, facts=Facts()) == []


# ── did the judge read it ────────────────────────────────────────────────────────────────────

def _judged(attempt: Any = 1, survived: Any = 1, row: Any = True, verdict: Any = True) -> Any:
    return {mk.JUDGE_ATTEMPTS: [{"attempt": 9, "approved": False}, {"attempt": attempt, "approved": row}],
            mk.JUDGE_VERDICT: {"attempts": survived, "approved": verdict}}


@pytest.mark.parametrize("metadata, answer", [
    (_judged(), True), (_judged(row=False), False), (_judged(verdict=False), False),
    (_judged(row=1), False), (_judged(verdict="true"), False), (_judged(survived=2), None),
    (_judged(survived=None, attempt=None), None), (_judged(survived=True), None),
    ({}, None), (None, None), ({mk.JUDGE_VERDICT: {"attempts": 1, "approved": True}}, None),
    ({**_judged(), mk.JUDGE_ATTEMPTS: []}, None), ({**_judged(), mk.JUDGE_ATTEMPTS: ["1"]}, None),
    ({**_judged(), mk.JUDGE_ATTEMPTS: {-1: {"attempt": 1, "approved": True}}}, None),
    ({**_judged(), mk.JUDGE_VERDICT: "approved"}, None)],
    ids=["approved", "row_no", "verdict_no", "row_one", "verdict_text", "another_attempt", "no_attempt",
         "attempt_true", "empty", "none", "no_ledger", "empty_ledger", "odd_row", "odd_ledger",
         "odd_verdict"])
def test_the_evidence_is_a_row_for_the_attempt_that_survived(metadata, answer):
    assert judge_read_it(metadata) is answer


# ── before the proposal ──────────────────────────────────────────────────────────────────────

def _record(index: int = 0, tool: str = TEXT_TOOL, outcome: str = ONE, name: str = "oduya"
            ) -> HeldRecipient:
    return HeldRecipient(index, tool, Recipient(outcome, WREN if outcome == ONE else None), name)


def _refusal(held: Any = None, **over: Any) -> "HeldMessageRefusal | None":
    given: "dict[str, Any]" = {"rules": _rules(), "said": SAID, "recipients": [_record()],
                               "judged": True, **over}
    return held_message_refusal([_call()] if held is None else held, **given)


def test_everything_right_may_be_proposed():
    assert _refusal() is None
    assert _refusal([_call(PLAIN_TOOL)], recipients=None, judged=None) is None
    assert held_message_refusal(None, rules=_rules(), said=SAID, recipients=None, judged=None) is None


@pytest.mark.parametrize("missing", ["rules", "said", "recipients", "judged"])
def test_what_was_not_done_has_to_be_said(missing):
    given = {"rules": _rules(), "said": SAID, "recipients": [_record()], "judged": True}
    given.pop(missing)
    with pytest.raises(TypeError):
        held_message_refusal([_call()], **given)


@pytest.mark.parametrize("outcome", [SELF, UNREADABLE, SEVERAL, JOINED, TOO_MANY, NOBODY, OTHER_COMPANY])
def test_a_recipient_that_is_not_one_person_is_not_proposed(outcome):
    refusal = _refusal(recipients=[_record(outcome=outcome)])
    assert refusal is not None and refusal.code == f"recipient_{outcome}" and refusal.place == 0
    assert refusal.recipient == Recipient(outcome) and refusal.text == ""


def test_of_several_reasons_about_who_the_first_is_the_sender():
    held = [_call(), _call(), _call(PLAIN_TOOL)]
    records = [_record(0, outcome=NOBODY), _record(1, outcome=SELF)]
    assert _refusal(held, recipients=records).code == f"recipient_{SELF}"
    for first, second in ((SEVERAL, JOINED), (JOINED, TOO_MANY), (JOINED, NOBODY)):
        both = [_record(0, outcome=second), _record(1, outcome=first)]
        assert _refusal(held, recipients=both).code == f"recipient_{first}"
    other = [_record(0), _record(1), _record(2, PLAIN_TOOL, NOBODY)]
    assert _refusal(held, recipients=other).code == f"recipient_{NOBODY}"


@pytest.mark.parametrize("recipients", [
    None, [], [_record(1)], [_record(0, GROUP_TOOL)],
    [HeldRecipient(0, TEXT_TOOL, Recipient(ONE), "Wren Oduya")],
    [HeldRecipient(0, TEXT_TOOL, Recipient("whoever", WREN), "Wren Oduya")],
    [HeldRecipient(0, TEXT_TOOL, Recipient(ONE, WREN._replace(label="Isko Brandt")), "brandt")]],
    ids=["none", "empty", "another_place", "another_tool", "no_person", "other_word",
         "another_name"])
def test_a_recipient_nobody_checked_is_not_proposed(recipients):
    refusal = _refusal(recipients=recipients)
    assert refusal == HeldMessageRefusal(RECIPIENT_NOT_CHECKED, (RECIPIENT_NOT_CHECKED,), 0)


def test_only_the_records_of_the_check_are_records():
    alike = SimpleNamespace(index=0, tool=TEXT_TOOL, recipient=Recipient(ONE, WREN), name="oduya")
    assert _refusal(recipients=[alike]).code == CHECK_FAILED


def test_what_is_left_after_the_split_passes_the_next_door():
    held = [_call(to="nobody"), _call(), _call(PLAIN_TOOL), _call(text="The kites are dry.")]
    split = split_unresolved(held, align_held_recipients(held, facts=Facts(), people=PEOPLE, sender=ME,
                                                         joins=JOINS, sends_to=the_send))
    assert split is not None and split.kept == held[1:]
    assert _refusal(split.kept, recipients=split.records) is None
    # The records of another batch are still not the ones of this one.
    assert _refusal(split.kept, recipients=split.records[:1]).code == RECIPIENT_NOT_CHECKED


def test_a_reason_about_the_whole_proposal_names_no_call():
    refusal = _refusal(whole=lambda texts: "too_many_links")
    assert (refusal.code, refusal.place) == ("too_many_links", -1)


def test_the_tools_addressed_elsewhere_are_the_ones_it_was_built_with():
    given = []
    rules = _rules(addressed_elsewhere=given)
    given.append(GROUP_TOOL)
    assert rules.addressed_elsewhere == frozenset()


def test_the_name_the_check_read_is_good_when_it_was_left_in_the_call():
    assert _refusal([_call(to="oduya")]) is None
    assert _refusal([_call(to="oduyas")]).code == RECIPIENT_NOT_CHECKED


def test_a_tool_without_a_recipients_name_has_to_be_declared():
    held = [_call(GROUP_TOOL)]
    assert _refusal(held, recipients=[]).code == RECIPIENT_NOT_CHECKED
    declared = _rules(addressed_elsewhere=[GROUP_TOOL])
    assert _refusal(held, recipients=[], rules=declared) is None
    # Declaring a tool that HAS one waives nothing.
    both = _rules(addressed_elsewhere=[GROUP_TOOL, TEXT_TOOL])
    assert _refusal(recipients=[], rules=both).code == RECIPIENT_NOT_CHECKED


@pytest.mark.parametrize("over, code, shown", [
    ({"text": ""}, MESSAGE_EMPTY, ""), ({"text": PHONE}, MESSAGE_PII, ""),
    ({"text": "w" * 201}, MESSAGE_TOO_LONG, "w" * 201), ({"at": "later"}, WHEN_INCOMPLETE, TEXT),
    ({"as_poem": True}, COMPOSED_AT_SEND, "")], ids=["empty", "pii", "long", "when", "mode"])
def test_the_text_is_given_back_only_when_it_may_be_shown(over, code, shown):
    refusal = _refusal([_call(PLAIN_TOOL), _call(**over)], recipients=[_record(1)])
    assert (refusal.code, refusal.place, refusal.text) == (code, 1, shown)


def test_a_text_the_guard_refused_is_not_given_back():
    refusal = _refusal(rules=_rules(guard=lambda text: "****"))
    assert (refusal.code, refusal.text) == (GUARDED, "")


@pytest.mark.parametrize("over, code", [
    ({}, MESSAGE_PII), ({"detector": PiiDetector([]), "guard": lambda text: text.replace("98765", "*")}, GUARDED),
    ({"detector": PiiDetector([]), "guard": _raises}, CHECK_FAILED)], ids=["personal", "guarded", "guard_broke"])
def test_a_text_too_long_is_given_back_only_after_it_was_read(over, code):
    """Its length says nothing about what is in it, and the refusal gives back what may be shown."""
    long = f"{PHONE} {TEXT}"
    refused = _refusal([_call(text=long)], rules=_rules(max_chars=40, **over))
    assert refused is not None and (refused.code, refused.text) == (code, "")
    read: "list[str]" = []
    clean = _refusal([_call()], rules=_rules(max_chars=9, guard=lambda text: read.append(text) or text))
    assert clean is not None and (clean.code, clean.text, read) == (MESSAGE_TOO_LONG, TEXT, [TEXT])


def test_every_finding_is_told():
    refusal = _refusal(rules=_rules(findings=lambda text, said: ("truncated", "wrong_language")))
    assert (refusal.code, refusal.codes) == ("truncated", ("truncated", "wrong_language"))


@pytest.mark.parametrize("judged, code", [(None, JUDGE_NOT_RUN), (False, JUDGE_REJECTED),
                                          (1, JUDGE_NOT_RUN), ("yes", JUDGE_NOT_RUN)],
                         ids=["none", "rejected", "one", "text"])
def test_only_an_approval_of_the_judge_is_one(judged, code):
    assert _refusal(judged=judged) == HeldMessageRefusal(code, (code,), 0, TEXT)


def test_several_messages_and_several_reasons():
    held, records = [_call(), _call(text="The kites are dry.")], [_record(0), _record(1)]
    assert _refusal(held, recipients=records, judged=False) == HeldMessageRefusal(
        JUDGE_REJECTED, (JUDGE_REJECTED,), 1, "The kites are dry.")
    refusal = _refusal(whole=lambda texts: ["too_many_links", "link_missing"])
    assert (refusal.code, refusal.codes) == ("too_many_links", ("too_many_links", "link_missing"))


def test_the_callers_checks_run_after_the_text_and_before_the_judge():
    asked = []

    def each(call: Any, text: str) -> str:
        asked.append((call.tool, text))
        return "photo_missing" if "photo" in text else ""

    def whole(texts: Any) -> str:
        asked.append(texts)
        return "link_missing"

    assert _refusal(each=each, whole=whole, judged=False).code == "link_missing"
    assert asked == [(TEXT_TOOL, TEXT), (TEXT,)]
    pictured = [_call(text="Here is the photo")]
    refusal = _refusal(pictured, each=each, whole=whole, judged=None)
    assert (refusal.code, refusal.text) == ("photo_missing", "Here is the photo")
    assert _refusal([_call(text="")], each=_raises).code == MESSAGE_EMPTY


@pytest.mark.parametrize("over", [
    {"each": _raises}, {"whole": _raises}, {"each": lambda call, text: None},
    {"whole": lambda texts: SECRET.upper()}, {"recipients": [{"outcome": "one"}]}, {"recipients": 7}],
    ids=["each", "whole", "each_none", "whole_prose", "odd_records", "no_records"])
def test_a_check_of_the_caller_that_breaks_proposes_nothing(over, caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    assert _refusal(**over) == HeldMessageRefusal(CHECK_FAILED, (CHECK_FAILED,))
    assert SECRET not in caplog.text.lower()


# ── the dates ────────────────────────────────────────────────────────────────────────────────

def test_the_days_of_the_held_proposals(caplog):
    held = [_call(at="2031-05-06 08:00"), {"tool": TEXT_TOOL, "arguments": _args(at="2031-05-04 09:00")},
            _call(at=" 2031-05-06 19:00 "), _call(at="soon"), _call(at=7), _call(at=None),
            _call(PLAIN_TOOL, at="2031-05-09 08:00"), SimpleNamespace(tool=TEXT_TOOL, arguments="x"), None]
    assert held_proposal_dates(held, facts=Facts(), read_when=_when) == ("2031-05-06", "2031-05-04")
    assert caplog.records == [], "a time nobody can read is no failure of the reader"
    assert held_proposal_dates(None, facts=Facts(), read_when=_when) == ()
    assert held_proposal_dates(held, facts=Facts(), read_when=_raises) == ()
    read = []
    held_proposal_dates([_call(at=" "), _call(at=7)], facts=Facts(), read_when=read.append)
    assert read == []


def _ran(tool: str, result: Any, ok: Any = True) -> Any:
    return SimpleNamespace(tool=tool, arguments={}, result=result, ok=ok, side_effect=False)


def test_the_days_the_turn_resolved():
    ctx = SimpleNamespace(metadata={}, ego_result=SimpleNamespace(tools_executed=[
        _ran("find_day", "2031-05-04 (Sunday)"), _ran("find_day", "2031-05-05", ok=False),
        _ran("read_wind", "2031-05-06"), _ran("find_day", "on 2031-05-07"),
        _ran("find_day", "2031-02-30"), _ran("find_day", None), _ran("find_day", "20310508")]))
    days = grounded_dates(ctx, date_tools="find_day",
                          proposed=["2031-05-09", "2031-05-10 08:00", "tomorrow", None])
    assert days == {"2031-05-04", "2031-05-09", "2031-05-10"}
    assert "2031-05-06" in grounded_dates(ctx, date_tools=["find_day", "read_wind"])
    assert grounded_dates(ctx, date_tools="find_day", proposed=None) == {   # type: ignore[arg-type]
        "2031-05-04"}


@pytest.mark.parametrize("ran", [_ran("find_day", "2031-05-04", ok=1),
                                 SimpleNamespace(tool="find_day", result="2031-05-04")],
                         ids=["one", "not_said"])
def test_a_reading_that_does_not_say_it_worked_resolved_nothing(ran):
    ctx = SimpleNamespace(metadata={}, ego_result=SimpleNamespace(tools_executed=[ran]))
    assert grounded_dates(ctx, date_tools="find_day") == frozenset()


def test_a_result_that_will_not_read_resolved_nothing(caplog):
    class _Broken:
        def __str__(self) -> str:
            raise RuntimeError(SECRET)

    ctx = SimpleNamespace(metadata={}, ego_result=SimpleNamespace(
        tools_executed=[_ran("find_day", _Broken())]))
    assert grounded_dates(ctx, date_tools="find_day", proposed=["2031-05-09"]) == {"2031-05-09"}
    assert SECRET not in caplog.text and "event=grounded_dates_unreadable" in caplog.text


# ── the approval that travels ────────────────────────────────────────────────────────────────

def _digest(raw: Any) -> str:
    return f"d:{len(raw)}:{raw[:3]}" if isinstance(raw, str) and raw else ""


def test_what_the_judge_approved_is_stamped_and_nothing_else():
    held = [_call(), _call(PLAIN_TOOL), _call(text=None)]
    stamps = approval_stamps(held, facts=Facts(), judged=True, digest=_digest)
    assert stamps == [[TEXT_TOOL, _digest(TEXT)]]
    for judged in (None, False, 1):
        assert approval_stamps(held, facts=Facts(), judged=judged, digest=_digest) == []
    rows = [{"tool": TEXT_TOOL, "arguments": _args()}, {"tool": TEXT_TOOL, "arguments": _args(text="No.")},
            {"tool": PLAIN_TOOL, "arguments": _args()}, {"tool": GROUP_TOOL, "arguments": {"text": TEXT}},
            "a row of somebody else"]
    stamped = stamp_the_hold(rows, stamps, facts=Facts(), key="read", digest=_digest)
    assert stamped == [{**rows[0], "read": _digest(TEXT)}, *rows[1:]]
    assert "read" not in rows[0], "the rows of the caller are not written in"


@pytest.mark.parametrize("stamps", [None, "ab", [TEXT_TOOL, "x"], [[TEXT_TOOL]], [[TEXT_TOOL, ""]],
                                    [[TEXT_TOOL, None]], [[None, "d:37:The"]], [[TEXT_TOOL, ["d"]]], [7]],
                         ids=["none", "text", "flat", "one", "blank", "null", "no_tool", "list", "number"])
def test_stamps_nobody_can_read_stamp_nothing(stamps):
    row = {"tool": TEXT_TOOL, "arguments": _args()}
    assert stamp_the_hold([row], stamps, facts=Facts(), key="read", digest=_digest) == [row]
    assert stamp_the_hold(None, stamps, facts=Facts(), key="read", digest=_digest) == []


@pytest.mark.parametrize("to, text, another", [
    ("Wren Oduya", TEXT, False), ("oduya", TEXT, False), (" oduya ", TEXT, False),
    ("oduya", "No.", True), ("Wren Oduya", "No.", True), ("Isko Brandt", TEXT, True), ("Oduya", TEXT, True)],
    ids=["as_shown", "as_written", "blanks", "another_text", "another_text_as_shown", "another_person", "another_name"])
def test_a_message_tried_again_under_either_of_its_names_is_no_other_one(to, text, another):
    rows = [{"tool": TEXT_TOOL, "arguments": _args()}]
    stamped = stamp_recipients(rows, [(TEXT_TOOL, "Wren Oduya", WREN.id, "oduya")], facts=Facts())
    assert another_was_tried([_call(to=to, text=text)], stamped, facts=Facts()) is another
    assert another_was_tried([_call(to=to, text=text)], iter(stamped), facts=Facts()) is another
    # a row without the key knows one name, as before
    assert another_was_tried([_call(to=to, text=text)], rows, facts=Facts()) is (another or to.strip() == "oduya")


@pytest.mark.parametrize("digest", [_raises, lambda raw: None, lambda raw: 7],
                         ids=["raises", "none", "number"])
def test_a_digest_that_cannot_be_made_is_no_approval(digest, caplog):
    no_text = Facts()
    no_text.delivered_text = lambda tool: ""      # type: ignore[method-assign]
    assert approval_stamps([_call()], facts=no_text, judged=True, digest=lambda raw: "d") == []
    assert approval_stamps([SimpleNamespace(tool=TEXT_TOOL, arguments="x")], facts=Facts(), judged=True,
                           digest=str) == []
    assert approval_stamps([_call()], facts=Facts(), judged=True, digest=digest) == []
    row = {"tool": TEXT_TOOL, "arguments": _args()}
    assert stamp_the_hold([row], [[TEXT_TOOL, "d"]], facts=Facts(), key="read", digest=digest) == [row]
    assert SECRET not in caplog.text


# ── at the execution ─────────────────────────────────────────────────────────────────────────

class _Desk:
    """Records every call that REACHED it."""

    margin = "an attribute of the desk"

    def __init__(self, broke: "BaseException | None" = None) -> None:
        self.calls: "list[tuple[str, Any]]" = []
        self._broke = broke

    def tools_schema(self) -> "list[dict]":
        return [{"type": "function", "function": {"name": TEXT_TOOL}}]

    async def execute(self, name: str, arguments: Any) -> ToolResult:
        self.calls.append((name, arguments))
        if self._broke:
            raise self._broke
        return ToolResult(output="sent", side_effect=True)


class _DeskWithPolicy(_Desk):
    def is_mutating(self, name: str) -> bool:
        return True

    def requires_confirmation(self, name: str) -> bool:
        return name == TEXT_TOOL


#: Nothing a host would write: what the executor reads around a reason is the caller's, to the byte.
WORDING = ExecutorWording(
    refused="STAYS ({why}) | {braces} \u2014 try once more.", check_broke="STAYS, nobody could look at it.",
    not_confirmed="STAYS, that was not the one.", no_reason="a rule of the house",
    rejected="<{tool}> stays: {why}", critique="LOOK AGAIN / {why} / no more.")


def _door(desk: Any, **over: Any) -> ThirdPartyMessageDispatcher:
    given: "dict[str, Any]" = {"rules": _rules(), "said": SAID, "wording": WORDING, "confirmed_calls": (),
                               "recipient": lambda name: Recipient(ONE, WREN), **over}
    return ThirdPartyMessageDispatcher(desk, **given)


CONFIRMED = [{"tool": TEXT_TOOL, "arguments": _args()}]


async def test_a_message_that_passes_leaves_as_it_was_given():
    desk, arguments = _Desk(), _args()
    assert (await _door(desk).execute(TEXT_TOOL, arguments)).side_effect
    assert desk.calls[0][1] is arguments


async def test_what_is_not_a_message_is_not_looked_at():
    desk = _Desk()
    assert (await _door(desk, rules=_rules(guard=_raises)).execute(PLAIN_TOOL, {"text": PHONE})).ok
    assert len(desk.calls) == 1


async def test_the_yes_is_to_one_call_and_once():
    desk = _Desk()
    # The confirmed call was checked when it was proposed: it is not judged again against the yes.
    door = _door(desk, confirmed_calls=CONFIRMED, rules=_rules(guard=_raises), recipient=_raises)
    other = await door.execute(TEXT_TOOL, _args(text="The tide is out."))
    assert not other.ok and not other.side_effect and other.error == WORDING.not_confirmed
    assert (await door.execute(TEXT_TOOL, _args())).ok
    assert not (await door.execute(TEXT_TOOL, _args())).ok
    assert desk.calls == [(TEXT_TOOL, _args())] and door.refused == 2


async def test_a_clean_text_nobody_was_shown_does_not_leave_on_a_yes():
    desk = _Desk()
    door = _door(desk, confirmed_calls=CONFIRMED)
    for arguments in (_args(to="Isko Brandt"), _args(note="x"), None, {}):
        assert (await door.execute(TEXT_TOOL, arguments)).error == WORDING.not_confirmed
    assert desk.calls == []


async def test_a_yes_that_was_spent_does_not_open_the_tool_again():
    """The second text passes every check, and is still one that nobody was shown."""
    desk, other = _Desk(), _args(text="The kites are on the roof.")
    door = _door(desk, confirmed_calls=CONFIRMED)
    assert (await door.execute(TEXT_TOOL, _args())).ok
    refused = await door.execute(TEXT_TOOL, dict(other))
    assert (refused.ok, refused.side_effect, refused.error) == (False, False, WORDING.not_confirmed)
    assert desk.calls == [(TEXT_TOOL, _args())]
    # With no yes on the turn the same text goes: what stopped it was the yes, and not its words.
    assert (await _door(_Desk()).execute(TEXT_TOOL, dict(other))).ok


@pytest.mark.parametrize("arguments, code", [
    (_args(text=""), MESSAGE_EMPTY), (_args(text=PHONE), MESSAGE_PII),
    (_args(at="soon"), WHEN_INCOMPLETE), (None, MESSAGE_UNREADABLE)],
    ids=["empty", "pii", "when", "null"])
async def test_a_message_that_does_not_pass_never_reaches_the_tool(arguments, code):
    desk = _Desk()
    door = _door(desk)
    refused = await door.execute(TEXT_TOOL, arguments)
    assert (refused.ok, refused.side_effect, refused.output, door.refused) == (False, False, "", 1)
    assert refused.error == WORDING.refused.replace("{why}", EXECUTOR_REASONS[code])
    assert desk.calls == []


async def test_the_reason_names_the_arguments_and_may_be_the_callers():
    refused = await _door(_Desk()).execute(TEXT_TOOL, _args(as_poem=True))
    assert "(`as_poem`)" in refused.error and "in `text`" in refused.error
    rules = _rules(findings=lambda text, said: ["truncated", "house_rule"])
    own = await _door(_Desk(), rules=rules, reasons={"truncated": "it is cut"}).execute(TEXT_TOOL, _args())
    assert own.error == WORDING.refused.replace("{why}", "it is cut; a rule of the house")
    verdict = await _ask(_Judge(), _turn(_call()), rules=rules, reasons={"truncated": "it is cut"})
    assert verdict.critique == f"LOOK AGAIN / <{TEXT_TOOL}> stays: it is cut; a rule of the house / no more."


@pytest.mark.parametrize("code", sorted(EXECUTOR_REASONS))
async def test_every_byte_around_a_reason_is_the_callers(code):
    """One frame at the execution and two in front of the judge, whatever the reason is."""
    rules = _rules(findings=lambda text, said: [code])
    reasons = {code: f"why {code}: `{{flag}}`, `{{arg}}`, {{why}}, {{tool}}"}
    why = f"why {code}: `as_poem`, `text`, {{why}}, {{tool}}"
    refused = await _door(_Desk(), rules=rules, reasons=reasons).execute(TEXT_TOOL, _args())
    whole = WORDING.check_broke if code == CHECK_FAILED else f"STAYS ({why}) | {{braces}} \u2014 try once more."
    assert refused.error == whole
    verdict = await _ask(_Judge(), _turn(_call(), _call()), rules=rules, reasons=reasons)
    one = f"<{TEXT_TOOL}> stays: {why}"
    assert verdict.critique == f"LOOK AGAIN / {one}; {one} / no more."


@pytest.mark.parametrize("missing", ["refused", "check_broke", "not_confirmed", "no_reason", "rejected", "critique"])
def test_no_sentence_the_executor_reads_around_a_reason_has_a_default(missing):
    given = {name: "x {why}" for name in ("refused", "check_broke", "not_confirmed", "no_reason", "rejected",
                                          "critique")}
    ExecutorWording(**given)
    for blank in ("", " \n", None, 7):
        with pytest.raises(ValueError):
            ExecutorWording(**{**given, missing: blank})
    del given[missing]
    with pytest.raises(TypeError):
        ExecutorWording(**given)


@pytest.mark.parametrize("frame", ["refused", "rejected", "critique"])
def test_a_frame_with_no_place_for_the_reason_is_not_built(frame):
    """The executor would be told that the message stays, and not what to correct."""
    with pytest.raises(ValueError):
        replace(WORDING, **{frame: "it stays"})


async def test_the_day_is_checked_here_unless_the_door_says_it_cannot():
    said, arguments = TurnSaid(words="tell Wren tomorrow"), _args(at="2031-05-04 16:30")
    assert not (await _door(_Desk(), said=said).execute(TEXT_TOOL, arguments)).ok
    assert (await _door(_Desk(), said=said, check_day=False).execute(TEXT_TOOL, arguments)).ok


@pytest.mark.parametrize("recipient, code", [
    (lambda name: Recipient(SEVERAL), f"recipient_{SEVERAL}"),
    (lambda name: Recipient(NOBODY), f"recipient_{NOBODY}"),
    (lambda name: Recipient(OTHER_COMPANY), f"recipient_{OTHER_COMPANY}"),
    (lambda name: Recipient(SELF), f"recipient_{SELF}"),
    (lambda name: Recipient(TOO_MANY), f"recipient_{TOO_MANY}"),
    (lambda name: Recipient(JOINED), f"recipient_{JOINED}"),
    (lambda name: Recipient(JOINED, one_call_each=True), ONE_CALL_EACH),
    (lambda name: Recipient(JOINED, one_call_each=1), f"recipient_{JOINED}"),
    (lambda name: Recipient(UNREADABLE), f"recipient_{UNREADABLE}"),
    (lambda name: Recipient("whoever"), CHECK_FAILED), (lambda name: None, CHECK_FAILED),
    (_raises, CHECK_FAILED)],
    ids=["several", "nobody", "elsewhere", "self", "many", "joined", "joined_to_split", "joined_one",
         "unreadable", "other_word", "none", "raises"])
async def test_a_call_nobody_confirmed_goes_to_one_person_or_does_not_go(recipient, code):
    desk = _Desk()
    refused = await _door(desk, recipient=recipient).execute(TEXT_TOOL, _args())
    broke = code == CHECK_FAILED
    assert desk.calls == []
    assert refused.error == (WORDING.check_broke if broke else WORDING.refused.replace(
        "{why}", EXECUTOR_REASONS[code]))


async def test_who_it_goes_to_is_asked_by_the_name_in_the_call():
    asked = []
    await _door(_Desk(), recipient=lambda name: asked.append(name) or Recipient(ONE, WREN)).execute(
        TEXT_TOOL, _args())
    assert asked == ["Wren Oduya"]
    assert (await _door(_Desk(), recipient=None).execute(TEXT_TOOL, _args())).ok
    assert not (await _door(_Desk(), recipient=_raises).execute(GROUP_TOOL, {"text": TEXT})).ok
    anybody = await _door(_Desk(), recipient=lambda name: Recipient(ONE, WREN)).execute(
        GROUP_TOOL, {"text": TEXT})
    assert not anybody.ok and EXECUTOR_REASONS[RECIPIENT_NOT_CHECKED] in anybody.error
    waived = _rules(addressed_elsewhere=[TEXT_TOOL])
    nobody = await _door(_Desk(), rules=waived, recipient=lambda name: Recipient(NOBODY)).execute(
        TEXT_TOOL, _args())
    assert not nobody.ok, "declaring a tool that HAS a recipient waives nothing"
    declared = _rules(addressed_elsewhere=[GROUP_TOOL])
    assert (await _door(_Desk(), rules=declared, recipient=_raises).execute(GROUP_TOOL, {"text": TEXT})).ok


@pytest.mark.parametrize("missing", ["confirmed_calls", "recipient", "rules", "said", "wording"])
def test_the_door_says_what_it_was_not_given(missing):
    given = {"rules": _rules(), "said": SAID, "wording": WORDING, "confirmed_calls": (), "recipient": None}
    given.pop(missing)
    with pytest.raises(TypeError):
        ThirdPartyMessageDispatcher(_Desk(), **given)


@pytest.mark.parametrize("wording", [None, "STAYS", {"refused": "{why}"}], ids=["none", "text", "mapping"])
def test_a_door_without_its_sentences_is_not_built(wording):
    with pytest.raises(TypeError):
        _door(_Desk(), wording=wording)
    with pytest.raises(TypeError):
        PresendJudge(_Judge(), rules=_rules(), said=lambda ctx: SAID, wording=wording)


async def test_what_breaks_before_the_send_is_a_refusal_and_what_breaks_in_it_is_not():
    """A repeat guard above keeps the claim of a call that raised. A check that raised sent nothing."""
    desk = _Desk()
    for broken in ({"rules": _rules(guard=_raises)}, {"reasons": {MESSAGE_EMPTY: 7}}):
        refused = await _door(desk, **broken).execute(TEXT_TOOL, _args(text=""  if "reasons" in broken
                                                                       else TEXT))
        assert not refused.ok and refused.error == WORDING.check_broke
    assert desk.calls == []
    late = TimeoutError("late")
    with pytest.raises(TimeoutError) as caught:
        await _door(_Desk(late)).execute(TEXT_TOOL, _args())
    assert caught.value is late


async def test_a_catalog_that_breaks_at_the_execution_sends_nothing():
    facts, desk = Facts(), _Desk()
    facts.third_party = _raises      # type: ignore[method-assign]
    assert not (await _door(desk, rules=_rules(facts=facts)).execute(PLAIN_TOOL, {})).ok
    assert desk.calls == []


def test_the_door_claims_the_policy_the_source_has_and_no_other():
    import copy

    with_policy, without = _door(_DeskWithPolicy()), _door(_Desk())
    assert isinstance(with_policy, ToolPolicyDispatcher)
    assert not isinstance(without, ToolPolicyDispatcher)
    for member in ("is_mutating", "requires_confirmation"):
        assert inspect.getattr_static(with_policy, member) is not None
        with pytest.raises(AttributeError):
            inspect.getattr_static(without, member)
    assert with_policy.margin == _Desk.margin and with_policy.tools_schema() == _Desk().tools_schema()
    assert copy.copy(with_policy).margin == _Desk.margin


# ── in front of the judge ────────────────────────────────────────────────────────────────────

class _Judge:
    name = "the judge underneath"

    def __init__(self) -> None:
        self.read: "list[Any]" = []

    async def evaluate(self, ctx: Any, backend: Any, *, limits_prompt: str) -> SuperegoResult:
        self.read.append((ctx, backend, limits_prompt))
        return SuperegoResult(critique="read", metrics=StageMetrics(
            stage="superego_judge", model="m", elapsed_ms=1, tokens_in=2, tokens_out=3))

    async def voice(self, ctx: Any, backend: Any, *, voice_prompt: str) -> str:
        return f"voiced {voice_prompt}"

    def _blocked_response(self, ctx: Any, *, block_message: Any = None) -> Any:
        return block_message


def _turn(*held: Any, **meta: Any) -> Any:
    return SimpleNamespace(metadata=meta, ego_result=SimpleNamespace(pending_confirmation=list(held)))


async def _ask(judge: Any, ctx: Any, **over: Any) -> SuperegoResult:
    given: "dict[str, Any]" = {"rules": _rules(), "said": lambda ctx: SAID, "wording": WORDING, **over}
    return await PresendJudge(judge, **given).evaluate(ctx, "backend", limits_prompt="limits")


async def test_a_message_that_does_not_pass_is_rejected_without_the_judge():
    judge = _Judge()
    verdict = await _ask(judge, _turn(_call(PLAIN_TOOL), _call(text=PHONE), _call(at="soon")))
    assert judge.read == [] and verdict.approved is False
    assert verdict.critique.startswith("LOOK AGAIN / <")
    assert EXECUTOR_REASONS[MESSAGE_PII] in verdict.critique
    assert EXECUTOR_REASONS[WHEN_INCOMPLETE] in verdict.critique
    assert PHONE not in verdict.critique and TEXT not in verdict.critique
    spent = verdict.metrics
    assert (spent.model, spent.elapsed_ms, spent.tokens_in, spent.tokens_out) == ("heuristic", 0, 0, 0)


@pytest.mark.parametrize("ctx", [_turn(_call()), _turn(_call(PLAIN_TOOL)), _turn(),
                                 _turn(_call(text=PHONE), **{mk.EGO_CONFIRMED: [TEXT_TOOL]}),
                                 SimpleNamespace(metadata=None, ego_result=None)],
                         ids=["passes", "no_message", "nothing_held", "confirmed", "no_executor"])
async def test_everything_else_is_the_judges_as_it_came(ctx):
    judge = _Judge()
    assert (await _ask(judge, ctx)).critique == "read"
    assert judge.read == [(ctx, "backend", "limits")]


ANOTHER = {"tool": GROUP_TOOL, "arguments": {"text": TEXT}}


@pytest.mark.parametrize("meta", [
    {mk.EGO_CONFIRMED: [GROUP_TOOL], mk.EGO_CONFIRMED_CALLS: [ANOTHER]}, {mk.EGO_CONFIRMED: (GROUP_TOOL,)},
    {mk.EGO_CONFIRMED: True, mk.EGO_CONFIRMED_CALLS: [ANOTHER]}, {mk.EGO_CONFIRMED: True},
    {mk.EGO_CONFIRMED: TEXT_TOOL}, {mk.EGO_CONFIRMED: 1}, {mk.EGO_CONFIRMED: [{"tool": TEXT_TOOL}]}],
    ids=["other_call", "other_name", "every_tool_and_the_other_call", "every_tool", "bare_text", "one", "rows"])
async def test_a_yes_to_something_else_waives_no_check_of_a_new_message(meta):
    """The message was written after the yes, so nobody was shown it and nothing has read it."""
    judge = _Judge()
    verdict = await _ask(judge, _turn(_call(text=PHONE), **meta))
    assert verdict.approved is False and judge.read == []
    assert EXECUTOR_REASONS[MESSAGE_PII] in verdict.critique


@pytest.mark.parametrize("meta", [
    {mk.EGO_CONFIRMED: {TEXT_TOOL}}, {mk.EGO_CONFIRMED: True, mk.EGO_CONFIRMED_CALLS: CONFIRMED}],
    ids=["name", "every_tool_and_the_call"])
async def test_only_the_message_of_the_confirmed_tool_was_checked_before(meta):
    judge, calls = _Judge(), (_call(text=PHONE), _call(GROUP_TOOL, at="soon"))
    assert (await _ask(judge, _turn(calls[0], **meta))).critique == "read"
    assert (await _ask(judge, _turn(*calls, **meta))).critique == "read"
    rules = _rules(findings=lambda text, said: ["truncated"] if text == TEXT else [])
    verdict = await _ask(judge, _turn(*calls, **meta), rules=rules)
    assert verdict.approved is False and verdict.critique.count("> stays: ") == 1
    assert f"<{GROUP_TOOL}>" in verdict.critique


async def test_on_the_turn_of_a_yes_the_judge_is_always_asked():
    judge, asked = _Judge(), []
    ctx = _turn(_call(), **{mk.EGO_CONFIRMED: [PLAIN_TOOL]})
    assert (await _ask(judge, ctx, approve=lambda c: asked.append(c) or True)).critique == "read"
    assert asked == [] and len(judge.read) == 1


@pytest.mark.parametrize("said", [_raises, lambda ctx: None, lambda ctx: {"words": "x"}],
                         ids=["raises", "none", "mapping"])
async def test_a_turn_nobody_can_read_is_a_rejection(said):
    judge = _Judge()
    verdict = await _ask(judge, _turn(_call()), said=said)
    assert not verdict.approved and judge.read == []
    assert EXECUTOR_REASONS[CHECK_FAILED] in verdict.critique


def _joined(index: int = 0, name: str = "Wren and Isko", split: Any = True) -> HeldRecipient:
    return HeldRecipient(index, TEXT_TOOL, Recipient(JOINED, one_call_each=split), name)


async def test_a_recipient_that_is_two_people_goes_back_to_be_called_once_for_each():
    judge, both = _Judge(), _call(to="Wren and Isko")
    verdict = await _ask(judge, _turn(both), recipients=lambda ctx: [_joined()])
    assert verdict.approved is False and judge.read == []
    assert verdict.critique == WORDING.critique.replace("{why}", WORDING.rejected.replace(
        "{tool}", TEXT_TOOL).replace("{why}", EXECUTOR_REASONS[ONE_CALL_EACH]))
    assert "Wren" not in verdict.critique
    # It goes with what is wrong with the text, and before it.
    empty = await _ask(_Judge(), _turn(_call(to="Wren and Isko", text="")), recipients=lambda ctx: [_joined()])
    assert f"{EXECUTOR_REASONS[ONE_CALL_EACH]}; {EXECUTOR_REASONS[MESSAGE_EMPTY]}" in empty.critique


@pytest.mark.parametrize("held, records, meta", [
    ([_call(to="Wren and Isko")], None, {}), ([_call(to="Wren and Isko")], [], {}),
    ([_call(to="Wren and Isko")], [_joined(split=False)], {}), ([_call(to="Wren and Isko")], [_joined(split=1)], {}),
    ([_call()], [_joined()], {}), ([_call(to=None)], [_joined(name="")], {}),
    ([_call(to="Wren and Isko"), _call()], [_joined(), _record(1)], {}),
    ([_call(to="Wren and Isko"), _call(PLAIN_TOOL)], [_joined()], {}),
    ([_call(to="Wren and Isko")], [_joined()], {mk.EGO_CONFIRMED: [TEXT_TOOL]})],
    ids=["no_records", "empty", "not_by_first_names", "one", "of_another_pass", "no_name", "beside_one_that_resolved",
         "beside_another_tool", "on_its_yes"])
async def test_the_executor_is_told_only_what_it_can_put_right(held, records, meta):
    """Everything else about the recipient is asked of the person, by the gate after the loop."""
    judge = _Judge()
    assert (await _ask(judge, _turn(*held, **meta), recipients=lambda ctx: records)).critique == "read"
    assert len(judge.read) == 1


async def test_records_that_cannot_be_read_are_a_rejection():
    judge = _Judge()
    verdict = await _ask(judge, _turn(_call()), recipients=_raises)
    assert not verdict.approved and judge.read == [] and EXECUTOR_REASONS[CHECK_FAILED] in verdict.critique


async def test_a_turn_with_no_metadata_is_checked_too():
    ctx = SimpleNamespace(metadata=None, ego_result=SimpleNamespace(pending_confirmation=[_call(at="soon")]))
    assert (await _ask(_Judge(), ctx)).approved is False


async def test_the_line_has_the_first_reason(caplog):
    caplog.set_level(logging.INFO, logger="cogno_anima.tools.held_message")
    rules = _rules(findings=lambda text, said: ["truncated", "wrong_language"])
    await _door(_Desk(), rules=rules).execute(TEXT_TOOL, _args())
    await _ask(_Judge(), _turn(_call()), rules=rules)
    assert [r.getMessage() for r in caplog.records] == [
        "event=message_refused_at_execute reason=truncated", "event=presend_rejected reason=truncated"]


async def test_the_caller_may_approve_what_no_model_wrote():
    judge, ctx = _Judge(), _turn(_call())
    assert (await _ask(judge, ctx, approve=lambda c: c is ctx)).approved and judge.read == []


@pytest.mark.parametrize("approve", [lambda ctx: 1, lambda ctx: "yes", lambda ctx: None, _raises],
                         ids=["one", "text", "none", "raises"])
async def test_only_true_approves_without_the_judge(approve):
    judge = _Judge()
    assert (await _ask(judge, _turn(_call()), approve=approve)).critique == "read"
    assert len(judge.read) == 1


async def test_a_caller_that_approves_nothing_has_not_failed(caplog):
    judge = _Judge()
    assert (await _ask(judge, _turn(_call()))).critique == "read" and caplog.records == []


async def test_no_approval_is_asked_for_what_failed_or_for_no_message():
    asked = []
    approve = lambda ctx: asked.append(ctx) or True      # noqa: E731
    assert not (await _ask(_Judge(), _turn(_call(text="")), approve=approve)).approved
    judge = _Judge()
    await _ask(judge, _turn(_call(PLAIN_TOOL)), approve=approve)
    await _ask(judge, _turn(), approve=approve)
    assert asked == [] and len(judge.read) == 2


async def test_the_rest_of_the_stage_is_the_inners():
    given: "dict[str, Any]" = {"rules": _rules(), "said": lambda ctx: SAID, "wording": WORDING}
    stage = PresendJudge(_Judge(), **given)
    assert stage.name == _Judge.name
    assert await stage.voice(None, None, voice_prompt="softly") == "voiced softly"
    assert stage._blocked_response(None, block_message="no") == "no"
    with pytest.raises(AttributeError):
        stage.not_there
    import copy
    assert copy.copy(stage)._blocked_response(None, block_message="no") == "no"
    assert PresendJudge(object(), **given).name == "superego"
    del given["wording"]
    with pytest.raises(TypeError):
        PresendJudge(object(), **given)


# ── the reading of a text ────────────────────────────────────────────────────────────────────

PATTERNS = TextPatterns(
    instruction=re.compile(r"\bremember to mention\b", re.I),
    announces=re.compile(r"\b(here is|writing about) the (summary|notice)\b", re.I),
    content=re.compile(r"\b\d{1,2}:\d{2}\b"),
    about=re.compile(r"\b(summary|details)\b", re.I),
    courtesy=frozenset("hello thanks kind regards have a good day and you".split()),
    verbs=frozenset({"is", "are"}), verb_ending=re.compile(r"^\w{3,}ed$"),
    question_word="whether", question_leads=frozenset({"ask"}), question_verbs=frozenset({"can"}),
    fold=str.casefold)


def test_the_sizes_of_the_reading_are_the_documented_ones():
    assert (PATTERNS.question_reach, PATTERNS.min_words) == (3, 3)


def _found(text: str, *, tools: Any = (), same: Any = True) -> "list[str]":
    return text_findings(text, TurnSaid(tools=tools), patterns=PATTERNS,
                         same_language=lambda text, said: same)


@pytest.mark.parametrize("text, codes", [
    (TEXT, []), ("The tide is…", ["truncated"]), ("The tide is... ", ["truncated"]),
    ("Remember to mention the tide.", ["executor_instruction"]),
    ("Here is the summary.", ["announces_without_content"]),
    ("Here is the summary: the tide turns at 16:30.", []),
    ("Here is the notice. The harbour is closed.", []),
    ("Here is the notice. The harbour closed early.", []),
    ("Here is the notice. The harbour master wants kites?", []),
    ("Here is the notice. Have a good day and thanks.", ["announces_without_content"]),
    ("Here is the notice. The harbour master.", ["announces_without_content"]),
    ("Here is the notice. The details are on the board.", ["announces_without_content"]),
    ("The harbour is closed. Here is the notice.", ["announces_without_content"]),
    ("Here is the notice. The harbour is closed. Here is the summary.", ["announces_without_content"]),
    ("Writing about the notice to ask whether the harbour master came.", []),
    ("Writing about the notice, whether the harbour can take kites.", []),
    ("Writing about the notice, whether the harbour master and crew can.", ["announces_without_content"]),
    ("Writing about the notice, whether the harbour master came.", ["announces_without_content"]),
    ("Writing about the notice to ask whether thanks.", ["announces_without_content"]),
    ("Writing about the notice to ask whether the details came through.", ["announces_without_content"]),
    ("Here is the notice. Hello, you may ask whether the harbour master came.", []),
    ("Here is the notice. The harbour closed.", []),
    ("Here is the notice. The tide is high.", []),
    ("Here is the notice. Hello and thanks, closed.", ["announces_without_content"]),
    ("Here is the notice. Hello. The harbour is closed.", []),
    ("Writing about the notice, ask whether harbour master came.", []),
    ("Writing about the notice, ask whether master came.", ["announces_without_content"]),
    ("Writing about the notice, hello whether the harbour master came.", ["announces_without_content"]),
    ("Writing about the notice, whether the harbour master will ask.", ["announces_without_content"]),
    ("Writing about the notice, whether the old harbour can take kites.", []),
    ("Writing about the notice, whether the old harbour master can come.", ["announces_without_content"]),
    ("Are you in? Is it dry?", ["questions_without_content"]), ("Are you in? Is it 16:30?", []),
    ("Are you in?", []), ("[PENDING CONFIRMATION] The tide is in.", ["internal_jargon"]),
    ("[note] The tide is in.", [])], ids=lambda value: None)
def test_what_is_found_in_a_text(text, codes):
    assert _found(text) == codes


def test_the_name_of_a_tool_is_not_for_a_person():
    assert _found("I ran read_wind for you.", tools=("read_wind", "tide", "")) == ["internal_jargon"]
    assert _found("I read the wind and the tide.", tools=("read_wind", "tide", "")) == []
    assert _found("I ran read_winds for you.", tools=("read_wind",)) == []


@pytest.mark.parametrize("same", [False, None, 1, "yes"], ids=["false", "none", "one", "text"])
def test_only_true_is_the_language_of_the_turn(same):
    assert _found(TEXT, same=same) == ["wrong_language"]


def test_the_findings_come_in_one_order():
    text = "Remember to mention it? Here is the summary? [READ ONLY] ..."
    assert _found(text, same=False) == [
        "truncated", "executor_instruction", "announces_without_content", "questions_without_content",
        "wrong_language", "internal_jargon"]


def test_every_code_has_a_reason_for_the_executor():
    codes = {CHECK_FAILED, COMPOSED_AT_SEND, GUARDED, MESSAGE_EMPTY, MESSAGE_PII, MESSAGE_TOO_LONG,
             MESSAGE_UNREADABLE, ONE_CALL_EACH, RECIPIENT_NOT_CHECKED, WHEN_IN_TEXT, WHEN_INCOMPLETE,
             WHEN_NOT_ACCEPTED, WHEN_UNGROUNDED, "truncated", "executor_instruction",
             "announces_without_content", "questions_without_content", "wrong_language", "internal_jargon"}
    codes |= {f"recipient_{o}" for o in (SELF, UNREADABLE, SEVERAL, JOINED, TOO_MANY, NOBODY, OTHER_COMPANY)}
    assert codes == set(EXECUTOR_REASONS)
    assert EXECUTOR_REASONS[f"recipient_{OTHER_COMPANY}"] == EXECUTOR_REASONS[f"recipient_{NOBODY}"]


# ── the log ──────────────────────────────────────────────────────────────────────────────────

async def test_no_line_carries_what_somebody_wrote(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    said = TurnSaid(words=SECRET, language=SECRET, tools=(SECRET,), dates=frozenset({SECRET}))
    held = _call(text=f"{SECRET} {PHONE}", to=SECRET, at=SECRET)
    held_message_refusal([held], rules=_rules(), said=said, recipients=[_record(name=SECRET)], judged=True)
    held_message_refusal([held], rules=_rules(), said=said, recipients=7, judged=True)   # type: ignore[arg-type]
    message_problem(TEXT_TOOL, _args(text=SECRET), rules=_rules(guard=_raises), said=said)
    held_proposal_dates([held], facts=Facts(), read_when=_raises)
    approval_stamps([held], facts=Facts(), judged=True, digest=_raises)
    grounded_dates(SimpleNamespace(metadata=7, ego_result=7), date_tools="find_day", proposed=[SECRET])
    await _door(_Desk(), said=said).execute(TEXT_TOOL, dict(held.arguments))
    await _door(_Desk(), said=said, confirmed_calls=CONFIRMED).execute(TEXT_TOOL, dict(held.arguments))
    await _door(_Desk(), recipient=_raises).execute(TEXT_TOOL, _args())
    await _door(_Desk(), reasons={MESSAGE_PII: 7}).execute(TEXT_TOOL, dict(held.arguments))
    for given in ({}, {"said": _raises}):
        await _ask(_Judge(), _turn(held), **given)
    for approve in (_raises, lambda ctx: True):
        await _ask(_Judge(), _turn(_call()), approve=approve)
    lines = [r.getMessage() for r in caplog.records]
    assert not [line for line in lines if SECRET in line or "98765" in line]
    assert {line.split("event=")[1].split()[0] for line in lines} >= {
        "held_message_refused", "held_message_check_failed", "held_date_unreadable",
        "approval_stamp_failed", "message_refused_at_execute", "message_check_failed",
        "message_door_failed", "recipient_check_failed", "presend_rejected", "presend_turn_unreadable",
        "presend_approve_failed", "presend_approved_without_judge"}
