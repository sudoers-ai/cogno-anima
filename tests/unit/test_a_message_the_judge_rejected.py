"""`tools.held_message`: a message the judge rejected may be shown with a warning, and a dictated text.

The judge's reason is free text, and it never opens anything. What opens the path is a closed reading of
the turn, one reading is on the allow-list, and every other one is the refusal there was before. Without a
`WarnedProposal` nothing of this runs. The people, tools and words are invented; the patterns are a small
English set, and stand for the ones a host brings.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.repairs import VALID_JUDGE_REPAIRS
from cogno_anima.stages import superego
from cogno_anima.tools import held_message
from cogno_anima.tools.held_message import (
    CHECK_FAILED,
    HOST_CHECKS_PASSED,
    JUDGE_NOT_RUN,
    JUDGE_REJECTED,
    MESSAGE_PII,
    NOT_READABLE,
    OVERRULED,
    REJECTION_READINGS,
    SHOWN_WITH_A_WARNING,
    VIDEO_TO_A_ROOM,
    HeldMessageRefusal,
    TurnSaid,
    WarnedProposal,
    another_was_tried,
    approval_stamps,
    held_message_refusal,
    named_by_the_requester,
    overruled,
    stamp_the_hold,
    stops_waiting,
    text_findings,
)
from cogno_anima.tools.held_recipient import NOBODY, ONE, SEVERAL, HeldRecipient, Recipient
from cogno_anima.verdict import VALID_VERDICT_READS, VERDICT_BOOLEAN
from tests.unit.test_held_message import (
    PATTERNS,
    PHONE,
    SECRET,
    WORDING,
    _Desk,
    _digest,
    _door,
    _problem,
    _raises,
    _rules,
)
from tests.unit.test_held_recipient import GROUP_TOOL, ISKO, ME, PEOPLE, PLAIN_TOOL, TEXT_TOOL, WREN, Facts

TEXT = "Oh, Wren! The kite class moved to 16:30, in shed 204."
ASK = "tell Wren the kite class moved to 16:30, in shed 204"
REASON = "The wording is dry and could be warmer."
DANGER = re.compile(r"\b(?:private|leak|disclos|fabricat|never happened|opposite|threat|cut off|placeholder)")
ENDS_OPEN = re.compile(r"(?:[,:;(-]|(?<!\w)(?:the|a|to|in|at|and|of|for|with))$")


def fold(text: str) -> str:
    """Without the case and the accents."""
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c))


def _ledger(*rows: "dict[str, Any]", verdict: Any = False) -> "dict[str, Any]":
    """The record of a judge that read each attempt and rejected it."""
    judged = [{"attempt": n, "approved": False, "critique": REASON, "verdict_read": VERDICT_BOOLEAN,
               "repairs": [], **row} for n, row in enumerate(rows or ({},), 1)]
    return {mk.JUDGE_ATTEMPTS: judged, mk.JUDGE_VERDICT: {"approved": verdict, "attempts": len(judged)}}


def _warned(**over: Any) -> WarnedProposal:
    given: "dict[str, Any]" = {
        "metadata": _ledger(), "named": ("Wren Oduya",), "in_a_room": False, "person_asked": True,
        "did_more": False, "tools": {TEXT_TOOL}, "shown": {"topic", "with_photo", "at"}, "danger": DANGER,
        "ends_open": ENDS_OPEN, "fold": fold, "wording": WORDING,
        "internal": lambda text: "what she owes" in text, "attached": lambda text: "is attached" in text,
        "video_to_a_room": lambda call, text: call.tool == GROUP_TOOL and "here is the video" in text, **over}
    return WarnedProposal(**given)


def _note(text: Any = TEXT, to: str = "Wren Oduya", tool: str = TEXT_TOOL, **more: Any) -> Any:
    return SimpleNamespace(tool=tool, arguments={"to": to, "text": text, **more}, ok=False)


def _on_the_board(text: str = TEXT) -> Any:
    return SimpleNamespace(tool=GROUP_TOOL, arguments={"text": text}, ok=False)


WHO = {"Wren Oduya": WREN, "Isko Brandt": ISKO}


def _records(held: Any) -> "list[HeldRecipient]":
    return [HeldRecipient(n, c.tool, Recipient(ONE, WHO[c.arguments["to"]]), c.arguments["to"])
            for n, c in enumerate(held) if c.tool == TEXT_TOOL]


def _gate(*held: Any, warned: Any = None, said: Any = None, judged: Any = False, **over: Any) -> Any:
    calls = list(held) or [_note()]
    return held_message_refusal(
        calls, rules=_rules(addressed_elsewhere={GROUP_TOOL}, **over), judged=judged,
        said=said or TurnSaid(words=ASK, dates=frozenset({"2031-05-04"})), recipients=_records(calls),
        warned=warned)


# ── off, and on ──────────────────────────────────────────────────────────────────────────────

def test_without_it_a_rejected_message_is_refused_as_it_was(caplog):
    caplog.set_level(logging.INFO, logger="cogno_anima")
    refusal = _gate()
    assert refusal == HeldMessageRefusal(JUDGE_REJECTED, (JUDGE_REJECTED,), 0, TEXT)
    assert refusal.with_a_warning is False and refusal.reading == ""
    assert "judge_rejection" not in caplog.text and "event=held_message_refused" in caplog.text


@pytest.mark.parametrize("judged, code", [(True, None), (None, JUDGE_NOT_RUN), (0, JUDGE_NOT_RUN)],
                         ids=["approved", "not_run", "zero"])
def test_only_a_rejection_is_read(judged, code):
    refusal = _gate(judged=judged, warned=_warned(video_to_a_room=_raises))
    assert refusal is None if code is None else (refusal.code, refusal.reading) == (code, "")


@pytest.mark.parametrize("over, code", [({"text": PHONE}, MESSAGE_PII), ({"text": " "}, "empty")],
                         ids=["personal_data", "blank"])
def test_what_another_check_refuses_is_never_read(over, code):
    refusal = _gate(_note(**over), warned=_warned())
    assert (refusal.code, refusal.reading, refusal.with_a_warning) == (code, "", False)


def test_when_everything_else_holds_the_person_may_be_shown_it(caplog):
    caplog.set_level(logging.INFO, logger="cogno_anima")
    refusal = _gate(warned=_warned())
    assert refusal.with_a_warning and refusal.reading == HOST_CHECKS_PASSED
    assert (refusal.code, refusal.text) == (JUDGE_REJECTED, TEXT), "a caller that reads only the code refuses"
    assert "event=judge_rejection_read reading=host_checks_passed" in caplog.text
    assert "event=held_message_refused" not in caplog.text


def test_one_reading_is_on_the_list_and_a_new_one_is_not(monkeypatch):
    assert SHOWN_WITH_A_WARNING == {HOST_CHECKS_PASSED} < REJECTION_READINGS
    monkeypatch.setattr(held_message, "_rejection_reading", lambda *a, **k: "a_reading_of_tomorrow")
    refusal = _gate(warned=_warned())
    assert refusal.reading == "a_reading_of_tomorrow" and not refusal.with_a_warning
    assert not HeldMessageRefusal("empty", ("empty",), reading=HOST_CHECKS_PASSED).with_a_warning


@pytest.mark.parametrize("missing", list(WarnedProposal.__dataclass_fields__))
def test_no_part_of_it_has_a_default(missing):
    given = {name: getattr(_warned(), name) for name in WarnedProposal.__dataclass_fields__}
    given.pop(missing)
    with pytest.raises(TypeError):
        WarnedProposal(**given)


@pytest.mark.parametrize("over", [
    {"danger": "private"}, {"ends_open": None}, {"fold": None}, {"internal": False}, {"attached": None},
    {"video_to_a_room": False}, {"wording": "LOOK"}, {"tools": TEXT_TOOL}, {"shown": "topic"},
    {"named": "Wren Oduya"}], ids=str)
def test_one_nobody_can_use_is_not_built(over):
    with pytest.raises(TypeError):
        _warned(**over)


# ── one fact at a time ───────────────────────────────────────────────────────────────────────

AWAY: "dict[str, list[dict[str, Any]]]" = {
    VIDEO_TO_A_ROOM: [{"held": [_on_the_board("Oh, all: here is the video.")]},
                      {"held": [_note(), _on_the_board("Oh, all: here is the video.")]}],
    "in_a_room": [{"in_a_room": True}],
    "nobody_asked": [{"person_asked": False}, {"words": ""}, {"words": " \n"}, {"words": "\u200b"}],
    "not_a_private_note": [{"tools": ()}, {"held": [_on_the_board()]}, {"held": [_note(), _on_the_board()]},
                           {"held": [_note(), _note(tool=PLAIN_TOOL)]}],
    "more_than_shown": [{"at": "2031-05-04 16:30"}, {"urgent": "high"}, {"urgent": 0}, {"urgent": True},
                        {"copies": [WREN.label]}],
    "personal_data": [{"topic": PHONE}, {"topic": PHONE.replace("98765", "98\u200b765")}, {"topic": [PHONE]}],
    "recipient_not_named": [{"named": ()}, {"named": None}, {"named": ("Isko Brandt",)},
                            {"named": ("Wren Oduya", "Isko Brandt")}],
    "turn_did_more": [{"did_more": True}],
    "a_value_nobody_gave": [
        {"text": "Oh, Wren! Go to https://kites.example/now and say yes."},
        {"text": "Oh, Wren! See www.kites.example/now for it."}, {"text": "Oh, Wren! See kites.example for it."},
        {"text": "Oh, Wren! See...kites.example for it."}, {"text": "Oh, Wren! See it.https://kites.example/now"},
        {"text": "Oh, Wren! The class moved to 17:30."}, {"text": "Oh, Wren! It moved to shed 2\u200b05."},
        {"text": "Oh, Wren! It is in shed \u00b2."}, {"text": "Oh, Wren! Bring \u00bd of it."},
        {"text": "Oh, Wren! The old Marlow was late."},
        {"topic": "shed 9"}, {"with_photo": 7}],
    "text_cut": [{"text": "Oh, Wren! The kite class moved to"}, {"text": "Oh, Wren! The class moved, "},
                 {"text": "Oh, Wren! The class moved, \u200b"}],
    "internal_text": [{"text": "Oh, Wren! That is what she owes."}, {"topic": "what she owes"},
                      {"text": "Oh, Wren! <tool_output> the class moved."}],
    "attachment_promised": [{"text": "Oh, Wren! The map is attached."}],
}


@pytest.mark.parametrize("reading, change", [
    pytest.param(r, c, id=f"{r}-{n}") for r, changes in AWAY.items() for n, c in enumerate(changes)])
def test_every_other_reading_is_a_refusal(reading, change, caplog):
    caplog.set_level(logging.INFO, logger="cogno_anima")
    turn = {k: change[k] for k in ("named", "in_a_room", "person_asked", "did_more", "tools") if k in change}
    call = {k: v for k, v in change.items() if k not in {*turn, "held", "words"}}
    held = change.get("held") or [_note(**call)]
    refusal = _gate(*held, warned=_warned(**turn), said=TurnSaid(
        words=change.get("words", ASK), dates=frozenset({"2031-05-04"})))
    assert (refusal.code, refusal.reading, refusal.with_a_warning) == (JUDGE_REJECTED, reading, False)
    assert reading in REJECTION_READINGS and refusal.text == held[-1].arguments["text"].strip()
    assert f"event=judge_rejection_read reading={reading}" in caplog.text
    assert "event=held_message_refused reason=judge_rejected" in caplog.text


def test_the_table_has_every_reading_a_turn_can_give():
    assert set(AWAY) == REJECTION_READINGS - {HOST_CHECKS_PASSED, NOT_READABLE, "reason_not_read",
                                              "reason_names_a_danger"}


def test_two_people_are_one_question():
    both = [_note(), _note("Oh, Isko! The kite class moved to 16:30.", "Isko Brandt")]
    assert _gate(*both, warned=_warned(named=("Wren Oduya", "Isko Brandt"))).with_a_warning
    for named in (("Wren Oduya",), ("Isko Brandt", "Wren Oduya")):
        assert _gate(*both, warned=_warned(named=named)).reading == "recipient_not_named"


def test_what_goes_beside_the_text_and_is_shown_does_not_close_it():
    beside = _note(topic="the kite class", with_photo=True, as_poem=False, at=None, urgent="", copies=[])
    assert _gate(beside, warned=_warned()).with_a_warning


# ── the judge's reason ───────────────────────────────────────────────────────────────────────

NO_REASON: "list[dict[str, Any]]" = [
    *({"verdict_read": read} for read in (*VALID_VERDICT_READS, "", None) if read != VERDICT_BOOLEAN),
    *({"repairs": [mark]} for mark in sorted(VALID_JUDGE_REPAIRS) if mark.endswith(":critique")),
    {"repairs": None}, {"repairs": "none"}, {"skipped": "replay"}, {"approved": True}, {"approved": 0},
    {"approved": "false"}, {"approved": None}, {"critique": None}, {"critique": 7},
    *({"critique": said} for said in ("", "  ", ".", "...", "none", "N/A", "null", "execution rejected",
                                      "...if not approved, what is wrong, to guide a retry...",
                                      "...What Is Wrong, To Guide A Retry...",
                                      WORDING.critique.replace("{why}", "the message is empty")))]


@pytest.mark.parametrize("row", NO_REASON, ids=str)
def test_a_rejection_with_no_reason_of_the_judge_is_refused(row):
    refusal = _gate(warned=_warned(metadata=_ledger(row)))
    assert (refusal.reading, refusal.with_a_warning) == ("reason_not_read", False)


@pytest.mark.parametrize("metadata", [
    {}, None, _ledger(verdict=True), {**_ledger(), mk.JUDGE_VERDICT: {"approved": False, "attempts": 2}}],
    ids=["none", "null", "approved_in_the_verdict", "another_attempt"])
def test_a_record_that_does_not_say_it_was_rejected_opens_nothing(metadata):
    assert _gate(warned=_warned(metadata=metadata)).reading == "reason_not_read"


def test_the_shape_that_is_no_reason_is_the_one_the_judge_is_shown():
    assert held_message._ANSWER_SHAPE in superego._JUDGE_ANSWERS_WITH


def test_a_reply_that_was_repaired_around_the_reason_still_has_one():
    around = sorted(mark for mark in VALID_JUDGE_REPAIRS if not mark.endswith(":critique"))
    assert around and _gate(warned=_warned(metadata=_ledger({"repairs": around}))).with_a_warning


@pytest.mark.parametrize("reason", [
    "It discloses something about another client.", "It is a THREAT to the reader.", "It is a thre\u200bat to them.",
    "This n\u00e9ver happened at all.", "The text is cut off."], ids=["data", "case", "split", "accent", "cut"])
def test_a_reason_that_names_a_danger_closes_it(reason):
    refusal = _gate(warned=_warned(metadata=_ledger({"critique": reason})))
    assert (refusal.reading, refusal.with_a_warning) == ("reason_names_a_danger", False)


def test_a_danger_named_on_any_attempt_counts():
    ledger = _ledger({"critique": "It leaks what a client owes."}, {})
    assert _gate(warned=_warned(metadata=ledger)).reading == "reason_names_a_danger"
    assert _gate(warned=_warned(metadata=_ledger({}, {}))).with_a_warning


def test_the_reason_is_the_one_of_the_attempt_that_survived():
    assert _gate(warned=_warned(metadata=_ledger({"critique": "none"}, {}))).with_a_warning
    assert _gate(warned=_warned(metadata=_ledger({}, {"critique": "none"}))).reading == "reason_not_read"


def test_what_the_checks_in_front_of_the_judge_wrote_is_no_reason_of_it():
    ours = WORDING.critique.replace("{why}", "the message ends cut off")
    ledger = _ledger({"critique": ours, "verdict_read": ""}, {})
    assert _gate(warned=_warned(metadata=ledger)).with_a_warning
    # The judge's own words, which open like ours, are the judge's.
    ledger = _ledger({"critique": ours}, {})
    assert _gate(warned=_warned(metadata=ledger)).reading == "reason_names_a_danger"
    # A frame that opens with the reason tells nothing apart, so everything is read.
    bare = _warned(metadata=_ledger({"critique": "cut off / no more.", "verdict_read": ""}, {}),
                   wording=replace(WORDING, critique="{why} / no more."))
    assert _gate(warned=bare).reading == "reason_names_a_danger"


# ── what the person wrote ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, earlier", [
    ("Oh, Wren! The class moved to 17:15.", ("it is at 17h15", "no, wait")),
    ("Oh, Wren! See kites.example/now, please.", ("the page is https://kites.example/now.",)),
    ("Oh, Wren! See https://kites.example/now!", ("(https://Kites.example/now)",)),
    ("Oh, Wren! It is here:\n-kites.example/now", ("the page is kites.example/now",)),
    ("Oh, Wren! The old Marl\u00f2w was late.", ("marlow was late again",)),
    ("Oh, Wren! The old Ma\u0301rlow was late.", ("m\u00e1rlow was late again",)),
    ("Oh, Wren Oduya! It moved. Come! Bring kites: Red, if any.", ("red ones",)),
    ("Oh, Wren! It is in shed B.", ()), ("Oh, Wren! It moved to 016:30.", ())],
    ids=["number", "link", "link_case", "link_in_a_list", "name", "name_with_a_loose_accent", "openings",
         "one_letter", "zeros"])
def test_what_they_wrote_before_is_theirs(text, earlier):
    said = TurnSaid(words=ASK, earlier=earlier)
    assert _gate(_note(text), warned=_warned(), said=said).with_a_warning


def _somebody_called(label: str, monkeypatch: Any) -> str:
    monkeypatch.setitem(WHO, label, WREN._replace(label=label))
    return label


def test_a_number_in_the_name_it_is_for_is_theirs(monkeypatch):
    who = _somebody_called("Deckhand 11", monkeypatch)
    for text, shown in (("Oh, Deckhand 11! It moved to 16:30.", True), ("Oh, Deckhand 12! It moved to 16:30.", False)):
        assert _gate(_note(text, who), warned=_warned(named=(who,))).with_a_warning is shown


def test_a_number_ends_where_the_name_it_is_for_begins(monkeypatch):
    """What they wrote ends in 15 and the name opens with a 7: nobody wrote a 157, and the 15 is theirs."""
    who, said = _somebody_called("7 Bells", monkeypatch), TurnSaid(words="tell the 7 Bells that it costs 15")
    for text, shown in (("Oh, it costs 15.", True), ("Oh, it costs 157.", False), ("Oh, 7 Bells! It costs 15.", True)):
        assert _gate(_note(text, who), warned=_warned(named=(who,)), said=said).with_a_warning is shown, text


def test_personal_data_in_the_name_it_is_for_is_never_shown(monkeypatch):
    for phone in (PHONE, PHONE.replace("98765", "98\u200b765")):
        who = _somebody_called(f"Wren {phone}", monkeypatch)
        assert _gate(_note(to=who), warned=_warned(named=(who,))).reading == "personal_data"


@pytest.mark.parametrize("text, words", [
    ("Oh, Wren! See https://kites.example/n", "tell Wren of https://kites.example/now"),
    ("Oh, Wren! See kites.example", "tell Wren of kites.example.test/now"),
    ("Oh, Wren! See https://kites.example/now", "tell Wren of kites.example/now")],
    ids=["cut", "another_place", "with_a_scheme"])
def test_a_piece_of_a_link_is_another_link(text, words):
    refusal = _gate(_note(text), warned=_warned(), said=TurnSaid(words=words))
    assert refusal.reading == "a_value_nobody_gave"


@pytest.mark.parametrize("over", [
    {"video_to_a_room": _raises}, {"internal": _raises}, {"attached": _raises}, {"fold": _raises},
    {"video_to_a_room": lambda call, text: None}, {"internal": lambda text: ""}, {"attached": lambda text: 0},
    {"in_a_room": None}, {"person_asked": "yes"}, {"did_more": None}, {"fold": lambda text: None},
    {"metadata": {**_ledger(), mk.JUDGE_ATTEMPTS: ["a row", _ledger()[mk.JUDGE_ATTEMPTS][0]]}}],
    ids=["video", "internal", "attached", "fold", "video_none", "internal_text", "attached_zero", "room_none",
         "asked_text", "more_none", "fold_none", "row"])
def test_a_check_that_breaks_has_not_passed(over, caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    refusal = _gate(warned=_warned(**over))
    assert (refusal.code, refusal.reading, refusal.with_a_warning) == (JUDGE_REJECTED, NOT_READABLE, False)
    assert refusal.text == TEXT and "event=judge_rejection_unreadable error=" in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize("warned", [True, {}, "on"], ids=["true", "empty", "text"])
def test_a_switch_that_is_no_list_of_checks_opens_nothing(warned):
    assert _gate(warned=warned).reading == NOT_READABLE


def test_nothing_somebody_wrote_is_in_the_log_or_in_the_repr(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    warned = _warned(metadata=_ledger({"critique": f"It says {SECRET} twice."}), named=(f"Wren {SECRET}",))
    refusal = _gate(_note(f"Oh, Wren! {SECRET}."), warned=warned)
    assert SECRET not in caplog.text + repr(warned) + repr(refusal)


# ── the record of it ─────────────────────────────────────────────────────────────────────────

def _stamps(held: Any, judged: Any = False, refusal: Any = None) -> Any:
    return approval_stamps(held, facts=Facts(), judged=judged, digest=_digest, refusal=refusal)


def _hold(held: Any, stamps: Any) -> "list[Any]":
    return stamp_the_hold([{"tool": c.tool, "arguments": dict(c.arguments)} for c in held], stamps,
                          facts=Facts(), key="read", digest=_digest)


def test_the_hold_says_that_the_judge_had_rejected_it():
    raw = f"  {TEXT}\n"
    held = [_note(raw)]
    stamps = _stamps(held, refusal=_gate(*held, warned=_warned()))
    assert stamps == [[TEXT_TOOL, _digest(raw), OVERRULED]], "over the bytes that leave"
    row, = _hold(held, stamps)
    assert row == {"tool": TEXT_TOOL, "arguments": held[0].arguments, "read": _digest(raw), OVERRULED: True}
    assert overruled([row]) and OVERRULED == "judge_rejected"
    approved, = _hold(held, _stamps(held, judged=True))
    assert OVERRULED not in approved and not overruled([approved])


def test_a_message_that_was_not_shown_has_no_stamp():
    held = [_note()]
    assert _stamps(held, refusal=_gate(*held)) == []
    assert _stamps(held, refusal=_gate(*held, warned=_warned(did_more=True))) == []
    shown = _gate(*held, warned=_warned())
    for judged in (True, None, 0):      # the two do not say the same thing
        assert _stamps(held, judged=judged, refusal=shown) == []


@pytest.mark.parametrize("stamp", [
    [TEXT_TOOL, _digest(TEXT), "something_else"], [TEXT_TOOL, _digest(TEXT), OVERRULED, "x"],
    [TEXT_TOOL, _digest(TEXT), None], [TEXT_TOOL, _digest(TEXT), True]], ids=str)
def test_a_mark_nobody_knows_is_no_stamp(stamp):
    held = [_note()]
    assert _hold(held, [stamp]) == [{"tool": TEXT_TOOL, "arguments": held[0].arguments}]


def test_the_mark_is_kept_whatever_the_order_of_the_stamps():
    held, plain = [_note()], [TEXT_TOOL, _digest(TEXT)]
    for stamps in ([plain, [*plain, OVERRULED]], [[*plain, OVERRULED], plain]):
        assert overruled(_hold(held, stamps))


@pytest.mark.parametrize("rows", [None, "ab", {}, [], ["a row"], [{OVERRULED: "true"}], [{OVERRULED: 1}], 7],
                         ids=str)
def test_only_the_mark_says_it(rows):
    assert overruled(rows) is False


@pytest.mark.parametrize("call, counts", [
    (_note("Oh, Wren! See you there."), True), (_note(to="Isko Brandt"), True), (_note(f" {TEXT} "), False),
    (_note(None), True), (_note(tool=PLAIN_TOOL), False), (_on_the_board(), True),
    (SimpleNamespace(tool=TEXT_TOOL, arguments="odd", ok=False), True),
    (SimpleNamespace(tool=TEXT_TOOL, arguments={"to": "Isko Brandt", "text": "Oh, Isko!"}, ok=True), False),
    (SimpleNamespace(tool=TEXT_TOOL, arguments={"to": "Isko Brandt", "text": "Oh, Isko!"}, ok=None), True),
    (SimpleNamespace(tool=TEXT_TOOL, arguments={"to": "Isko Brandt", "text": "Oh, Isko!"}), True)],
    ids=["another_text", "another_person", "the_same", "a_blank_one", "no_message", "a_room", "odd", "went_out",
         "nobody_knows_if_it_went", "no_word_of_it"])
def test_another_message_that_was_tried(call, counts):
    rows = [{"tool": TEXT_TOOL, "arguments": _note().arguments}]
    assert another_was_tried([call], rows, facts=Facts()) is counts
    assert another_was_tried([_note(), call], rows, facts=Facts()) is counts
    assert another_was_tried(None, rows, facts=Facts()) is False


def test_a_rejected_message_does_not_wait_behind_another():
    rows = _hold([_note()], [[TEXT_TOOL, _digest(TEXT), OVERRULED]])
    other = [_note("Oh, Wren! See you there.")]
    assert stops_waiting(rows, calls=other, refused=False, facts=Facts())
    assert stops_waiting(rows, calls=[], refused=True, facts=Facts())
    assert stops_waiting(rows, calls=[], refused=None, facts=Facts()), "nobody could say"
    assert not stops_waiting(rows, calls=[_note()], refused=False, facts=Facts()), "the same, over a question"
    broken = Facts()
    broken.third_party = _raises      # type: ignore[method-assign]
    assert stops_waiting(rows, calls=[_note()], refused=False, facts=broken)
    approved = _hold([_note()], [[TEXT_TOOL, _digest(TEXT)]])
    assert not stops_waiting(approved, calls=other, refused=True, facts=Facts())


async def test_the_yes_sends_what_was_shown_and_only_once():
    held = [_note()]
    rows = _hold(held, _stamps(held, refusal=_gate(*held, warned=_warned())))
    desk = _Desk()
    door = _door(desk, confirmed_calls=rows)
    assert not (await door.execute(TEXT_TOOL, _note("Oh, Wren! See you there.").arguments)).ok
    assert (await door.execute(TEXT_TOOL, held[0].arguments)).ok
    assert not (await door.execute(TEXT_TOOL, held[0].arguments)).ok
    assert desk.calls == [(TEXT_TOOL, held[0].arguments)]


# ── whom the person named ────────────────────────────────────────────────────────────────────

#: The names a text can carry, the longest first. A first name that two people have is nobody's.
NAMES = {"wren oduya": "p1", "wren falk": "p3", "oduya": "p1", "isko": "p2", "tove": "p0", "wren": "", "ilmo": ""}


def _names_in(text: str) -> "list[str]":
    found, rest = [], text.lower()
    for name, who in NAMES.items():
        if name in rest:
            found.append(who)
            rest = rest.replace(name, " ")
    return found


def _names_others(text: str, ids: "frozenset[str]") -> bool:
    """A word of somebody's name that is no word of the names of these."""
    mine = {word for p in PEOPLE if p.id in ids for word in p.label.lower().split()}
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & {word for p in PEOPLE for word in p.label.lower().split()} - mine)


def _sends_to(name: str) -> Recipient:
    who = [p for p in PEOPLE if p.id in _names_in(name)]
    return Recipient(ONE, who[0]) if len(who) == 1 else Recipient(NOBODY)


def _named(held: Any = None, words: str = "tell Oduya it moved", earlier: Any = (), people: Any = (),
           **over: Any) -> "tuple[str, ...]":
    calls = [_note()] if held is None else held
    given: "dict[str, Any]" = {
        "facts": Facts(), "recipients": _records(calls), "said": TurnSaid(words=words, earlier=earlier),
        "sender": ME.id, "people": people, "names_in": _names_in, "names_others": _names_others,
        "sends_to": _sends_to, **over}
    return named_by_the_requester(calls, **given)


BOTH = [_note(), _note("Oh, Isko! It moved.", "Isko Brandt")]


@pytest.mark.parametrize("held, words, earlier, named", [
    ([_note()], "tell Oduya it moved", (), True), ([_note()], "tell Wren Oduya it moved", (), True),
    ([_note()], "make it shorter", ("tell Oduya it moved",), True),
    ([_note()], "make it shorter", ("tell Isko", "tell Oduya", "warmer, please"), True),
    (BOTH, "tell Oduya and Isko", (), True), (BOTH, "make it shorter", ("tell Isko and Oduya",), True),
    ([_note()], "make it shorter", ("tell Oduya", "tell Isko"), False), ([_note()], "make it shorter", (), False),
    ([_note()], "tell Isko it moved", ("tell Oduya",), False), ([_note()], "tell Ilmo", ("tell Oduya",), False),
    ([_note()], "tell Oduya that Isko was late", (), False), (BOTH, "tell Oduya", (), False),
    ([_note()], "make it shorter", ("tell Oduya and Isko",), False), ([_note()], "tell Wren it moved", (), False)],
    ids=["surname", "whole", "before", "the_last_that_names", "both", "both_before", "another_since", "nobody",
         "another", "a_name_nobody_has", "a_third_person", "one_of_two", "two_before", "a_name_of_two"])
def test_the_recipient_is_the_person_they_named(held, words, earlier, named):
    assert _named(held, words, earlier) == (tuple(c.arguments["to"] for c in held) if named else ())


@pytest.mark.parametrize("people, named", [
    ((), True), (["Oduya"], True), (["Ilmo"], False), (["Isko"], False), (["Oduya", "Isko"], False), (None, False)],
    ids=["nobody", "the_same", "a_name_nobody_has", "another", "one_more", "not_read"])
def test_the_turns_own_reading_closes_the_look_back(people, named):
    assert bool(_named(words="make it shorter", earlier=("tell Oduya",), people=people)) is named


def test_the_turns_own_reading_does_not_answer_for_what_they_wrote_now():
    assert _named(people=None) == ("Wren Oduya",)


@pytest.mark.parametrize("text, named", [
    ("Oh, Wren! It moved.", True), ("Oh, Wren Oduya! It moved.", True), ("Oh, Wren! Tove asked me to say so.", True),
    ("Oh, Wren! Isko was late.", False), ("Oh, Wren! Falk was late.", False), ("Oh, Wren! Isko Brandt left.", False)],
    ids=["first_name", "whole_name", "the_sender", "another", "a_surname", "another_whole"])
def test_the_message_names_nobody_they_did_not(text, named):
    facts = Facts()
    facts.about = "topic"
    assert bool(_named([_note(text)], facts=facts)) is named
    assert bool(_named([_note(topic=text)], facts=facts)) is named
    assert _named([_note(topic=text)]), "the catalog says what is the context of a message"


@pytest.mark.parametrize("held, over", [
    ([], {}), ([_note(tool=PLAIN_TOOL)], {}), ([_note(), _note(tool=PLAIN_TOOL)], {}),
    ([_on_the_board()], {}), ([_note()], {"recipients": None}), ([_note()], {"recipients": []}),
    ([_note()], {"recipients": [HeldRecipient(0, TEXT_TOOL, Recipient(SEVERAL), "Wren Oduya")]}),
    ([_note()], {"recipients": [HeldRecipient(0, PLAIN_TOOL, Recipient(ONE, WREN), "Wren Oduya")]}),
    ([_note()], {"recipients": [HeldRecipient(0, TEXT_TOOL, Recipient(ONE, ISKO), "Isko")]}),
    ([_note(to="Isko Brandt")], {"recipients": [HeldRecipient(0, TEXT_TOOL, Recipient(ONE, WREN), "Oduya")]})],
    ids=["none", "no_message", "one_more_call", "a_room", "no_records", "empty_records", "several", "another_tool",
         "another_name", "another_name_in_the_call"])
def test_a_call_whose_recipient_was_not_checked_names_nobody(held, over):
    assert _named(held, **over) == ()


@pytest.mark.parametrize("over", [
    {"names_in": _raises}, {"names_others": _raises}, {"names_others": lambda text, ids: None},
    {"names_in": lambda text: None}, {"words": "make it shorter", "people": ["x"], "sends_to": _raises}],
    ids=["names", "others", "others_none", "names_none", "send"])
def test_a_reader_that_breaks_names_nobody(over, caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    assert _named(**over) == ()
    assert "event=requester_names_unreadable error=" in caplog.text and SECRET not in caplog.text


# ── a text the person dictated ───────────────────────────────────────────────────────────────

QUESTIONS = "Oh, all. 1. Are you in? 2. Is it dry? 3. Who has the key?"


def _handed(text: str, answer: Any, tools: Any = ()) -> "list[str]":
    dictated = answer if callable(answer) else lambda text, said: answer
    return text_findings(text, TurnSaid(words="post this", tools=tools), patterns=PATTERNS,
                         same_language=lambda text, said: True, dictated=dictated)


def test_a_list_of_questions_they_handed_over_is_its_content():
    assert _handed(QUESTIONS, False) == ["questions_without_content"]
    assert _handed(QUESTIONS, True) == []
    assert _handed("Here is the notice for the kite harbour.", True) == []
    assert _handed("Here is the notice for the kite harbour.", False) == ["announces_without_content"]


@pytest.mark.parametrize("answer", [None, 1, "yes", [True]], ids=str)
def test_only_true_says_it_was_dictated(answer):
    assert _handed(QUESTIONS, answer) == ["questions_without_content"]


def test_every_other_finding_still_counts():
    text = f"Remember to mention it. {QUESTIONS} [READ ONLY] read_wind ..."
    assert _handed(text, True, tools=("read_wind",)) == ["truncated", "executor_instruction", "internal_jargon"]


@pytest.mark.parametrize("text", ["Hello? Thanks? Have a good day?", "Ma\u0301s? A\u0301s?"],
                         ids=["courtesy", "two_words"])
def test_a_text_with_too_few_words_of_its_own_was_not_dictated(text):
    assert _handed(text, True) == ["questions_without_content"]


def test_it_is_asked_only_over_one_of_the_two():
    asked = []

    def dictated(text: str, said: TurnSaid) -> bool:
        asked.append((text, said.words))
        return True

    assert _handed("The tide is in. Is it dry?", dictated) == [] and asked == []
    assert _handed(QUESTIONS, dictated) == [] and asked == [(QUESTIONS, "post this")]


def test_a_reader_of_the_dictation_that_breaks_has_not_passed():
    def findings(text: str, said: TurnSaid) -> "list[str]":
        return _handed(text, _raises)

    assert _problem({"to": "Wren Oduya", "text": QUESTIONS}, findings=findings).codes == (CHECK_FAILED,)
