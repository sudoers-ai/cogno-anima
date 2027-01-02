"""`tools.held_message`: two people in one name are asked about once, and neither of them is written to.

"Vale e Rossa" may be two people, or one with two surnames, and only the person who asked can say which. The
door refuses it so that they are asked. Each half alone is somebody's name, though: a door that forgot what it
had refused would let the message out once for each half. The people are invented, and the library's own
resolver reads their names.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from cogno_anima.security.visible_text import visible_text
from cogno_anima.stages.ego import EgoStage
from cogno_anima.tools.held_message import EXECUTOR_REASONS, ONE_CALL_EACH
from cogno_anima.tools.held_recipient import (
    JOINED,
    NOBODY,
    ONE,
    OTHER_COMPANY,
    SELF,
    SEVERAL,
    TOO_MANY,
    UNREADABLE,
    Person,
    Recipient,
    resolve_recipient,
)
from tests.unit.test_ego import ScriptedToolCallingBackend, _ctx, _tool_turn
from tests.unit.test_held_message import WORDING, _args, _Desk, _door, _rules
from tests.unit.test_held_recipient import TEXT_TOOL, Facts
from tests.unit.test_one_text_two_people import HERE, JOINS, ME, by_name

SUNNA, MAREN = Person("v1", "Sunna Vale", HERE), Person("v2", "Maren Rossa", HERE)
CREW = [ME, SUNNA, MAREN, Person("v3", "Bento Falk", HERE), Person("v4", "Noa Hale", HERE)]
BOTH = "Vale e Rossa"


def _who(name: Any) -> Recipient:
    """The library's resolver over the crew, with a rule that reads a name as it is shown."""
    return resolve_recipient(name, people=CREW, sender=ME, joins=JOINS,
                             search_name=lambda query, entries, said="": by_name(visible_text(query), entries, said))


def _reason(code: str) -> str:
    return WORDING.refused.replace("{why}", EXECUTOR_REASONS[code])


ASKED = _reason(f"recipient_{JOINED}")


async def _tries(door: Any, *names: Any, tool: str = TEXT_TOOL) -> "list[str]":
    """What the executor reads after one call to each of ``names``: ``""`` for a message that left."""
    return [(await door.execute(tool, _args(to=name))).error or "" for name in names]


def _written_to(desk: Any) -> "list[str]":
    return [arguments["to"] for _tool, arguments in desk.calls]


# ── nobody is written to ─────────────────────────────────────────────────────────────────────

async def test_the_question_stands_for_the_rest_of_the_turn():
    desk = _Desk()
    door = _door(desk, recipient=_who)
    assert await _tries(door, BOTH, "Vale", "Rossa", "rossa", "Rossa e Vale", "Vale Rossa", BOTH) == [ASKED] * 7
    assert desk.calls == [] and door.refused == 7


@pytest.mark.parametrize("half", [
    "Vale", "Rossa", "ROSSA", "Vále", "  Vale ", "Vale.", "Va\u200ble", "\uff36\uff41\uff4c\uff45"],
    ids=["first", "second", "capitals", "accent", "blanks", "point", "invisible", "wide"])
async def test_a_half_is_a_half_however_it_is_written(half):
    assert _who(half).outcome == ONE, "alone it is somebody, and the message would leave"
    desk = _Desk()
    for both in (BOTH, "Vale/Rossa"):
        assert await _tries(_door(desk, recipient=_who), both, half) == [ASKED] * 2
    assert desk.calls == []


@pytest.mark.parametrize("name", ["Sunna Vale", "Maren Rossa", "SUNNA VALE", "Sunna", "the Sunna Vale", "Maren Rossa."])
async def test_the_full_name_of_somebody_it_may_be_is_a_half_too(name):
    """An executor can look both halves up and come back with a name nobody said. Somebody else still receives."""
    assert _who(name).outcome == ONE and _who(name).person in _who(BOTH).everyone
    desk = _Desk()
    assert await _tries(_door(desk, recipient=_who), BOTH, name, "Bento Falk", "Noa") == [ASKED, ASKED, "", ""]
    assert _written_to(desk) == ["Bento Falk", "Noa"]


async def test_a_half_that_is_two_people_is_both_of_them():
    """The list shown to the person names nobody then. The door knows who they are all the same."""
    ilse = Person("v5", "Ilse Vale", HERE)

    def two_vales(name: Any) -> Recipient:
        return resolve_recipient(name, people=[*CREW, ilse], sender=ME, joins=JOINS, search_name=by_name)

    both = two_vales(BOTH)
    assert both == Recipient(JOINED) and set(both.everyone) == {SUNNA, ilse, MAREN}
    assert "Vale" not in repr(both) and "Rossa" not in repr(both)
    desk = _Desk()
    assert await _tries(_door(desk, recipient=two_vales), BOTH, "Ilse Vale", "Sunna Vale") == [ASKED] * 3
    assert desk.calls == []


async def test_the_one_person_found_for_two_names_does_not_get_it_by_their_own():
    """The rule found one of the two in what was typed, and the other would be lost: nobody can say that it is them."""
    def typed(query: str, entries: Any, said: str = "") -> Any:
        found = by_name(query, entries)
        there = [entry for entry in entries if said and entry[1] in said]
        return by_name(there[0][1], entries) if found.outcome == "none" and len(there) == 1 else found

    def who(name: Any) -> Recipient:
        return resolve_recipient(name, people=CREW, sender=ME, joins=JOINS, search_name=typed, said="tell Bento Falk")

    assert who("the baker and the smith") == Recipient(JOINED) and who("the baker and the smith").everyone == (CREW[3],)
    desk = _Desk()
    assert await _tries(_door(desk, recipient=who), "the baker and the smith", "Bento Falk", "Noa Hale") == [
        ASKED, ASKED, ""]
    assert _written_to(desk) == ["Noa Hale"]


@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
async def test_an_executor_that_tries_each_half_writes_to_nobody(native):
    """In one step or in several: what it was told is only words, and the door does not depend on them."""
    halves = [_tool_turn(TEXT_TOOL, _args(to=name))["tool_calls"][0] for name in ("Vale", "Rossa")]
    backend = ScriptedToolCallingBackend([
        _tool_turn(TEXT_TOOL, _args(to=BOTH)), {"content": "", "tool_calls": halves},
        _tool_turn(TEXT_TOOL, _args(to="rossa")), {"content": "Who should receive it?"}], native=native)
    desk = _Desk()
    ego = (await EgoStage().process(_ctx(), backend, _door(desk, recipient=_who), system_prompt="Carry it.")).ego_result
    assert desk.calls == [] and ego.draft == "Who should receive it?"
    assert [(call.arguments["to"], call.ok, call.error) for call in ego.tools_executed] == [
        (name, False, ASKED) for name in (BOTH, "Vale", "Rossa", "rossa")]


async def test_it_is_kept_for_every_tool_and_stops_nothing_that_was_confirmed():
    """The question is who the person meant, whatever carries the message. A yes has answered it."""
    letter = "send_letter"

    class _TwoTools(Facts):
        def delivered_text(self, tool: str) -> str:
            return super().delivered_text(TEXT_TOOL if tool == letter else tool)

        def third_party(self, tool: str) -> bool:
            return super().third_party(TEXT_TOOL if tool == letter else tool)

        def recipient_name(self, tool: str) -> str:
            return super().recipient_name(TEXT_TOOL if tool == letter else tool)

    for confirmed, last in (((), ASKED), ([{"tool": letter, "arguments": _args(to="Vale")}], "")):
        desk = _Desk()
        door = _door(desk, rules=_rules(facts=_TwoTools()), recipient=_who, confirmed_calls=confirmed)
        assert await _tries(door, BOTH, "Vale") == [ASKED] * 2
        assert await _tries(door, "Vale", tool=letter) == [last]
        assert desk.calls == ([] if last else [(letter, _args(to="Vale"))])


def test_the_reason_asks_for_one_question_and_for_no_other_call():
    """Word for word. An executor told to get the name of each person can take it for one call to each."""
    assert EXECUTOR_REASONS[f"recipient_{JOINED}"] == (
        "only the user knows whether that recipient is one person or more than one, so nobody gets this message now. "
        "Do not call the tool again in this reply, not with one of the names either. Answer the user with ONE "
        "question: who exactly should receive it, with the full name of each person")


# ── everything else goes as it went ──────────────────────────────────────────────────────────

async def test_whoever_is_no_part_of_it_is_asked_about_as_always():
    """A part is made of whole words: "Val" is another name, and so is one that has a word more."""
    asked: "list[Any]" = []
    desk = _Desk()
    door = _door(desk, recipient=lambda name: asked.append(name) or _who(name))
    nobody, unread = _reason(f"recipient_{NOBODY}"), _reason(f"recipient_{UNREADABLE}")
    assert await _tries(door, BOTH, "Vale", "Bento", "Zenna", "Val", "Vale Bento", "&", None, 7) == [
        ASKED, ASKED, "", nobody, nobody, nobody, nobody, unread, unread]
    assert _written_to(desk) == ["Bento"]
    assert asked == [BOTH, "Bento", "Zenna", "Val", "Vale Bento", "&", None, 7], "a half is not asked about again"


async def test_what_the_executor_was_told_decides_what_its_next_calls_do():
    """Told to call once for each, it does, and both calls go. Told to ask, neither does."""
    for both, told, left in (("Bento e Noa", _reason(ONE_CALL_EACH), ["Bento", "Noa"]), (BOTH, ASKED, []),
                             ("Bento Falk e Noa Hale", _reason(ONE_CALL_EACH), ["Bento Falk", "Noa Hale"])):
        desk, halves = _Desk(), both.split(" e ")
        after = [""] * 2 if left else [ASKED] * 2
        assert await _tries(_door(desk, recipient=_who), both, *halves) == [told, *after]
        assert _written_to(desk) == left


async def test_the_next_turn_starts_with_nothing_kept():
    """The person has answered by then, and the answer may be one of the two."""
    desk = _Desk()
    for _turn in range(2):
        assert await _tries(_door(desk, recipient=_who), BOTH, "Vale") == [ASKED] * 2
    assert await _tries(_door(desk, recipient=_who), "Vale") == [""]
    assert _written_to(desk) == ["Vale"]


@pytest.mark.parametrize("answer, kept", [
    (Recipient(JOINED), True), (Recipient(JOINED, one_call_each=True), False), (Recipient(SEVERAL), False),
    (Recipient(TOO_MANY), False), (Recipient(NOBODY), False), (Recipient(SELF), False),
    (Recipient(OTHER_COMPANY), False), (Recipient(UNREADABLE), False), (None, False)],
    ids=["joined", "one_call_each", "several", "too_many", "nobody", "self", "other_company", "unreadable", "broke"])
async def test_only_a_name_the_person_has_to_explain_is_kept(answer, kept):
    """The others say something about one name, and the next one may be the right one."""
    desk = _Desk()
    known = {"Vale Rossa": answer, "Vale": Recipient(ONE, SUNNA)}
    first, then = await _tries(_door(desk, recipient=known.__getitem__), "Vale Rossa", "Vale")
    assert first != "" and then == (ASKED if kept else "")
    assert _written_to(desk) == ([] if kept else ["Vale"])


async def test_two_questions_are_two():
    """Each is kept, whole and in parts. A name with one word of each is a part of neither."""
    joined = (BOTH, "Bento e Noa")
    desk = _Desk()
    door = _door(desk, recipient=lambda name: Recipient(JOINED) if name in joined else Recipient(ONE, MAREN))
    assert await _tries(door, *joined, "Rossa Bento", "Noa e Bento", "Noa", "Vale") == [
        ASKED, ASKED, "", ASKED, ASKED, ASKED]
    assert _written_to(desk) == ["Rossa Bento"]


async def test_the_people_of_the_first_question_are_kept_when_there_is_a_second():
    desk = _Desk()
    assert await _tries(_door(desk, recipient=_who), BOTH, "Falk e Hale", "Sunna Vale", "Noa Hale") == [ASKED] * 4
    assert desk.calls == []


async def test_the_line_has_the_reason_and_no_name(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima.tools.held_message")
    await _tries(_door(_Desk(), recipient=_who), BOTH, "Vale")
    assert [r.getMessage() for r in caplog.records] == [
        f"event=message_refused_at_execute reason=recipient_{JOINED}"] * 2
