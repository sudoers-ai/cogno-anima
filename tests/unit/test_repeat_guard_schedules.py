"""`tools.repeat_guard`: a scheduled message that was cancelled can be scheduled again, and one that left
cannot be sent again.

The two are told apart by the time the call carries, and by nothing that is stored. A cancellation that
forgot too much would let a message out twice; one that forgot too little answers "it is scheduled" about a
message nobody will send. The tools, people and values are invented.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from cogno_anima.tools.repeat_guard import (
    DELIVERED,
    EVERY_ARGUMENT,
    NEW,
    SCHEDULED,
    SENT,
    UNKNOWN,
    CallCheck,
    InMemoryRepeatStore,
    RepeatGuard,
    RepeatGuardNotBuilt,
    RepeatRule,
    default_scheduled_notice,
    family_key,
    forget_scheduled,
    scheduled,
)
from cogno_anima.types import ToolResult

SEND, POST, CANCEL = "send_postcard", "post_on_board", "cancel_postcard"
LEND, RETURN = "lend_kite", "return_kite"
COMPANY, ACTOR = "harbour", "keeper-7"
START = datetime(2031, 5, 4, 9, 15, tzinfo=timezone.utc)
CARD = {"to": "Wren Oduya", "text": "The kites are dry again."}
LATER = {**CARD, "at": "2031-05-04 16:30"}
NOTE = {"text": "The pier is closed.", "at": "2031-05-05 08:00"}
SECRET = "zzkestrelzz"
RULES = {SEND: RepeatRule(1800, errand=("to", "text", "at"), aside=("tone",), when="at"),
         POST: RepeatRule(1800, errand=("text", "at"), when="at"), LEND: RepeatRule(600, errand=("kite",))}
UNDOES = {CANCEL: (scheduled(SEND), scheduled(POST)), RETURN: (LEND,)}


class _Desk:
    """Records every call that REACHED it. ``outcome`` is a result, or an exception to raise."""

    def __init__(self, outcome: Any = None) -> None:
        self.calls: "list[tuple[str, Any]]" = []
        self.outcome = outcome

    def tools_schema(self) -> "list[dict]":
        return []

    async def execute(self, name: str, arguments: Any) -> Any:
        self.calls.append((name, arguments))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome or ToolResult(output="done", side_effect=True)


class _Turns:
    """The turns of one conversation over one store: each call has a guard of its own."""

    def __init__(self, store: Any = None, **over: Any) -> None:
        self.store = InMemoryRepeatStore() if store is None else store
        self.desk, self.over, self.now = _Desk(), over, START

    def guard(self, **over: Any) -> RepeatGuard:
        given: "dict[str, Any]" = {"company": COMPANY, "actor": ACTOR, "rules": RULES, "undoes": UNDOES,
                                   "clock": lambda: self.now, **self.over, **over}
        return RepeatGuard(self.store, **given)

    async def does(self, tool: str, arguments: Any, outcome: Any = None, **over: Any) -> Any:
        self.desk.outcome = outcome
        return await self.guard(**over).over(self.desk).execute(tool, dict(arguments))

    async def asks(self, tool: str, arguments: Any, **over: Any) -> Any:
        return await self.guard(**over).delivered([SimpleNamespace(tool=tool, arguments=dict(arguments))])

    def ran(self, tool: str) -> int:
        return sum(name == tool for name, _ in self.desk.calls)


# ── scheduled, cancelled, scheduled again ────────────────────────────────────────────────────

@pytest.mark.parametrize("tool, call", [(SEND, LATER), (POST, NOTE)], ids=["to_a_person", "to_a_board"])
async def test_what_was_cancelled_can_be_scheduled_again(tool, call):
    turns = _Turns()
    await turns.does(tool, call)
    await turns.does(tool, call)
    assert turns.ran(tool) == 1 and (await turns.asks(tool, call)).state == DELIVERED
    await turns.does(CANCEL, {"id": "7"})
    assert (await turns.asks(tool, call)).state == NEW
    assert (await turns.does(tool, call)).side_effect and turns.ran(tool) == 2


@pytest.mark.parametrize("sent", [CARD, {**CARD, "at": ""}, {**CARD, "at": None}, {**CARD, "at": " \u200b"},
                                  {**CARD, "tone": "warm"}], ids=["no_time", "blank", "null", "invisible", "aside"])
async def test_what_left_at_once_is_not_forgotten_by_a_cancellation(sent):
    """Nothing calls it back, so the same message again is a second one in somebody's hands."""
    turns = _Turns()
    await turns.does(SEND, sent)
    await turns.does(SEND, LATER)
    await turns.does(CANCEL, {"id": "7"})
    assert (await turns.asks(SEND, sent)).state == DELIVERED
    assert "NOT REPEATED" in (await turns.does(SEND, sent)).output
    assert [args.get("at") for name, args in turns.desk.calls if name == SEND] == [sent.get("at"), LATER["at"]]


@pytest.mark.parametrize("outcome", [
    ToolResult(output="", ok=False, error="no such postcard"), ToolResult(output="nothing was scheduled"),
    ToolResult(output="which one?", side_effect=True, needs_confirmation=True)], ids=["failed", "found_none", "asked"])
async def test_a_cancellation_that_cancelled_nothing_forgets_nothing(outcome):
    turns = _Turns()
    await turns.does(SEND, LATER)
    await turns.does(CANCEL, {"id": "7"}, outcome)
    assert (await turns.asks(SEND, LATER)).state == DELIVERED


async def test_a_colleague_cancels_and_another_company_does_not():
    turns = _Turns()
    await turns.does(SEND, LATER)
    await turns.does(CANCEL, {"id": "7"}, company="marina")
    assert (await turns.asks(SEND, LATER)).state == DELIVERED
    await turns.does(CANCEL, {"id": "7"}, actor="keeper-8")
    assert (await turns.asks(SEND, LATER)).state == NEW


async def test_a_schedule_with_no_outcome_can_be_cancelled_and_a_send_with_none_cannot():
    """It may have been scheduled, and then its cancellation may have cancelled it."""
    turns = _Turns()
    for call in (LATER, CARD):
        with pytest.raises(TimeoutError):
            await turns.does(SEND, call, TimeoutError(SECRET))
        assert (await turns.asks(SEND, call)).state == UNKNOWN
    await turns.does(CANCEL, {"id": "7"})
    assert (await turns.asks(SEND, LATER)).state == NEW
    assert (await turns.asks(SEND, CARD)).state == UNKNOWN


async def test_the_other_undo_forgets_what_it_always_did():
    turns = _Turns()
    for tool, call in ((LEND, {"kite": "red"}), (SEND, LATER)):
        await turns.does(tool, call)
    await turns.does(RETURN, {"kite": "red"})
    assert (await turns.asks(LEND, {"kite": "red"})).state == NEW
    assert (await turns.asks(SEND, LATER)).state == DELIVERED


# ── cancelled where no executor runs ─────────────────────────────────────────────────────────

async def test_a_cancellation_from_outside_a_conversation_forgets_the_same():
    turns = _Turns()
    for tool, call in ((SEND, LATER), (POST, NOTE), (SEND, CARD), (LEND, {"kite": "red"})):
        await turns.does(tool, call)
    assert await forget_scheduled(turns.store, company="marina", tools=(SEND, POST)) is True
    assert (await turns.asks(SEND, LATER)).state == DELIVERED
    assert await forget_scheduled(turns.store, company=COMPANY, tools=iter([SEND, POST])) is True
    states = [(await turns.asks(tool, call)).state
              for tool, call in ((SEND, LATER), (POST, NOTE), (SEND, CARD), (LEND, {"kite": "red"}))]
    assert states == [NEW, NEW, DELIVERED, DELIVERED]


async def test_a_store_that_fails_never_undoes_the_cancellation(caplog):
    class _Broken(InMemoryRepeatStore):
        asked = 0

        async def forget_family(self, family: str) -> None:
            self.asked += 1
            raise ConnectionError(SECRET)

    store = _Broken()
    assert await forget_scheduled(store, company=COMPANY, tools=(SEND, POST)) is False and store.asked == 2
    lines = [r.getMessage() for r in caplog.records]
    assert [line.split(" ")[:3] for line in lines] == [
        ["event=repeat_family_failed", f"tool={tool}", "reason=forget"] for tool in (SEND, POST)]
    assert not [line for line in lines if SECRET in line or COMPANY in line]


async def test_one_family_that_was_not_forgotten_is_said_and_the_other_is():
    class _Half(InMemoryRepeatStore):
        async def forget_family(self, family: str) -> None:
            if family == family_key(COMPANY, scheduled(POST)):
                raise ConnectionError(SECRET)
            await super().forget_family(family)

    for order in ((SEND, POST), (POST, SEND)):
        turns = _Turns(_Half())
        for tool, call in ((SEND, LATER), (POST, NOTE)):
            await turns.does(tool, call)
        assert await forget_scheduled(turns.store, company=COMPANY, tools=order) is False
        assert [(await turns.asks(tool, call)).state for tool, call in ((SEND, LATER), (POST, NOTE))] == [NEW, DELIVERED]


async def test_a_cancelled_task_stays_cancelled():
    class _Gone(InMemoryRepeatStore):
        async def forget_family(self, family: str) -> None:
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await forget_scheduled(_Gone(), company=COMPANY, tools=(SEND,))


@pytest.mark.parametrize("over, reason", [
    ({"store": None}, "no_store"), ({"store": object()}, "store_incomplete"), ({"company": ""}, "bad_company"),
    ({"company": None}, "bad_company"), ({"tools": SEND}, "bad_undo"), ({"tools": ()}, "bad_undo"),
    ({"tools": None}, "bad_undo"), ({"tools": (SEND, "")}, "bad_undo")],
    ids=["no_store", "no_families", "no_company", "company_none", "bare_name", "no_tool", "none", "blank_tool"])
async def test_what_would_forget_nothing_says_so(over, reason):
    given = {"store": InMemoryRepeatStore(), "company": COMPANY, "tools": (SEND,), **over}
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        await forget_scheduled(given.pop("store"), **given)
    assert caught.value.reason == reason


# ── what the person is told ──────────────────────────────────────────────────────────────────

def _notices(zone: Any = timezone.utc) -> "dict[str, Any]":
    return {"tz": zone, "notice": lambda tool, state, at: f"{tool}: {state}, {at:%H:%M}",
            "scheduled_notice": lambda tool, at, when: (
                f"{tool}: asked {at:%H:%M}, leaves {when:%d/%m %H:%M %z}" if when else f"{tool}: asked {at:%H:%M}")}


async def test_a_repeat_says_which_of_the_two_it_was_and_for_when():
    turns = _Turns(**_notices(ZoneInfo("America/Recife")))
    for call in (LATER, CARD):
        await turns.does(SEND, call)
    turns.now += timedelta(minutes=5)
    later, sent = await turns.asks(SEND, LATER), await turns.asks(SEND, CARD)
    half_past_four = datetime(2031, 5, 4, 16, 30, tzinfo=ZoneInfo("America/Recife"))
    assert (later.calls[0].how, later.calls[0].when) == (SCHEDULED, half_past_four)
    assert later.calls[0].when.utcoffset() == timedelta(hours=-3)
    assert (sent.calls[0].how, sent.calls[0].when) == (SENT, None)
    assert later.sentence == f"{SEND}: asked 06:15, leaves 04/05 16:30 -0300"
    assert sent.sentence == f"{SEND}: done, 06:15"
    # The send says the same as the question before the proposal.
    assert (await turns.does(SEND, LATER)).output.endswith(f"«{later.sentence}»")
    assert (await turns.does(SEND, CARD)).output.endswith(f"«{sent.sentence}»")


@pytest.mark.parametrize("at", ["2031-05-04T16:30:00", "2031-05-04T19:30Z", " 2031-5-4 16:30 ",
                                "2031-05-04\u200b 16:30"], ids=["iso", "utc", "short", "invisible"])
async def test_the_instant_is_the_one_of_the_call_however_it_is_written(at):
    turns = _Turns(**_notices(ZoneInfo("America/Recife")))
    await turns.does(SEND, LATER)
    check = await turns.asks(SEND, {**CARD, "at": at})
    assert check.state == DELIVERED and check.sentence.endswith("leaves 04/05 16:30 -0300")
    assert (await turns.does(SEND, {**CARD, "at": at})).output.endswith(f"«{check.sentence}»")


@pytest.mark.parametrize("at", ["tomorrow at nine", "2031-02-30 16:30", "16:30", 1630, ["2031-05-04 16:30"]],
                         ids=["words", "no_such_day", "hour_alone", "number", "list"])
async def test_a_time_nobody_can_read_is_still_a_schedule(at):
    turns = _Turns(**_notices())
    await turns.does(SEND, {**CARD, "at": at})
    check = await turns.asks(SEND, {**CARD, "at": at})
    assert (check.calls[0].how, check.calls[0].when) == (SCHEDULED, None)
    assert check.sentence == f"{SEND}: asked 09:15"
    await turns.does(CANCEL, {"id": "7"})
    assert (await turns.asks(SEND, {**CARD, "at": at})).state == NEW


@pytest.mark.parametrize("at", [False, 0, [], {}], ids=["false", "zero", "empty_list", "empty_object"])
async def test_what_is_no_time_schedules_nothing(at):
    turns = _Turns()
    await turns.does(SEND, {**CARD, "at": at})
    assert (await turns.asks(SEND, {**CARD, "at": at})).calls[0].how == SENT
    await turns.does(CANCEL, {"id": "7"})
    assert (await turns.asks(SEND, {**CARD, "at": at})).state == DELIVERED


def test_a_blank_time_is_no_time():
    assert _Turns().guard().how(SEND, {**CARD, "at": "  "}) == (SENT, None)


async def test_a_call_with_no_outcome_is_never_said_to_be_scheduled():
    turns = _Turns(**_notices())
    with pytest.raises(TimeoutError):
        await turns.does(SEND, LATER, TimeoutError())
    check = await turns.asks(SEND, LATER)
    assert check.sentence == f"{SEND}: pending, 09:15"
    assert check.calls == (CallCheck(SEND, UNKNOWN, START),)
    assert "pending" in (await turns.does(SEND, LATER)).output


async def test_a_tool_with_no_time_is_neither():
    turns = _Turns()
    await turns.does(LEND, {"kite": "red"})
    check = await turns.asks(LEND, {"kite": "red"})
    assert (check.calls[0].how, check.calls[0].when) == ("", None) and "I already did exactly this" in check.sentence


async def test_of_several_twins_the_one_told_is_told_as_it_was():
    turns = _Turns(**_notices())
    for call in (CARD, LATER):
        await turns.does(SEND, call)
    held = [SimpleNamespace(tool=SEND, arguments=dict(call)) for call in (CARD, LATER)]
    assert (await turns.guard().delivered(held)).sentence.startswith(f"{SEND}: asked")
    assert (await turns.guard().delivered(held[::-1])).sentence == f"{SEND}: done, 09:15"
    assert [c.how for c in (await turns.guard().delivered(held)).calls] == [SENT, SCHEDULED]
    # Two that are the same: each answer has the time of its own call.
    twice = [SimpleNamespace(tool=LEND, arguments={"kite": "red"}), *held]
    await turns.does(LEND, {"kite": "red"})
    assert (await turns.guard().delivered(twice)).sentence.startswith(f"{SEND}: asked")


async def test_two_calls_at_once_are_each_told_their_own_time():
    turns = _Turns(**_notices())
    other = {**CARD, "at": "2031-05-06 07:00"}
    for call in (LATER, other, CARD):
        await turns.does(SEND, call)

    class _Slow(InMemoryRepeatStore):
        async def claim(self, key: str, *, now: datetime, window_s: float) -> Any:
            await asyncio.sleep(0)
            return await turns.store.claim(key, now=now, window_s=window_s)

    door = RepeatGuard(_Slow(), company=COMPANY, actor=ACTOR, rules=RULES, undoes=UNDOES, clock=lambda: START,
                       **_notices()).over(_Desk())
    told = await asyncio.gather(*(door.execute(SEND, dict(call)) for call in (LATER, other, CARD, LATER)))
    assert [t.output.split("«")[1] for t in told] == [
        f"{SEND}: asked 09:15, leaves {when} +0000»" for when in ("04/05 16:30", "06/05 07:00")] + [
        f"{SEND}: done, 09:15»", f"{SEND}: asked 09:15, leaves 04/05 16:30 +0000»"]


# ── the library's own sentence ───────────────────────────────────────────────────────────────

def _raises(*_: Any) -> str:
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("over", [{}, {"notice": lambda *_: "done", "scheduled_notice": _raises},
                                  {"notice": lambda *_: "done", "scheduled_notice": lambda *_: " "}],
                         ids=["none_brought", "raises", "blank"])
async def test_the_librarys_sentence_never_says_that_it_was_sent(over, caplog):
    turns = _Turns(**over)
    await turns.does(SEND, LATER)
    said = ("NOT SENT YET, and nothing was added now: this same message is already scheduled and leaves by itself on "
            "2031-05-04 at 16:30. To change it, or to send one more, tell me what changes.")
    assert (await turns.asks(SEND, LATER)).sentence == said
    assert (await turns.does(SEND, LATER)).output.endswith(f"«{said}»")
    assert SECRET not in caplog.text


def test_with_no_instant_it_says_only_that_it_was_asked_for():
    assert default_scheduled_notice(SEND, START, None) == (
        "You had already asked me for exactly this at 09:15, to go out later — I did not repeat it. If you want "
        "another one, tell me what changes.")


def test_the_hour_it_was_asked_for_is_not_in_the_sentence_of_one_that_waits():
    """Of two hours the person may be told the wrong one. At any minute of the day it is the same sentence."""
    leaves = datetime(2031, 5, 4, 16, 30, tzinfo=timezone.utc)
    day = [START.replace(hour=minute // 60, minute=minute % 60) for minute in range(24 * 60)]
    assert len({default_scheduled_notice(SEND, asked, leaves, waits=True) for asked in day}) == 1


@pytest.mark.parametrize("zone, at", [("UTC", "2031-05-04 09:25"), ("America/Sao_Paulo", "2031-05-04 06:25")])
async def test_it_waits_until_its_hour_and_no_longer(zone, at):
    """The repeat may come after the message left. "NOT SENT YET" would then deny what the other person has read."""
    turns, soon = _Turns(tz=ZoneInfo(zone)), {**CARD, "at": at}
    await turns.does(SEND, soon)
    for minutes, waits in ((0, True), (9, True), (10, False), (11, False), (29, False)):
        turns.now = START + timedelta(minutes=minutes)
        said = (await turns.asks(SEND, soon)).sentence
        assert said.startswith("NOT SENT YET, ") is waits and f"on 2031-05-04 at {at[-5:]}" in said, minutes
        assert said.startswith("You had already asked me for exactly this at ") is not waits, minutes
        assert (await turns.does(SEND, soon)).output.endswith(f"«{said}»")
    assert turns.ran(SEND) == 1


async def test_what_nobody_can_read_is_not_said_to_wait():
    """Neither an hour in words nor a clock that breaks after the claim. The repeat is refused all the same."""
    asked = "You had already asked me for exactly this at 09:15, to go out "
    turns, some_day = _Turns(), {**CARD, "at": "when the tide turns"}
    for call in (some_day, LATER):
        await turns.does(SEND, call)
    assert (await turns.asks(SEND, some_day)).sentence.startswith(asked + "later — ")
    ticks = iter([START])
    found = await turns.asks(SEND, LATER, clock=lambda: next(ticks))
    assert found.state == DELIVERED and found.sentence.startswith(asked + "on 2031-05-04 at 16:30 — ")


# ── built whole, or not at all ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("errand, when", [(("to", "text"), "at"), (("to", "at"), " "), (("to", "at"), None),
                                          (("to", "at"), 7), (("to", "at"), ("at",)), (EVERY_ARGUMENT, " ")],
                         ids=["not_of_the_errand", "blank", "none", "number", "list", "blank_with_every"])
def test_a_time_that_is_not_one_of_the_errand_is_no_rule(errand, when):
    """The twin is told the time of the call at hand, so it has to be one of what makes them twins."""
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        RepeatRule(60, errand=errand, when=when)
    assert caught.value.reason == "bad_errand"


async def test_every_argument_has_the_time_in_it():
    turns = _Turns(rules={SEND: RepeatRule(60, errand=EVERY_ARGUMENT, when="at")}, undoes={CANCEL: (scheduled(SEND),)})
    await turns.does(SEND, LATER)
    assert (await turns.asks(SEND, LATER)).calls[0].how == SCHEDULED


@pytest.mark.parametrize("undoes", [
    {CANCEL: (SEND,)}, {CANCEL: (scheduled(SEND), POST)}, {RETURN: (scheduled(LEND),)}, {SEND: (scheduled(SEND),)}],
    ids=["what_was_sent", "one_of_them_sent", "a_tool_that_never_schedules", "itself"])
def test_an_undo_that_would_forget_the_wrong_thing_is_not_built(undoes):
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        _Turns(undoes=undoes).guard()
    assert (caught.value.reason, caught.value.tool) == ("bad_undo", next(iter(undoes)))


def test_a_caller_with_a_sentence_of_its_own_has_both():
    """``notice`` alone would say of a scheduled message that it was sent."""
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        _Turns(notice=lambda *_: "done").guard()
    assert (caught.value.reason, caught.value.tool) == ("bad_notice", SEND)
    with pytest.raises(RepeatGuardNotBuilt):
        _Turns(scheduled_notice="it is scheduled").guard()
    assert _Turns(notice=lambda *_: "done", rules={LEND: RULES[LEND]}, undoes=None).guard()


# ── what is stored ───────────────────────────────────────────────────────────────────────────

async def test_a_row_has_a_key_and_a_label_and_nothing_else():
    """The label of what was sent is the one it always had, and the other is a digest too."""
    labels: "list[tuple[str, str]]" = []

    class _Watched(InMemoryRepeatStore):
        async def set_family(self, key: str, family: str) -> None:
            labels.append((key, family))
            await super().set_family(key, family)

    turns = _Turns(_Watched())
    for call in (LATER, CARD):
        await turns.does(SEND, call)
    guard = turns.guard()
    assert labels == [(guard.key(SEND, LATER), family_key(COMPANY, scheduled(SEND))),
                      (guard.key(SEND, CARD), family_key(COMPANY, SEND))]
    assert family_key(COMPANY, scheduled(SEND)) == hashlib.sha256(b"harbour\x1fsend_postcard:schedule").hexdigest()
    assert [f.name for f in fields(RepeatRule)] == ["window_s", "errand", "aside", "when"]


async def test_a_label_that_could_not_be_written_is_said_and_costs_nothing(caplog):
    class _NoLabel(InMemoryRepeatStore):
        async def set_family(self, key: str, family: str) -> None:
            raise ConnectionError(SECRET)

    turns = _Turns(_NoLabel())
    assert (await turns.does(SEND, LATER)).side_effect
    assert f"event=repeat_family_failed tool={SEND} reason=label error=ConnectionError" in caplog.text
    assert SECRET not in caplog.text and "Wren" not in caplog.text
