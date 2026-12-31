"""`tools.repeat_guard`: a confirmed errand is carried out once, or the wiring fails.

Two doors read one configuration. The dispatcher refuses the twin of a call that went through, and
:meth:`RepeatGuard.delivered` says before the proposal whether the held call already did. Every test
about a failure asserts what did NOT run. The tools, people and values are invented.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import FrozenInstanceError, fields
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from cogno_anima.tools import ToolPolicyDispatcher
from cogno_anima.tools.idempotency import DONE, PENDING, Claim, IdempotencyStore, idempotency_key
from cogno_anima.tools.repeat_guard import (
    DELIVERED,
    EVERY_ARGUMENT,
    MAX_HELD_CALLS,
    MAX_WINDOW_S,
    NEW,
    NO_ERRAND,
    PARTLY,
    REPEAT_REFUSALS,
    UNDECLARED_ARGUMENT,
    UNGUARDED,
    UNKNOWN,
    UNREADABLE,
    UNREADABLE_ARGUMENTS,
    WRITES_REFUSED,
    InMemoryRepeatStore,
    RepeatGuard,
    RepeatGuardNotBuilt,
    RepeatRule,
    RepeatStore,
    RepeatStoreFull,
    WritesRefusedDispatcher,
    actor_scope,
    expiry_sweeper,
    family_key,
)
from cogno_anima.types import ToolResult

SEND, LEND, RETURN, READ = "send_postcard", "lend_kite", "return_kite", "read_wind"
COMPANY, ACTOR = "harbour", "keeper-7"
START = datetime(2031, 5, 4, 9, 15, tzinfo=timezone.utc)
CARD = {"to": "Wren Oduya", "text": "The kites are dry again."}
SECRET = "zzkestrelzz"


class _Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


class _Desk:
    """Records every call that REACHED it. ``outcome`` is a result, or an exception to raise."""

    margin = "an attribute of the desk"

    def __init__(self, outcome: Any = None) -> None:
        self.calls: "list[tuple[str, Any]]" = []
        self.outcome = outcome

    def tools_schema(self) -> "list[dict]":
        return [{"type": "function", "function": {"name": SEND}}]

    async def execute(self, name: str, arguments: Any) -> Any:
        self.calls.append((name, arguments))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome or ToolResult(output="done", side_effect=name != READ)


class _DeskWithPolicy(_Desk):
    def is_mutating(self, name: str) -> bool:
        return name != READ

    def requires_confirmation(self, name: str) -> bool:
        return name == SEND


class _Failing(InMemoryRepeatStore):
    """A store that raises at the named methods, with a text nobody may log."""

    def __init__(self, *methods: str) -> None:
        super().__init__()
        for method in methods:
            setattr(self, method, self._raise)

    async def _raise(self, *_: Any, **__: Any) -> Any:
        raise ConnectionError(SECRET)


RULES = {SEND: RepeatRule(1800, errand=("to", "text"), aside=("tone",)),
         LEND: RepeatRule(600, errand=("kite",))}


def _guard(store: Any = None, **over: Any) -> RepeatGuard:
    given: "dict[str, Any]" = {"company": COMPANY, "actor": ACTOR, "rules": RULES, "clock": _Clock(),
                               "undoes": {RETURN: (LEND,)}, **over}
    return RepeatGuard(InMemoryRepeatStore() if store is None else store, **given)


def _held(tool: str = SEND, **arguments: Any) -> Any:
    return SimpleNamespace(tool=tool, arguments=arguments or dict(CARD))


# ── built whole, or not at all ───────────────────────────────────────────────────────────────

class _NoPeek:
    async def claim(self, key: str, *, now: datetime, window_s: float) -> Claim: ...   # type: ignore[empty-body]
    async def complete(self, key: str, *, now: datetime, window_s: float) -> None: ...
    async def release(self, key: str) -> None: ...


class _NoFamilies(_NoPeek):
    async def peek(self, key: str, *, now: datetime) -> None: ...


@pytest.mark.parametrize("store, over, reason", [
    (None, {}, "no_store"),
    (_NoPeek(), {"undoes": None}, "store_incomplete"),
    (_NoFamilies(), {}, "store_incomplete"),
    (object(), {}, "store_incomplete"),
    ("mem", {"company": ""}, "bad_company"),
    ("mem", {"company": None}, "bad_company"),
    ("mem", {"company": 7}, "bad_company"),
    ("mem", {"company": " harbour"}, "bad_company"),
    ("mem", {"company": "harbour\x1fkeeper-7"}, "bad_company"),
    ("mem", {"actor": ""}, "bad_actor"),
    ("mem", {"actor": "   "}, "bad_actor"),
    ("mem", {"actor": None}, "bad_actor"),
    ("mem", {"actor": "keeper\x7f"}, "bad_actor"),
    ("mem", {"rules": {}}, "no_rules"),
    ("mem", {"rules": None}, "no_rules"),
    ("mem", {"rules": [SEND]}, "no_rules"),
    ("mem", {"rules": {SEND: 1800}}, "bad_rule"),
    ("mem", {"rules": {" ": RULES[SEND]}}, "bad_rule"),
    ("mem", {"undoes": [RETURN]}, "bad_undo"),
    ("mem", {"undoes": []}, "bad_undo"),
    ("mem", {"undoes": {"": (LEND,)}}, "bad_undo"),
    ("mem", {"undoes": {RETURN: LEND}}, "bad_undo"),
    ("mem", {"undoes": {RETURN: ()}}, "bad_undo"),
    ("mem", {"undoes": {LEND: (LEND,)}}, "bad_undo"),
    ("mem", {"clock": None}, "bad_clock"),
    ("mem", {"clock": START}, "bad_clock"),
    ("mem", {"tz": "America/Recife"}, "bad_zone"),
    ("mem", {"notice": "already done"}, "bad_notice"),
    ("mem", {"notice": ""}, "bad_notice"),
    ("mem", {"closed_notice": "later"}, "bad_notice"),
    ("mem", {"on_unavailable": 1}, "bad_notice"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_it_does_not_build_without(store, over, reason):
    given = {"company": COMPANY, "actor": ACTOR, "rules": RULES, "clock": _Clock(),
             "undoes": {RETURN: (LEND,)}, **over}
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        RepeatGuard(InMemoryRepeatStore() if store == "mem" else store, **given)
    assert caught.value.reason == reason
    assert "keeper" not in str(caught.value) and "harbour" not in str(caught.value)


def test_what_did_not_build_says_which_tool():
    with pytest.raises(RepeatGuardNotBuilt) as rule:
        _guard(rules={SEND: 1800})
    with pytest.raises(RepeatGuardNotBuilt) as undo:
        _guard(undoes={RETURN: ()})
    assert (rule.value.tool, undo.value.tool) == (SEND, RETURN)
    for over in ({"rules": {" ": RULES[SEND]}}, {"undoes": {" ": (LEND,)}}):
        with pytest.raises(RepeatGuardNotBuilt) as nameless:
            _guard(**over)
        assert nameless.value.tool == ""
    assert str(rule.value) == f"the repeat guard was not built: bad_rule ({SEND})"
    assert str(RepeatGuardNotBuilt("no_store")) == "the repeat guard was not built: no_store"


def test_the_limits_are_the_documented_ones():
    assert (MAX_HELD_CALLS, MAX_WINDOW_S) == (64, 366 * 86_400)


def test_a_rule_keeps_what_it_was_built_with():
    errand, aside = ["to", "text"], ["tone"]
    rule = RepeatRule(60, errand=errand, aside=aside)      # type: ignore[arg-type]
    errand.clear()
    aside.append("text")
    assert (rule.errand, rule.aside) == (("to", "text"), ("tone",))
    with pytest.raises(FrozenInstanceError):
        rule.window_s = 1      # type: ignore[misc]


def test_an_id_may_have_a_blank_inside():
    assert actor_scope("north harbour", "keeper 7") == "north harbour\x1fkeeper 7"


def test_a_store_without_families_is_enough_when_nothing_undoes():
    assert _guard(_NoFamilies(), undoes=None)
    assert _guard(_NoFamilies(), undoes={})


@pytest.mark.parametrize("missing", ["company", "actor", "rules", "clock"])
def test_what_it_needs_has_no_default(missing):
    given = {"company": COMPANY, "actor": ACTOR, "rules": RULES, "clock": _Clock()}
    given.pop(missing)
    with pytest.raises(TypeError):
        RepeatGuard(InMemoryRepeatStore(), **given)


@pytest.mark.parametrize("window", [
    0, -1, True, False, None, "60", float("nan"), float("inf"), MAX_WINDOW_S + 1, 10 ** 400], ids=[
    "zero", "negative", "true", "false", "none", "text", "nan", "inf", "over", "huge"])
def test_a_window_that_is_not_one_is_no_rule(window):
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        RepeatRule(window, errand=("to",))
    assert caught.value.reason == "bad_window"


def test_the_window_may_be_as_long_as_the_maximum():
    assert RepeatRule(MAX_WINDOW_S, errand=("to",)).window_s == MAX_WINDOW_S
    assert RepeatRule(0.5, errand=("to",)).window_s == 0.5


@pytest.mark.parametrize("errand, aside", [
    ((), ()), ("to", ()), (None, ()), (("to", ""), ()), (("to", "to"), ()), (("to", 3), ()),
    (("to",), ("to",)), (("to",), "tone"), (EVERY_ARGUMENT, ("tone",)), (EVERY_ARGUMENT, "tone"),
    ({"to": 1}, ()),
], ids=["empty", "bare_text", "none", "blank", "twice", "number", "both", "aside_text",
        "every_with_aside", "every_with_text", "mapping"])
def test_an_errand_nobody_can_read_is_no_rule(errand, aside):
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        RepeatRule(60, errand=errand, aside=aside)
    assert caught.value.reason == "bad_errand"


def test_the_errand_has_no_default():
    with pytest.raises(TypeError):
        RepeatRule(60)      # type: ignore[call-arg]


# ── the dispatcher: once ─────────────────────────────────────────────────────────────────────

async def test_the_second_yes_does_not_send_again_and_says_when():
    store, desk, clock = InMemoryRepeatStore(), _Desk(), _Clock()
    first = await _guard(store, clock=clock).over(desk).execute(SEND, dict(CARD))
    clock.now += timedelta(minutes=20)
    turn = _guard(store, clock=clock, tz=ZoneInfo("America/Recife"),
                  notice=lambda tool, state, at: f"{tool} {state} {at:%H:%M}").over(desk)
    second = await turn.execute(SEND, dict(CARD))
    assert first.side_effect and len(desk.calls) == 1
    assert second.ok and not second.side_effect and f"{SEND} done 06:15" in second.output
    assert turn.repeats_withheld == 1


async def test_after_the_window_it_is_a_new_errand():
    store, desk, clock = InMemoryRepeatStore(), _Desk(), _Clock()
    await _guard(store, clock=clock).over(desk).execute(SEND, dict(CARD))
    clock.now += timedelta(seconds=1799)
    await _guard(store, clock=clock).over(desk).execute(SEND, dict(CARD))
    assert len(desk.calls) == 1
    clock.now += timedelta(seconds=1)
    await _guard(store, clock=clock).over(desk).execute(SEND, dict(CARD))
    assert len(desk.calls) == 2


async def test_two_yeses_at_the_same_time_send_once():
    store, gate = InMemoryRepeatStore(), asyncio.Event()

    class _Slow(_Desk):
        async def execute(self, name: str, arguments: Any) -> Any:
            self.calls.append((name, arguments))
            await gate.wait()
            return ToolResult(output="sent", side_effect=True)

    desk = _Slow()
    turns = [asyncio.ensure_future(_guard(store).over(desk).execute(SEND, dict(CARD)))
             for _ in range(5)]
    while not desk.calls:
        await asyncio.sleep(0)
    held_back = await asyncio.gather(*turns[1:])
    gate.set()
    sent = await turns[0]
    assert len(desk.calls) == 1 and sent.side_effect
    assert all(r.ok and not r.side_effect and "MAY have gone through" in r.output for r in held_back)


@pytest.mark.parametrize("broke", [TimeoutError("late"), asyncio.CancelledError(), KeyboardInterrupt()],
                         ids=["timeout", "cancelled", "interrupted"])
async def test_a_crash_between_the_run_and_the_mark_is_unknown_and_not_run_again(broke):
    store, desk = InMemoryRepeatStore(), _Desk(broke)
    task_error = None
    try:
        await _guard(store).over(desk).execute(SEND, dict(CARD))
    except BaseException as exc:      # noqa: BLE001 — the point is that it is not swallowed
        task_error = exc
    assert task_error is broke
    desk.outcome = None
    again = await _guard(store).over(desk).execute(SEND, dict(CARD))
    assert len(desk.calls) == 1 and "MAY have gone through" in again.output
    check = await _guard(store).delivered([_held()])
    assert (check.state, check.clear) == (UNKNOWN, False)


async def test_a_mark_that_fails_leaves_the_call_unknown_and_not_new():
    store, desk = _Failing("complete"), _Desk()
    turn = _guard(store).over(desk)
    assert (await turn.execute(SEND, dict(CARD))).side_effect
    assert turn.store_unavailable == 1
    assert "MAY have gone through" in (await _guard(store).over(desk).execute(SEND, dict(CARD))).output
    assert len(desk.calls) == 1


@pytest.mark.parametrize("outcome", [
    ToolResult(output="", ok=False, error="no stamp"), ToolResult(output="nothing to do"),
    ToolResult(output="shall I?", side_effect=True, needs_confirmation=True)],
    ids=["failed", "wrote_nothing", "asked"])
async def test_a_call_that_committed_nothing_may_be_made_again(outcome):
    store, desk = InMemoryRepeatStore(), _Desk(outcome)
    for _ in range(2):
        assert await _guard(store).over(desk).execute(SEND, dict(CARD)) is outcome
    assert len(desk.calls) == 2 and len(store) == 0


async def test_a_tool_with_no_rule_is_never_looked_up():
    store, desk = _Failing("claim", "peek"), _Desk()
    for _ in range(2):
        assert (await _guard(store).over(desk).execute(READ, {"at": "dusk"})).ok
    assert len(desk.calls) == 2


async def test_the_arguments_reach_the_tool_as_they_were_given():
    desk, given = _Desk(), {**CARD, "text": "soft\u00ad hyphen", "tone": None}
    await _guard().over(desk).execute(SEND, given)
    assert desk.calls[0][1] is given and given["text"] == "soft\u00ad hyphen"


async def test_the_result_is_the_tools_own():
    result = ToolResult(output="sent", side_effect=True)
    assert await _guard().over(_Desk(result)).execute(SEND, dict(CARD)) is result


# ── the store that does not answer ───────────────────────────────────────────────────────────

class _Mumbling(InMemoryRepeatStore):
    """Answers, and nobody can read the answer."""

    def __init__(self, answer: Any) -> None:
        super().__init__()
        self._answer = answer

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Any:
        return self._answer

    async def peek(self, key: str, *, now: datetime) -> Any:
        return self._answer


BAD_ANSWERS = [Claim("claimed?"), Claim(""), "done", 1, Claim(DONE, at="09:00"),     # type: ignore[arg-type]
               Claim(PENDING, at=1.5), Claim(DONE, at=0)]                             # type: ignore[arg-type]
BAD_IDS = ["other_word", "blank", "text", "number", "instant_text", "instant_number", "instant_zero"]


@pytest.mark.parametrize("store", [_Failing("claim"), *map(_Mumbling, [*BAD_ANSWERS, None])],
                         ids=["raises", *BAD_IDS, "none"])
async def test_a_claim_with_no_usable_answer_refuses_the_call(store):
    steps: "list[str]" = []
    desk = _Desk()
    turn = _guard(store, on_unavailable=steps.append,
                  closed_notice=lambda tool: f"later, {tool}").over(desk)
    refused = await turn.execute(SEND, dict(CARD))
    assert desk.calls == [] and not refused.ok and not refused.side_effect
    assert f"later, {SEND}" in refused.output
    assert turn.store_unavailable == 1 and steps == ["claim"]


class _Forgetful(InMemoryRepeatStore):
    """Keeps the state of a row, and gives back an instant nobody can read."""

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Any:
        answer = await super().claim(key, now=now, window_s=window_s)
        return answer if answer.at is None else Claim(answer.state, at="09:00")      # type: ignore[arg-type]

    async def peek(self, key: str, *, now: datetime) -> Any:
        answer = await super().peek(key, now=now)
        return answer and Claim(answer.state, at="09:00")      # type: ignore[arg-type]


@pytest.mark.parametrize("outcome", [None, TimeoutError()], ids=["done", "pending"])
async def test_a_call_whose_state_was_read_never_runs_again(outcome):
    """The state is enough to know that it went out, or may have. No rule can say to run it."""
    store, desk = _Forgetful(), _Desk(outcome)
    try:
        await _guard(store).over(desk).execute(SEND, dict(CARD))
    except TimeoutError:
        pass
    refused = await _guard(store).over(desk).execute(SEND, dict(CARD))
    check = await _guard(store).delivered([_held()])
    assert (len(desk.calls), refused.ok, refused.side_effect, check.state) == (1, False, False, UNREADABLE)
    assert [field.name for field in fields(RepeatRule)] == ["window_s", "errand", "aside", "when"]


@pytest.mark.parametrize("clock", [lambda: None, lambda: 1.5, lambda: 1 / 0],
                         ids=["none", "epoch", "raises"])
async def test_a_clock_that_gives_no_instant_refuses_the_call(clock):
    desk = _Desk()
    assert not (await _guard(clock=clock).over(desk).execute(SEND, dict(CARD))).ok
    check = await _guard(clock=clock).delivered([_held()])
    assert desk.calls == [] and (check.state, check.reason, check.clear) == (UNREADABLE, "clock", False)


async def test_a_naive_clock_is_read_as_utc():
    store = InMemoryRepeatStore()
    await _guard(store, clock=lambda: START.replace(tzinfo=None)).over(_Desk()).execute(SEND, dict(CARD))
    check = await _guard(store).delivered([_held()])
    assert check.calls[0].at == START


async def test_a_row_with_no_instant_is_told_with_the_present_one():
    check = await _guard(_Mumbling(Claim(DONE))).delivered([_held()])
    assert (check.state, check.calls[0].at) == (DELIVERED, START)


def _broken_notice(*_: Any) -> str:
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("notice", [_broken_notice, lambda *_: "", lambda *_: None],
                         ids=["raises", "blank", "none"])
async def test_a_notice_that_gives_no_sentence_never_costs_the_answer(notice):
    store, desk = InMemoryRepeatStore(), _Desk()
    await _guard(store).over(desk).execute(SEND, dict(CARD))
    turn = _guard(store, notice=notice, closed_notice=notice)
    assert "I already did exactly this at 09:15" in (
        await turn.over(desk).execute(SEND, dict(CARD))).output
    closed = _guard(_Failing("claim"), notice=notice, closed_notice=notice)
    assert "try again in a moment" in (await closed.over(desk).execute(SEND, dict(CARD))).output
    assert len(desk.calls) == 1


# ── which call it is ─────────────────────────────────────────────────────────────────────────

async def _runs(first: Any, second: Any, *, rules: Any = None, tool: str = SEND) -> int:
    store, desk = InMemoryRepeatStore(), _Desk()
    for arguments in (first, second):
        await _guard(store, rules=rules or RULES).over(desk).execute(tool, arguments)
    return len(desk.calls)


@pytest.mark.parametrize("second", [
    {**CARD, "tone": "warm"}, {**CARD, "tone": None}, {**CARD, "extra": None},
    {**CARD, "text": "  The kites are   dry again. "}, {**CARD, "text": "The kites are\u200b dry again."},
    {**CARD, "to": "Wren\u200e Oduya"}, dict(reversed(list(CARD.items())))],
    ids=["aside", "aside_null", "null", "spaces", "zero_width", "direction_mark", "order"])
async def test_what_says_nothing_new_is_the_same_errand(second):
    assert await _runs(dict(CARD), second) == 1


@pytest.mark.parametrize("second", [
    {**CARD, "text": "The kites are wet again."}, {**CARD, "to": "Wren Oduya Jr"},
    {**CARD, "text": "the kites are dry again."}, {**CARD, "text": "The kites are dry again"}],
    ids=["other_text", "other_person", "case", "punctuation"])
async def test_a_different_message_is_never_taken_for_a_twin(second):
    assert await _runs(dict(CARD), second) == 2


TIMED = {SEND: RepeatRule(1800, errand=("to", "text", "at"))}
AT = {**CARD, "at": "2031-05-04 16:30"}


@pytest.mark.parametrize("rules", [TIMED, {SEND: RepeatRule(1800, errand=EVERY_ARGUMENT)}],
                         ids=["declared", "every_argument"])
@pytest.mark.parametrize("first, second", [
    (CARD, {**CARD, "at": ""}), ({**CARD, "at": "  \n"}, CARD), ({**CARD, "at": None}, {**CARD, "at": "\u200b"}),
    (AT, {**CARD, "at": "2031-05-04T16:30"}), (AT, {**CARD, "at": "2031-05-04 16:30:00"}),
    (AT, {**CARD, "at": " 2031-5-4t16:30:00.000 "}), (AT, {**CARD, "at": "2031-05-04   16:30:00"}),
    (AT, {**CARD, "at": "2031-05-04T16:30Z"}), (AT, {**CARD, "at": "2031-05-04T13:30:00-03:00"}),
    (AT, {**CARD, "at": "2031-05-04T22:00+0530"}), ({**CARD, "at": "2031-05-04 16:30:00.5"},
                                                    {**CARD, "at": "2031-05-04T16:30:00.500"}),
    ({**CARD, "at": {"day": "4", "note": ""}}, {**CARD, "at": {"day": "4"}}),
    ({**CARD, "at": ["2031-05-04T16:30"]}, {**CARD, "at": ["2031-05-04 16:30"]})],
    ids=["blank", "spaces", "invisible", "letter_t", "seconds", "loose", "wide", "utc", "offset", "half_hour_offset", "fraction", "nested_blank",
         "in_a_list"])
async def test_one_message_has_one_key_however_its_time_is_written(first, second, rules):
    """Asked before the proposal and at the send: a second yes to the same message sends nothing."""
    store, desk = InMemoryRepeatStore(), _Desk()
    await _guard(store, rules=rules).over(desk).execute(SEND, dict(first))
    check = await _guard(store, rules=rules).delivered([SimpleNamespace(tool=SEND, arguments=second)])
    await _guard(store, rules=rules).over(desk).execute(SEND, dict(second))
    assert (check.state, check.clear, len(desk.calls)) == (DELIVERED, False, 1)


@pytest.mark.parametrize("second", [
    CARD, {**CARD, "at": "2031-05-04 16:31"}, {**CARD, "at": "2031-05-04 16:30:01"},
    {**CARD, "at": "2031-05-04 16:30:00.5"}, {**CARD, "at": "2031-05-05 16:30"}, {**CARD, "at": "2031-05-04"},
    {**CARD, "at": "16:30"}, {**CARD, "at": "2031-05-04T16:30-03:00"}, {**CARD, "at": False}],
    ids=["none", "minute", "second", "fraction", "day", "day_alone", "hour_alone", "elsewhere", "false"])
async def test_another_time_is_another_errand(second):
    assert await _runs(dict(AT), second, rules=TIMED) == 2


async def test_a_time_with_no_zone_is_the_clock_of_the_guards():
    store, desk = InMemoryRepeatStore(), _Desk()
    for at in ("2031-05-04 16:30", "2031-05-04T19:30Z", "2031-05-04T16:30Z"):
        guard = _guard(store, rules=TIMED, tz=ZoneInfo("America/Recife"))
        await guard.over(desk).execute(SEND, {**CARD, "at": at})
    assert [a["at"] for _, a in desk.calls] == ["2031-05-04 16:30", "2031-05-04T16:30Z"]


@pytest.mark.parametrize("at", ["2031-02-30 16:30", "2031-05-04 24:00", "9999-12-31T23:59-14:00",
                                "2031-05-04T16:30+99:99", "see 2031-05-04 16:30", "2031-05-04 16:30 at the pier"],
                         ids=["no_such_day", "no_such_hour", "past_the_calendar", "no_such_zone", "ends_a_text",
                              "opens_a_text"])
async def test_what_is_not_a_whole_time_counts_as_it_is_written(at):
    guard = _guard(rules=TIMED)
    errand, reason = guard.errand(SEND, {**CARD, "at": at})
    assert reason == "" and errand == {**CARD, "at": at}


@pytest.mark.parametrize("at, spelt", [("2031-05-04T16:30:00Z", "2031-05-04 16:30"),
                                       ("2031-05-04T16:30:07.250", "2031-05-04 16:30:07.250000")],
                         ids=["whole_minute", "fraction"])
async def test_the_one_spelling_is_the_plain_one(at, spelt):
    errand, _reason = _guard(rules=TIMED).errand(SEND, {**CARD, "at": at})
    assert errand == {**CARD, "at": spelt}


@pytest.mark.parametrize("arguments", [{"to": "", "text": " "}, {"to": "\u200b", "at": None}],
                         ids=["blanks", "invisible"])
async def test_an_errand_of_blanks_is_no_errand(arguments):
    desk = _Desk()
    refused = await _guard(rules=TIMED).over(desk).execute(SEND, arguments)
    assert desk.calls == [] and refused.error == REPEAT_REFUSALS[NO_ERRAND]


@pytest.mark.parametrize("arguments, reason", [
    ({**CARD, "note": "x"}, UNDECLARED_ARGUMENT), ({**CARD, "to ": "x"}, UNDECLARED_ARGUMENT),
    ({**CARD, "note": 0}, UNDECLARED_ARGUMENT), ({**CARD, "note": ""}, UNDECLARED_ARGUMENT),
    ({}, NO_ERRAND), ({"tone": "warm"}, NO_ERRAND), ({"to": None, "text": None}, NO_ERRAND),
    (None, UNREADABLE_ARGUMENTS), ("to", UNREADABLE_ARGUMENTS), ([("to", "x")], UNREADABLE_ARGUMENTS),
    ({"to": object()}, UNREADABLE_ARGUMENTS), ({"to": float("nan")}, UNREADABLE_ARGUMENTS),
    ({1: "x"}, UNREADABLE_ARGUMENTS), ({"to": "\ud800"}, UNREADABLE_ARGUMENTS)],
    ids=["undeclared", "near_name", "undeclared_zero", "undeclared_blank", "none_there", "only_aside", "only_nulls", "null", "text", "pairs",
         "object", "nan", "number_key", "lone_surrogate"])
async def test_a_call_nobody_can_name_is_refused_with_its_reason(arguments, reason):
    desk, store = _Desk(), InMemoryRepeatStore()
    turn = _guard(store).over(desk)
    refused = await turn.execute(SEND, arguments)
    assert desk.calls == [] and len(store) == 0 and turn.unnamed_refused == 1
    assert (refused.ok, refused.side_effect, refused.error) == (False, False, REPEAT_REFUSALS[reason])
    check = await _guard(store).delivered([SimpleNamespace(tool=SEND, arguments=arguments)])
    assert not check.clear and check.state == UNREADABLE


async def test_the_refusal_is_the_callers_when_it_brings_one():
    turn = _guard(refusals={UNDECLARED_ARGUMENT: "not like that"}).over(_Desk())
    assert (await turn.execute(SEND, {**CARD, "note": "x"})).error == "not like that"
    assert (await turn.execute(SEND, {})).error == REPEAT_REFUSALS[NO_ERRAND]


async def test_every_argument_is_the_weaker_reading_and_has_to_be_asked_for():
    rules = {SEND: RepeatRule(60, errand=EVERY_ARGUMENT)}
    assert await _runs(dict(CARD), {**CARD, "tone": "warm"}, rules=rules) == 2
    assert await _runs(dict(CARD), dict(CARD), rules=rules) == 1
    assert await _runs({}, {}, rules=rules) == 1
    assert await _runs({"copies": 0}, {}, rules=rules) == 2


def test_the_key_is_the_idempotency_key_of_the_scope():
    guard = _guard(rules={SEND: RepeatRule(60, errand=EVERY_ARGUMENT)})
    errand, reason = guard.errand(SEND, dict(CARD))
    assert reason == "" and errand == CARD
    assert guard.key(SEND, errand) == idempotency_key(actor_scope(COMPANY, ACTOR), SEND, CARD)


@pytest.mark.parametrize("other", [{"company": "marina"}, {"actor": "keeper-8"}])
async def test_nobody_is_told_about_somebody_elses_errand(other):
    store, desk = InMemoryRepeatStore(), _Desk()
    await _guard(store).over(desk).execute(SEND, dict(CARD))
    assert (await _guard(store, **other).delivered([_held()])).clear
    await _guard(store, **other).over(desk).execute(SEND, dict(CARD))
    assert len(desk.calls) == 2


async def test_the_key_is_taken_before_the_tool_can_write_in_the_arguments():
    class _Stamping(_Desk):
        async def execute(self, name: str, arguments: Any) -> Any:
            arguments["to"] = "somebody else"
            return await super().execute(name, arguments)

    store, desk = InMemoryRepeatStore(), _Stamping()
    await _guard(store).over(desk).execute(SEND, dict(CARD))
    await _guard(store).over(desk).execute(SEND, dict(CARD))
    assert len(desk.calls) == 1


# ── the check before the proposal ────────────────────────────────────────────────────────────

async def test_a_new_call_may_be_proposed_and_the_question_leaves_no_row():
    store = InMemoryRepeatStore()
    check = await _guard(store).delivered([_held()])
    assert (check.state, check.clear, check.reason, check.sentence) == (NEW, True, "", "")
    assert len(store) == 0


async def test_a_delivered_call_is_not_proposed_and_the_sentence_is_the_guards():
    store = InMemoryRepeatStore()
    await _guard(store).over(_Desk()).execute(SEND, dict(CARD))
    notice = lambda tool, state, at: f"{tool} {state} {at:%H:%M}"      # noqa: E731
    for held in ([_held()], [{"tool": SEND, "arguments": dict(CARD)}], iter([_held(), _held()])):
        check = await _guard(store, notice=notice).delivered(held)
        assert (check.state, check.clear, check.sentence) == (DELIVERED, False, f"{SEND} done 09:15")
        assert {c.state for c in check.calls} == {DELIVERED}


async def test_of_several_the_last_one_is_told(caplog):
    caplog.set_level(logging.WARNING, logger="cogno_anima.tools.repeat_guard")
    store, clock = InMemoryRepeatStore(), _Clock()
    await _guard(store, clock=clock).over(_Desk()).execute(SEND, dict(CARD))
    clock.now += timedelta(minutes=5)
    await _guard(store, clock=clock).over(_Desk()).execute(LEND, {"kite": "red"})
    check = await _guard(store, clock=clock).delivered([_held(), _held(LEND, kite="red")])
    assert check.state == DELIVERED and "09:20" in check.sentence and "09:15" not in check.sentence
    assert caplog.records == [], "a caller that brings no sentence has not failed"


@pytest.mark.parametrize("answer", [False, 0, "", ()], ids=["false", "zero", "blank", "empty"])
async def test_only_none_says_that_no_row_was_found(answer):
    check = await _guard(_Mumbling(answer)).delivered([_held()])
    assert (check.state, check.reason) == (UNREADABLE, "store")


async def test_a_call_with_no_arguments_is_an_errand_when_every_argument_counts():
    store, rules = InMemoryRepeatStore(), {LEND: RepeatRule(60, errand=EVERY_ARGUMENT)}
    held = [SimpleNamespace(tool=LEND, arguments={})]
    assert (await _guard(store, rules=rules).delivered(held)).state == NEW
    await _guard(store, rules=rules).over(_Desk()).execute(LEND, {})
    assert (await _guard(store, rules=rules).delivered(held)).state == DELIVERED


async def test_the_twin_that_may_have_gone_out_is_told_before_the_one_that_did():
    store = InMemoryRepeatStore()
    with pytest.raises(TimeoutError):
        await _guard(store).over(_Desk(TimeoutError())).execute(LEND, {"kite": "red"})
    await _guard(store).over(_Desk()).execute(SEND, dict(CARD))
    for held in ([_held(LEND, kite="red"), _held()], [_held(), _held(LEND, kite="red")]):
        check = await _guard(store).delivered(held)
        assert check.state == UNKNOWN and "may have gone through" in check.sentence


async def test_some_delivered_and_some_new_is_its_own_answer_and_is_not_clear():
    store = InMemoryRepeatStore()
    await _guard(store).over(_Desk()).execute(SEND, dict(CARD))
    check = await _guard(store).delivered([_held(), _held(to="Isko Brandt", text="Hello.")])
    assert (check.state, check.clear, check.sentence) == (PARTLY, False, "")
    assert [c.state for c in check.calls] == [DELIVERED, NEW]


@pytest.mark.parametrize("store", [_Failing("peek"), *map(_Mumbling, BAD_ANSWERS)],
                         ids=["raises", *BAD_IDS])
@pytest.mark.parametrize("place", [0, 1])
async def test_a_read_that_failed_is_never_not_sent(store, place):
    """A call that has no rule beside it, before or after, does not make the check clear."""
    held = [_held(READ, at="dusk")]
    held.insert(place, _held())
    check = await _guard(store, closed_notice=lambda tool: f"later, {tool}").delivered(held)
    assert (check.state, check.reason, check.clear) == (UNREADABLE, "store", False)
    assert check.sentence == f"later, {SEND}"
    assert [c.state for c in check.calls].count(UNREADABLE) == 1


async def test_one_unreadable_call_makes_the_whole_check_unreadable():
    store = InMemoryRepeatStore()
    await _guard(store).over(_Desk()).execute(SEND, dict(CARD))
    check = await _guard(store).delivered([_held(), _held(LEND, colour="red")])
    assert (check.state, check.reason) == (UNREADABLE, UNDECLARED_ARGUMENT)


async def test_a_tool_with_no_rule_is_said_not_to_have_been_looked_up():
    check = await _guard(_Failing("peek")).delivered([_held(READ, at="dusk")])
    assert check.clear and check.calls[0].state == UNGUARDED


def _breaking():
    yield _held()
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("held, reason", [
    (None, "no_calls"), (7, "unreadable_call"), (_breaking(), "unreadable_call"),
    ([None], "unreadable_call"), ([{"arguments": CARD}], "unreadable_call"),
    ([_held()] * (MAX_HELD_CALLS + 1), "call_limit")],
    ids=["none", "number", "breaks", "null_row", "no_tool", "too_many"])
async def test_held_calls_nobody_can_walk_are_not_nothing_held(held, reason):
    check = await _guard().delivered(held)
    assert (check.state, check.reason, check.clear) == (UNREADABLE, reason, False)


async def test_nothing_held_is_clear_and_the_most_it_looks_up_is_the_maximum():
    assert (await _guard().delivered([])).clear
    assert (await _guard().delivered([_held()] * MAX_HELD_CALLS)).clear


async def test_a_cancelled_lookup_is_not_an_answer():
    class _Cancelled(InMemoryRepeatStore):
        async def peek(self, key: str, *, now: datetime) -> Any:
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _guard(_Cancelled()).delivered([_held()])


# ── the undo ─────────────────────────────────────────────────────────────────────────────────

async def test_an_undo_makes_the_write_possible_again_for_the_whole_company():
    store, desk = InMemoryRepeatStore(), _Desk()
    await _guard(store).over(desk).execute(LEND, {"kite": "red"})
    await _guard(store, actor="keeper-8").over(desk).execute(RETURN, {"kite": "red"})
    await _guard(store).over(desk).execute(LEND, {"kite": "red"})
    assert [name for name, _ in desk.calls] == [LEND, RETURN, LEND]


async def test_an_undo_forgets_a_write_that_raised_too():
    store, desk = InMemoryRepeatStore(), _Desk(TimeoutError())
    with pytest.raises(TimeoutError):
        await _guard(store).over(desk).execute(LEND, {"kite": "red"})
    desk.outcome = None
    await _guard(store).over(desk).execute(RETURN, {"kite": "red"})
    assert (await _guard(store).delivered([_held(LEND, kite="red")])).clear


@pytest.mark.parametrize("company, tool", [("marina", LEND), (COMPANY, SEND)], ids=["company", "tool"])
async def test_an_undo_forgets_nothing_else(company, tool):
    store, held = InMemoryRepeatStore(), {LEND: {"kite": "red"}, SEND: dict(CARD)}[tool]
    await _guard(store, company=company).over(_Desk()).execute(tool, held)
    await _guard(store).over(_Desk()).execute(RETURN, {"kite": "red"})
    check = await _guard(store, company=company).delivered([_held(tool, **held)])
    assert check.state == DELIVERED


async def test_an_undo_that_did_nothing_forgets_nothing():
    store = InMemoryRepeatStore()
    await _guard(store).over(_Desk()).execute(LEND, {"kite": "red"})
    await _guard(store).over(_Desk(ToolResult(output="", ok=False))).execute(RETURN, {"kite": "red"})
    assert (await _guard(store).delivered([_held(LEND, kite="red")])).state == DELIVERED


async def test_a_write_that_undoes_another_is_remembered_and_forgets():
    store, desk = InMemoryRepeatStore(), _Desk()
    rules = {LEND: RULES[LEND], RETURN: RepeatRule(60, errand=("kite",))}
    await _guard(store, rules=rules).over(desk).execute(LEND, {"kite": "red"})
    await _guard(store, rules=rules).over(desk).execute(RETURN, {"kite": "red"})
    check = await _guard(store, rules=rules).delivered([_held(LEND, kite="red"),
                                                        _held(RETURN, kite="red")])
    assert [c.state for c in check.calls] == [NEW, DELIVERED]


@pytest.mark.parametrize("method", ["set_family", "forget_family"])
async def test_the_bookkeeping_never_costs_a_call_that_ran(method):
    store, desk = _Failing(method), _Desk()
    assert (await _guard(store).over(desk).execute(LEND, {"kite": "red"})).side_effect
    assert (await _guard(store).over(desk).execute(RETURN, {"kite": "red"})).side_effect
    assert (await _guard(store).delivered([_held(LEND, kite="red")])).state == DELIVERED


async def test_a_row_is_labelled_even_when_this_turn_has_no_undo():
    store = InMemoryRepeatStore()
    await _guard(store, undoes=None).over(_Desk()).execute(LEND, {"kite": "red"})
    await store.forget_family(family_key(COMPANY, LEND))
    assert len(store) == 0


async def test_a_store_without_families_is_never_asked_for_one(caplog):
    class _Plain:
        def __init__(self) -> None:
            self.rows = InMemoryRepeatStore()
            self.claim, self.complete = self.rows.claim, self.rows.complete
            self.release, self.peek = self.rows.release, self.rows.peek

    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    store = _Plain()
    assert (await _guard(store, undoes=None).over(_Desk()).execute(LEND, {"kite": "red"})).side_effect
    assert len(store.rows) == 1 and caplog.records == []


# ── the double ───────────────────────────────────────────────────────────────────────────────

def test_the_double_is_the_port():
    assert isinstance(InMemoryRepeatStore(), RepeatStore)
    assert issubclass(RepeatStore, IdempotencyStore)


async def test_a_full_store_refuses_the_new_call_and_keeps_the_live_rows():
    clock, desk = _Clock(), _Desk()
    store = InMemoryRepeatStore(max_rows=2)
    for kite in ("red", "blue"):
        await _guard(store, clock=clock).over(desk).execute(LEND, {"kite": kite})
    third = await _guard(store, clock=clock).over(desk).execute(LEND, {"kite": "green"})
    assert not third.ok and len(desk.calls) == 2 and len(store) == 2
    assert (await _guard(store, clock=clock).delivered([_held(LEND, kite="red")])).state == DELIVERED
    twin = await _guard(store, clock=clock).over(desk).execute(LEND, {"kite": "red"})
    assert twin.ok and not twin.side_effect, "a known row is still answered by a full store"
    clock.now += timedelta(seconds=600)
    assert (await _guard(store, clock=clock).over(desk).execute(LEND, {"kite": "green"})).side_effect
    assert len(store) == 1


async def test_the_double_expires_by_the_instant_it_is_given():
    store = InMemoryRepeatStore()
    await store.claim("k", now=START, window_s=60)
    await store.set_family("k", "f")
    assert (await store.peek("k", now=START + timedelta(seconds=59))) == Claim(PENDING, START)
    assert await store.peek("k", now=START + timedelta(seconds=60)) is None
    assert await store.sweep_expired(now=START + timedelta(seconds=59)) == 0
    assert await store.sweep_expired(now=START + timedelta(seconds=60)) == 1
    assert len(store) == 0 and store._families == {}


async def test_the_double_drops_the_label_with_the_row():
    store = InMemoryRepeatStore()
    for drop in (store.release, store.forget):
        await store.claim("k", now=START, window_s=60)
        await store.set_family("k", "f")
        await drop("k")
        assert len(store) == 0 and store._families == {}
    await store.set_family("absent", "f")
    assert store._families == {}
    await store.complete("k", now=START, window_s=60)
    await store.set_family("k", "f")
    await store.release("k")
    assert len(store) == 1 and store._families == {"k": "f"}


@pytest.mark.parametrize("size", [0, -1, True, 1.5, None, "9"], ids=repr)
def test_the_double_has_a_size(size):
    with pytest.raises(RepeatGuardNotBuilt) as caught:
        InMemoryRepeatStore(max_rows=size)
    assert caught.value.reason == "bad_size"


async def test_the_double_may_hold_a_single_row():
    store = InMemoryRepeatStore(max_rows=1)
    await store.claim("k", now=START, window_s=60)
    with pytest.raises(RepeatStoreFull):
        await store.claim("other", now=START, window_s=60)


def test_a_full_store_says_so_by_its_type():
    assert issubclass(RepeatStoreFull, RuntimeError) and "full" in str(RepeatStoreFull())


async def test_the_sweeper_reads_epoch_seconds_and_refuses_a_store_that_cannot_sweep():
    store = InMemoryRepeatStore()
    await store.claim("k", now=START, window_s=60)
    sweep = expiry_sweeper(store)
    assert await sweep(START.timestamp() + 59) == 0
    assert await sweep(START.timestamp() + 60) == 1
    with pytest.raises(RepeatGuardNotBuilt):
        expiry_sweeper(_NoFamilies())


# ── without a guard ──────────────────────────────────────────────────────────────────────────

async def test_without_a_guard_reads_run_and_no_write_does():
    desk = _DeskWithPolicy()
    turn = WritesRefusedDispatcher(desk)
    assert (await turn.execute(READ, {"at": "dusk"})).ok
    refused = await turn.execute(SEND, dict(CARD))
    assert (refused.ok, refused.side_effect, refused.error) == (False, False, WRITES_REFUSED)
    assert [name for name, _ in desk.calls] == [READ] and turn.refused == 1


HAND_OFF = "call_the_keeper"


async def test_without_a_guard_the_way_out_to_a_person_runs_when_the_caller_names_it():
    desk = _DeskWithPolicy()
    assert not (await WritesRefusedDispatcher(desk).execute(HAND_OFF, {})).ok and desk.calls == []
    turn = WritesRefusedDispatcher(desk, allow=[HAND_OFF])
    assert (await turn.execute(HAND_OFF, {"why": "lost"})).side_effect
    for name in (SEND, HAND_OFF.upper(), HAND_OFF + " ", HAND_OFF[:4], ""):
        assert (await turn.execute(name, {})).error == WRITES_REFUSED
    assert desk.calls == [(HAND_OFF, {"why": "lost"})] and turn.refused == 5


@pytest.mark.parametrize("allow, runs", [((), []), (HAND_OFF, [HAND_OFF]), ({HAND_OFF: "a reason"}, [HAND_OFF]),
                                         ([[HAND_OFF]], None), (None, None)],
                         ids=["nothing", "bare_text", "table", "nested", "none"])
async def test_what_is_allowed_is_a_list_of_names(allow, runs):
    """A bare text is one name, and never its letters."""
    desk = _Desk()
    if runs is None:
        with pytest.raises(TypeError):
            WritesRefusedDispatcher(desk, allow=allow)
        return
    turn = WritesRefusedDispatcher(desk, allow=allow)
    for name in (HAND_OFF, HAND_OFF[0], SEND):
        await turn.execute(name, {})
    assert [name for name, _ in desk.calls] == runs


@pytest.mark.parametrize("policy", [None, lambda name: None, lambda name: 0, lambda name: "no",
                                    lambda name: 1 / 0],
                         ids=["absent", "none", "zero", "text", "raises"])
async def test_a_policy_that_does_not_say_false_runs_nothing(policy):
    desk = _Desk()
    if policy is not None:
        desk.is_mutating = policy      # type: ignore[attr-defined]
    refused = await WritesRefusedDispatcher(desk, refusal="closed").execute(READ, {})
    assert desk.calls == [] and refused.error == "closed"


# ── the wrappers' contract and the log ───────────────────────────────────────────────────────

@pytest.mark.parametrize("wrap", [lambda i: _guard().over(i), WritesRefusedDispatcher],
                         ids=["guard", "refused"])
def test_a_wrapper_claims_the_policy_the_source_has_and_no_other(wrap):
    import copy
    import inspect

    with_policy, without = wrap(_DeskWithPolicy()), wrap(_Desk())
    assert isinstance(with_policy, ToolPolicyDispatcher)
    assert not isinstance(without, ToolPolicyDispatcher)
    for member in ("is_mutating", "requires_confirmation"):
        assert inspect.getattr_static(with_policy, member) is not None
        with pytest.raises(AttributeError):
            inspect.getattr_static(without, member)
    assert with_policy.requires_confirmation(SEND) and not with_policy.is_mutating(READ)
    assert with_policy.margin == _Desk.margin
    assert with_policy.tools_schema() == _Desk().tools_schema()
    assert copy.copy(with_policy).margin == _Desk.margin


async def test_no_line_carries_what_somebody_wrote(caplog):
    """The names in a line are the ones the host declared; the rest is a closed word or a class."""
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    said = {"to": SECRET, "text": SECRET}
    for store in (_Failing("claim", "peek"), _Failing("complete", "set_family", "forget_family"),
                  InMemoryRepeatStore()):
        turn = _guard(store, notice=_broken_notice, closed_notice=_broken_notice)
        for arguments in (said, dict(said), {**said, SECRET: "x"}):
            await turn.over(_Desk()).execute(SEND, arguments)
            await turn.delivered([SimpleNamespace(tool=SEND, arguments=arguments)])
        await turn.over(_Desk()).execute(RETURN, said)
    await WritesRefusedDispatcher(_Desk()).execute(SECRET, said)
    lines = [r.getMessage() for r in caplog.records]
    assert lines and not [line for line in lines if SECRET in line]
    seen = {line.split("event=")[1].split()[0] for line in lines}
    assert {"repeat_guard_refused", "repeat_lookup_failed", "repeat_check_unreadable",
            "repeat_family_failed", "repeat_notice_failed", "write_refused_unguarded"} <= seen
