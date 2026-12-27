"""`tools.hidden_tools`: a tool the host hides is off the table for the turn, and is still what it was.

Two halves. The wrapper alone: the schema, the call, the counters, the policy probes, the log. Then the
real EGO over it, on both of its paths, for everything a model reads or writes in a turn: the tools it is
offered, the list in the prompt, a call it invents, and the record that is left. The tools and the people
are invented.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import pickle
from typing import Any

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.scope_table import build_tool_table
from cogno_anima.stages.ego import EgoStage
from cogno_anima.tools import (
    CommitRecordingDispatcher,
    CompositeDispatcher,
    HiddenToolsDispatcher,
    ToolPolicyDispatcher,
    new_sink,
)
from cogno_anima.types import ToolResult
from tests.unit.test_ego import SYS, ScriptedToolCallingBackend, _ctx, _tool_turn

READ, SEND, LEND, WIPE = "read_wind", "send_postcard", "lend_kite", "wipe_shelf"
TOOLS = (READ, SEND, LEND, WIPE)
INSTEAD = "The shelf is closed on this turn. Read the wind and answer."
SECRET = "zzkestrelzz"


def _entry(name: str) -> "dict[str, Any]":
    return {"type": "function", "function": {
        "name": name, "description": f"does the {name.split('_')[1]} thing",
        "parameters": {"type": "object", "properties": {}}}}


class _Desk:
    """A source with no policy. It keeps every call that REACHED it."""

    margin = "an attribute of the desk"

    def __init__(self, names: "tuple[str, ...]" = TOOLS) -> None:
        self.schema: "list[Any]" = [_entry(name) for name in names]
        self.calls: "list[tuple[str, Any]]" = []

    def tools_schema(self) -> "list[Any]":
        return self.schema

    async def execute(self, name: str, arguments: Any) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(output=f"{name} done", side_effect=name != READ)


class _DeskWithPolicy(_Desk):
    def is_mutating(self, name: str) -> bool:
        return name != READ

    def requires_confirmation(self, name: str) -> bool:
        return name == WIPE


def _hide(inner: Any, names: Any = SEND, **over: Any) -> HiddenToolsDispatcher:
    return HiddenToolsDispatcher(inner, names, **{"refusal": INSTEAD, **over})


def _offered(dispatcher: Any) -> "list[str]":
    return [entry["function"]["name"] for entry in dispatcher.tools_schema()]


@pytest.fixture
def lines(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    return lambda: [r.getMessage() for r in caplog.records if r.name.startswith("cogno_anima")]


# ── the schema ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("names, left", [
    (SEND, [READ, LEND, WIPE]),
    ([SEND], [READ, LEND, WIPE]),
    ({SEND, WIPE}, [READ, LEND]),
    (frozenset(TOOLS), []),
    ((n for n in (LEND, "not_there")), [READ, SEND, WIPE]),
    ((), list(TOOLS)),
    ("not_there", list(TOOLS)),
], ids=["one", "list", "several", "all", "generator", "none", "unknown"])
def test_what_is_hidden_leaves_and_the_rest_is_the_same_objects_in_the_same_order(names, left):
    desk = _Desk()
    before = list(desk.schema)
    turn = _hide(desk, names)
    kept = turn.tools_schema()
    assert [entry["function"]["name"] for entry in kept] == left
    assert all(entry is next(e for e in before if e == entry) for entry in kept)
    assert desk.schema == before and all(a is b for a, b in zip(desk.schema, before))
    assert turn.hidden == len(TOOLS) - len(left)


async def test_a_bare_text_is_one_name_and_never_its_letters():
    desk = _Desk()
    desk.schema = [_entry(f"{n}_x") | {"function": {"name": n}} for n in ("transfer", "t", "r")]
    turn = _hide(desk, "transfer")
    assert _offered(turn) == ["t", "r"]
    assert (await turn.execute("t", {})).ok and not (await turn.execute("transfer", {})).ok


async def test_a_name_is_compared_exactly():
    desk = _Desk()
    turn = _hide(desk)
    for near in (SEND.upper(), f" {SEND}", SEND[:-1], f"{SEND}s"):
        assert (await turn.execute(near, {})).ok
    assert len(desk.calls) == 4 and turn.refused == 0


@pytest.mark.parametrize("odd", [None, "send_postcard", 7, {}, {"function": None}, {"function": SEND},
                                 {"function": {}}, {"function": {"name": None}},
                                 {"function": {"name": [SEND]}}, {"name": SEND}],
                         ids=repr)
def test_an_entry_whose_name_cannot_be_read_stays(odd):
    desk = _Desk()
    desk.schema = [odd, _entry(SEND), _entry(READ)]
    kept = _hide(desk).tools_schema()
    assert kept[0] is odd and kept[1:] == [_entry(READ)]


def test_the_count_is_of_the_last_schema_and_not_a_sum():
    desk = _Desk()
    turn = _hide(desk, {SEND, LEND})
    assert turn.hidden == 0
    turn.tools_schema(), turn.tools_schema()
    assert turn.hidden == 2
    desk.schema = [_entry(READ)]
    turn.tools_schema()
    assert turn.hidden == 0


# ── the call ─────────────────────────────────────────────────────────────────────────────────

async def test_a_hidden_tool_called_all_the_same_is_refused_and_the_source_sees_nothing():
    desk = _Desk()
    turn = _hide(desk, {SEND, LEND})
    for refused in (await turn.execute(SEND, {"to": "Wren"}), await turn.execute(LEND, None)):
        assert (refused.output, refused.ok, refused.side_effect, refused.error) == (
            "", False, False, INSTEAD)
        assert not refused.needs_confirmation
    assert desk.calls == [] and turn.refused == 2
    arguments = {"at": "dusk"}
    assert (await turn.execute(READ, arguments)).output == "read_wind done"
    assert desk.calls == [(READ, arguments)] and desk.calls[0][1] is arguments and turn.refused == 2


async def test_a_name_that_is_no_text_is_the_sources_to_answer():
    desk = _Desk()
    assert (await _hide(desk).execute([SEND], {})).ok      # type: ignore[arg-type]
    assert desk.calls == [([SEND], {})]


async def test_switched_off_it_is_the_source(lines):
    desk, told = _Desk(), []
    turn = _hide(desk, TOOLS, active=False, on_hidden=lambda *said: told.append(said))
    assert turn.tools_schema() is desk.schema
    for name in TOOLS:
        assert (await turn.execute(name, {})).ok
    assert [name for name, _ in desk.calls] == list(TOOLS)
    assert (turn.hidden, turn.refused, told, lines()) == (0, 0, [], [])


@pytest.mark.parametrize("missing", [None, 0, ""], ids=repr)
async def test_only_the_literal_false_switches_it_off(missing):
    desk = _Desk()
    turn = _hide(desk, active=missing)
    assert SEND not in _offered(turn) and not (await turn.execute(SEND, {})).ok


@pytest.mark.parametrize("blank", ["", "  \n", None, 3], ids=repr)
@pytest.mark.parametrize("active", [True, False])
def test_the_refusal_has_to_say_something(blank, active):
    with pytest.raises(ValueError):
        _hide(_Desk(), refusal=blank, active=active)


def test_the_refusal_and_the_names_have_no_default():
    with pytest.raises(TypeError):
        HiddenToolsDispatcher(_Desk(), SEND)      # type: ignore[call-arg]


@pytest.mark.parametrize("wrong", [None, b"send_postcard", [None], [""], [b"send_postcard"], [[SEND]],
                                   {SEND: False}], ids=repr)
def test_names_that_are_no_collection_of_names_are_an_error_and_not_an_open_table(wrong):
    with pytest.raises(ValueError):
        _hide(_Desk(), wrong)


async def test_two_of_them_hide_both_sets_and_each_counts_its_own():
    desk = _Desk()
    inner = _hide(desk, {SEND, LEND}, refusal="inner")
    outer = _hide(inner, {WIPE}, refusal="outer")
    assert _offered(outer) == [READ]
    assert (inner.hidden, outer.hidden) == (2, 1)
    said = [(await outer.execute(name, {})).error for name in (WIPE, SEND, LEND)]
    assert said == ["outer", "inner", "inner"] and desk.calls == []
    assert (inner.refused, outer.refused) == (2, 1)


async def test_around_the_router_it_hides_the_name_whichever_source_has_it():
    first, second = _Desk((SEND, READ)), _Desk((SEND, LEND))
    turn = _hide(CompositeDispatcher([first, second]))
    assert _offered(turn) == [READ, LEND]
    assert not (await turn.execute(SEND, {})).ok and first.calls == second.calls == []


# ── the policy ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("active", [True, False])
def test_the_probes_answer_what_the_source_answers_and_claim_nothing_it_lacks(active):
    desk = _DeskWithPolicy()
    with_policy = _hide(desk, {SEND, WIPE}, active=active)
    without = _hide(_Desk(), {SEND, WIPE}, active=active)
    assert isinstance(with_policy, ToolPolicyDispatcher)
    assert not isinstance(without, ToolPolicyDispatcher)
    for member in ("is_mutating", "requires_confirmation"):
        assert inspect.getattr_static(with_policy, member) is not None
        with pytest.raises(AttributeError):
            inspect.getattr_static(without, member)
        for name in (*TOOLS, "nobody_offered_this"):
            assert getattr(with_policy, member)(name) is getattr(desk, member)(name)


def test_everything_else_is_the_sources_and_a_copy_does_not_recurse():
    turn = _hide(_DeskWithPolicy())
    assert turn.margin == _Desk.margin
    for twin in (copy.copy(turn), copy.deepcopy(turn), pickle.loads(pickle.dumps(turn))):
        assert twin.margin == _Desk.margin and _offered(twin) == [READ, LEND, WIPE]
        assert twin.requires_confirmation(WIPE) is True
    with pytest.raises(AttributeError):
        HiddenToolsDispatcher.__new__(HiddenToolsDispatcher).margin


# ── what the host is told, and what the log says ─────────────────────────────────────────────

async def test_the_host_is_told_the_phase_and_how_many_and_only_when_something_was_hidden(lines):
    told: "list[tuple[str, int]]" = []
    desk = _Desk()
    turn = _hide(desk, {SEND, LEND}, on_hidden=lambda *said: told.append(said))
    turn.tools_schema()
    await turn.execute(SEND, {})
    await turn.execute(READ, {})
    desk.schema = [_entry(READ)]
    turn.tools_schema()
    assert told == [("schema", 2), ("execute", 1)]
    assert lines() == ["event=tools_hidden phase=schema count=2", "event=tools_hidden phase=execute count=1"]


async def test_a_hook_that_raises_costs_a_warning_and_nothing_else(lines):
    def broken(phase: str, count: int) -> None:
        raise LookupError(SECRET)

    turn, calm = _hide(_Desk(), on_hidden=broken), _hide(_Desk())
    assert turn.tools_schema() == calm.tools_schema()
    assert await turn.execute(SEND, {}) == await calm.execute(SEND, {})
    assert (turn.hidden, turn.refused) == (1, 1)
    assert [line for line in lines() if "hook" in line] == [
        "event=tools_hidden_hook_failed phase=schema error=LookupError",
        "event=tools_hidden_hook_failed phase=execute error=LookupError"]
    assert SECRET not in "".join(lines())


async def test_no_line_carries_a_name_an_argument_or_the_refusal(lines):
    turn = _hide(_Desk((f"read_{SECRET}", READ)), {f"read_{SECRET}"}, refusal=f"not {SECRET}")
    turn.tools_schema()
    await turn.execute(f"read_{SECRET}", {SECRET: SECRET})
    assert len(lines()) == 2 and not [line for line in lines() if SECRET in line or "read_" in line]


# ── under the real EGO: what a model is offered, reads, invents and leaves behind ────────────

def _everything_read(backend: ScriptedToolCallingBackend) -> str:
    """All that the model was given on every step, as one text."""
    return json.dumps(backend.calls, ensure_ascii=False, default=str)


@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
@pytest.mark.parametrize("active", [True, False], ids=["hidden", "control"])
async def test_the_model_is_not_shown_a_hidden_tool_on_either_path(native, active):
    desk = _DeskWithPolicy()
    backend = ScriptedToolCallingBackend([_tool_turn(READ, {}), {"content": "Calm."}], native=native)
    ctx = await EgoStage().process(_ctx(user="how is the wind"), backend, _hide(desk, active=active),
                                   system_prompt=SYS)
    read = _everything_read(backend)
    assert (SEND in read) is (not active) and ("does the postcard thing" in read) is (not active)
    assert READ in read and LEND in read
    assert (SEND in ctx.ego_result.tools_offered) is (not active)
    assert (SEND in ctx.ego_result.prompt_text) is (not active and not native)
    assert [name for name, _ in desk.calls] == [READ]


async def test_native_a_hidden_tool_the_model_invents_does_not_run_and_is_answered_and_recorded(lines):
    """The EGO stops it by itself, so what the model reads back is ``unknown tool`` and not the
    host's refusal."""
    desk = _DeskWithPolicy()
    turn = _hide(desk, {SEND, WIPE})
    backend = ScriptedToolCallingBackend(
        [_tool_turn(SEND, {"to": "Wren"}), _tool_turn(READ, {}), _tool_turn(WIPE, {}),
         {"content": "Calm."}])
    ctx = await EgoStage().process(_ctx(user="how is the wind"), backend, turn, system_prompt=SYS)
    result = ctx.ego_result
    assert [name for name, _ in desk.calls] == [READ]
    assert [(c.tool, c.ok, c.side_effect, c.error) for c in result.tools_executed] == [
        (SEND, False, False, f"unknown tool '{SEND}'"), (READ, True, False, None),
        (WIPE, False, False, f"unknown tool '{WIPE}'")]
    assert result.pending_confirmation == [], "nobody is asked to confirm what is not on the table"
    assert not result.has_side_effects and result.tools_offered == sorted([READ, LEND])
    answered = [m["content"] for m in backend.calls[-1]["messages"] if m["role"] == "tool"]
    assert answered == [f"unknown tool '{SEND}'", "read_wind done", f"unknown tool '{WIPE}'"]
    assert turn.refused == 0
    assert not [line for line in lines() if SEND in line or WIPE in line]


@pytest.mark.parametrize("said", [f'<TOOL_CALL>{{"tool": "{SEND}", "args": {{}}}}</TOOL_CALL>',
                                  f'{{"tool": "{SEND}", "args": {{}}}}', f"[{SEND}]"],
                         ids=["tag", "json", "bracket"])
@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
async def test_a_hidden_tool_the_model_writes_in_its_text_is_not_read_as_a_call(native, said):
    """Nothing runs. It is the draft of the turn, so the record keeps what the model wrote. The control
    is the same text with the wrapper off: the parser runs it."""
    for active, ran in ((True, []), (False, [SEND])):
        desk = _Desk()
        backend = ScriptedToolCallingBackend([{"content": said}, {"content": "Calm."}], native=native)
        ctx = await EgoStage().process(_ctx(user="how is the wind"), backend,
                                       _hide(desk, active=active), system_prompt=SYS)
        assert [name for name, _ in desk.calls] == ran
        assert [c.tool for c in ctx.ego_result.tools_executed] == ran
        assert ctx.ego_result.draft == (said if active else "Calm.")


@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
async def test_beside_a_tool_that_stays_only_that_one_runs(native):
    both = {"content": "", "tool_calls": [_tool_turn(n, {})["tool_calls"][0] for n in (SEND, READ)]}
    desk = _Desk()
    backend = ScriptedToolCallingBackend([both, {"content": "Calm."}], native=native)
    await EgoStage().process(_ctx(user="how is the wind"), backend, _hide(desk), system_prompt=SYS)
    assert [name for name, _ in desk.calls] == [READ]


async def test_a_call_confirmed_before_the_tool_was_hidden_does_not_run():
    desk = _DeskWithPolicy()
    held = [{"tool": WIPE, "arguments": {}}]
    backend = ScriptedToolCallingBackend([{"content": "It cannot be done now."}])
    ctx = await EgoStage().process(
        _ctx(user="yes", **{mk.EGO_CONFIRMED: True, mk.EGO_CONFIRMED_CALLS: held}), backend,
        _hide(desk, WIPE), system_prompt=SYS)
    assert desk.calls == []
    assert [(c.tool, c.ok) for c in ctx.ego_result.tools_executed] == [(WIPE, False)]


async def test_the_tools_that_stay_are_still_held_for_their_confirmation():
    """The defect this wrapper must not bring: a policy probe that stopped answering, and the
    destructive tool it did NOT hide running without its question."""
    desk = _DeskWithPolicy()
    backend = ScriptedToolCallingBackend([_tool_turn(WIPE, {})])
    ctx = await EgoStage().process(_ctx(user="wipe the shelf"), backend, _hide(desk), system_prompt=SYS)
    assert [c.tool for c in ctx.ego_result.pending_confirmation] == [WIPE] and desk.calls == []


def test_the_scope_guards_table_does_not_name_it():
    built = build_tool_table(_hide(_Desk()).tools_schema(), max_tools=20, max_desc=80)
    shown = str(built)
    assert READ in shown and SEND not in shown and "postcard" not in shown
    assert SEND in str(build_tool_table(_Desk().tools_schema(), max_tools=20, max_desc=80)), "the control"


async def test_a_recorder_above_it_sees_a_call_that_did_nothing():
    sink = new_sink()
    turn = CommitRecordingDispatcher(_hide(_DeskWithPolicy()), sink)
    await turn.execute(SEND, {})
    assert not sink
    await turn.execute(LEND, {})
    assert len(sink) == 1, "the control: a write that ran is recorded"
