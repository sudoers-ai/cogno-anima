"""`tools.confirmed_calls`: on the confirmation turn, a yes runs the call it was given to, once.

Gate B is opened by tool name, so every test here is about a second call to the SAME tool, which
the name alone would let through. The tools, people and values are invented.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima.stages.ego import EgoStage
from cogno_anima.tools import ToolPolicyDispatcher
from cogno_anima.tools.confirmed_calls import (
    NOT_THE_CONFIRMED_CALL,
    ConfirmedCallDispatcher,
    canonical_arguments,
    confirmed_rows,
    take_confirmed,
)
from cogno_anima.types import ToolResult

RENT = "rent_kayak"
SHOWN = {"pier": "west", "at": "08:20", "renter": "Quillan Ombrosa"}
HELD = [{"tool": RENT, "arguments": dict(SHOWN)}]


class _Source:
    """Records every call that REACHED it."""

    margin = "an attribute of the source"

    def __init__(self, *, ok: bool = True) -> None:
        self.calls: "list[tuple[str, Any]]" = []
        self._ok = ok

    def tools_schema(self) -> "list[dict]":
        return [{"type": "function", "function": {"name": RENT}}]

    async def execute(self, name: str, arguments: Any) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(output="done", ok=self._ok, side_effect=self._ok)


class _SourceWithPolicy(_Source):
    def is_mutating(self, name: str) -> bool:
        return name == RENT

    def requires_confirmation(self, name: str) -> bool:
        return name == RENT


def _run(gate: Any, name: str, arguments: Any) -> ToolResult:
    return asyncio.run(gate.execute(name, arguments))


# ── the rule ────────────────────────────────────────────────────────────────────────────────

def test_the_confirmed_call_runs_and_is_handed_over_unchanged():
    source, arguments = _Source(), dict(SHOWN)
    assert _run(ConfirmedCallDispatcher(source, confirmed_calls=HELD), RENT, arguments).ok
    assert source.calls == [(RENT, SHOWN)] and source.calls[0][1] is arguments


def test_other_arguments_of_a_confirmed_tool_never_reach_the_source():
    source = _Source()
    gate = ConfirmedCallDispatcher(source, confirmed_calls=HELD)
    refused = _run(gate, RENT, {**SHOWN, "at": "09:50"})
    assert (refused.ok, refused.side_effect, refused.needs_confirmation, refused.error) == (
        False, False, False, NOT_THE_CONFIRMED_CALL)
    assert source.calls == [] and gate.refused == 1
    assert _run(gate, RENT, dict(SHOWN)).ok, "a refusal must not spend the confirmed row"


def test_each_row_is_good_for_one_call_even_when_that_call_failed():
    source = _Source(ok=False)
    gate = ConfirmedCallDispatcher(source, confirmed_calls=HELD)
    _run(gate, RENT, dict(SHOWN))
    assert _run(gate, RENT, dict(SHOWN)).error == NOT_THE_CONFIRMED_CALL
    assert len(source.calls) == 1


def test_a_call_confirmed_twice_runs_twice():
    source = _Source()
    gate = ConfirmedCallDispatcher(source, confirmed_calls=HELD * 2)
    assert [_run(gate, RENT, dict(SHOWN)).ok for _ in range(3)] == [True, True, False]


@pytest.mark.parametrize("arguments", [
    {**SHOWN, "at": "8h20"}, {**SHOWN, "pier": "West"}, {**SHOWN, "note": ""},
    {k: v for k, v in SHOWN.items() if k != "renter"}, {}, None, "west", list(SHOWN.items()),
], ids=["spelling", "case", "one_more", "one_less", "none", "null", "text", "pairs"])
def test_a_near_call_is_refused(arguments):
    source = _Source()
    assert not _run(ConfirmedCallDispatcher(source, confirmed_calls=HELD), RENT, arguments).ok
    assert source.calls == []


def test_the_order_of_the_keys_is_not_a_difference():
    turned = dict(reversed(list(SHOWN.items())))
    assert list(turned) != list(SHOWN)
    assert _run(ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD), RENT, turned).ok


@pytest.mark.parametrize("confirmed", [HELD, (), None], ids=["another_tool", "empty", "none"])
def test_a_tool_no_row_names_is_not_held_here(confirmed):
    source = _Source()
    gate = ConfirmedCallDispatcher(source, confirmed_calls=confirmed)
    assert _run(gate, "read_tides", {"pier": "west"}).ok and gate.refused == 0


def test_what_holds_another_write_is_gate_b_and_only_when_it_is_given_names():
    """The wrapper passes it, so with ``ego_confirmed=True`` nothing holds it: a host stamps the names."""
    source = _SourceWithPolicy()
    assert _run(ConfirmedCallDispatcher(source, confirmed_calls=HELD), "sell_kayak", {}).ok
    assert source.calls == [("sell_kayak", {})]
    assert EgoStage._is_confirmed(True, "sell_kayak")
    assert not EgoStage._is_confirmed([RENT], "sell_kayak")
    assert not EgoStage._is_confirmed(None, "sell_kayak")


def test_the_refusal_is_the_callers_when_it_brings_one():
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, refusal="not that one")
    assert _run(gate, RENT, {}).error == "not that one"


def test_the_rows_must_be_named():
    with pytest.raises(TypeError):
        ConfirmedCallDispatcher(_Source())      # type: ignore[call-arg]


# ── the written identity ────────────────────────────────────────────────────────────────────

def test_the_identity_is_the_json_with_sorted_keys():
    assert canonical_arguments({"b": "é", "a": [1, 2.5, None, True]}) == (
        '{"a": [1, 2.5, null, true], "b": "é"}')
    written = {canonical_arguments({"n": v}) for v in (1, 1.0, True, "1", None, [1], {"1": 1})}
    assert len(written) == 7


def _endless() -> dict:
    loop: dict = {}
    loop["again"] = loop
    return loop


@pytest.mark.parametrize("value", [
    {"n": float("nan")}, {"n": (1, 2)}, {1: "one"}, {"n": {2: "two"}}, {"n": Decimal("4")},
    {"n": object()}, {"n": {1, 2}}, {1: "a", "b": 2}, _endless(), {"n": 10 ** 5000},
], ids=["nan", "tuple", "number_key", "deep_number_key", "decimal", "object", "set", "mixed_keys",
        "endless", "huge"])
def test_what_is_not_plain_json_matches_nothing_not_even_itself(value):
    assert canonical_arguments(value) is None
    source = _Source()
    gate = ConfirmedCallDispatcher(source, confirmed_calls=[{"tool": RENT, "arguments": value}])
    assert not _run(gate, RENT, value).ok and not _run(gate, RENT, {}).ok
    assert source.calls == []


@pytest.mark.parametrize("answer", [None, "", 0, b"x", ["x"]], ids=repr)
def test_a_form_that_gives_no_text_confirms_nothing(answer):
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, canonical=lambda _a: answer)
    assert not _run(gate, RENT, dict(SHOWN)).ok


def test_a_form_that_raises_confirms_nothing():
    def _broken(_arguments):
        raise RuntimeError("Quillan Ombrosa")

    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, canonical=_broken)
    assert _run(gate, RENT, dict(SHOWN)).error == NOT_THE_CONFIRMED_CALL


def test_the_callers_form_is_the_one_both_sides_are_written_in():
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD,
                                   canonical=lambda a: str(a.get("pier")))
    assert _run(gate, RENT, {"pier": "west", "at": "23:59"}).ok


# ── the rows ────────────────────────────────────────────────────────────────────────────────

def test_a_row_is_read_as_the_replay_reads_it():
    rows = confirmed_rows([
        {"tool": "a", "arguments": {"x": 1}}, SimpleNamespace(tool="b", arguments={"y": 2}),
        {"tool": "c"}, {"tool": "d", "arguments": None}, SimpleNamespace(tool="e")])
    assert rows == [("a", '{"x": 1}'), ("b", '{"y": 2}'), ("c", "{}"), ("d", "{}"), ("e", "{}")]


def test_a_row_whose_arguments_cannot_be_read_still_holds_its_tool():
    assert confirmed_rows([{"tool": RENT, "arguments": "west"}]) == [(RENT, None)]
    source = _Source()
    gate = ConfirmedCallDispatcher(source, confirmed_calls=[{"tool": RENT, "arguments": "west"}])
    for arguments in ({}, dict(SHOWN), "west"):
        assert not _run(gate, RENT, arguments).ok
    assert source.calls == []


def test_a_row_that_names_no_tool_is_no_row():
    class _Broken:
        @property
        def tool(self):
            raise RuntimeError("no name")

    assert confirmed_rows([None, "west", {}, {"tool": ""}, {"arguments": {}}, _Broken()]) == []


def test_taking_a_row_spends_it():
    rows = confirmed_rows(HELD)
    assert take_confirmed(rows, "read_tides", dict(SHOWN)) is False
    assert take_confirmed(rows, RENT, dict(SHOWN)) is True and rows == []
    assert take_confirmed(rows, RENT, dict(SHOWN)) is False


# ── leaving a tool to another wrapper ───────────────────────────────────────────────────────

class _Facts:
    about = ""

    def __init__(self, answer: Any) -> None:
        self._answer = answer

    def third_party(self, tool: str) -> Any:
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


def test_third_party_tools_are_left_out_only_when_asked_and_declared():
    assert confirmed_rows(HELD, facts=_Facts(True), leave_third_party=True) == []
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, facts=_Facts(True),
                                   leave_third_party=True)
    assert _run(gate, RENT, {"pier": "east"}).ok


@pytest.mark.parametrize("answer", [False, None, 1, "yes", RuntimeError("catalog")], ids=repr)
def test_an_answer_that_is_not_true_leaves_the_tool_held(answer):
    assert len(confirmed_rows(HELD, facts=_Facts(answer), leave_third_party=True)) == 1


@pytest.mark.parametrize("switch", [False, None, 1, "true"], ids=repr)
def test_only_the_literal_true_leaves_a_tool_out(switch):
    assert len(confirmed_rows(HELD, facts=_Facts(True), leave_third_party=switch)) == 1
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, facts=_Facts(True),
                                   leave_third_party=switch)
    assert not _run(gate, RENT, {"pier": "east"}).ok


def test_facts_alone_leave_nothing_out_and_neither_does_the_switch_alone():
    assert len(confirmed_rows(HELD, leave_third_party=True)) == 1
    assert len(confirmed_rows(HELD, facts=_Facts(True))) == 1
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD, facts=_Facts(True))
    assert not _run(gate, RENT, {"pier": "east"}).ok


# ── a wrapper like the others ───────────────────────────────────────────────────────────────

def test_the_policy_is_the_sources_and_absent_when_the_source_has_none():
    gate = ConfirmedCallDispatcher(_SourceWithPolicy(), confirmed_calls=HELD)
    assert isinstance(gate, ToolPolicyDispatcher)
    assert gate.is_mutating(RENT) and not gate.requires_confirmation("read_tides")
    for member in ("is_mutating", "requires_confirmation"):      # as Python 3.12 probes them
        assert inspect.getattr_static(gate, member)
    assert not isinstance(ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD),
                          ToolPolicyDispatcher)


def test_the_surface_and_every_other_attribute_are_the_sources():
    gate = ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD)
    assert gate.tools_schema() == _Source().tools_schema()
    assert gate.margin == "an attribute of the source"
    with pytest.raises(AttributeError):
        ConfirmedCallDispatcher.__new__(ConfirmedCallDispatcher).margin


def test_the_log_line_names_the_tool_and_nothing_of_the_call(caplog):
    caplog.set_level(logging.DEBUG)
    _run(ConfirmedCallDispatcher(_Source(), confirmed_calls=HELD), RENT, {**SHOWN, "at": "09:50"})
    assert [r.getMessage() for r in caplog.records if r.name.startswith("cogno_anima")] == [
        f"event=confirmed_call_refused tool={RENT} reason=not_the_confirmed_call"]
