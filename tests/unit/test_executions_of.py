"""`types.executions_of`: every execution record of the turn, once each.

The list is read by rules that grant an EXEMPTION from it (the turn did read, the turn did write),
so the error that matters is a record that is MISSING: it takes away an exemption the turn earned.
Two properties follow, and this file is built around them:

  * the list walks the sources the predicates walk, so the two never disagree about one turn;
  * two records are merged only when they are the same call with the same outcome.

Every tool, name and value here is invented.
"""

from __future__ import annotations

import ast
import inspect
import random
from types import SimpleNamespace

import pytest

from cogno_anima import types as core
from cogno_anima.types import (
    EgoResult,
    EgoStep,
    PipelineContext,
    StageMetrics,
    ToolExecution,
    committed_this_turn,
    executions_of,
    read_succeeded_this_turn,
    write_attempted_this_turn,
)


def _call(tool: str = "read_shelf", *, ok: bool = True, wrote: bool = False, result: str = "2 jars",
          error: "str | None" = None, mutating: "bool | None" = None, **arguments) -> ToolExecution:
    return ToolExecution(tool=tool, arguments=arguments or {"aisle": "north"}, result=result, ok=ok,
                         error=error, side_effect=wrote, tool_mutating=mutating)


def _trace(*calls: ToolExecution) -> EgoResult:
    return EgoResult(steps=[EgoStep(index=0, path="native", tool_calls=list(calls))],
                     metrics=StageMetrics(stage="ego", elapsed_ms=1.0, tokens_in=0, tokens_out=0,
                                          model="stub"))


def _turn(*, consult=None, turn=(), survivor=None) -> PipelineContext:
    ctx = PipelineContext(user_input="how many jars are left?")
    if consult is not None:
        ctx.consult_result = _trace(*consult)
    ctx.turn_executions = list(turn)
    if survivor is not None:
        ctx.ego_result = _trace(*survivor)
    return ctx


# ── the sources, and their order ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("where", ["consult", "turn", "survivor"])
def test_each_source_alone_reaches_the_list(where):
    """One source at a time: a call present in two of them proves neither."""
    only = _call("weigh_crate")
    assert executions_of(_turn(**{where: [only]})) == [only]


def test_the_order_is_the_order_of_time():
    consult, first, last = _call("ask_grower"), _call("read_shelf"), _call("order_jars")
    ctx = _turn(consult=[consult], turn=[first], survivor=[first, last])
    assert [c.tool for c in executions_of(ctx)] == ["ask_grower", "read_shelf", "order_jars"]


def test_a_turn_that_executed_nothing_is_an_empty_list():
    assert executions_of(_turn()) == []
    assert executions_of(object()) == []


@pytest.mark.parametrize("broken", ["consult_result", "turn_executions", "ego_result"])
def test_a_source_that_raises_says_nothing_and_the_others_still_speak(broken):
    parts = {"consult_result": SimpleNamespace(tools_executed=[_call("ask_grower")]),
             "turn_executions": [_call("read_shelf")],
             "ego_result": SimpleNamespace(tools_executed=[_call("order_jars")])}

    def _raise(_self):
        raise RuntimeError("no carrier")

    carrier = type("Carrier", (), {
        name: property(_raise) if name == broken else value for name, value in parts.items()})
    said = {"consult_result": "ask_grower", "turn_executions": "read_shelf",
            "ego_result": "order_jars"}
    assert [c.tool for c in executions_of(carrier())] == [
        tool for name, tool in said.items() if name != broken]


def test_the_first_source_may_be_the_one_that_raises():
    class _Carrier:
        ego_result = SimpleNamespace(tools_executed=[_call("order_jars")])

        @property
        def turn_executions(self):
            raise RuntimeError("no carrier")

    assert [c.tool for c in executions_of(_Carrier())] == ["order_jars"]


# ── one call, one record ────────────────────────────────────────────────────────────────────

def test_the_copy_in_the_surviving_attempt_is_the_same_call():
    call = _call()
    twin = call.model_copy(deep=True)
    assert twin is not call
    assert executions_of(_turn(turn=[call], survivor=[twin])) == [call]


def test_the_order_of_the_argument_keys_does_not_make_two_calls():
    one = _call(aisle="north", jar="plum")
    other = _call(jar="plum", aisle="north")
    assert len(executions_of(_turn(turn=[one], survivor=[other]))) == 1


@pytest.mark.parametrize("first,second", [
    (_call(aisle="north"), _call(aisle="south")),
    (_call(count=1), _call(count=True)),
    (_call("read_shelf"), _call("read_cellar")),
    (_call(ok=False, error="closed", result=""), _call(result="")),
    (_call(ok=False, error="closed", result=""), _call(ok=False, error="late", result="")),
    (_call(result=""), _call(result="", wrote=True)),
    (_call(result=""), _call(result="", mutating=False)),
    (_call(result="jar " * 60 + "2 left"), _call(result="jar " * 60 + "0 left")),
], ids=["arguments", "one_is_not_true", "tool", "failed_then_worked", "error", "side_effect",
        "mutating", "the_end_of_a_long_result"])
def test_two_calls_that_differ_in_any_fact_are_two_records(first, second):
    assert executions_of(_turn(turn=[first, second])) == [first, second]


def test_the_list_never_loses_the_success_a_failure_came_before():
    """The shape the exemptions depend on: a write refused, tried again and accepted, with the
    same arguments and no text either time."""
    ctx = _turn(turn=[_call("order_jars", ok=False, error="busy", result="", mutating=True),
                      _call("order_jars", wrote=True, result="", mutating=True)])
    assert committed_this_turn(ctx) is True
    assert any(c.ok and c.side_effect for c in executions_of(ctx))
    assert not any(c.ok and c.side_effect for c in executions_of(ctx, exact=False))


# ── the loose comparison, by name only ──────────────────────────────────────────────────────

def test_exact_false_merges_on_the_tool_the_arguments_and_the_head_of_the_result():
    head = "j" * 120
    calls = [_call(result=head + "a"), _call(result=head + "b"), _call(result=head[:-1] + "k"),
             _call(result=head + "a", ok=False), _call(aisle="south", result=head + "a")]
    assert executions_of(_turn(turn=calls), exact=False) == [calls[0], calls[2], calls[4]]
    assert executions_of(_turn(turn=calls)) == calls


@pytest.mark.parametrize("value", [None, 0, "", "false", True, 1], ids=repr)
def test_only_the_literal_false_selects_the_loose_comparison(value):
    calls = [_call(ok=False, result=""), _call(result="")]
    assert executions_of(_turn(turn=calls), exact=value) == calls


# ── a record nobody can compare is kept ─────────────────────────────────────────────────────

class _Unreadable:
    tool = "read_shelf"

    @property
    def result(self):
        raise RuntimeError("no result")


@pytest.mark.parametrize("exact", [True, False])
def test_a_record_that_cannot_be_read_is_kept_and_merges_only_with_itself(exact):
    one, other = _Unreadable(), _Unreadable()
    carrier = SimpleNamespace(turn_executions=[one, other],
                              ego_result=SimpleNamespace(tools_executed=[one]))
    assert executions_of(carrier, exact=exact) == [one, other]


def test_arguments_whose_keys_do_not_sort_are_never_merged_away():
    one = SimpleNamespace(tool="read_shelf", arguments={1: "a", "b": 2}, result="")
    other = SimpleNamespace(tool="read_shelf", arguments={1: "z", "b": 9}, result="")
    carrier = SimpleNamespace(turn_executions=[one, other])
    assert executions_of(carrier) == [one, other]
    assert executions_of(carrier, exact=False) == [one]


@pytest.mark.parametrize("exact", [True, False])
def test_arguments_that_are_not_a_mapping_are_compared_as_they_are(exact):
    same = [SimpleNamespace(tool="read_shelf", arguments="north", result="") for _ in range(2)]
    other = SimpleNamespace(tool="read_shelf", arguments="south", result="")
    carrier = SimpleNamespace(turn_executions=[*same, other])
    assert executions_of(carrier, exact=exact) == [same[0], other]


def test_a_missing_field_is_not_a_field_that_says_none():
    said = SimpleNamespace(tool="read_shelf", arguments={}, result="", ok=None)
    silent = SimpleNamespace(tool="read_shelf", arguments={}, result="")
    assert executions_of(SimpleNamespace(turn_executions=[said, silent])) == [said, silent]


# ── one walk: the list and the predicates agree ─────────────────────────────────────────────

def test_the_list_and_the_predicates_agree_about_every_turn():
    """Over generated turns with few distinct values, so that near-identical records are common.
    Any fact a predicate can see in the sources must be visible in the list."""
    rng = random.Random(20)

    def _some():
        return [ToolExecution(tool=rng.choice(["read_shelf", "order_jars"]),
                              arguments={"aisle": rng.choice(["north", "south"])},
                              result=rng.choice(["", "2 jars"]), ok=rng.random() < 0.5,
                              side_effect=rng.random() < 0.3,
                              tool_mutating=rng.choice([None, True, False]))
                for _ in range(rng.randint(0, 3))]

    answers = set()
    for _ in range(1500):
        ctx = _turn(consult=_some() if rng.random() < 0.5 else None, turn=_some(),
                    survivor=_some() if rng.random() < 0.5 else None)
        listed = SimpleNamespace(turn_executions=executions_of(ctx))
        for predicate in (committed_this_turn, write_attempted_this_turn,
                          read_succeeded_this_turn):
            assert predicate(ctx) is predicate(listed), (predicate.__name__, ctx.turn_executions)
            answers.add((predicate.__name__, predicate(ctx)))
    assert len(answers) == 6, f"a predicate answered one way only: {sorted(answers)}"


def test_one_function_reads_the_turns_own_two_records():
    """A second function of the module that named both lists would be a second walk, free to
    drift from this one."""
    tree = ast.parse(inspect.getsource(core))
    readers = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            asked = {c.args[1].value for c in ast.walk(node)
                     if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "getattr"
                     and len(c.args) > 1 and isinstance(c.args[1], ast.Constant)}
            if {"turn_executions", "tools_executed"} <= asked:
                readers.add(node.name)
    assert readers == {"_own_sources"}
    for walker in (core._any_execution, core.executions_of):
        called = {c.func.id for c in ast.walk(ast.parse(inspect.getsource(walker)))
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert {"_own_sources", "_consult_source"} <= called, walker.__name__
