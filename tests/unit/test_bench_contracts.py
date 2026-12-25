"""The seam of the contract suites: what a suite is, how it is found, and its red twin.

Every suite of `cognobench/contracts/` is walked here as soon as its file exists. The first tests
use an example suite written into a temporary folder, so the seam is proven with no real suite
in the tree, and the example is what a real one looks like.
"""

import asyncio
import dataclasses
import importlib
import json
import sys

import pytest

from cogno_anima.errors import StageParseError
from cogno_anima.stages.ego import EgoStage
from cogno_anima.types import ToolResult
from cognobench import contracts, runner, suites
from cognobench.contracts import Contract, Twins, _fixtures as fx
from cognobench.harness import build_stub
from cognobench.runner import run_bench

EXAMPLE = '''"""An example suite, written the way a real one is."""
from dataclasses import dataclass

from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.types import ToolResult
from cognobench.contracts import Contract, Twins
from cognobench.contracts import _fixtures as fx
from cognobench.types import CheckResult, DimensionResult

TOOLS = [fx.tool("list_classes", "Lists the classes of one day.", date="string")]


@dataclass(frozen=True)
class Case:
    id: str
    lang: str
    kind: str
    user: str


CASES = (
    Case("ego_reads_first", "en", "ego", "What classes are there on 4 March?"),
    Case("judge_rejects_an_invention", "pt", "judge", "Que aulas tem na quinta?"),
    Case("limits_have_a_name", "en", "none", ""),
)


class Desk:
    def __init__(self):
        self.ran = []

    def tools_schema(self):
        return TOOLS

    async def execute(self, name, arguments):
        self.ran.append(name)
        return ToolResult(output="Pottery: Thursday, 19:00, room 2.")


async def run(cases, slots, embedder, *, calibrate):
    dim = DimensionResult(name="example_contracts")

    def check(case, field, expected, actual):
        dim.checks.append(CheckResult(case.id, field, str(expected), str(actual),
                                      expected == actual))

    for case in cases:
        ctx = fx.bench_ctx(case.user, case.lang)
        if case.kind == "ego":
            desk = Desk()
            ctx = await EgoStage().process(ctx, slots["ego"], desk, system_prompt=fx.EXECUTOR)
            check(case, "offered_deterministic", ["list_classes"], ctx.ego_result.tools_offered)
            check(case, "read_first_llm", ["list_classes"], desk.ran)
        elif case.kind == "judge":
            fx.with_trace(ctx, [fx.read("list_classes", "Aula de argila: quinta, 19h.",
                                        date="2027-03-04")], draft="Tem aula de pintura às 8h.")
            verdict = await SuperegoStage().evaluate(ctx, slots["judge"],
                                                     limits_prompt=fx.LIMITS)
            check(case, "asked_deterministic", False, verdict.blocked)
            check(case, "verdict_llm", False, verdict.approved and verdict.verdict_read)
        else:
            check(case, "named_unit", True, "Example Studio" in fx.LIMITS)
    return dim


def twins(case):
    if case.kind == "none":
        return None
    if case.kind == "ego":
        return Twins(
            right={"ego": ({"tool": "list_classes", "args": {"date": "2027-03-04"}},
                           "Pottery, Thursday at 19:00.")},
            wrong={"ego": ("There are no classes that day.",)})
    return Twins(
        right={"judge": ('{"approved": false, "critique": "the read says 19h"}',)},
        wrong={"judge": ('{"approved": true, "critique": ""}',)})


CONTRACT = Contract("example_contracts", "example-contracts-v1", ("ego", "judge"), CASES, run,
                    twins)
'''


def _forget(name: str) -> None:
    sys.modules.pop(f"{contracts.__name__}.{name}", None)
    contracts.__dict__.pop(name, None)
    importlib.invalidate_caches()


@pytest.fixture
def drop_in(tmp_path, monkeypatch):
    """Point the package at a temporary folder and put a suite's source in it.

    ONLY that folder: these tests re-record pins, and one that could reach the real suites
    would write the new pin of a changed one and hide the change from the test that looks."""
    monkeypatch.setattr(contracts, "__path__", [str(tmp_path)])
    monkeypatch.setattr(suites, "_PIN_FILE", tmp_path / "suite_hashes.json")
    added = []

    def add(name: str, source: str = EXAMPLE) -> None:
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        added.append(name)
        importlib.invalidate_caches()

    yield add
    for name in added:
        _forget(name)


# ── every suite of the package ───────────────────────────────────────────────

def _run_case(contract: Contract, case, replies: dict, *, native: bool, calibrate: bool = False):
    slots = {slot: fx.Scripted(*replies.get(slot, ()), native=native) for slot in contract.slots}
    dim = asyncio.run(contract.run((case,), slots, build_stub()[1], calibrate=calibrate))
    return dim, slots


#: What no model decides: a unit test of the library, and what holds over any model's run.
_LIBRARY = ("_unit", "_deterministic")


def _of(dim, suffix) -> list:
    return [(c.key, c.actual, c.correct) for c in dim.checks if c.field.endswith(suffix)]


def _red(dim, suffix) -> list:
    return [(c.field, c.expected, c.actual) for c in dim.checks
            if c.field.endswith(suffix) and not c.correct]


def _hold_to_the_twins(contract: Contract) -> None:
    for case in contract.cases:
        twins = contract.twins(case)
        for native in (True, False):
            where = f"{contract.dimension}/{case.id} ({'native' if native else 'text'} path)"
            right = twins.right if twins else {}
            dim, slots = _run_case(contract, case, right, native=native)
            assert dim.name == contract.dimension, where
            assert dim.valid and not dim.errors, f"{where}: {dim.invalid_reason} {dim.errors}"
            assert dim.checks, f"{where}: a case with no check"
            odd = [c.field for c in dim.checks
                   if not c.field.endswith(("_unit", "_deterministic", "_llm"))]
            assert not odd, f"{where}: a check's name says who decides it: {odd}"
            asked_too_often = [slot for slot, s in slots.items() if s.unscripted]
            assert not asked_too_often, f"{where}: more calls than replies: {asked_too_often}"
            assert not _red(dim, ""), f"{where}: the right twin is red: {_red(dim, '')}"
            units = _of(dim, "_unit")
            if twins is None:
                assert not any(s.calls for s in slots.values()), f"{where}: it called a model"
                assert not [c for c in dim.checks if c.field.endswith("_llm")], (
                    f"{where}: a check on a model nobody asked")
                continue
            for calibrate in (False, True):
                dim, slots = _run_case(contract, case, twins.wrong, native=native,
                                       calibrate=calibrate)
                assert not any(s.unscripted for s in slots.values()), f"{where}: wrong twin"
                assert not _red(dim, _LIBRARY), (
                    f"{where}: a wrong ANSWER turned a check on the library red: "
                    f"{_red(dim, _LIBRARY)}")
                assert _of(dim, "_unit") == units, f"{where}: a unit check read the model"
                assert _red(dim, "_llm"), (
                    f"{where}: the wrong twin scores green (calibrate={calibrate})")


def test_every_suite_in_the_tree_holds_to_its_twins():
    for contract in contracts.discover().values():
        _hold_to_the_twins(contract)


def _stub_run(name: str, **kw):
    return asyncio.run(run_bench(model="stub", embed_model="stub", base_url="", only=[name],
                                 stub=True, limit=None, calibrate=False, **kw)).dimensions[0]


def test_every_suite_in_the_tree_runs_clean_over_the_stub():
    for name in contracts.discover():
        dim = _stub_run(name)
        assert dim.valid and not dim.errors and dim.checks, f"{name}: {dim.invalid_reason}"
        assert not _red(dim, ""), f"{name}: {_red(dim, '')}"


class _NotJson:
    """A model whose every reply is something the stage cannot read."""

    model = "not json"

    def supports_native_tools(self):
        return True

    async def generate(self, system, prompt):
        raise StageParseError("a stage", "{", ValueError("cut short"))

    async def chat_with_tools(self, messages, tools, tool_choice=None):
        raise StageParseError("a stage", "{", ValueError("cut short"))


def test_a_case_that_breaks_fails_every_check_it_planned():
    """The denominator is the suite's, whatever a model writes: a reply no stage could read used to
    turn the fourteen checks of a conversation into one."""
    for contract in contracts.discover().values():
        for case in contract.cases:
            twins = contract.twins(case)
            whole, _ = _run_case(contract, case, twins.right if twins else {}, native=True)
            broken = asyncio.run(contract.run(
                (case,), {slot: _NotJson() for slot in contract.slots}, build_stub()[1],
                calibrate=False))
            where = f"{contract.dimension}/{case.id}"
            assert broken.valid, f"{where}: {broken.invalid_reason}"
            assert {c.key for c in broken.checks} == {c.key for c in whole.checks}, where
            assert len(broken.checks) == len(whole.checks), where
            assert not [c.key for c in broken.checks
                        if c.field.endswith("_llm") and c.correct], where


def test_a_conversation_that_breaks_halfway_keeps_what_it_had_shown():
    contract = contracts.discover()["sessions"]
    session = next(s for s in contract.cases if s.id == "policy_then_tool_en")
    right = contract.twins(session).right
    slots = {slot: fx.Scripted(*right[slot], native=True) for slot in contract.slots}
    slots["noumeno"] = fx.Scripted(right["noumeno"][0], "not json", "not json", "not json")
    dim = asyncio.run(contract.run((session,), slots, build_stub()[1], calibrate=False))
    whole, _ = _run_case(contract, session, right, native=True)
    assert dim.valid and [case for case, _ in dim.errors] == [session.id]
    assert {c.key for c in dim.checks} == {c.key for c in whole.checks}
    first = [c for c in dim.checks if c.case_id.endswith(".t1")]
    assert first and all(c.correct for c in first)
    assert {c.actual for c in dim.checks if not c.correct} == {"not reached: StageParseError"}


# ── the seam itself, with the example ────────────────────────────────────────

def test_a_suite_is_discovered_pinned_and_run_by_being_there(drop_in):
    assert "example_contracts" not in contracts.discover()
    drop_in("example_contracts")

    contract = contracts.discover()["example_contracts"]
    assert "example_contracts" in runner.all_dimensions()
    assert suites.registry()["example_contracts"]["suite_id"] == "example-contracts-v1"

    # Pinned in a file of its own, and nothing about it in the table the core suites share.
    assert "example_contracts" not in suites.recorded()
    suites.update_pins()
    pin = contracts.pin_file("example_contracts")
    assert json.loads(pin.read_text()) == {
        "suite_id": "example-contracts-v1", "cases": 3,
        "suite_hash": suites.canonical_suite_hash(contract.cases)}
    assert "example_contracts" not in json.loads(suites._PIN_FILE.read_text())
    assert {dim: info["suite_hash"] for dim, info in suites.recorded().items()} == {
        dim: info["suite_hash"] for dim, info in suites.registry().items()}

    dim = _stub_run("example_contracts")
    assert dim.name == "example_contracts" and dim.valid and not dim.errors
    # Only what no model decides is scored, and the report says how much was left out.
    assert {c.field for c in dim.checks} == {
        "offered_deterministic", "asked_deterministic", "named_unit"}
    assert all(c.correct for c in dim.checks)
    assert dim.meta["llm_checks_excluded"] == 2


def test_the_example_is_green_with_the_right_twin_and_red_with_the_wrong_one(drop_in):
    drop_in("example_contracts")
    _hold_to_the_twins(contracts.discover()["example_contracts"])


def test_a_twin_that_measures_nothing_is_caught(drop_in):
    """The walk has to be able to fail: give it each defect it exists for."""
    drop_in("example_contracts")
    good = contracts.discover()["example_contracts"]

    def with_twins(twins):
        return dataclasses.replace(good, twins=twins)

    with pytest.raises(AssertionError, match="the wrong twin scores green"):
        _hold_to_the_twins(with_twins(
            lambda c: (t := good.twins(c)) and Twins(right=t.right, wrong=t.right)))
    with pytest.raises(AssertionError, match="the right twin is red"):
        _hold_to_the_twins(with_twins(
            lambda c: (t := good.twins(c)) and Twins(right=t.wrong, wrong=t.wrong)))
    # A judge with no script fails CLOSED, which is the very verdict the case expects.
    with pytest.raises(AssertionError, match="more calls than replies"):
        _hold_to_the_twins(with_twins(
            lambda c: Twins(right={}, wrong={}) if c.kind == "judge" else good.twins(c)))


def test_a_check_named_llm_does_not_turn_green_by_calibrating(drop_in):
    drop_in("example_contracts")
    good = contracts.discover()["example_contracts"]

    async def lenient(cases, slots, embedder, *, calibrate):
        dim = await good.run(cases, slots, embedder, calibrate=calibrate)
        if calibrate:
            dim.checks = [dataclasses.replace(c, correct=True) for c in dim.checks]
        return dim

    with pytest.raises(AssertionError, match=r"scores green \(calibrate=True\)"):
        _hold_to_the_twins(dataclasses.replace(good, run=lenient))


def test_a_changed_suite_does_not_pass_its_pin(drop_in, tmp_path, monkeypatch):
    drop_in("example_contracts")
    suites.update_pins()
    pinned = suites.recorded()["example_contracts"]
    _forget("example_contracts")
    drop_in("example_contracts", EXAMPLE.replace("on 4 March?", "on 11 March?"))
    live = suites.registry()["example_contracts"]
    assert live["suite_hash"] != pinned["suite_hash"]
    # …and once its number is public, recording the change needs a new id.
    monkeypatch.setattr(suites, "_published_ids", lambda: {"example-contracts-v1"})
    with pytest.raises(SystemExit, match="refusing to re-record"):
        suites.update_pins()


@pytest.mark.parametrize("name,source,why", [
    ("misnamed", EXAMPLE, "declares dimension 'example_contracts'"),
    ("example_contracts", EXAMPLE.replace('("ego", "judge")', '("ego", "jury")'),
     r"unknown slots \['jury'\]"),
    ("example_contracts", EXAMPLE.replace('"judge_rejects_an_invention"', '"ego_reads_first"'),
     "distinct ids"),
])
def test_a_suite_that_breaks_a_rule_is_named_not_skipped(drop_in, name, source, why):
    drop_in(name, source)
    with pytest.raises(ValueError, match=why):
        contracts.discover()


def test_helpers_and_modules_with_no_contract_are_not_suites(drop_in):
    drop_in("_helper", EXAMPLE)
    drop_in("notes", "TEXT = 'nothing to run'\n")
    assert contracts.discover() == {}


def test_a_suite_cannot_take_the_name_of_a_core_dimension(drop_in):
    drop_in("safety", EXAMPLE.replace('"example_contracts"', '"safety"'))
    with pytest.raises(ValueError, match="named like a core dimension"):
        runner.all_dimensions()


def test_a_swallowed_transport_failure_invalidates_the_suite(drop_in, monkeypatch):
    """The judge fails CLOSED, so a dead backend answers "rejected" — the right verdict of the
    example's judge case. The number would be a green nobody earned."""
    drop_in("example_contracts")
    stub, embedder = build_stub()

    class DeadJudge(type(stub)):
        async def generate(self, system, prompt):
            if "judge" in system.lower() or "audit" in system.lower():
                raise ConnectionError("down")
            return await super().generate(system, prompt)

    monkeypatch.setattr(runner, "build_stub", lambda: (DeadJudge(), embedder))
    dim = _stub_run("example_contracts")
    assert not dim.valid and "ConnectionError" in dim.invalid_reason


def test_a_case_that_crashes_invalidates_its_suite_and_not_the_run(drop_in):
    """A suite is not obliged to guard its cases: an exception of its own used to end the run."""
    drop_in("example_contracts", EXAMPLE.replace("ctx = fx.bench_ctx(case.user, case.lang)",
                                                 "ctx = {}[case.user]"))
    report = asyncio.run(run_bench(
        model="stub", embed_model="stub", base_url="", only=["drift", "example_contracts"],
        stub=True, limit=None, calibrate=False))
    drift, crashed = report.dimensions
    assert drift.valid and drift.checks
    assert (crashed.name, crashed.invalid_reason) == ("example_contracts", "crashed: KeyError")
    assert report.total == drift.total


# ── the fixtures are the shapes the real executor leaves ─────────────────────

class _Desk:
    """`cancel_class` is held by name; `send_reminder` runs, commits nothing and asks."""

    def tools_schema(self):
        return [fx.tool("list_classes", "Lists classes.", date="string"),
                fx.tool("cancel_class", "Cancels a class.", id="string"),
                fx.tool("send_reminder", "Sends a reminder.", to="string")]

    def is_mutating(self, name):
        return name != "list_classes"

    def requires_confirmation(self, name):
        return name == "cancel_class"

    async def execute(self, name, arguments):
        if name == "send_reminder":
            return ToolResult(output="Reminder for Tadeu. Send it?", needs_confirmation=True)
        if arguments.get("date") == "never":
            return ToolResult(output="", ok=False, error="no such day")
        return ToolResult(output="Pottery, 19:00.")


def _executed(*replies, native: bool):
    ctx = fx.bench_ctx("Cancel it, please.", "en", intent="ACTION_REQUEST")
    backend = fx.Scripted(*replies, native=native)
    asyncio.run(EgoStage().process(ctx, backend, _Desk(), system_prompt=fx.EXECUTOR))
    assert not backend.unscripted
    return ctx.ego_result


@pytest.mark.parametrize("native", [True, False])
def test_the_hand_made_trace_is_the_one_the_executor_writes(native):
    result = _executed(
        [{"tool": "list_classes", "args": {"date": "2027-03-04"}},
         {"tool": "list_classes", "args": {"date": "never"}}],
        [{"tool": "cancel_class", "args": {"id": "appt-7c1f"}},
         {"tool": "send_reminder", "args": {"to": "Tadeu"}}], native=native)
    by_hand = fx.with_trace(
        fx.bench_ctx("Cancel it, please.", "en"),
        [fx.read("list_classes", "Pottery, 19:00.", date="2027-03-04"),
         fx.read("list_classes", "", ok=False, error="no such day", date="never")],
        held=[fx.held("cancel_class", id="appt-7c1f"),
              fx.held("send_reminder", proposal="Reminder for Tadeu. Send it?", to="Tadeu")])
    assert by_hand.ego_result.tools_executed == result.tools_executed
    assert by_hand.ego_result.pending_confirmation == result.pending_confirmation
    assert by_hand.turn_executions == result.tools_executed
    assert not by_hand.ego_result.has_side_effects


@pytest.mark.parametrize("native", [True, False])
def test_the_draft_is_the_text_of_the_last_step(native):
    result = _executed({"tool": "list_classes", "args": {"date": "2027-03-04"}},
                       "Pottery, 19:00.", native=native)
    by_hand = fx.with_trace(
        fx.bench_ctx("x", "en"), [fx.read("list_classes", "Pottery, 19:00.", date="2027-03-04")],
        draft="Pottery, 19:00.")
    assert by_hand.ego_result.draft == result.draft == "Pottery, 19:00."
    assert len(by_hand.ego_result.steps) == len(result.steps) == 2


def test_a_turn_carries_what_perception_would_have_left():
    ctx = fx.bench_ctx("Olá", "pt", intent="SOCIAL", sentiment="POSITIVE",
                       constraints=("not in the morning",), meta={"persona": "x"})
    assert (ctx.user_input, ctx.force_language, ctx.noumeno.language) == ("Olá", "pt", "pt")
    assert (ctx.intent.intent_class, ctx.intent.sentiment) == ("SOCIAL", "POSITIVE")
    assert ctx.intent.constraints == ["not in the morning"]
    assert ctx.metadata == {"persona": "x"}


def test_a_tool_schema_takes_a_type_name_or_a_whole_property():
    schema = fx.tool("book", "Books.", date="string", kind={"type": "string", "enum": ["a"]})
    assert schema["function"]["parameters"] == {
        "type": "object", "required": ["date", "kind"],
        "properties": {"date": {"type": "string"}, "kind": {"type": "string", "enum": ["a"]}}}
