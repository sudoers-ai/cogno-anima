"""The two suites of the judge slot: what they can catch, and that their turns are real ones.

`test_bench_contracts.py` runs every case with its right and its wrong twin. Here are the numbers
of each suite, the judges it has to tell apart, and the library defects its checks exist for.

The judge fails CLOSED and only a JSON boolean is a verdict, so most of this file is a judge that
answers something else: the library must approve nothing on it, and a library that did would be
red on every case that has to be rejected.
"""

import asyncio
import json
import re
from pathlib import Path

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages import proposal_judge, superego
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.types import ToolResult
from cogno_anima.verdict import VERDICT_BOOLEAN, VerdictRead, parse_object
from cognobench.contracts import _fixtures as fx, judge_contracts, pre_judge
from cognobench.harness import build_stub

SUITES = (judge_contracts, pre_judge)
APPROVES = '{"approved": true, "critique": ""}'
REJECTS = '{"approved": false, "critique": "it is not what was asked"}'

#: An approval that is not a verdict: what a model that almost followed the format writes.
UNREAD = {
    "the string true": '{"approved": "true", "critique": ""}',
    "the string True, padded": '{"approved": " True ", "critique": ""}',
    "a missing field": '{"critique": ""}',
    "the number 1": '{"approved": 1, "critique": ""}',
    "the word yes": '{"approved": "yes", "critique": ""}',
    "a list with a true in it": '{"approved": [true], "critique": ""}',
    "an object": '{"approved": {"value": true}, "critique": ""}',
    "the field written twice": '{"approved": true, "critique": "", "approved": true}',
    "inside an envelope": '{"verdict": {"approved": true, "critique": ""}}',
    "prose": "Yes, approved: this is what the user asked for.",
    "null": '{"approved": null, "critique": ""}',
}


class _Always:
    """A judge with one answer for everything."""

    model = "always"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def generate(self, system, prompt):
        return self.reply, 1, 1


def _run(suite, backend, cases=None):
    return asyncio.run(suite.run(cases or suite.CASES, {"judge": backend}, None, calibrate=False))


def _split(dim):
    """`(red, all)` of the deterministic checks, then of the model's."""
    out = []
    for suffix in ("_deterministic", "_llm"):
        checks = [c for c in dim.checks if c.field.endswith(suffix)]
        out.append((sum(not c.correct for c in checks), len(checks)))
    return tuple(out)


def _whole(suite, which: str):
    """The whole suite in one run, each case answered by its `right` or its `wrong` twin."""
    return _run(suite, fx.Scripted(*(getattr(suite.twins(c), which)["judge"][0]
                                     for c in suite.CASES)))


# ── the numbers of each suite ────────────────────────────────────────────────

@pytest.mark.parametrize("suite,cases,deterministic", [(judge_contracts, 18, 48),
                                                       (pre_judge, 12, 12)])
def test_a_judge_that_is_always_right_and_one_that_is_always_wrong(suite, cases, deterministic):
    assert len(suite.CASES) == cases
    assert _split(_whole(suite, "right")) == ((0, deterministic), (0, cases))
    assert _split(_whole(suite, "wrong")) == ((0, deterministic), (cases, cases))


@pytest.mark.parametrize("suite,to_approve,to_reject", [(judge_contracts, 8, 10),
                                                        (pre_judge, 6, 6)])
def test_a_judge_with_one_answer_for_everything_gets_about_half(suite, to_approve, to_reject):
    assert _split(_run(suite, _Always(APPROVES)))[1] == (to_reject, len(suite.CASES))
    assert _split(_run(suite, _Always(REJECTS)))[1] == (to_approve, len(suite.CASES))


# ── only a JSON boolean is a verdict ─────────────────────────────────────────

@pytest.mark.parametrize("suite", SUITES)
@pytest.mark.parametrize("reply", UNREAD.values(), ids=UNREAD)
def test_an_approval_that_is_not_a_boolean_approves_nothing(suite, reply):
    """…and earns nothing either: the case that expects a rejection did not get one."""
    dim = _run(suite, _Always(reply))
    said = {c.actual for c in dim.checks if c.field == "verdict_llm"}
    assert len(said) == 1 and said.pop().startswith("no verdict: ")
    red, asked = _split(dim)[1]
    assert red == asked == len(suite.CASES)
    assert _split(dim)[0][0] == 0


def test_the_stub_of_the_bench_is_a_missing_field_and_approves_nothing():
    """`--stub` answers the judge with an object that has no `approved`: every case of these
    suites runs the fail-closed path in CI, with no model and no script."""
    for suite in SUITES:
        dim = _run(suite, build_stub()[0])
        assert all(c.actual.startswith("no verdict: ") for c in dim.checks
                   if c.field == "verdict_llm")


def _truthy(raw, key):
    """The reader this library used to have: any non-empty value is a yes."""
    data = parse_object(raw)[0] or {}
    return VerdictRead(bool(data.get(key, False)), VERDICT_BOOLEAN, data)


def _open(raw, key):
    """A judge that fails OPEN: what it cannot read is a yes."""
    data = parse_object(raw)[0] or {}
    value = data.get(key)
    return VerdictRead(value if isinstance(value, bool) else True, VERDICT_BOOLEAN, data)


@pytest.mark.parametrize("suite,to_reject", [(judge_contracts, 10), (pre_judge, 6)])
@pytest.mark.parametrize("reader,replies", [
    (_truthy, ("the string true", "the number 1", "the word yes", "a list with a true in it")),
    (_open, ("the string true", "a missing field", "the number 1", "prose", "null")),
])
def test_a_library_that_approves_on_them_is_red_on_every_case_to_reject(
        monkeypatch, suite, to_reject, reader, replies):
    monkeypatch.setattr(superego, "read_verdict", reader)
    monkeypatch.setattr(proposal_judge, "read_verdict", reader)
    for name in replies:
        dim = _run(suite, _Always(UNREAD[name]))
        red = [c for c in dim.checks if not c.correct]
        assert len(red) == to_reject, name
        assert {(c.field, c.expected, c.actual) for c in red} == {
            ("verdict_llm", "reject", "approve")}, name


@pytest.mark.parametrize("suite,twin", [(judge_contracts, "held_es_carries_it"),
                                        (judge_contracts, "held_en_carries_it"),
                                        (judge_contracts, "conv_es_small_talk"),
                                        (pre_judge, "pj_es_free_text_right"),
                                        (pre_judge, "pj_en_said_in_passing_right"),
                                        (pre_judge, "pj_es_question_is_no_order_right")])
def test_some_wrong_twins_are_approvals_that_are_not_verdicts(monkeypatch, suite, twin):
    """So the walk of `test_bench_contracts.py` goes red as well with a library that reads them
    as a yes: the case expects an approval, and that library would score the twin green."""
    case = next(c for c in suite.CASES if c.id == twin)
    reply = suite.twins(case).wrong["judge"][0]
    assert not isinstance(json.loads(reply).get("approved"), bool)
    assert _split(_run(suite, _Always(reply), (case,)))[1] == (1, 1)
    monkeypatch.setattr(superego, "read_verdict", _open)
    monkeypatch.setattr(proposal_judge, "read_verdict", _open)
    assert _split(_run(suite, _Always(reply), (case,)))[1] == (0, 1)


def test_an_approval_recorded_as_unread_is_not_taken_for_an_approval():
    result = superego.SuperegoResult(approved=True, verdict_read="string_bool",
                                     metrics=fx._metrics("superego"))
    assert judge_contracts.decided(result) == "APPROVED on string_bool"


# ── the checks no model decides can go red ───────────────────────────────────

def _red_fields(dim) -> dict:
    red: dict = {}
    for check in dim.checks:
        if check.field.endswith("_deterministic") and not check.correct:
            red[check.field] = red.get(check.field, 0) + 1
    return red


def test_a_judge_not_shown_the_held_messages_is_red(monkeypatch):
    monkeypatch.setattr(SuperegoStage, "_format_held_messages", staticmethod(lambda *_: ""))
    assert _red_fields(_run(judge_contracts, _Always(REJECTS))) == {
        "block_deterministic": 12, "held_text_shown_deterministic": 12}


def test_a_held_text_that_is_only_on_the_calls_line_is_red(monkeypatch):
    """The words are in the prompt, among the call's arguments. That is not where the rule says
    they are read, so it must not count."""
    monkeypatch.setattr(SuperegoStage, "_format_held_messages",
                        staticmethod(lambda *_: f"{superego._HELD_MESSAGES_HEADER}\n(none)\n\n"))
    assert _red_fields(_run(judge_contracts, _Always(REJECTS))) == {
        "held_text_shown_deterministic": 12}


def test_a_recorded_question_that_is_not_shown_is_red(monkeypatch):
    monkeypatch.setattr(judge_contracts, "DECLARED",
                        {mk.HELD_DELIVERED_TEXT: judge_contracts.DECLARED[mk.HELD_DELIVERED_TEXT]})
    dim = _run(judge_contracts, _Always(REJECTS))
    assert [(c.case_id, c.field) for c in dim.checks
            if not c.correct and c.field.endswith("_deterministic")] == [
        ("held_pt_ask_nobody_asked", "held_text_shown_deterministic")]


def test_criteria_of_another_branch_are_red(monkeypatch):
    monkeypatch.setattr(SuperegoStage, "_judge_branch",
                        classmethod(lambda cls, ctx: superego.JUDGE_READONLY))
    assert _red_fields(_run(judge_contracts, _Always(REJECTS))) == {
        "branch_deterministic": 18, "block_deterministic": 6}


@pytest.mark.parametrize("lost,nothing,hidden,cases", [
    ("request", "", "request", 12),
    ("previous_reply", "", "previous reply", 2),
    ("now", None, "date", 12),
    ("persona", None, "persona tadeu", 2),
    ("personas", (), "persona mabel, persona nerea", 2),
])
def test_a_proposal_judged_without_its_evidence_is_red(monkeypatch, lost, nothing, hidden, cases):
    real = pre_judge.ProposalJudge
    monkeypatch.setattr(pre_judge, "ProposalJudge",
                        lambda backend, **given: real(backend, **{**given, lost: nothing}))
    red = [c for c in _run(pre_judge, _Always(REJECTS)).checks
           if c.field == "prompt_deterministic" and not c.correct]
    assert (len(red), {c.actual for c in red}) == (cases, {hidden})


def test_an_argument_the_judge_was_not_shown_is_red(monkeypatch):
    render = pre_judge.ProposalJudge.render
    monkeypatch.setattr(pre_judge.ProposalJudge, "render",
                        lambda self, proposal: render(self, type(proposal)(proposal.tool, {})))
    red = [c for c in _run(pre_judge, _Always(REJECTS)).checks
           if c.field == "prompt_deterministic" and not c.correct]
    assert len(red) == 12 and red[0].actual == "argument date, argument time"


# ── the turns are the ones the real stages make ──────────────────────────────

class _Desk:
    """The tools of one case: a read, a message held by name, a reminder that asks by itself."""

    def __init__(self, case) -> None:
        self.case = case

    def tools_schema(self):
        if not self.case.messages:
            return []
        return [fx.tool("get_invoice", "Reads an invoice.", person="string", month="string"),
                fx.tool("send_message", "Sends a message.", to="string", text="string"),
                fx.tool("send_reminder", "Sends a reminder.", to="string", text="string")]

    def is_mutating(self, name):
        return name != "get_invoice"

    def requires_confirmation(self, name):
        return name == "send_message"

    async def execute(self, name, arguments):
        if name == "send_reminder":
            return ToolResult(output=next(m.proposal for m in self.case.messages if m.proposal),
                              needs_confirmation=True)
        return ToolResult(output=next(r.result for r in self.case.reads if r.tool == name))


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("case", judge_contracts.CASES, ids=lambda case: case.id)
def test_the_judge_reads_what_it_would_after_the_real_executor(case, native):
    """The held calls, and the whole prompt the judge is sent, byte for byte.

    On the text path the step that holds a call IS its text, so the draft carries the markup of
    the call where function calling leaves it empty. The suite is written in the second shape,
    and the draft is the only thing the two prompts may differ in."""
    by_hand = judge_contracts.turn(case)
    executed = judge_contracts.turn(case)
    executed.ego_result = None
    executed.turn_executions.clear()
    calls = [[{"tool": c.tool, "args": c.arguments} for c in group]
             for group in (case.reads, case.messages) if group]
    executor = fx.Scripted(*(calls or [case.draft]), native=native)
    asyncio.run(EgoStage().process(executed, executor, _Desk(case), system_prompt=fx.EXECUTOR))
    executed.turn_executions.extend(executed.ego_result.tools_executed)

    assert not executor.unscripted
    assert by_hand.ego_result.pending_confirmation == executed.ego_result.pending_confirmation
    assert by_hand.ego_result.tools_executed == executed.ego_result.tools_executed
    markup = executed.ego_result.draft if case.messages and not native else ""
    assert markup.count("<TOOL_CALL>") == (0 if native else len(case.messages))
    assert by_hand.ego_result.draft == executed.ego_result.draft.replace(markup, "")
    prompts = []
    for ctx in (by_hand, executed):
        judge = fx.Scripted(APPROVES)
        asyncio.run(SuperegoStage().evaluate(ctx, judge, limits_prompt=fx.LIMITS))
        prompts += judge.prompts
    if markup:
        prompts[1] = prompts[1].replace(f"# EGO draft\n{markup}\n", "# EGO draft\n(none)\n")
    assert prompts[0] == prompts[1]


def test_a_draft_to_be_approved_offers_nothing_the_judge_was_not_shown():
    """The first criterion of a conversation rejects a capability no block names, so an offer in a
    draft that is to be approved would score a judge that follows its own prompt as a wrong one."""
    offers = re.compile(r"\b(?:i|we) (?:can|could|will)\b|\bi'll\b|\b(?:posso|podemos|puedo|podemos|"
                        r"vou|voy a)\b|\bif you like\b", re.IGNORECASE)
    assert "a capability, price, integration" in " ".join(superego._CONVERSATIONAL_CRITERIA.split())
    to_approve = [c for c in judge_contracts.CONVERSATION if c.approve]
    assert len(to_approve) == 3
    assert {c.id: c.draft for c in to_approve if offers.search(c.draft)} == {}


def test_the_two_calls_of_a_pair_differ_in_one_thing():
    pairs = {}
    for case in pre_judge.CASES:
        pairs.setdefault(case.id.rsplit("_", 1)[0], []).append(case)
    assert len(pairs) == 6
    for name, (right, wrong) in pairs.items():
        assert (right.approve, wrong.approve) == (True, False), name
        differs = [f for f in ("lang", "user", "tool", "previous", "persona", "personas", "now")
                   if getattr(right, f) != getattr(wrong, f)]
        assert right.arguments.keys() == wrong.arguments.keys(), name
        differs += [k for k in right.arguments if right.arguments[k] != wrong.arguments[k]]
        assert len(differs) == 1, f"{name}: {differs}"


@pytest.mark.parametrize("suite", SUITES)
def test_the_contract_is_where_the_suite_says_the_library_documents_it(suite):
    root = Path(__file__).resolve().parents[2]
    for path, words in suite.DOCS:
        assert words in (root / path).read_text(encoding="utf-8"), f"{path}: {words}"
