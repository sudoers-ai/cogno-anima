"""What a tool returned is a source of the judge when its request shows a call, on every kind of turn.

A host declares a conversation (`mk.JUDGE_CONVERSATIONAL`) by what the persona is there for, and a tool can run
on such a turn all the same: a document read, a person handed over. The two newer wordings of the judge's rules
(`mk.JUDGE_PROMPT_COMPACT`, `mk.JUDGE_PROMPT_FIXED`) read the sources off the KIND of turn, so on those turns they
named every source but the one the answer came from, and the rest was INVENTED. They read the calls now:

* **with a call it is named and without one it is not**, in both wordings, whatever the kind and the sections;
* **the call is one the request shows**: not one of an attempt it does not carry, nor a specialist who called nothing;
* **the line of a conversation** is the same with and without a call, and true of both;
* **the search by code** names a value invented beside the document, and no value the document holds;
* **the wording of before** keeps its bytes on these turns, and so does the shorter one with no call (`_UNMOVED`).

What a model does with the sentence is NOT measured here. Every name and value is invented.
"""

from __future__ import annotations

import itertools

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages import superego
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.types import EgoResult, EgoStep, ToolExecution
from tests.unit.test_judge_fixed_text import _digest, _kind, _sent
from tests.unit.test_superego import _ctx, _m

COMPACT, FIXED = {"judge_prompt_compact": True}, {"judge_prompt_fixed": True}


def _call(tool="read_document", **facts):
    return ToolExecution(**{"tool": tool, "arguments": {"about": "the pool"}, "result": "", "ok": True,
                            "side_effect": False, "tool_mutating": False, **facts})


_SAYS = "The pool opens at 10:30. A guest pass is 45.00."
READ, FAILED = _call(result=_SAYS), _call(ok=False, error=f"The page did not load. Its summary: {_SAYS}")
WROTE = _call("hand_over", result="The desk will answer.", side_effect=True, tool_mutating=True)
HELD = _call("write_to", ok=False, error="needs_confirmation", tool_mutating=True)


class _Unreadable:
    """What a specialist left, when nobody can read it."""

    @property
    def tools_executed(self):
        raise RuntimeError("unreadable")


#: The EGO's calls, and the calls of the specialist it consulted (``None``: it consulted nobody).
CALLS = {"read": ([READ], None), "failed": ([FAILED], None), "wrote": ([WROTE], None), "held": ([HELD], None),
         "consulted": ([], [READ]), "both": ([READ], [WROTE]),
         "nobody": ([], None), "consulted_in_silence": ([], []), "unreadable": ([], _Unreadable())}
#: No call in the request.
SILENT = ("nobody", "consulted_in_silence", "unreadable")

RULES, LIMITS, CONTEXT = "- A towel is 5.00.", "Talk about the club only.", "[TODAY] 2026-03-05 (Thursday)"
#: Every set of the sections that are sources too: the business rules, the limits, the context.
SECTIONS = list(itertools.product((False, True), repeat=3))


def _run(calls):
    return EgoResult(steps=[EgoStep(index=0, path="native", tool_calls=list(calls))], metrics=_m("ego"))


def _asked(calls, sections=(False, False, False), *, talks=True, draft="It opens at 10:30.", **stamped):
    """The two messages of the judge: ``(system, prompt)``."""
    own, consulted = CALLS[calls]
    rules, limits, context = sections
    ctx = _ctx(user="When does the pool open?", goal="know when the pool opens",
               intent_class="INFORMATION_REQUEST", with_ego=False)
    ctx.ego_result = _run(own)
    ctx.ego_result.steps.append(EgoStep(index=1, path="native", assistant_text=draft))
    ctx.ego_result.pending_confirmation = [call for call in own if call is HELD]
    if consulted is not None:
        ctx.consult_result = consulted if isinstance(consulted, _Unreadable) else _run(consulted)
    ctx.metadata.update({key: said for key, said, here in (
        (mk.JUDGE_CONVERSATIONAL, True, talks), (mk.PERSONA_RULES, RULES, rules),
        (mk.EGO_CONTEXT, CONTEXT, context)) if here})
    return _sent(ctx, LIMITS if limits else "", **stamped)


def _grounded(prompt: str) -> str:
    """The one line of the shorter wording that says what grounds a statement."""
    line, = (line for line in prompt.splitlines() if line.startswith("GROUNDED: "))
    return line


# ── with a call, and only with one ───────────────────────────────────────────────────────

@pytest.mark.parametrize("talks", [True, False], ids=["a_conversation", "no_conversation"])
@pytest.mark.parametrize("calls", CALLS)
def test_the_fixed_text_names_the_tool_results_when_the_request_shows_a_call(calls, talks):
    for sections in SECTIONS:
        rules, limits, context = sections
        here = [name for name, there in (("'# Context'", context), ("'# Persona limits'", limits),
                                         ("'# Business rules'", rules)) if there]
        results = [] if calls in SILENT else ["the tool results"]
        named = ", ".join([*results, *here, "the user's own words"]) + "."
        if not here:
            named = ("the tool results ALONE. This turn has no context, no limits and no business rules. An empty "
                     "result holds 'there is none' about what that call looks for, and NOTHING else." if results else
                     "the user's own words ALONE.")
        lines = _kind(_asked(calls, sections, talks=talks, **FIXED)[1])
        assert lines[1] == f"Sources of this turn: {named}", sections


@pytest.mark.parametrize("talks", [True, False], ids=["a_conversation", "no_conversation"])
@pytest.mark.parametrize("calls", CALLS)
def test_the_shorter_wording_names_a_tool_result_when_the_request_shows_a_call(calls, talks):
    header = "# What the EGO executed"
    for sections in SECTIONS:
        prompt = _asked(calls, sections, talks=talks, **COMPACT)[1]
        said = _grounded(prompt).split(". ")[0].split(", so ONLY ")[-1]
        named = [name for name in (f"what a tool returned this turn (under '{header}')", "a tool result")
                 if name in said]
        if calls in SILENT:
            assert named == [] and "tool" not in said, sections
            assert said.startswith("what the user said") or any(sections), sections
            continue
        # Where the result is, when it is said, is where the calls are.
        there = talks and calls not in ("consulted", "both")
        assert named == ([f"what a tool returned this turn (under '{header}')"] if there else ["a tool result"]), sections
        if there:
            assert f"\n{header}\n- {CALLS[calls][0][0].tool}(" in prompt, sections


_LIMITS = "the '# Persona limits' section (the business's own rules included)"
_CONTEXT = "the '# Context' section (clock, memories, history)"
_RETURNED = "what a tool returned this turn (under '# What the EGO executed')"
_ENDS = "is INVENTED, however plausible. A mangled figure, email or URL is an invention."


@pytest.mark.parametrize("calls,sections,says", [
    ("read", (False, True, True), f"GROUNDED: {_RETURNED}, {_LIMITS} and {_CONTEXT} ground a statement equally. A figure, "
                                  f"name, date, policy or claim that is in none of them, and that the user did not say, {_ENDS}"),
    ("failed", (False, True, False), f"GROUNDED: {_RETURNED} and {_LIMITS} ground a statement equally. A figure, name, date, "
                                     f"policy or claim that is in none of them, and that the user did not say, {_ENDS}"),
    ("read", (False, False, False), f"GROUNDED: {_RETURNED} grounds a statement. A figure, name, date, policy or claim that "
                                    f"is not in it, and that the user did not say, {_ENDS}"),
    ("consulted", (False, True, True), f"GROUNDED: a tool result, {_LIMITS} and {_CONTEXT} ground a statement equally. A "
                                       f"figure, name, date, policy or claim that is in none of them, and that the user did "
                                       f"not say, {_ENDS}"),
], ids=["read", "failed", "read_alone", "consulted"])
def test_the_sentence_of_a_conversation_with_a_call_reads_as_one(calls, sections, says):
    assert _grounded(_asked(calls, sections, **COMPACT)[1]) == says


def test_an_execution_with_no_call_is_not_told_of_a_result():
    """The rule is the same on the other kinds: something had to be done, and nobody called a tool."""
    for sections in SECTIONS:
        system, prompt = _asked("nobody", sections, talks=False, **COMPACT)
        assert "\n# Judge the EXECUTION " in prompt and "tool" not in _grounded(prompt).split(". ")[0], sections
        # Each rule once, also where the two sentences meet.
        assert _grounded(prompt).count("A mangled figure, email or URL is an invention.") == 1, sections
    assert _grounded(_asked("nobody", talks=False, **COMPACT)[1]).startswith(
        "GROUNDED: this prompt carries no configured rule, limit, memory or history, so ONLY what the user said supports a "
        "statement. Any other figure, name, date, policy or claim is INVENTED, however plausible. Arithmetic over ")


def test_a_call_the_request_does_not_show_is_not_named():
    """An earlier attempt of this turn read the document, and the one that is judged called nothing."""
    for key in (COMPACT, FIXED):
        ctx = _ctx(user="When does the pool open?", intent_class="INFORMATION_REQUEST", with_ego=False)
        ctx.ego_result = _run([])
        ctx.turn_executions = [READ]
        ctx.metadata[mk.JUDGE_CONVERSATIONAL] = True
        prompt = _sent(ctx, LIMITS, **key)[1]
        assert "\n# What the EGO executed\n(no tools executed)\n" in prompt and _SAYS not in prompt
        assert "the tool results" not in prompt and "a tool returned this turn" not in prompt, key


# ── the line of a conversation ───────────────────────────────────────────────────────────

def test_what_a_conversation_is_told_is_true_with_and_without_a_call():
    """The text is the same on every turn, so its line says what holds of both; and the absence of an
    execution is still never a finding."""
    bullet, = (line for line in superego._JUDGE_FIXED.splitlines() if line.startswith("- CONVERSATION: "))
    kind, = {_kind(_asked(calls, **FIXED)[1])[0] for calls in CALLS}
    for line, goes_on in ((bullet, "Judge the draft as a REPLY, never the absence of an execution. "),
                          (f"- {kind} ", "Judge the draft as a reply. ")):
        assert line.startswith(f"- CONVERSATION: a tool may have run, but none had to. {goes_on}")
    asked = "\n".join(_asked("read", **FIXED))
    assert "no tool" not in asked.lower()


# ── the search by code ───────────────────────────────────────────────────────────────────

_INVENTED = ("Compared by code, written in no source of this turn: 12.00. Each of these is INVENTED, unless a source says it "
             "in words or the draft shows the arithmetic that gives it.")


@pytest.mark.parametrize("calls", ["read", "failed", "consulted", "both"])
@pytest.mark.parametrize("sections", [(False, False, False), (False, True, True)], ids=["alone", "limits_and_context"])
def test_a_value_of_the_document_has_a_source_and_one_invented_beside_it_has_none(calls, sections):
    right = "It opens at 10:30, and a guest pass is 45.00."
    for draft, found in ((right, []), (f"{right} A locker is 12.00.", [_INVENTED])):
        lines = _kind(_asked(calls, sections, draft=draft, **FIXED)[1])
        assert lines[0].startswith("CONVERSATION: ") and "the tool results" in lines[1] and lines[2:] == found, draft


def test_with_no_call_the_same_values_have_no_source():
    """The control: it is the call that grounds them."""
    lines = _kind(_asked("nobody", (False, True, True), draft="A guest pass is 45.00.", **FIXED)[1])
    assert lines[1:] == ["Sources of this turn: '# Context', '# Persona limits', the user's own words.",
                         _INVENTED.replace("12.00", "45.00")]


# ── what did not move ────────────────────────────────────────────────────────────────────

#: Both messages of these conversations, over every set of sections, taken on the tree before this rule: the wording of before
#: with each kind of call, and the shorter one with no call.
_UNMOVED = {
    ("before", "read"): "585b4b46b2879711", ("before", "failed"): "aa71efac5a4a92ac",
    ("before", "wrote"): "b46f5a98bc996bc9", ("before", "held"): "23e481f6498704c8",
    ("before", "consulted"): "39d52cc0a24bd40d", ("before", "both"): "8e56b76ad79607d4",
    ("before", "nobody"): "c0db65e15b294efa", ("before", "consulted_in_silence"): "fa834d983bb31075",
    ("shorter", "nobody"): "4fbd673ad88d721d", ("shorter", "consulted_in_silence"): "0fd25a1ad43cb438",
}


def _unmoved(wording: str, calls: str) -> str:
    stamped = {"before": {}, "shorter": COMPACT}[wording]
    return _digest(tuple(half for sections in SECTIONS for half in _asked(calls, sections, **stamped)))


def test_the_wording_of_before_and_a_conversation_with_no_call_keep_their_bytes():
    assert {key: _unmoved(*key) for key in _UNMOVED} == _UNMOVED


def test_no_row_of_the_inventory_moved():
    for calls in CALLS:
        for key, last in ((COMPACT, "criteria_conversational"), (FIXED, "kind_of_turn")):
            rows = SuperegoStage.judge_prompt_inventory("\n\n".join(_asked(calls, (True, True, True), **key)))
            assert rows[-1]["block"] == last, (calls, key)
