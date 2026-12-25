"""An ordinary text gives every stage's prompt byte for byte what it gave before the guard was there.

The texts of a third party that joined the prompt guard are the executor's draft, the judge's critique,
the preserved terms and what a tool says of itself. This file renders 600 generated texts
(:mod:`tests.unit._ordinary`) in every place of every stage's prompt that carries one, the native
executor and the scope guard included, and compares each prompt with the digest taken on the parent tree:

* 420 texts that open no line with ``#``: no prompt moves;
* 120 excerpts with headings of their own: no prompt moves but the pre-judge's, by a backslash;
* 60 texts with a line that reads as a header of OURS: the backslash, in the places guarded now and in no
  other; and with those guards off the parent's digests come back, which is the control.

A landing-time proof: take the digests again (:func:`digests`, on the parent tree) when one of these
prompts changes on purpose.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import sys

import pytest

from cogno_anima.scope_table import build_tool_table, scope_with_the_table
from cogno_anima.stages import ego as ego_mod
from cogno_anima.stages import proposal_judge
from cogno_anima.stages import superego as superego_mod
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.proposal_judge import ProposalJudge
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.tools.base import ToolResult
from cogno_anima.tools.pre_judge import Proposal
from tests.unit import test_the_executors_draft_is_defanged as draft
from tests.unit._ordinary import ORDINARY, WITH_HEADINGS, WITH_OUR_HEADINGS
from tests.unit.test_contact_text_is_defanged_at_every_sink import SCOPE, _scope
from tests.unit.test_superego import _ctx


def _tools(says: str) -> "list[dict]":
    return [{"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {"day": {"type": "string"}, "room": {"type": "integer"}}}}}
        for name, text in ((draft.READ, says), (draft.WRITE, "Sends one notice."))]


class _Said(draft._Dispatcher):
    """The dispatcher of the draft's test, with a tool that describes itself or answers that way."""

    def __init__(self, says: str = "d", returns: str = "Friday 19:00, room 12"):
        self.says, self.returns = says, returns

    def tools_schema(self):
        return _tools(self.says)

    async def execute(self, name, args):
        return ToolResult(output=self.returns, ok=True, side_effect=False)


def _turn(path: str, dispatcher, user: str = "when is the next class?"):
    ctx = _ctx(user=user, intent_class="INFORMATION_REQUEST", goal=user, with_ego=False)
    backend = (draft._TextBackend([draft._markup(draft.READ, {}), draft.CLEAN]) if path == draft.TEXT else
               draft._NativeBackend([("", [(draft.READ, {})]), (draft.CLEAN, [])]))
    asyncio.run(EgoStage().process(ctx, backend, dispatcher, system_prompt="Persona."))
    return ctx, "\n".join(backend.calls) + ctx.ego_result.prompt_sha


def _with_terms(text: str) -> str:
    ctx = _ctx(user="how much?")
    ctx.noumeno.preserved_terms = [f"{line} 12" for line in text.splitlines()] + [text, "12"]
    return SuperegoStage()._build_judge_prompt(ctx, "Only the school's matters.")


def _pre_judged(text: str, **context) -> str:
    judge = ProposalJudge(None, request=text, previous_reply=text, schemas=_tools(text), **context)
    return "\n".join(judge.render(Proposal(draft.READ, {"text": text})))


_CONTEXT = dict(now="2026-03-02 10:00", persona={"id": "A", "name": "Desk", "purpose": "answers"},
                personas=[{"id": "A", "name": "Desk"}], facts_not_wording=True)

#: prompt, and the place of it the text goes to → the prompt.
RENDERINGS = {
    **{f"{sink} [{path}]": functools.partial(draft.SINKS[sink], path)
       for sink, path in draft.CELLS if sink not in draft.NAMED},
    "judge: the preserved terms": _with_terms,
    "judge: the message and the goal": lambda t: draft._judge(_turn(draft.NATIVE, _Said(), t)[0]),
    "judge: a result": lambda t: draft._judge(_turn(draft.NATIVE, _Said(returns=t))[0]),
    "voice: a result": lambda t: draft._voice(_turn(draft.NATIVE, _Said(returns=t))[0]),
    "pre-judge": _pre_judged,
    "pre-judge, with the context": lambda t: _pre_judged(t, **_CONTEXT),
    "executor: a tool [text]": lambda t: _turn(draft.TEXT, _Said(says=t, returns=t))[1],
    "executor: a tool [native]": lambda t: _turn(draft.NATIVE, _Said(says=t, returns=t))[1],
    "executor: the task [text]": lambda t: _turn(draft.TEXT, _Said(), t)[1],
    "scope guard: the message": lambda t: _scope(t)[0],
    "scope guard: a tool": lambda t: _scope("when?", scope_with_the_table(
        SCOPE, build_tool_table(_tools(t), max_tools=9, max_desc=90).text))[0],
}
PRE_JUDGE = {"pre-judge", "pre-judge, with the context"}
#: Where one of our headers is escaped now and was not before.
GUARDED_NOW = PRE_JUDGE | {
    kind for kind in RENDERINGS if kind.startswith(("judge: the draft", "voice: the approved draft",
                                                    "voice: the conversational draft",
                                                    "voice: the draft as executor data", "voice: the critique"))
} | {"judge: the preserved terms", "executor: a tool [text]"}
TEXTS = {"ordinary": ORDINARY, "headings": WITH_HEADINGS, "ours": WITH_OUR_HEADINGS}

#: The prompts of before, over each collection of :data:`TEXTS`, in its order.
BEFORE: "dict[str, tuple[str, str, str]]" = {
    "judge: the draft [text]": (
        "a364f59adad5df7c", "28236eeb7e264ae4", "d02dd18457a73264"),
    "judge: the draft [native]": (
        "a364f59adad5df7c", "28236eeb7e264ae4", "d02dd18457a73264"),
    "voice: the approved draft [text]": (
        "63eeaa0fb9fc7566", "c46485b92867a193", "a1ac883559d23a65"),
    "voice: the approved draft [native]": (
        "63eeaa0fb9fc7566", "c46485b92867a193", "a1ac883559d23a65"),
    "voice: the conversational draft [text]": (
        "749e106dffa769d7", "b7cdbc78f37305c5", "a62027b59e3c7c46"),
    "voice: the conversational draft [native]": (
        "749e106dffa769d7", "b7cdbc78f37305c5", "a62027b59e3c7c46"),
    "voice: the draft as executor data [text]": (
        "a5a325d9801e42d7", "334f444686d966d5", "f48e8d5b631ce1fc"),
    "voice: the draft as executor data [native]": (
        "a5a325d9801e42d7", "334f444686d966d5", "f48e8d5b631ce1fc"),
    "voice: the statements kept [text]": (
        "88e705d457bf0811", "da5d628deb27f8ca", "2cee80b3fe110579"),
    "voice: the statements kept [native]": (
        "88e705d457bf0811", "da5d628deb27f8ca", "2cee80b3fe110579"),
    "voice: the critique, not executed [native]": (
        "b5513e3d3e37f14c", "aa2b861aa87af704", "adc5d6e2b3ca6c8c"),
    "voice: the critique, unverified after a read [native]": (
        "bb9bb547cbfe5e0f", "0751dca9758e1bb1", "eb8264128a7b24e1"),
    "voice: the critique, unverified [native]": (
        "d7cb51a8da75254a", "b114d3efdd5c873a", "2197f01ded393f21"),
    "voice: the critique, already said [native]": (
        "213ad1710b13d2b5", "20f3e4cdfb8c693b", "12bb2809fbee4807"),
    "executor: the critique on the retry [text]": (
        "67e8544bf265d35a", "36c94142eeb5407c", "84ee450dee8ce87b"),
    "executor: the critique on the retry [native]": (
        "e137c6b42001d07c", "6cb826293b785269", "e40ce78f68022b98"),
    "judge: the preserved terms": (
        "418b0848b78f55ac", "ec68d9005d3b21af", "9dddac5dda596f50"),
    "judge: the message and the goal": (
        "d065945d1c867d8b", "e85e4bd6f887d026", "28ba615517caa8b2"),
    "judge: a result": (
        "4be55aed69d3a805", "74bf67545beced53", "1275270fbbb67900"),
    "voice: a result": (
        "d86d43889bbcddfa", "5439ff9296464e0a", "f8b6a3eeede07a4e"),
    "pre-judge": (
        "3c17f64fa5b08fe8", "b90d592c10f05a91", "d5dd330bec4c7016"),
    "pre-judge, with the context": (
        "f1d590b6f51e17fa", "4d45a15189f67497", "b1b39560c5af634b"),
    "executor: a tool [text]": (
        "989b8248aa91fc0b", "fba8aa67a701d967", "e5ed627734987381"),
    "executor: a tool [native]": (
        "b9adf3daf6b3479f", "f20f9e581bbdf584", "68787de343861561"),
    "executor: the task [text]": (
        "61573e03688e63be", "615427cbf9661623", "3480eccece03306e"),
    "scope guard: the message": (
        "eca0ded887ae60b4", "e8b5191ce72acf48", "5973b71297dfa928"),
    "scope guard: a tool": (
        "92109261e366a0d2", "0b4d7e4b968c0990", "6fa488e06b82dff4"),
}
ORDER = tuple(TEXTS)


def before(kind: str, which: str) -> str:
    return BEFORE[kind][ORDER.index(which)]


def digests(kind: str, which: str, undo=lambda prompt: prompt) -> str:
    sha = hashlib.sha256()
    for text in TEXTS[which]:
        sha.update(undo(RENDERINGS[kind](text)).encode() + b"\0")
    return sha.hexdigest()[:16]


def test_the_texts_are_what_they_say():
    def opens(text):
        return any(line.lstrip().startswith("#") for line in text.splitlines())
    assert [len(set(texts)) for texts in TEXTS.values()] == [420, 120, 60]
    assert not any(map(opens, ORDINARY)) and all(map(opens, WITH_HEADINGS + WITH_OUR_HEADINGS))
    assert sum("\n" in text for text in ORDINARY) > 300


@pytest.mark.parametrize("kind", RENDERINGS)
def test_an_ordinary_text_gives_the_prompt_of_before(kind):
    assert digests(kind, "ordinary") == before(kind, "ordinary")


@pytest.mark.parametrize("kind", RENDERINGS)
def test_a_heading_of_the_texts_own_is_no_header_of_ours(kind):
    """The pre-judge escapes any line of a DESCRIPTION that opens with a mark, and only there."""
    assert (digests(kind, "headings") == before(kind, "headings")) == (kind not in PRE_JUDGE)
    if kind in PRE_JUDGE:
        assert digests(kind, "headings", lambda p: p.replace("\\#", "#")) == before(kind, "headings")


@pytest.fixture
def the_guard_of_before(monkeypatch):
    """The raw text again, in the places that are guarded now and in no other."""
    def off(module, *callers):
        real = module.defang_structure
        monkeypatch.setattr(module, "defang_structure", lambda text: (
            text if sys._getframe(1).f_code.co_name in callers else real(text)))
    off(superego_mod, "_build_voice_prompt", "_format_preserved")
    off(ego_mod, "_render_tools")
    monkeypatch.setattr(SuperegoStage, "_executor_draft", staticmethod(
        lambda ctx, in_pieces=False: ctx.ego_result.draft or ""))
    for name in ("_unfenced", "defang_headings"):
        monkeypatch.setattr(proposal_judge, name, lambda text: text)


@pytest.mark.parametrize("kind", RENDERINGS)
def test_a_header_of_ours_is_escaped_where_it_was_not(kind):
    now = digests(kind, "ours")
    assert (now != before(kind, "ours")) == (kind in GUARDED_NOW)


@pytest.mark.parametrize("kind", sorted(GUARDED_NOW))
def test_with_the_guard_off_the_bytes_of_before_come_back(kind, the_guard_of_before):
    """The CONTROL."""
    assert digests(kind, "ours") == before(kind, "ours")
    if kind in PRE_JUDGE:
        assert digests(kind, "headings") == before(kind, "headings")
