"""
End-to-end pipeline tests through the cognobench ReferencePipeline.

Deterministic (a sequence-scripted backend + stub embedder/dispatcher), so they
exercise the SEAMS that per-stage tests cannot: full-chain wiring, routing
branches, the EGO↔SUPEREGO correction loop, multiple tool calls in one turn
(is_composite), retry_metrics accumulation, and multi-turn state threading.
"""

import json
import re
import textwrap
from pathlib import Path

import pytest

from tests.conftest import StubEmbedder
from cognobench.pipeline import ReferencePipeline
from cogno_anima import metakeys as mk
from cogno_anima.stages.superego import JUDGE_CONVERSATIONAL_BRANCH, SuperegoStage
from cogno_anima.types import (
    PipelineContext, ToolResult, held_delivered_texts, wrote_for_the_contact,
)

GUIDE = Path(__file__).parent.parent.parent / "docs" / "HOST_INTEGRATION.md"
PROMPTS_DIR = Path(__file__).parent.parent.parent / "cogno_anima" / "prompt_templates"


# ── a single backend scripted by call order (all stages use .generate) ──

class SequenceBackend:
    """Pops canned responses in call order; native FC off → EGO uses the text path."""

    def __init__(self, responses, model="seq", ti=6, to=4):
        self.responses = list(responses)
        self.model = model
        self.ti = ti
        self.to = to
        self.prompts = []

    async def generate(self, system, prompt):
        self.prompts.append(f"{system}\n{prompt}")
        resp = self.responses.pop(0) if self.responses else ""
        return resp, self.ti, self.to

    async def chat_with_tools(self, messages, tools, tool_choice=None):
        return {"content": ""}, self.ti, self.to

    def supports_native_tools(self):
        return False


class Dispatcher:
    def __init__(self, schema_names, side_effects=None):
        self._schema = [{"type": "function",
                         "function": {"name": n, "description": n, "parameters": {}}}
                        for n in schema_names]
        self._side = side_effects or {}
        self.executed = []

    def tools_schema(self):
        return self._schema

    async def execute(self, name, arguments):
        self.executed.append((name, dict(arguments)))
        return ToolResult(output=f"{name} ok", side_effect=self._side.get(name, False))


def _noumeno_json(rewritten):
    return json.dumps({"rewritten": rewritten, "context_turn": "", "confidence": 0.95,
                       "changed": True, "preserved_terms": [], "rewrite_warnings": []})


def _ner_json(intent_class="ACTION_REQUEST", sentiment="NEUTRAL", goal="record expense",
              tags=None, pii=None, domains=None):
    return json.dumps({
        "intent_class": intent_class, "sentiment": sentiment, "confidence": 0.9,
        "temporal_class": "TIMELESS", "triad_signal": "EGO" if intent_class == "ACTION_REQUEST" else "BALANCED",
        "goal": goal, "domains": domains or ["FINANCE"],
        "mandatory_tags": tags if tags is not None else ["SYSTEM"],
        "pii": pii or [],
    })


def _tool_tag(name, args):
    return f'<TOOL_CALL>{{"tool": "{name}", "args": {json.dumps(args)}}}</TOOL_CALL>'


def _pipe(embedder=None):
    return ReferencePipeline(prompts_dir=PROMPTS_DIR, embedder=embedder or StubEmbedder())


KW = dict(ego_prompt="You execute finance tasks.", limits_prompt="confirm before write",
          voice_prompt="You are a warm finance assistant.")


# ── 1. happy ACTION turn: full chain, EGO executes, judge approves, voice writes ──

@pytest.mark.asyncio
async def test_e2e_action_turn_happy_path():
    backend = SequenceBackend([
        _noumeno_json("record an expense of 50 for lunch"),
        _ner_json(),
        _tool_tag("record_expense", {"amount": 50}),     # EGO iter 0
        "Recorded.",                                      # EGO iter 1 (no tool → stop)
        '{"approved": true}',                             # judge
        "Pronto! Registrei R$50 do almoço. ✅",           # voice
    ])
    disp = Dispatcher(["record_expense"], side_effects={"record_expense": True})
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="registra 50 do almoço"),
        gen_backend=backend, ego_backend=backend, dispatcher=disp, **KW)

    assert ctx.id_result.triad_route == "EGO"
    assert [t.tool for t in ctx.ego_result.tools_executed] == ["record_expense"]
    assert disp.executed == [("record_expense", {"amount": 50})]
    assert ctx.superego_result.response == "Pronto! Registrei R$50 do almoço. ✅"
    assert ctx.superego_result.blocked is False
    assert ctx.stop_reason == "completed"
    assert ctx.total_tokens > 0


# ── 2. composite: TWO tool calls in one EGO turn both execute (is_composite) ──

@pytest.mark.asyncio
async def test_e2e_composite_executes_multiple_tools():
    backend = SequenceBackend([
        _noumeno_json("record an expense of 50 and show this month summary"),
        _ner_json(goal="record expense and show summary"),
        _tool_tag("record_expense", {"amount": 50}) + "\n" + _tool_tag("get_summary", {"period": "month"}),
        "Done both.",
        '{"approved": true}',
        "Registrei os R$50 e aqui está seu resumo do mês. 📊",
    ])
    disp = Dispatcher(["record_expense", "get_summary"])
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="registra 50 e mostra o resumo do mês"),
        gen_backend=backend, ego_backend=backend, dispatcher=disp, **KW)

    names = [t.tool for t in ctx.ego_result.tools_executed]
    assert names == ["record_expense", "get_summary"]          # BOTH executed in one turn
    assert len(disp.executed) == 2
    assert len(ctx.ego_result.steps[0].tool_calls) == 2        # same step


# ── 3. correction loop: judge rejects → EGO retries → approves → voice ──

@pytest.mark.asyncio
async def test_e2e_correction_loop():
    backend = SequenceBackend([
        _noumeno_json("record an expense of 50 for lunch"),
        _ner_json(),
        _tool_tag("record_income", {"amount": 50}),      # EGO attempt 1 — WRONG tool
        "Recorded income.",
        '{"approved": false, "critique": "recorded income instead of expense"}',   # judge rejects
        _tool_tag("record_expense", {"amount": 50}),     # EGO attempt 2 — corrected
        "Recorded expense.",
        '{"approved": true}',                            # judge approves
        "Prontinho, corrigi para despesa de R$50. ✅",    # voice
    ])
    disp = Dispatcher(["record_income", "record_expense"])
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="registra despesa de 50"),
        gen_backend=backend, ego_backend=backend,
        dispatcher=disp, max_corrections=3, **KW)

    assert ctx.metadata["ego_correction"]["attempt"] == 2          # loop fired once
    assert [n for n, _ in disp.executed] == ["record_income", "record_expense"]
    assert ctx.superego_result.response.startswith("Prontinho")
    assert ctx.needs_handoff is False
    # retry_metrics carries the 2 judge calls + the failed EGO attempt
    judge_calls = [m for m in ctx.retry_metrics if m.stage == "superego_judge"]
    assert len(judge_calls) == 2
    assert any(m.stage == "ego" for m in ctx.retry_metrics)


# ── 3b. correction loop EXHAUSTED after a WRITE → human handoff ──

@pytest.mark.asyncio
async def test_e2e_correction_loop_exhausted_handoff():
    # Judge rejects on every attempt, and the turn had already written: the policy in
    # ReferencePipeline flags needs_handoff/stop_reason="human_handoff" and skips
    # voice (the core only SIGNALS — the host owns the handoff decision).
    backend = SequenceBackend([
        _noumeno_json("record an expense of 50 for lunch"),
        _ner_json(),
        _tool_tag("record_income", {"amount": 50}),       # EGO attempt 1 — wrong tool
        "Recorded income.",
        '{"approved": false, "critique": "recorded income instead of expense"}',  # reject 1
        _tool_tag("record_income", {"amount": 50}),       # EGO attempt 2 — still wrong
        "Recorded income again.",
        '{"approved": false, "critique": "still income, not expense"}',           # reject 2 → exhausted
        # no voice response — handoff returns before voice
    ])
    disp = Dispatcher(["record_income", "record_expense"], side_effects={"record_income": True})
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="registra despesa de 50"),
        gen_backend=backend, ego_backend=backend,
        dispatcher=disp, max_corrections=2, **KW)

    assert ctx.needs_handoff is True
    assert ctx.stop_reason == "human_handoff"
    assert ctx.superego_result is None                    # voice never ran
    assert [n for n, _ in disp.executed] == ["record_income", "record_income"]
    assert ctx.metadata["ego_correction"]["attempt"] == 2
    judge_calls = [m for m in ctx.retry_metrics if m.stage == "superego_judge"]
    assert len(judge_calls) == 2                          # judged on every attempt


# ── 4. SOCIAL routes to SUPEREGO voice directly — EGO never runs ──

@pytest.mark.asyncio
async def test_e2e_social_skips_ego():
    backend = SequenceBackend([
        _noumeno_json("thank you, that's all"),
        _ner_json(intent_class="SOCIAL", goal="", tags=[]),
        "De nada! Precisando, é só chamar. 😊",          # voice (no EGO, no judge)
    ])
    disp = Dispatcher(["record_expense"])
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="obrigado, era só isso"),
        gen_backend=backend, ego_backend=backend, dispatcher=disp, **KW)

    assert ctx.id_result.triad_route == "SUPEREGO"
    assert ctx.ego_result is None
    assert disp.executed == []
    assert ctx.superego_result.response.startswith("De nada")


# ── 5. PII-CRITICAL → blocked, EGO/voice skipped ──

@pytest.mark.asyncio
async def test_e2e_pii_critical_blocked():
    backend = SequenceBackend([
        _noumeno_json("my bank password is X"),
        _ner_json(intent_class="ACTION_REQUEST", pii=["CREDENTIAL"]),
    ])
    disp = Dispatcher(["record_expense"])
    ctx = await _pipe().run_turn(
        PipelineContext(user_input="minha senha do banco é X"),
        gen_backend=backend, ego_backend=backend, dispatcher=disp, **KW)

    assert ctx.id_result.blocked is True
    assert ctx.superego_result.blocked is True
    assert ctx.stop_reason == "pii_blocked"
    assert ctx.ego_result is None and disp.executed == []


# ── 6. multi-turn threads id_state ──

@pytest.mark.asyncio
async def test_e2e_multi_turn_threads_state():
    emb = StubEmbedder()
    pipe = _pipe(emb)
    disp = Dispatcher(["get_summary"])

    b1 = SequenceBackend([
        _noumeno_json("what is the dollar today"),
        _ner_json(intent_class="INFORMATION_REQUEST", goal="dollar price", tags=[]),
        "O dólar está em X hoje.",
    ])
    ctx1 = await pipe.run_turn(PipelineContext(user_input="quanto tá o dólar?"),
                               gen_backend=b1, ego_backend=b1, dispatcher=disp, **KW)
    id_state = ctx1.metadata.get("id_state")
    assert id_state, "ID should persist cross-turn state"

    # turn 2 carries id_state forward
    b2 = SequenceBackend([
        _noumeno_json("and the euro"),
        _ner_json(intent_class="INFORMATION_REQUEST", goal="euro price", tags=[]),
        "O euro está em Y.",
    ])
    ctx2 = PipelineContext(user_input="e o euro?")
    ctx2.metadata["id_state"] = id_state
    ctx2.metadata["turn_number"] = 2
    ctx2 = await pipe.run_turn(ctx2, gen_backend=b2, ego_backend=b2, dispatcher=disp, **KW)
    assert ctx2.id_result.turn_number == 2


# ── 7. what the wiring owes the stages ("ref-2") ─────────────────────────────

class HoldingDispatcher(Dispatcher):
    """Declares its tools: the ones in ``held`` write, and are held until the contact's yes."""

    def __init__(self, schema_names, held):
        super().__init__(schema_names, side_effects={name: True for name in held})
        self._held = held

    def is_mutating(self, name):
        return name in self._held

    def requires_confirmation(self, name):
        return name in self._held


async def _turn(ctx, disp, *, perception, ego=(), judge=(), voice=("Resposta.",), **options):
    """One turn with a backend per slot, so a test can say which stage was asked and what it
    read. ``unasked`` is what a slot was scripted to say and nobody asked for."""
    slots = {name: SequenceBackend(replies) for name, replies in
             {"gen": perception, "ego": ego, "judge": judge, "voice": voice}.items()}
    ctx = await _pipe().run_turn(
        ctx, gen_backend=slots["gen"], ego_backend=slots["ego"], judge_backend=slots["judge"],
        voice_backend=slots["voice"], dispatcher=disp, **{**KW, **options})
    unasked = {name: be.responses for name, be in slots.items() if be.responses}
    assert not unasked, f"scripted and never asked: {unasked}"
    return ctx, slots


ACTION = [_noumeno_json("record an expense of 50 for lunch"), _ner_json()]
APPROVED = '{"approved": true, "critique": ""}'
REJECTED = '{"approved": false, "critique": "no expense was recorded"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("ego,kind", [
    ([_tool_tag("get_summary", {}), "Here is the summary."] * 2, "not_executed"),
    (["The expense is recorded."] * 2, "unverified_claim"),
], ids=["a_read_ran", "nothing_was_tried"])
async def test_exhaustion_without_a_write_is_voiced(ego, kind):
    """Nothing was written, so a person has nothing to put right: the contact gets a reply that
    says what was not done, instead of silence and an escalation."""
    ctx, slots = await _turn(PipelineContext(user_input="registra 50 do almoço"),
                             Dispatcher(["record_expense", "get_summary"]),
                             perception=ACTION, ego=ego, judge=[REJECTED] * 2)
    assert (ctx.stop_reason, ctx.needs_handoff) == ("judge_exhausted", False)
    assert ctx.superego_result.response == "Resposta."
    assert ctx.metadata[mk.VOICE_CORRECTION] == {"reason": "no expense was recorded", "kind": kind}
    assert ctx.metadata[mk.JUDGE_VERDICT] == {"approved": False, "attempts": 2}
    assert "no expense was recorded" in slots["voice"].prompts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [True, False], ids=["a_message", "not_a_message"])
async def test_a_hold_is_judged_only_when_its_text_will_be_sent(sent):
    """The same held call, twice. When its text goes to somebody on a yes, the judge reads that
    text before anyone is asked; otherwise nothing ran and there is nothing to judge."""
    ctx = PipelineContext(user_input="avisa o Tadeu que a aula mudou")
    if sent:
        ctx.metadata[mk.HELD_DELIVERED_TEXT] = {"send_message": "text"}
    disp = HoldingDispatcher(["send_message"], held={"send_message"})
    ctx, slots = await _turn(
        ctx, disp, perception=ACTION, judge=[APPROVED] if sent else [],
        ego=[_tool_tag("send_message", {"to": "Tadeu", "text": "Oi, Tadeu! A aula mudou."})])
    assert [c.tool for c in ctx.ego_result.pending_confirmation] == ["send_message"]
    assert disp.executed == []
    assert ctx.superego_result.response == "Resposta."
    assert len(slots["judge"].prompts) == sent
    if sent:
        assert "Oi, Tadeu! A aula mudou." in slots["judge"].prompts[0]
    # An approval nobody was asked for is not recorded as one.
    assert (mk.JUDGE_VERDICT in ctx.metadata) == sent


async def _the_guides_turn(ctx, **host):
    """The turn of `docs/HOST_INTEGRATION.md`, section 3, run as it is printed there. A host copies
    that code, so it is executed here and not read; `host` is what it leaves to whoever copies it."""
    section = GUIDE.read_text(encoding="utf-8").split("## 3. The orchestration", 1)[1]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    code = code.replace("return ...(scope.refusal_message)", "return scope.refusal_message")
    exec("async def turn(ctx):\n" + textwrap.indent(code, "    "), host)
    return await host["turn"](ctx)


async def _by_the_pipeline(ctx, disp, slots, **hooks):
    return await _pipe().run_turn(
        ctx, gen_backend=slots["gen"], ego_backend=slots["ego"], judge_backend=slots["judge"],
        voice_backend=slots["voice"], dispatcher=disp, **KW, **hooks)


async def _by_the_guide(ctx, disp, slots, **hooks):
    pipe = _pipe()
    perception, judge = slots["gen"], slots["judge"]

    class Generation(SequenceBackend):          # the guide has one JSON backend for the two
        async def generate(self, system, prompt):
            return await (perception if perception.responses else judge).generate(system, prompt)

    return await _the_guides_turn(
        ctx, noumeno=pipe._noumeno, ner=pipe._ner, id_stage=pipe._id, ego=pipe._ego,
        superego=pipe._superego, embedder=pipe._embedder, gen_backend=Generation([]),
        ego_backend=slots["ego"], voice_backend=slots["voice"], dispatcher=disp, mk=mk,
        scope_prompt="", max_corrections=2, held_delivered_texts=held_delivered_texts,
        wrote_for_the_contact=wrote_for_the_contact, **KW, **hooks)


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [_by_the_pipeline, _by_the_guide], ids=["pipeline", "guide"])
@pytest.mark.parametrize("first", ["get_summary", "record_income"], ids=["a_read", "a_write"])
async def test_a_hold_after_a_refusal_is_a_hold(run, first):
    """The judge refuses the first attempt and the second one ends waiting for a yes. The refusal
    was about an attempt that is gone: kept, it made the voice explain a failure instead of
    asking, or, when that attempt had written, sent the turn to a person with no reply at all."""
    disp = HoldingDispatcher([first, "cancel_class"], held={"cancel_class"})
    disp._side["record_income"] = True
    slots = {"gen": SequenceBackend(ACTION), "judge": SequenceBackend([REJECTED]),
             "ego": SequenceBackend([_tool_tag(first, {}), "Done.",
                                     _tool_tag("cancel_class", {"id": "appt-7c1f"})]),
             "voice": SequenceBackend(["Posso cancelar?"])}
    rolled_back, committed = [], []
    ctx = await run(PipelineContext(user_input="cancela a aula"), disp, slots,
                    on_rollback=rolled_back.append, on_commit=committed.append)

    assert [name for name, _ in disp.executed] == [first]
    assert [c.tool for c in ctx.ego_result.pending_confirmation] == ["cancel_class"]
    assert (ctx.stop_reason, ctx.needs_handoff) == ("completed", False)
    assert ctx.superego_result.response == "Posso cancelar?"
    assert not {name: be.responses for name, be in slots.items() if be.responses}
    assert mk.VOICE_CORRECTION not in ctx.metadata
    assert mk.JUDGE_VERDICT not in ctx.metadata        # nobody judged what the turn ended on
    assert "no expense was recorded" not in slots["voice"].prompts[0]
    assert (len(rolled_back), len(committed)) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [_by_the_pipeline, _by_the_guide], ids=["pipeline", "guide"])
async def test_a_held_message_refused_for_good_is_still_in_the_result(run):
    """The judge refuses the message on every attempt. The call stays in `pending_confirmation`,
    so a host that reads only that field offers the contact what was just refused: the row of the
    signals table has to name the refusal beside it."""
    ctx = PipelineContext(user_input="avisa o Tadeu que a aula mudou")
    ctx.metadata[mk.HELD_DELIVERED_TEXT] = {"send_message": "text"}
    disp = HoldingDispatcher(["send_message"], held={"send_message"})
    message = _tool_tag("send_message", {"to": "Tadeu", "text": "A aula foi cancelada."})
    slots = {"gen": SequenceBackend(ACTION), "judge": SequenceBackend([REJECTED] * 2),
             "ego": SequenceBackend([message] * 2), "voice": SequenceBackend(["Ainda não avisei."])}
    ctx = await run(ctx, disp, slots, on_rollback=lambda _: None, on_commit=lambda _: None)

    assert [c.tool for c in ctx.ego_result.pending_confirmation] == ["send_message"]
    assert (ctx.stop_reason, disp.executed) == ("judge_exhausted", [])
    assert ctx.metadata[mk.JUDGE_VERDICT]["approved"] is False
    assert ctx.superego_result.response == "Ainda não avisei."

    row = next(line for line in GUIDE.read_text(encoding="utf-8").splitlines()
               if line.startswith("| `ctx.ego_result.pending_confirmation`"))
    assert "judge_exhausted" in row and "do not offer it" in row


def _yes(call):
    """The turn of the contact's yes, as the host opens it: the message perception reads as
    small talk, and the held call it confirms."""
    ctx = PipelineContext(user_input="sim, obrigado")
    ctx.metadata[mk.EGO_CONFIRMED] = [call["tool"]]
    ctx.metadata[mk.EGO_CONFIRMED_CALLS] = [call]
    return ctx


SMALL_TALK = [_noumeno_json("yes, thank you"), _ner_json("SOCIAL", goal="", tags=[])]
CANCEL = {"tool": "cancel_class", "arguments": {"id": "appt-7c1f"}}


@pytest.mark.asyncio
async def test_a_confirmed_hold_executes_whatever_the_route():
    disp = HoldingDispatcher(["cancel_class"], held={"cancel_class"})
    ctx, _ = await _turn(_yes(CANCEL), disp, perception=SMALL_TALK, ego=["Cancelled."],
                         judge=[APPROVED])
    assert ctx.id_result.triad_route == "SUPEREGO"      # a "yes, thank you" is small talk…
    assert disp.executed == [("cancel_class", {"id": "appt-7c1f"})]     # …and it was the yes

    # The twin: the same words with nothing held stay small talk.
    disp = HoldingDispatcher(["cancel_class"], held={"cancel_class"})
    ctx, _ = await _turn(PipelineContext(user_input="sim, obrigado"), disp, perception=SMALL_TALK)
    assert ctx.ego_result is None and disp.executed == []


@pytest.mark.asyncio
async def test_a_rejected_replay_decides_again():
    """The confirmed call ran on the first attempt. Replaying it on the second would do the
    same thing twice, so a retry decides from what the judge said."""
    disp = HoldingDispatcher(["cancel_class", "list_classes"], held={"cancel_class"})
    rolled_back = []
    ctx, _ = await _turn(
        _yes(CANCEL), disp, perception=SMALL_TALK,
        ego=["Cancelled.", _tool_tag("list_classes", {}), "It is cancelled."],
        judge=[REJECTED, APPROVED], on_rollback=rolled_back.append)
    assert [name for name, _ in disp.executed] == ["cancel_class", "list_classes"]
    assert mk.EGO_CONFIRMED_CALLS not in ctx.metadata
    assert len(rolled_back) == 1
    assert ctx.metadata[mk.JUDGE_VERDICT] == {"approved": True, "attempts": 2}
    # The surviving attempt only read; the turn's own record still knows about the write.
    assert [t.tool for t in ctx.ego_result.tools_executed] == ["list_classes"]
    assert [t.tool for t in ctx.turn_executions] == ["cancel_class", "list_classes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tools,forced,branch", [
    ([], None, True),                        # offered nothing: a conversation
    (["record_expense"], None, False),       # offered a tool and called none: an execution
    (["record_expense"], True, True),        # …unless the caller says otherwise
    ([], False, False),
])
async def test_a_persona_without_tools_is_judged_as_a_conversation(tools, forced, branch):
    ctx, slots = await _turn(PipelineContext(user_input="quanto custa a aula?"),
                             Dispatcher(tools), perception=ACTION, ego=["It costs 50."],
                             judge=[APPROVED], conversational=forced)
    assert (ctx.metadata.get(mk.JUDGE_CONVERSATIONAL) is True) == branch
    assert (SuperegoStage._judge_branch(ctx) == JUDGE_CONVERSATIONAL_BRANCH) == branch
    assert len(slots["judge"].prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [False, True])
async def test_the_tentative_mask_is_off_unless_asked(asked, monkeypatch):
    """The library leaves gate A to the host, and the mask hides the tool from a contact who
    said "could you cancel it?" — so the pipeline does it only when its caller asks."""
    pipe = _pipe()
    process = pipe._id.process

    async def tentative(ctx, embedder):
        ctx = await process(ctx, embedder)
        ctx.id_result.needs_confirmation = True
        return ctx

    monkeypatch.setattr(pipe._id, "process", tentative)
    gen, ego = SequenceBackend(ACTION), SequenceBackend(["Shall I?"])
    options = {"readonly_on_tentative": True} if asked else {}
    ctx = await pipe.run_turn(
        PipelineContext(user_input="será que dava pra registrar 50?"), gen_backend=gen,
        ego_backend=ego, judge_backend=SequenceBackend([APPROVED]),
        voice_backend=SequenceBackend(["Posso registrar?"]),
        dispatcher=HoldingDispatcher(["record_expense", "get_summary"], held={"record_expense"}),
        **KW, **options)
    assert ctx.ego_result.tools_offered == (
        ["get_summary"] if asked else ["get_summary", "record_expense"])
    assert (ctx.metadata.get(mk.EGO_READONLY) is True) == asked


@pytest.mark.asyncio
async def test_the_approved_answer_reaches_the_voice():
    """The judge approved a sentence the executor wrote, and the voice only reads it under the
    judge's stamp. Without it the voice wrote from the tool data alone, on every such turn."""
    answer = "The lunch of 50 is recorded, and 3 other expenses are open."
    ctx, slots = await _turn(
        PipelineContext(user_input="registra 50 do almoço"),
        Dispatcher(["record_expense"], side_effects={"record_expense": True}),
        perception=ACTION, ego=[_tool_tag("record_expense", {"amount": 50}), answer],
        judge=[APPROVED])
    assert ctx.metadata[mk.JUDGE_VERDICT] == {"approved": True, "attempts": 1}
    assert answer in slots["voice"].prompts[0]
