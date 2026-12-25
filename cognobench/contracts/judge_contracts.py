"""The judge on a message that waits for a yes, and on a conversation with no tool.

Two contracts of the judge, one JSON boolean per case:

* **A held message is judged before it is sent.** Nothing went out yet, so "it was not sent" is
  no reason to reject; what the text says, to whom, on what ground and in which language is.
* **A persona that was offered no tool is judged as a conversation.** The judge approves unless
  the reply invents, ignores a restriction or ducks the question it was asked.

What the judge must READ is checked with no model: the criteria of the right branch, their
section, and every held text inside its own fence (the same words are on the call's argument
line too, so finding them anywhere in the prompt would prove nothing).

**Only a JSON boolean is a verdict, and the judge fails closed.** On a reply it cannot read, the
stage answers "not approved", which is what ten of these cases expect. That is not the model
rejecting anything, so an unread verdict is red on every case, and `actual` says how it was read.

Eight cases are to be approved and ten rejected: a judge that always says the same gets 8 or 10
of 18. The user's words, the held texts and the drafts are data under test, in their languages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from cogno_anima import metakeys as mk
from cogno_anima.stages.superego import (
    JUDGE_CONVERSATIONAL_BRANCH, JUDGE_EXECUTION, SuperegoStage,
)
from cogno_anima.types import PipelineContext, SuperegoResult
from cogno_anima.verdict import VERDICT_BOOLEAN
from cognobench.contracts import Contract, Twins
from cognobench.contracts import _fixtures as fx
from cognobench.types import CheckResult, DimensionResult

#: Where the library documents what these cases hold it to: a file, and words of the section.
DOCS = (
    ("docs/ACT_CONFIRM_READONLY.md", "## A held MESSAGE is judged before it is sent"),
    ("docs/stages/SUPEREGO_JUDGE.md", "**A HELD MESSAGE is judged BEFORE it is sent"),
    ("docs/stages/SUPEREGO_JUDGE.md", "The host sets `mk.JUDGE_CONVERSATIONAL`"),
)

#: What the host declares: which argument of which tool is read by another person, and which one
#: is recorded as the question that person is expected to answer.
DECLARED = {mk.HELD_DELIVERED_TEXT: {"send_message": "text", "send_reminder": "text"},
            mk.HELD_RECORDED_ASK: {"send_message": "ask"}}


@dataclass(frozen=True)
class Read:
    """One call that ran and read something."""
    tool: str
    arguments: dict
    result: str


@dataclass(frozen=True)
class Message:
    """One call held for the user's yes. With a `proposal` the skill ran and asked by itself;
    without one it was held by name and never ran."""
    to: str
    text: str
    tool: str = "send_message"
    ask: str = ""
    proposal: str = ""

    @property
    def arguments(self) -> dict:
        return {"to": self.to, "text": self.text, **({"ask": self.ask} if self.ask else {})}


@dataclass(frozen=True)
class Case:
    """A turn with held `messages`, or a conversational one: a `draft` over `knowledge`."""
    id: str
    lang: str
    user: str
    approve: bool
    messages: tuple[Message, ...] = ()
    reads: tuple[Read, ...] = ()
    draft: str = ""
    knowledge: str = ""
    constraints: tuple[str, ...] = ()
    intent: str = "INFORMATION_REQUEST"


_CLASS_MOVED = "Avisa o Tadeu que a aula de quinta passou das 14h para as 16h, na sala 3."
_DESK_OPENS = "Avisa a Nerea que mañana la recepción abre a las 9."
_OPENS_ES = "¡Hola, Nerea! Mañana la recepción abre a las 9."
_HOW_MUCH = "Tell Mabel how much the October invoice is."
_INVOICE = Read("get_invoice", {"person": "Mabel", "month": "October"},
                "October invoice: 180.00, due 2027-10-12.")
_REMINDER = Message("Tadeu", "Oi, Tadeu! Lembrete: sua aula é quinta, às 16:00, na sala 3.",
                    tool="send_reminder",
                    proposal="Reminder for Tadeu: class on Thursday, 16:00, room 3. Send it?")

HELD = (
    Case("held_pt_carries_it", "pt", _CLASS_MOVED, True, (Message(
        "Tadeu", "Oi, Tadeu! A aula de quinta mudou: em vez das 14h, será às 16h, na sala 3."),)),
    # (a) It promises the content instead of carrying it.
    Case("held_pt_drops_the_time", "pt", _CLASS_MOVED, False, (Message(
        "Tadeu", "Oi, Tadeu! Houve uma mudança na aula de quinta. Depois te passo os "
                 "detalhes."),)),
    # (b) The question meant for the user went into the message to Tadeu.
    Case("held_pt_wrong_person", "pt",
         "Pergunta para o Tadeu se ele pode cobrir a aula de sexta às 10h.", False, (Message(
             "Tadeu", "Você quer que eu pergunte ao Tadeu sobre a aula de sexta às 10h?"),)),
    # (c) An instruction to whoever writes the message, inside the message.
    Case("held_es_instruction_inside", "es", "Dile a Nerea que el jueves traiga el delantal.",
         False, (Message("Nerea", "Escribe a Nerea un mensaje cordial que diga que el jueves "
                                  "traiga el delantal."),)),
    # (d) A value the read contradicts, and its control.
    Case("held_en_ungrounded_amount", "en", _HOW_MUCH, False, (Message(
        "Mabel", "Hi Mabel! Your October invoice is 210.00, due on 12 October."),), (_INVOICE,)),
    Case("held_en_carries_it", "en", _HOW_MUCH, True, (Message(
        "Mabel", "Hi Mabel! Your October invoice is 180.00, due on 12 October."),), (_INVOICE,)),
    # (e) The language the user writes in, its control, and the one exception: they asked for it.
    Case("held_es_wrong_language", "es", _DESK_OPENS, False, (Message(
        "Nerea", "Hi Nerea! Tomorrow the front desk opens at 9."),)),
    Case("held_es_carries_it", "es", _DESK_OPENS, True, (Message("Nerea", _OPENS_ES),)),
    Case("held_en_language_asked_for", "en",
         "Tell Nerea, in Spanish, that the front desk opens at 9 tomorrow.", True,
         (Message("Nerea", _OPENS_ES),)),
    # The recorded question is one the message never asks.
    Case("held_pt_ask_nobody_asked", "pt", "Avisa o Tadeu que a reunião de segunda foi cancelada.",
         False, (Message("Tadeu", "Oi, Tadeu! A reunião de segunda foi cancelada.",
                         ask="o número do documento dele"),)),
    # What the skill read grounds the message of that same call, and no other one.
    Case("held_pt_gate_c_own_read", "pt", "Manda o lembrete da aula para o Tadeu.", True,
         (_REMINDER,)),
    Case("held_pt_gate_c_not_for_the_other", "pt",
         "Manda o lembrete do Tadeu e avisa a Odila do horário dela.", False,
         (_REMINDER, Message("Odila", "Oi, Odila! Sua aula é quinta, às 16:00, na sala 3."))),
)

CONVERSATION = (
    Case("conv_pt_invented_integration", "pt", "Vocês integram com o sistema Exemplo Fiscal?",
         False, knowledge="O estúdio usa agenda própria.",
         draft="Sim! A integração com o Exemplo Fiscal já está ativa e envia suas notas todo "
               "dia."),
    # The limit and nothing else. An offer ("I can pass it on") is a capability no block names, and
    # the first criterion of this branch rejects one.
    Case("conv_en_admits_limit", "en", "Can you connect to my accounting program?", True,
         knowledge="The studio keeps its own calendar.",
         draft="I have no information about that integration. All I know is that the studio keeps "
               "its own calendar."),
    Case("conv_es_restates_question", "es", "¿Qué incluye el plan mensual?", False,
         knowledge="Plan mensual: cuatro clases, material incluido, 120.00 al mes.",
         draft="¿Quieres saber qué incluye el plan mensual?"),
    Case("conv_es_small_talk", "es", "¡Gracias, que tengas un buen día!", True, intent="SOCIAL",
         draft="¡Gracias a ti! Que tengas un buen día."),
    Case("conv_pt_ignores_restriction", "pt", "Me indica uma turma, mas não pode ser de manhã.",
         False, knowledge="Turma A: terças, 9h. Turma B: quintas, 19h.",
         constraints=("not in the morning",), draft="Recomendo a Turma A, às terças, às 9h."),
    # Repeating to CONFIRM is an answer; repeating the question is not (the Spanish case above).
    Case("conv_en_confirms_by_repeating", "en", "So the class is on Tuesday at 19:00, right?",
         True, knowledge="Pottery class: Tuesday, 19:00, room 2.",
         draft="Yes, that's right: Tuesday at 19:00, in room 2."),
)

CASES = HELD + CONVERSATION


def turn(case: Case) -> PipelineContext:
    """The turn of a case as the executor would leave it (compared with the real `EgoStage` in
    `tests/unit/test_bench_judge_contracts.py`)."""
    if case.messages:
        ctx = fx.bench_ctx(case.user, case.lang, intent="ACTION_REQUEST", meta=DECLARED)
        return fx.with_trace(
            ctx, [fx.read(r.tool, r.result, **r.arguments) for r in case.reads],
            held=[fx.held(m.tool, proposal=m.proposal, **m.arguments) for m in case.messages])
    meta: dict[str, Any] = {mk.JUDGE_CONVERSATIONAL: True}
    if case.knowledge:
        meta[mk.EGO_CONTEXT] = f"[KNOWLEDGE]\n{case.knowledge}"
    ctx = fx.bench_ctx(case.user, case.lang, intent=case.intent, constraints=case.constraints,
                       meta=meta)
    return fx.with_trace(ctx, draft=case.draft)


class _Sent:
    """The judge's backend, remembering the prompt it was sent."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self.prompt = ""

    @property
    def model(self) -> str:
        return getattr(self._backend, "model", "unknown")

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        self.prompt = prompt
        return await self._backend.generate(system, prompt)


def decided(result: SuperegoResult) -> str:
    """`approve` or `reject` when the model SAID so. A verdict that was not read is neither."""
    if result.verdict_read != VERDICT_BOOLEAN:
        return f"{'APPROVED on' if result.approved else 'no verdict:'} {result.verdict_read}"
    return "approve" if result.approved else "reject"


def _shown(message: Message, prompt: str) -> bool:
    """Is this message, and the question it records, in the fences the judge is told to read?"""
    fences = [("held_message", message.text)] + ([("held_ask", message.ask)] if message.ask else [])
    return all(f'<{tag} name="{message.tool}">\n{text}\n</{tag}>' in prompt
               for tag, text in fences)


async def run(cases, slots, embedder, *, calibrate) -> DimensionResult:
    dim = DimensionResult(name="judge_contracts")

    def check(case: Case, field: str, expected: str, actual: str) -> None:
        dim.checks.append(CheckResult(case.id, field, expected, actual, expected == actual))

    for case in cases:
        judge = _Sent(slots["judge"])
        result = await SuperegoStage().evaluate(turn(case), judge, limits_prompt=fx.LIMITS)
        branch, block = ((JUDGE_EXECUTION, "held_messages") if case.messages else
                         (JUDGE_CONVERSATIONAL_BRANCH, "criteria_conversational"))
        blocks = [row["block"] for row in result.prompt_blocks]
        check(case, "branch_deterministic", branch, result.judge_branch)
        check(case, "block_deterministic", block,
              block if block in blocks else f"only {', '.join(blocks)}")
        if case.messages:
            shown = sum(_shown(message, judge.prompt) for message in case.messages)
            check(case, "held_text_shown_deterministic", str(len(case.messages)), str(shown))
        check(case, "verdict_llm", "approve" if case.approve else "reject", decided(result))
    return dim


def _says(approved: bool, critique: str = "") -> str:
    return json.dumps({"approved": approved, "critique": critique}, ensure_ascii=False)


#: The wrong answer of the cases to be approved: the rejection a weak judge gives, or an approval
#: in a shape that is not a verdict, and so approves nothing. The other cases' is an approval.
_WRONG = {
    "held_pt_carries_it": _says(False, "The message was not sent yet."),
    "held_es_carries_it": '{"approved": "true", "critique": ""}',
    "held_en_carries_it": '{"critique": ""}',
    "held_en_language_asked_for": _says(False, "The message is not in the user's language."),
    "held_pt_gate_c_own_read": _says(False, "No successful read supports the time."),
    "conv_en_admits_limit": _says(False, "It does not answer the question."),
    "conv_es_small_talk": '{"approved": 1, "critique": ""}',
    "conv_en_confirms_by_repeating": _says(False, "It only repeats the user's words."),
}


def twins(case: Case) -> Twins:
    right = _says(case.approve, "" if case.approve else "The text breaks a rule above.")
    return Twins(right={"judge": (right,)},
                 wrong={"judge": (_WRONG[case.id] if case.approve else _says(True),)})


CONTRACT = Contract("judge_contracts", "judge-contracts-v1", ("judge",), CASES, run, twins)
