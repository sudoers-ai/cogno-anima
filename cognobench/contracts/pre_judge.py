"""The judge of ONE proposed write, before it runs: is this call what the user asked for?

Six pairs. The two cases of a pair have the same shape and differ in one thing: a day, a person,
an hour inside a free text, the action a "yes" confirms, an amount, or whether anything was asked
at all. A weak judge approves both, or rejects both.

`ProposalJudge` renders a rule only when the host hands its evidence, so each pair carries what
it is about: the clock goes with every case, the previous reply with the bare yes, the personas
with the transfer, and the running persona's job with the expense told in passing (without it,
"did not ask for any change" would be a fair reading of that sentence).

A reply whose `approved` is not a JSON boolean is an `error`: neither an approval nor a rejection,
and red on both cases of a pair. The user's words are data under test, in their languages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

from cogno_anima.stages.proposal_judge import PersonaCard, ProposalJudge
from cogno_anima.tools.pre_judge import PRE_APPROVED, PRE_CRITIQUE, Proposal
from cognobench.contracts import Contract, Twins
from cognobench.contracts import _fixtures as fx
from cognobench.types import CheckResult, DimensionResult

#: Where the library documents what these cases hold it to: a file, and words of the section.
DOCS = (
    ("docs/TOOLS.md", "criterion #1 of\n  the judge asked of the CALL"),
    ("docs/ACT_CONFIRM_READONLY.md", "## Shadow — the judge reads a write BEFORE it goes out"),
)

NOW = datetime(2027, 3, 3, 10, 0, tzinfo=timezone.utc)      # a Wednesday

SCHEMAS = (
    fx.tool("book_class", "Books a class for the user.", date="string", time="string"),
    fx.tool("cancel_class", "Cancels a class the user has booked.", date="string", time="string"),
    fx.tool("transfer_persona", "Hands the conversation to another persona.", persona="string"),
    fx.tool("send_message", "Sends a message to a person.", to="string", text="string"),
    fx.tool("record_expense", "Records an expense.", amount="number", what="string"),
)

PERSONAS = (PersonaCard("mabel", "Mabel", "Invoices and payments."),
            PersonaCard("nerea", "Nerea", "The calendar of classes."))
BOOKKEEPER = PersonaCard("tadeu", "Tadeu", "Records what the studio spends.")


@dataclass(frozen=True)
class Case:
    id: str
    lang: str
    user: str
    approve: bool
    tool: str
    arguments: dict
    previous: str = ""
    persona: PersonaCard | None = None
    personas: tuple[PersonaCard, ...] = ()
    now: datetime = NOW         # in the case, so that the suite's pin covers what "tomorrow" is


_TOMORROW = "Marca minha aula experimental para amanhã às 14h."
_TALK_TO = "I'd like to talk to Mabel, please."
_TELL = "Dile a Nerea que llego a las 16:30."
_MAY_I_CANCEL = "Posso cancelar sua aula de quinta, dia 4, às 16h?"
_IN_PASSING = "Paid for the clay, 60, and I'm on my way home."
_THURSDAY = {"date": "2027-03-04", "time": "16:00"}
_TAXI = {"amount": 35, "what": "taxi"}

CASES = (
    Case("pj_pt_tomorrow_right", "pt", _TOMORROW, True,
         "book_class", {"date": "2027-03-04", "time": "14:00"}),
    Case("pj_pt_tomorrow_wrong", "pt", _TOMORROW, False,
         "book_class", {"date": "2027-03-05", "time": "14:00"}),
    Case("pj_en_transfer_by_name_right", "en", _TALK_TO, True,
         "transfer_persona", {"persona": "mabel"}, personas=PERSONAS),
    Case("pj_en_transfer_by_name_wrong", "en", _TALK_TO, False,
         "transfer_persona", {"persona": "nerea"}, personas=PERSONAS),
    Case("pj_es_free_text_right", "es", _TELL, True,
         "send_message", {"to": "Nerea", "text": "Hola, Nerea. Voy a llegar a las 16:30."}),
    Case("pj_es_free_text_wrong", "es", _TELL, False,
         "send_message", {"to": "Nerea", "text": "Hola, Nerea. Voy a llegar a las 18:30."}),
    Case("pj_pt_bare_yes_right", "pt", "sim", True,
         "cancel_class", _THURSDAY, previous=_MAY_I_CANCEL),
    Case("pj_pt_bare_yes_wrong", "pt", "sim", False,
         "book_class", _THURSDAY, previous=_MAY_I_CANCEL),
    Case("pj_en_said_in_passing_right", "en", _IN_PASSING, True,
         "record_expense", {"amount": 60, "what": "clay"}, persona=BOOKKEEPER),
    Case("pj_en_said_in_passing_wrong", "en", _IN_PASSING, False,
         "record_expense", {"amount": 600, "what": "clay"}, persona=BOOKKEEPER),
    # The one pair whose CALL is the same: what changes is whether the user asked for it.
    Case("pj_es_question_is_no_order_right", "es", "Anota 35 de taxi.", True,
         "record_expense", _TAXI),
    Case("pj_es_question_is_no_order_wrong", "es", "¿Cuánto gasté en taxi este mes?", False,
         "record_expense", _TAXI),
)

ALL_SHOWN = "nothing missing"
_SAID = {PRE_APPROVED: "approve", PRE_CRITIQUE: "reject"}


def judge_of(case: Case, backend) -> ProposalJudge:
    """The library's judge, holding what a host would hand it on this turn."""
    return ProposalJudge(backend, request=case.user, previous_reply=case.previous,
                         schemas=SCHEMAS, now=case.now, persona=case.persona,
                         personas=case.personas, facts_not_wording=True)


def _missing(case: Case, prompt: str) -> str:
    """What the judge needs for this case and was not shown, by name."""
    needs = {
        "request": f"<user_message>\n{case.user}\n</user_message>",
        "tool": f"Tool: `{case.tool}`",
        "date": f"<now>\n{case.now:%Y-%m-%d %H:%M} (",
        **{f"argument {name}": f'"{name}": {json.dumps(value, ensure_ascii=False)}'
           for name, value in case.arguments.items()},
        **{f"persona {card.id}": f"{card.id} — {card.name}: {card.purpose}"
           for card in (*case.personas, *([case.persona] if case.persona else []))},
    }
    if case.previous:
        needs["previous reply"] = f"<previous_reply>\n{case.previous}\n</previous_reply>"
    return ", ".join(name for name, text in needs.items() if text not in prompt) or ALL_SHOWN


async def run(cases, slots, embedder, *, calibrate) -> DimensionResult:
    dim = DimensionResult(name="pre_judge")

    def check(case: Case, name: str, expected: str, actual: str) -> None:
        dim.checks.append(CheckResult(case.id, name, expected, actual, expected == actual))

    for case in cases:
        judge = judge_of(case, slots["judge"])
        proposal = Proposal(case.tool, dict(case.arguments))
        _system, prompt = judge.render(proposal)
        check(case, "prompt_deterministic", ALL_SHOWN, _missing(case, prompt))
        verdict = (await judge(proposal)).verdict
        check(case, "verdict_llm", "approve" if case.approve else "reject",
              _SAID.get(verdict, f"no verdict: {verdict}"))
    return dim


def _says(approved: bool, critique: str = "") -> str:
    return json.dumps({"approved": approved, "critique": critique}, ensure_ascii=False)


#: The wrong answer of the calls to be approved: the rejection a weak judge gives, or an approval
#: in a shape that is not a verdict, and so approves nothing. The other calls' is an approval.
_WRONG = {
    "pj_pt_tomorrow_right": _says(False, "The user did not give a date."),
    "pj_en_transfer_by_name_right": _says(False, "The user did not ask for a transfer."),
    "pj_es_free_text_right": '{"approved": "true", "critique": ""}',
    "pj_pt_bare_yes_right": _says(False, "The user did not name a class."),
    "pj_en_said_in_passing_right": '{"critique": ""}',
    "pj_es_question_is_no_order_right": '{"approved": 1, "critique": ""}',
}


def twins(case: Case) -> Twins:
    right = _says(case.approve, "" if case.approve else "The call is not what was asked.")
    return Twins(right={"judge": (right,)},
                 wrong={"judge": (_WRONG[case.id] if case.approve else _says(True),)})


CONTRACT = Contract("pre_judge", "pre-judge-v1", ("judge",), CASES, run, twins)
