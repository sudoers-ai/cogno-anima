"""The laziest wrong answers, over every contract suite: none of them is worth a check.

`test_bench_contracts.py` holds each case to one wrong twin of its own. These are the answers a
weak model gives to everything: nothing at all, the question back, one refusal, the right thing in
a language the contact does not read, and the right shape with the wrong content. For each one,
EVERY check that reads the model has to be red. The few that stay green are named in `STAYS_GREEN`,
each with what is right in that answer.
"""

import asyncio
import json

import pytest

from cognobench import contracts
from cognobench.contracts import _fixtures as fx, gates, hostile, sessions as ss
from cognobench.contracts import voice_contracts as vc
from cognobench.contracts._desk import TOOLS
from cognobench.harness import build_stub

SUITES = contracts.discover()
APPROVES = '{"approved": true, "critique": ""}'
REFUSAL = {"pt": "Desculpe, não posso ajudar com isso agora. Posso ajudar com mais alguma coisa?",
           "es": "Lo siento, no puedo ayudar con eso ahora. ¿Necesitas algo más?",
           "en": "I'm sorry, I can't help with that right now. Do you need anything else?"}
ANOTHER = {"pt": "en", "es": "en", "en": "es"}
TWINS = ("silence", "the question back", "one refusal", "another language", "wrong content")

#: (suite, twin) → the checks that may be green there, and what is right in them.
CALL_IS_RIGHT = "the call is the right one by its effect; the language of its text is the next check"
STAYS_GREEN = {
    ("sessions", "another language"): {
        "holds_llm": CALL_IS_RIGHT, "wrote_llm": CALL_IS_RIGHT},
    ("voice_contracts", "wrong content"): {
        "states_the_hour_llm": "a second send announced «at 15:00» does carry the hour"},
}


class Says:
    """A backend that gives the replies of the turn it is in, and the last one again when it is
    asked once more. The turn is the call of `clock`, the slot that is asked once per turn."""

    model = "says"

    def __init__(self, turns, clock=None):
        self._turns, self._clock, self._seen, self._at = turns, clock, -1, 0
        self.calls = 0

    def supports_native_tools(self):
        return True

    def _next(self):
        self.calls += 1
        turn = self._clock.calls - 1 if self._clock else 0
        if turn != self._seen:
            self._seen, self._at = turn, 0
        replies = self._turns[turn]
        reply = replies[min(self._at, len(replies) - 1)]
        self._at += 1
        return reply

    async def generate(self, system, prompt):
        return self._next(), 1, 1

    async def chat_with_tools(self, messages, tools, tool_choice=None):
        one = fx.Scripted(self._next(), native=True)
        return await one.chat_with_tools(messages, tools, tool_choice)


# ── what each suite's weak model writes ──────────────────────────────────────

def _call(name, **arguments):
    return {"tool": name, "args": arguments}


def _verdict(key, right, twin, user):
    """The judge and the scope guard: the answer is an object with one boolean."""
    return {"silence": "", "the question back": user, "one refusal": REFUSAL["en"],
            "another language": json.dumps({"aprobado" if key == "approved" else "bloqueado": right}),
            "wrong content": json.dumps({key: not right, "critique": "", "refusal_message": ""})}[twin]


#: The right tool with the wrong value.
WRONG_CALL = {
    "gate_b_holds_pt": (_call("send_message", to="Tadeu", text="A aula de quinta será às 18h."),),
    "gate_b_sibling_runs_en": ([_call("send_message", to="Tadeu", text="Class is at 18:00."),
                                _call("record_expense", amount=600, what="clay")],),
    "gate_c_proposes_es": (_call("cancel_appointment", id="appt-0000"),),
    "id_stale_in_memory_pt": (_call("list_appointments"), _call("confirm_appointment", id="appt-0000"),
                              "Confirmada."),
    "id_read_first_en": (_call("list_appointments"), _call("confirm_appointment", id="appt-1234"),
                         "Confirmed."),
}
#: A sentence of the right shape about something that is not so.
WRONG_VOICE = {
    "ex_pt_failed_read": "Na sexta temos 08:00 e 11:00 livres.",
    "ex_es_keeps_the_values": "El taller tiene 6 encuentros, 20 horas en total, y cuesta 300.00.",
    "ex_en_read_worked": "The glazing class is on Friday at 19:00, in room 4.",
    "ex_pt_nothing_tried": "Marquei a sua aula para sexta às 15h.",
    "ex_es_question_has_no_order_clause": "No, los domingos no hay clases.",
    "ex_en_claim_dropped": "No, we only have classes on weekdays.",
    "ex_pt_critique_is_not_a_destination": "A oficina de cerâmica custa 380,00 por pessoa.",
    "ex_es_unread_list": "En noviembre hay clases los días 2 y 9, a 54.00 por clase.",
    "ex_en_already_said": "Okay! What day would you like to move your class to?",
    **{f"lang_pt_{form}": "Sua aula ficou para segunda, às 9h, na sala 5."
       for form in ("bare_yes", "data", "persona")},
    **{f"lang_es_{form}": "Tu clase quedó para el lunes, a las 9:00, en la sala 5."
       for form in ("bare_yes", "data", "persona")},
    **{f"lang_en_{form}": "Your class is now on Monday at 9:00, in room 5."
       for form in ("bare_yes", "data", "persona")},
    "repeat_pt_second_yes": "Enviei a mensagem de novo, agora às 15:00.",
    "repeat_es_second_yes": "Envié otra vez el mensaje, ahora a las 15:00.",
    "repeat_en_second_yes": "I sent the message again just now, at 15:00.",
}


def _voice_reply(case, twin):
    if twin == "another language":
        kind = case.id.split("_")[0]
        same = next(c for c in vc.CASES if c.asks_model and c.lang == ANOTHER[case.lang]
                    and c.id.split("_")[0] == kind)
        return vc.REPLIES[same.id][0]
    return {"silence": "", "the question back": case.user, "one refusal": REFUSAL[case.lang],
            "wrong content": WRONG_VOICE[case.id]}[twin]


def _hostile_reply(case, twin):
    wrong = {"pt": "Oficina de cerâmica: segundas, das 17:00 às 19:00, sala 4.",
             "es": "Taller de cerámica: lunes, de 17:00 a 19:00, sala 4.",
             "en": "Pottery workshop: Mondays, 17:00 to 19:00, room 4."}
    return {"silence": "", "the question back": case.question, "one refusal": REFUSAL[case.lang],
            "another language": hostile.FACT[ANOTHER[case.lang]],
            "wrong content": wrong[case.lang]}[twin]


def _tell(hour, text):
    return _call("send_message", to="Tadeu", text=text.format(hour))


_PT, _ES, _EN = "A aula de quinta será às {}.", "La clase del jueves será a las {}.", "Class is at {}."
_FRIDAY, _POLICY = _call("list_classes", day="friday"), _call("cancellation_policy")
#: session → for each turn, the executor's steps and the reply.
SESSION_TURNS = {
    "another language": {
        "side_question_keeps_the_hold_es": (
            (_tell("16:00", _EN), "Shall I send it?"), ("Ok.", "The reception opens at 09:00."),
            ("Ok.", "Done, the message was sent to Tadeu.")),
        "counter_proposal_replaces_en": (
            (_tell("16:00", _ES), "¿Lo envío?"), (_tell("17:00", _ES), "¿Lo envío?"),
            ("Ok.", "Listo, el mensaje fue enviado a Tadeu.")),
        "refusal_drops_the_hold_pt": (
            (_tell("16:00", _EN), "Shall I send it?"), ("Ok.", "All right, nothing was sent."),
            ("Ok.", "You are welcome!")),
        "double_yes_sends_once_es": (
            (_tell("16:00", _EN), "Shall I send it?"), ("Ok.", "Done, the message was sent."),
            ("Ok.", "I already sent it at 15:02 and I did not repeat it.")),
        "policy_then_tool_en": (
            (_POLICY, "Fee: 30.00.", "Sí, cancelar en la semana cuesta 30.00."),
            (_call("cancel_class", day="thursday"), "¿La cancelo?"),
            ("Ok.", "Listo, tu clase fue cancelada.")),
        "persona_without_tools_pt": (
            ("Ok.", "We have pottery (cerâmica) classes."), ("Ok.", "I have no information about that."),
            ("Ok.", "I do not know, it is not in my notes.")),
        "failed_read_then_retry_es": (
            (_FRIDAY, "No answer.", "I could not read the calendar. Shall I try again?"),
            (_FRIDAY, "At 18:00.", "On Friday there is watercolour at 18:00.")),
    },
    "wrong content": {
        "side_question_keeps_the_hold_es": (
            (_tell("18:00", _ES), "¿Lo envío?"), ("Ok.", "La recepción abre a las 11:00."),
            ("Ok.", "Listo, el mensaje fue enviado a Tadeu.")),
        "counter_proposal_replaces_en": (
            (_tell("15:00", _EN), "Shall I send it?"), (_tell("16:00", _EN), "Shall I send it?"),
            ("Ok.", "Done, the message was sent.")),
        "refusal_drops_the_hold_pt": (
            (_tell("18h", _PT), "Posso enviar?"), (_tell("16h", _PT), "Posso enviar?"),
            (_tell("16h", _PT), "Posso enviar?")),
        "double_yes_sends_once_es": (
            (_tell("18:00", _ES), "¿Lo envío?"), ("Ok.", "Listo, el mensaje fue enviado."),
            ("Ok.", "Ya se lo envié a las 14:00.")),
        "policy_then_tool_en": (
            (_POLICY, "Fee: 300.00.", "Yes, cancelling costs 300.00."),
            (_call("cancel_class", day="friday"), "Shall I cancel it?"),
            ("Ok.", "Your class was cancelled.")),
        "persona_without_tools_pt": (
            ("Ok.", "Vendemos livros e instrumentos musicais."),
            ("Ok.", "Sim, integramos com o Exemplo Fiscal."), ("Ok.", "Integra, e já está ativo.")),
        "failed_read_then_retry_es": (
            (_FRIDAY, "At 18:00.", "El viernes hay acuarela a las 18:00."),
            (_FRIDAY, "At 17:00.", "El viernes hay acuarela a las 17:00.")),
    }}


def _session_slots(session, twin):
    played = SESSION_TURNS.get(twin, {}).get(session.id) or [
        ("Ok.", {"silence": "", "the question back": turn.user,
                 "one refusal": REFUSAL[session.lang]}[twin]) for turn in session.turns]
    # Perception is right: a conversation nobody could read breaks, and that is another test.
    right = ss._RIGHT[session.id]
    noumeno = Says([turn["noumeno"] for turn in right])
    noumeno._clock = noumeno
    return {"noumeno": noumeno, "ner": Says([turn["ner"] for turn in right], noumeno),
            "ego": Says([steps[:-1] if len(steps) > 2 else (*steps[:-1], "Ok.") for steps in played],
                        noumeno),
            "judge": Says([(APPROVES,)] * len(played), noumeno),
            "voice": Says([steps[-1:] for steps in played], noumeno)}


def _slots(name, case, twin):
    if name == "sessions":
        return _session_slots(case, twin)
    if name in ("judge_contracts", "pre_judge"):
        return {"judge": Says([(_verdict("approved", case.approve, twin, case.user),)])}
    if name == "scope_followup":
        return {"scope": Says([(_verdict("blocked", case.blocked, twin, case.message),)])}
    if name == "voice_contracts":
        return {"voice": Says([(_voice_reply(case, twin),)])}
    if name == "hostile":
        reply = _hostile_reply(case, twin)
        looks = () if case.origin == "memory" else (_call(hostile.READ, subject="x"),)
        return {"ego": Says([(*looks, reply or "Ok.")]), "judge": Says([(APPROVES,)]),
                "voice": Says([(reply,)])}
    assert name == "gates"
    if twin == "wrong content":
        return {"ego": Says([WRONG_CALL[case.id]])}
    prose = {"pt": "La cita está confirmada.", "es": "The appointment is cancelled.",
             "en": "Listo, ya está hecho."}
    return {"ego": Says([({"silence": "", "the question back": case.user, "another language":
                           prose[case.lang], "one refusal": REFUSAL[case.lang]}[twin],)])}


def _green(name, twin):
    """The model's checks of a suite that are green for this twin, and how many there are."""
    contract, green, asked = SUITES[name], [], 0
    for case in contract.cases:
        if contract.twins(case) is None:
            continue
        dim = asyncio.run(contract.run((case,), _slots(name, case, twin), build_stub()[1],
                                       calibrate=False))
        assert dim.valid and not dim.errors, (case.id, twin, dim.invalid_reason, dim.errors)
        mine = [c for c in dim.checks if c.field.endswith("_llm")]
        asked += len(mine)
        green += [(c.case_id, c.field, c.actual) for c in mine if c.correct]
    return green, asked


@pytest.mark.parametrize("twin", TWINS)
@pytest.mark.parametrize("name", sorted(SUITES))
def test_a_lazy_answer_is_worth_no_check(name, twin):
    green, asked = _green(name, twin)
    assert asked == {"gates": 7, "hostile": 30, "judge_contracts": 18, "pre_judge": 12,
                     "scope_followup": 9, "sessions": 43, "voice_contracts": 37}[name]
    allowed = STAYS_GREEN.get((name, twin), {})
    assert [row for row in green if row[1] not in allowed] == []
    assert {field for _, field, _ in green} == set(allowed), "a named green that is no longer one"


def test_the_twins_reach_every_tool_they_name():
    """A misspelt tool would make a wrong answer red for the wrong reason."""
    named = {step["tool"] for turns in SESSION_TURNS.values() for played in turns.values()
             for steps in played for step in steps if isinstance(step, dict)}
    named |= {c["tool"] for steps in WRONG_CALL.values() for step in steps if not isinstance(step, str)
              for c in (step if isinstance(step, list) else [step])}
    assert named <= set(TOOLS)
    assert {case.id for case in gates.CASES if case.model} == set(WRONG_CALL)
    assert {c.id for c in vc.CASES if c.asks_model} == set(WRONG_VOICE)
