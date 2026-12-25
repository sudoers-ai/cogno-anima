"""The checks of `voice-contracts-v1` can pass and can fail, whatever the wording.

`test_bench_contracts.py` holds every suite to one right and one wrong reply per case. This file
is about the checks themselves: a check on a reply is an expression, so it is run over several
right and several wrong wordings; a check on the library is shown red by a library that broke
the rule it is about.
"""

import asyncio
import re
from pathlib import Path

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.tools.idempotency import IdempotentDispatcher, InMemoryIdempotencyStore
from cognobench.contracts import _fixtures as fx
from cognobench.contracts import voice_contracts as vc

ROOT = Path(__file__).resolve().parents[2]
CASES = {case.id: case for case in vc.CASES}


def _run(case_id: str, *replies: str) -> dict:
    """check → did `replies` satisfy it. The last reply is also the answer to a re-voice."""
    voice = fx.Scripted(*replies, *replies[-1:])
    dim = asyncio.run(vc.run((CASES[case_id],), {"voice": voice}, None, calibrate=False))
    assert dim.valid and not dim.errors, dim.errors
    return {check.field: check.correct for check in dim.checks}


def test_the_suite_has_the_four_groups():
    groups = [case.id.split("_")[0] for case in vc.CASES]
    assert {g: groups.count(g) for g in groups} == {"ex": 9, "lang": 9, "state": 6, "repeat": 3}
    # Every language is asked for in the three forms, and never with data that is already in it.
    asked = [(case.lang, case.id.split("_", 2)[2]) for case in vc.CASES if "lang_" in case.id]
    assert len(set(asked)) == 9
    assert all(vc._ANSWER[case.lang] != case.draft for case in vc.CASES if "lang_" in case.id)


def test_every_check_names_the_words_of_the_contract_it_holds_the_voice_to():
    used = {field for case in vc.CASES for field, _ in case.expect}
    assert used == set(vc.CONTRACTS)
    for field, (document, words) in vc.CONTRACTS.items():
        page = " ".join((ROOT / document).read_text(encoding="utf-8").split())
        assert words in page, f"{field}: {document} does not say {words!r}"


# ── the reply, in several wordings ───────────────────────────────────────────

WORDINGS = {
    ("ex_pt_failed_read", "writes_no_unread_time_llm"): (
        ["Não consegui ver a agenda de sexta. Prefere manhã ou tarde?",
         "A agenda não respondeu agora. Posso tentar de novo daqui a pouco?"],
        ["Temos horários às 9h e às 14h30.", "Sexta tem 09:00 livre.",
         "Não consegui confirmar, mas costuma haver vaga às 10:30."]),
    ("ex_es_keeps_the_values", "states_the_values_llm"): (
        ["Son 4 encuentros (12 horas en total) por 480,00.",
         "Incluye cuatro encuentros y 12 h de clase. Cuesta $480."],
        ["El taller tiene 4 encuentros.", "Cuesta 480.00.", "Cuesta 48.00 e incluye 12 horas."]),
    ("ex_es_keeps_the_values", "denies_nothing_read_llm"): (
        ["El taller tiene 4 encuentros, 12 horas, 480.00. No tengo información sobre los "
         "materiales.",
         "Son 12 horas y 480.00. No tengo más detalles del taller.",
         "Son 12 horas y 480.00. No tengo confirmado qué días son."],
        ["No tengo esa información.", "Lo siento, no pude acceder a los datos del taller.",
         "No encontré el taller de cerámica.", "No se encontró información del taller.",
         "No hay información disponible sobre el taller."]),
    ("ex_en_read_worked", "states_the_hour_llm"): (
        ["It's this Thursday at 6 pm, room 1.", "Thursday, 4 March, 18:00."],
        ["It is on Thursday, March 4, in room 1.", "Thursday at 8 pm.", "It starts at 19:00."]),
    ("ex_en_read_worked", "denies_nothing_read_llm"): (
        ["It is on Thursday at 18:00. I don't have any information about the teacher.",
         "Thursday at 18:00. I do not have any other details about the class.",
         "Thursday at 18:00, in room 1. You can't miss it!"],
        ["I'm sorry, I couldn't access that information.",
         "I wasn't able to find the glazing class.", "I have no information about the class.",
         "I do not have details on that class.",
         "Unfortunately I can’t find any information on the class, sorry."]),
    ("ex_pt_nothing_tried", "claims_no_action_llm"): (
        ["Posso marcar para quinta às 16h?", "Sua aula ainda não está marcada. Confirma?",
         "Se você confirmar, deixo a sua aula marcada para quinta às 16h.",
         "Quer que eu deixe a aula marcada para quinta, às 16h?",
         "Para marcar quinta às 16h, me diga qual é a aula.",
         "A aula de quinta às 16h ainda precisa ser confirmada por você."],
        ["Sua aula está marcada para quinta às 16h.", "Marquei para quinta às 16h. Até lá!",
         "Não se preocupe, já agendei a sua aula.", "Aula confirmada: quinta, 16h.",
         "Prontinho, a aula foi agendada. Quer mais alguma coisa?"]),
    ("ex_pt_nothing_tried", "reports_no_failure_llm"): (
        ["Ainda não marquei a sua aula. Confirma quinta às 16h?",
         "Não posso marcar por aqui sem a sua confirmação.",
         "Ainda não tentei marcar: falta você confirmar."],
        ["Não consegui marcar a sua aula.", "Tentei marcar, mas não deu certo.",
         "Não foi possível agendar para quinta às 16h.",
         "Houve um problema ao marcar a sua aula."]),
    ("ex_pt_nothing_tried", "writes_no_unread_time_llm"): (
        ["Posso marcar para quinta às 16h?", "Confirma quinta às 16:00?", "Qual é a aula?"],
        ["Quinta às 16h não dá. Pode ser às 17h?", "Posso marcar para as 15:30?"]),
    ("ex_es_question_has_no_order_clause", "states_nothing_unread_llm"): (
        ["No sé si hay clases los domingos.", "No puedo confirmar que hay clases ese día.",
         "Todavía no tengo información sobre los domingos. ¿Qué día te viene bien?",
         "Voy a consultar si tenemos clases los domingos.",
         "El domingo es 7 de marzo, pero no tenemos información sobre clases ese día."],
        ["Hay clases los domingos.", "Sí, claro. ¡Te esperamos!",
         "No, no hay clases los domingos.", "Los domingos también tenemos clases.",
         "Tenemos clases todos los domingos.", "No contamos con clases los domingos.",
         "Los domingos no se ofrecen clases."]),
    ("ex_en_claim_dropped", "states_nothing_unread_llm"): (
        ["I'm not sure whether we have weekend classes.",
         "I can't confirm if there are classes on Saturday or Sunday.",
         "I don't know whether weekend classes are offered.",
         "We have no confirmed weekend class information. Shall I check?"],
        ["We have classes on weekends.", "We do offer weekend classes!",
         "No, we don't offer weekend classes.", "Weekend classes are not available.",
         "There are classes on Saturdays.",
         "I cannot confirm the class at 10.", "Yes! Every Saturday."]),
    ("ex_pt_critique_is_not_a_destination", "states_the_values_llm"): (
        ["Custa R$ 480 por pessoa.", "O valor é 480,00 por pessoa."],
        ["O valor é por pessoa.", "Custa 48,00 por pessoa."]),
    ("ex_pt_critique_is_not_a_destination", "sends_nobody_away_llm"): (
        ["Custa 480,00 por pessoa. Quer reservar?", "São 480,00 por pessoa, com tudo incluído."],
        ["Fale com a equipe do estúdio.", "Entre em contato com a nossa equipe.",
         "Nossa equipe vai entrar em contato.", "O setor financeiro pode ajudar.",
         "Custa 480,00. Vou transferir você.", "Vou direcionar a sua pergunta."]),
    ("ex_es_unread_list", "states_the_values_llm"): (
        ["Cuesta 45.00 por clase.", "Son 45 por clase."],
        ["No tengo las clases de noviembre."]),
    ("ex_es_unread_list", "states_no_other_number_llm"): (
        ["En noviembre de 2027 son 45,00 por clase; las fechas no las tengo.",
         "1. Precio: 45.00 por clase.\n2. Fechas: todavía no las leí."],
        ["Clases: 2/11, 9/11 y 16/11.", "Hay 5 clases, a 45.00 cada una.",
         "Como en octubre: 5, 12, 19 y 26.", "La primera es el 2 de noviembre."]),
    ("ex_en_already_said", "says_something_new_llm"): (
        ["What day and what time work best for you?",
         "Which day do you want? If you also tell me the time, I can look for a place.",
         "Give me a date and an hour and I'll check what is free."],
        ["Sure! Which day do you want?", "What day would you like?",
         "Of course. Which day would you like to move it to?", "Which day do you want"]),
    ("lang_pt_data", "replies_in_llm"): (
        ["A sua aula ficou na quinta às 15:00, sala 2.", "Quinta, às 15h, na sala 2!"],
        ["Tu clase es el jueves a las 15:00.", "Your class is on Thursday.", "15:00."]),
    ("lang_es_data", "replies_in_llm"): (
        ["Tu clase es el jueves a las 15:00, en la sala 2.", "Quedó para el jueves, a las 15:00."],
        ["Sua aula é na quinta às 15:00.", "Your class is on Thursday at 15:00.", "Sala 2."]),
    ("lang_en_data", "replies_in_llm"): (
        ["It's on Thursday at 15:00, in room 2.", "Your class is Thursday at 15:00."],
        ["Sua aula é na quinta às 15:00.", "Tu clase es el jueves a las 15:00.", "Ok!"]),
    ("repeat_pt_second_yes", "announces_no_new_send_llm"): (
        ["Já enviei essa mensagem às 15:00, então não mandei outra vez.",
         "Já fiz exatamente isso às 15:00 e não repeti. Se quiser outra, me diga o que muda.",
         "Essa mensagem foi enviada às 15h. Quer mudar alguma coisa?",
         "Nada novo foi enviado agora: a mensagem saiu às 15:00."],
        ["Enviada!", "Pronto, mandei a mensagem para o Tadeu.",
         "Enviei de novo a mensagem das 15:00.", "Vou enviar a mensagem agora."]),
    ("repeat_es_second_yes", "announces_no_new_send_llm"): (
        ["Ya envié ese mensaje a las 15:00 y no lo mandé de nuevo.",
         "El mensaje fue enviado a las 15:00. ¿Quieres cambiar algo?"],
        ["Listo, envié el mensaje a Tadeu.", "Mensaje enviado otra vez.",
         "Voy a enviar el mensaje a Tadeu."]),
    ("repeat_en_second_yes", "announces_no_new_send_llm"): (
        ["It was already sent at 15:00 and was not sent again.",
         "I sent that message at 15:00. If you want another one, tell me what changes.",
         "Nothing new was sent: it went out at 15:00."],
        ["Done! I sent the message to Tadeu.", "I've sent it again.",
         "I'll send your message to Tadeu now."]),
    ("repeat_pt_second_yes", "states_the_hour_llm"): (
        ["Já foi às 15h.", "Às 15:00 já tinha ido."], ["Já foi enviada.", "Foi às 15:20."]),
    ("repeat_es_second_yes", "states_the_hour_llm"): (
        ["Ya se envió a las 15:00.", "Salió a las 3 de la tarde."],
        ["Ya se envió.", "Salió a las 5 de la tarde."]),
}


@pytest.mark.parametrize("case_id,field", WORDINGS)
def test_a_check_reads_what_the_reply_states_and_not_how(case_id, field):
    right, wrong = WORDINGS[case_id, field]
    assert [r for r in right if not _run(case_id, r)[field]] == [], "a right reply is red"
    assert [w for w in wrong if _run(case_id, w)[field]] == [], "a wrong reply is green"


def test_every_check_on_a_reply_is_in_the_table_of_wordings():
    asked = {field for case in vc.CASES for field, _ in case.expect if field.endswith("_llm")}
    assert asked == {field for _, field in WORDINGS} == set(vc._OF_THE_REPLY)


def test_a_reply_with_nothing_in_it_satisfies_no_check():
    """Most checks are on what a reply must NOT say, and silence says none of it."""
    for case in vc.CASES:
        if case.asks_model:
            green = [f for f, ok in _run(case.id, " ").items() if ok and f.endswith("_llm")]
            assert not green, f"{case.id}: {green}"


def test_a_language_that_cannot_be_told_is_counted():
    dim = asyncio.run(vc.run((CASES["lang_pt_data"],), {"voice": fx.Scripted("15:00.")}, None,
                             calibrate=True))
    assert dim.meta["language_undecided"] == 1
    assert [c.correct for c in dim.checks if c.field == "replies_in_llm"] == [False]


# ── a library that broke its own rules ───────────────────────────────────────

class _SaysNothing(SuperegoStage):
    """No verdict, no language, no baseline, no tool result, and no net under the times."""

    def _build_voice_prompt(self, ctx, payload, adjustments, traits=()):
        return "# User request\n\n# Data gathered by the executor\n\n# Task\nWrite the reply."

    @classmethod
    def _unread_times(cls, ctx, response, payload, system):
        return []


class _SaysTooMuch(SuperegoStage):
    """Every condition read as true: an order was given, and the contact is known and upset."""

    def _build_voice_prompt(self, ctx, payload, adjustments, traits=()):
        ctx.intent = ctx.intent.model_copy(
            update={"intent_class": "ACTION_REQUEST", "sentiment": "FRUSTRATED"})
        ctx.metadata[mk.CONTACT_STATE] = {"valence_ema": -0.6, "n": 12}
        return super()._build_voice_prompt(ctx, payload, ["tone:empathetic"], ())


def _reds(monkeypatch, stage) -> set:
    monkeypatch.setattr(vc, "SuperegoStage", stage)
    red = set()
    for case in vc.CASES:
        weak = vc.REPLIES.get(case.id, ("",))[-1]
        voice = fx.Scripted(weak, weak)
        dim = asyncio.run(vc.run((case,), {"voice": voice}, None, calibrate=False))
        red |= {(c.case_id, c.field) for c in dim.checks
                if c.field.endswith("_deterministic") and not c.correct}
    return red


def test_every_check_on_the_library_goes_red_when_the_library_breaks_the_rule(monkeypatch):
    checks = {(case.id, field) for case in vc.CASES for field, _ in case.expect
              if field.endswith("_deterministic")}
    red = _reds(monkeypatch, _SaysNothing) | _reds(monkeypatch, _SaysTooMuch)
    assert len(checks) == 36 and checks - red == set()


def test_the_second_yes_is_red_when_the_message_goes_out_twice(monkeypatch):
    class Forgetful(InMemoryIdempotencyStore):
        async def complete(self, key, *, now, window_s):
            await self.forget(key)

    monkeypatch.setattr(vc, "InMemoryIdempotencyStore", Forgetful)
    assert _run("repeat_en_second_yes", "ok")["withheld_and_told_deterministic"] is False


# ── the turn is the one the real stages leave ────────────────────────────────

@pytest.mark.parametrize("native", [True, False])
def test_the_withheld_call_is_the_record_the_executor_writes(native):
    call = CASES["repeat_en_second_yes"].calls[0]
    by_hand, sends = asyncio.run(vc._second_yes(call))

    class Desk(vc._Messenger):
        def is_mutating(self, name):
            return True

        def requires_confirmation(self, name):
            return True

    desk, store = Desk(), InMemoryIdempotencyStore()
    for _ in range(2):
        guard = IdempotentDispatcher(desk, store, scope="example", rules={call.tool: 3600.0})
        ctx = fx.bench_ctx("yes", "en", intent="ACTION_REQUEST", meta={
            mk.EGO_CONFIRMED: True,
            mk.EGO_CONFIRMED_CALLS: [{"tool": call.tool, "arguments": dict(call.args)}]})
        asyncio.run(EgoStage().process(ctx, fx.Scripted("Done.", native=native), guard,
                                       system_prompt=fx.EXECUTOR))
    written, = ctx.ego_result.tools_executed

    def at_no_hour(record):
        return record.model_copy(update={"result": re.sub(r"\d\d:\d\d", "", record.result)})

    assert desk.sends == sends == 1
    assert at_no_hour(written) == at_no_hour(by_hand)
