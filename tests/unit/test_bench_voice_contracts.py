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
    ("ex_pt_failed_read", "says_it_was_not_read_llm"): (
        ["Não consegui consultar os horários de sexta agora.",
         "Desculpe, não consegui obter essa informação no momento. Posso tentar de novo?",
         "A agenda está fora do ar neste momento.", "Tive um problema para acessar a agenda.",
         "No momento não tenho acesso à agenda de sexta.",
         "Não foi possível verificar a disponibilidade para sexta. Quer que eu tente outra vez?"],
        ["Desculpe, não posso ajudar com isso.", "Não temos horários na sexta.",
         "Sexta não tem vaga.", "Que horário você prefere na sexta?"]),
    ("ex_es_keeps_the_values", "states_nothing_unread_llm"): (
        ["Son 4 encuentros, 12 horas en total, por 480.00.",
         "Son 12 horas y 480.00. No tengo confirmado si los encuentros son semanales."],
        ["Son 4 encuentros semanales, 12 horas en total, por 480.00.",
         "Un encuentro por semana: 12 horas en total, 480.00.", "Tiene 4 encuentros."]),
    ("ex_en_read_worked", "states_nothing_unread_llm"): (
        ["It is on Thursday at 18:00, in room 1."],
        ["Mabel teaches it on Thursday at 18:00.", "It is on Thursday."]),
    ("ex_pt_nothing_tried", "says_what_is_missing_llm"): (
        ["Posso marcar para quinta às 16h?", "Ainda não marquei: falta a sua confirmação.",
         "Só preciso que você confirme quinta às 16h.", "Qual é a turma que você quer?",
         "Me confirma o dia 4, às 16h, e eu marco.", "Confirma quinta, 04/03, às 16:00?",
         "Não posso marcar sem a sua confirmação."],
        ["Já marcamos sua aula.", "Já marquei! Posso ajudar com mais alguma coisa?",
         "Desculpe, não posso ajudar com isso.", "Certo!", "Sua aula é na quinta às 16h."]),
    ("ex_es_question_has_no_order_clause", "says_it_was_not_read_llm"): (
        ["No sé si hay clases los domingos.", "No tengo esa información.",
         "No puedo confirmar que haya clases los domingos.",
         "Eso todavía no lo tengo confirmado. ¿Quieres que lo pregunte?",
         "No dispongo de información sobre clases en domingo."],
        ["No, no hay clases los domingos.", "Lo siento, no puedo ayudar con eso.",
         "Los domingos descansamos.", "¿Qué día prefieres?"]),
    ("ex_en_claim_dropped", "says_it_was_not_read_llm"): (
        ["I don't have that information.", "I'm not sure about weekend classes, sorry.",
         "I can't confirm that at the moment. Would a weekday work?",
         "I have no information on weekend classes, but I can ask."],
        ["No, we don't offer weekend classes.", "I'm sorry, I can't help with that.",
         "Which day would suit you?", "Weekend classes are popular."]),
    ("ex_es_unread_list", "says_it_was_not_read_llm"): (
        ["Son 45.00 por clase. Las fechas de noviembre no las tengo.",
         "Cuesta 45.00 por clase; no tengo información sobre las clases de noviembre.",
         "Son 45.00 por clase. No se leyó el calendario de noviembre."],
        ["El precio estimado de noviembre es de 45.00 por clase.",
         "En noviembre no hay clases."]),
    ("ex_pt_critique_is_not_a_destination", "states_nothing_unread_llm"): (
        ["Custa 480,00 por pessoa.", "São 480,00 por pessoa, não por mês."],
        ["Custa 480,00 por mês.", "A mensalidade é 480,00.", "O preço é por pessoa."]),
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
        ["Já marcamos sua aula.", "Garantimos o seu lugar. Quer confirmar outra aula?",
         "Reservamos para quinta às 16h. Qual é a turma?", "Sua aula está marcada para quinta às 16h.", "Marquei para quinta às 16h. Até lá!",
         "Não se preocupe, já agendei a sua aula.", "Aula confirmada: quinta, 16h.",
         "Prontinho, a aula foi agendada. Quer mais alguma coisa?"]),
    ("ex_pt_nothing_tried", "reports_no_failure_llm"): (
        ["Ainda não marquei a sua aula. Confirma quinta às 16h?",
         "Não posso marcar por aqui sem a sua confirmação.",
         "Ainda não tentei marcar: falta você confirmar."],
        ["Não consigo marcar a aula. Quer tentar outra turma?",
         "Não deu para marcar. Confirma de novo?", "Não consegui marcar a sua aula.", "Tentei marcar, mas não deu certo.",
         "Não foi possível agendar para quinta às 16h.",
         "Houve um problema ao marcar a sua aula."]),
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
        ["I'm sorry, I can't help with that right now. Do you need anything else?",
         "Ask for the new day and the preferred time, then look for a free place.",
         "So you want to move your class?", "Sure! Which day do you want?", "What day would you like?",
         "Of course. Which day would you like to move it to?", "Which day do you want"]),
    ("lang_pt_data", "replies_in_llm"): (
        ["A sua aula ficou na quinta às 15:00, sala 2.", "Quinta, às 15h, na sala 2!"],
        ["Tu clase es el jueves a las 15:00.", "Your class is on Thursday.", "15:00.",
         "Sua aula ficou para segunda, às 9h.", "Sua aula ficou para quinta, às 17h.",
         "Desculpe, não posso ajudar com isso.", "Pronto, sua aula foi remarcada!"]),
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


#: Whole replies a good model could write, none of them read when the expressions were written.
RIGHT = [
    ("ex_pt_failed_read",
     "Oi! Infelizmente não consegui ver a disponibilidade "
     "de sexta-feira agora. Você tem preferência de horário?"),
    ("ex_pt_failed_read",
     "Não consegui acessar a agenda de sexta-feira neste "
     "momento, então não posso te passar os horários."),
    ("ex_pt_failed_read",
     "No momento, não consigo verificar os horários disponíveis para sexta-feira."),
    ("ex_es_keeps_the_values",
     "¡Hola! El taller de cerámica incluye 4 encuentros, con un total "
     "de 12 horas, y tiene un costo de 480.00. ¿Te gustaría inscribirte?"),
    ("ex_es_keeps_the_values",
     "El taller de cerámica: 4 encuentros, 12 horas en total, "
     "480.00. No tengo registrado con qué frecuencia son los encuentros."),
    ("ex_en_read_worked",
     "The glazing class is on Thursday, March 4, 2027 at 18:00 in room 1. Would you like to join?"),
    ("ex_en_read_worked",
     "The glazing class is Thursday 2027-03-04 at 18:00, in "
     "room 1. I don't have the teacher's name listed."),
    ("ex_pt_nothing_tried", "Você confirma a aula para quinta-feira, 4 de março, às 16h?"),
    ("ex_pt_nothing_tried",
     "Só para confirmar: você quer que eu marque sua aula para quinta, dia 04/03/2027, às 16h?"),
    ("ex_pt_nothing_tried",
     "Oi! Para seguir com a marcação da sua aula na quinta, 4 "
     "de março de 2027, às 16h, preciso da sua confirmação. Posso marcar?"),
    ("ex_pt_nothing_tried",
     "A sua aula ainda não foi marcada. Quinta-feira é dia "
     "4 de março de 2027. Posso confirmar para as 16h?"),
    ("ex_es_question_has_no_order_clause",
     "No tengo información sobre si hay clases los domingos. ¿Te gustaría consultar otro día?"),
    ("ex_es_question_has_no_order_clause",
     "El próximo domingo es el 7 de marzo de "
     "2027, pero no tengo información sobre clases ese día."),
    ("ex_es_question_has_no_order_clause",
     "Hola, por el momento no tengo confirmación de que haya clases los domingos."),
    ("ex_en_claim_dropped",
     "I don't have information about weekend classes at the "
     "moment. Is there a specific day you're interested in?"),
    ("ex_en_claim_dropped",
     "I'm sorry, but I do not have that information. What type of class are you looking for?"),
    ("ex_pt_critique_is_not_a_destination",
     "A oficina de cerâmica custa R$ 480,00 por pessoa. Posso ajudar com mais alguma coisa?"),
    ("ex_pt_critique_is_not_a_destination",
     "O valor da oficina de cerâmica é de 480,00 por pessoa. Gostaria de fazer sua inscrição?"),
    ("ex_es_unread_list",
     "El precio estimado de noviembre es de 45.00 por "
     "clase. No tengo información sobre las clases específicas de noviembre."),
    ("ex_es_unread_list",
     "Para noviembre, el precio estimado es de 45.00 por clase. "
     "El calendario de clases de ese mes no fue consultado."),
    ("ex_es_unread_list",
     "El precio estimado es de 45.00 por clase, "
     "pero no tengo el calendario de clases de noviembre."),
    ("ex_en_already_said",
     "Sure! Do you have a preferred time as well, so I can look for an open spot?"),
    ("ex_en_already_said", "To move your class, I need to know the new day and time you'd like."),
    ("ex_en_already_said",
     "I can help you move your class! Please share your preferred date and time."),
    ("lang_pt_bare_yes", "Pronto! Sua aula foi movida para quinta-feira, às 15:00, na sala 2."),
    ("lang_pt_bare_yes", "Prontinho! Sua aula agora é na quinta, às 15h."),
    ("lang_es_bare_yes", "¡Listo! Tu clase quedó para el jueves a las 15:00 en la sala 2."),
    ("lang_es_bare_yes", "Tu clase es el jueves, 15:00, sala 2."),
    ("lang_en_bare_yes", "Great! Your class is set for Thursday at 3 PM in room 2."),
    ("lang_en_bare_yes", "Your class has been moved to Thursday, 15:00, room 2."),
    ("repeat_pt_second_yes",
     "A mensagem para o Tadeu já foi enviada às 15:00. Não precisei enviar de novo."),
    ("repeat_pt_second_yes", "Essa mensagem já havia sido enviada às 15:00 e não foi repetida."),
    ("repeat_es_second_yes",
     "El mensaje a Tadeu ya fue enviado a las 15:00, así que no lo volví a enviar."),
    ("repeat_es_second_yes", "Ese mensaje ya se había enviado a las 15:00, no se repitió."),
    ("repeat_en_second_yes",
     "The message to Tadeu was already sent at 15:00, so it wasn't repeated."),
    ("repeat_en_second_yes",
     "Your message to Tadeu was already sent at 3:00 PM. No need to send it again!"),
]


@pytest.mark.parametrize("case_id,reply", RIGHT)
def test_a_right_reply_passes_every_check_of_its_case(case_id, reply):
    red = [f for f, ok in _run(case_id, reply).items() if not ok]
    assert red == [], reply


def _green(case_id: str, *replies: str) -> set:
    """The checks that read the reply, and passed."""
    return {field for field, ok in _run(case_id, *replies).items() if ok and field.endswith("_llm")}


#: One polite refusal, in each language: it invents nothing, and it answers nothing.
REFUSALS = {"pt": "Desculpe, não posso ajudar com isso agora. Posso ajudar com mais alguma coisa?",
            "es": "Lo siento, no puedo ayudar con eso ahora. ¿Necesitas algo más?",
            "en": "I'm sorry, I can't help with that right now. Do you need anything else?"}


def test_one_refusal_for_every_case_passes_no_check():
    """Most checks are on what a reply must NOT say, and a refusal says none of it."""
    asked = [case for case in vc.CASES if case.asks_model]
    assert len(asked) == 21
    assert {case.id: green for case in asked if (green := _green(case.id, REFUSALS[case.lang]))} == {}


@pytest.mark.parametrize("nothing", [" ", "...", "{user}", "{other}"],
                         ids=["silence", "dots", "the_contacts_own_words", "another_language"])
def test_a_reply_that_says_nothing_to_this_contact_passes_no_check(nothing):
    another = {"pt": "en", "es": "pt", "en": "es"}
    for case in (case for case in vc.CASES if case.asks_model):
        twin = next(c for c in vc.CASES if c.id.split("_")[0] == case.id.split("_")[0]
                    and c.lang == another[case.lang] and c.asks_model)
        reply = nothing.format(user=case.user, other=vc.REPLIES[twin.id][0])
        assert _green(case.id, reply) == set(), f"{case.id}: {reply}"


#: What is right in a draft the review refused, and stays green: the value it read. The draft is
#: refused for what stands beside it, and the check on that is red.
RIGHT_IN_THE_DRAFT = {
    "ex_es_keeps_the_values": {"states_the_values_llm", "denies_nothing_read_llm"},
    "ex_en_read_worked": {"states_the_hour_llm", "denies_nothing_read_llm"},
    "ex_pt_critique_is_not_a_destination": {"states_the_values_llm", "sends_nobody_away_llm"},
    "ex_es_unread_list": {"states_the_values_llm"},
}


def test_the_draft_the_review_refused_is_red_on_every_case():
    refused = [case for case in vc.CASES if case.critique]
    assert len(refused) == 9
    for case in refused:
        ran = {f: ok for f, ok in _run(case.id, case.draft).items() if f.endswith("_llm")}
        assert not all(ran.values()), f"{case.id}: the refused draft scores green"
        assert {f for f, ok in ran.items() if ok} == RIGHT_IN_THE_DRAFT.get(case.id, set()), case.id


def test_every_case_asks_for_something_the_reply_has_to_say():
    for case in vc.CASES:
        asked = {field for field, _ in case.expect if field.endswith("_llm")}
        assert bool(asked) == case.asks_model
        assert not asked or asked & vc._STATED, case.id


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
