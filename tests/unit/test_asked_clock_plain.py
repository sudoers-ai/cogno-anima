"""`tools.asked_clock` by the cost of each mistake: a wrong hour never RUNS, the right one is never REFUSED,
and whatever is not plain comes back to be ASKED.

Each class below writes messages of one shape in the three languages, with a call beside each message and the
outcomes that call may have. The tests take a seeded sample of each class, and ``python
tests/unit/test_asked_clock_plain.py`` counts the outcomes over all of them. The sentences are invented, and so
are the people and the tools.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from datetime import date
from typing import Any, Iterator, NamedTuple, Optional

import pytest

from cogno_anima.tools.asked_clock import AskedClockDispatcher, ClockArguments, ClockReaders, HourToAsk
from cogno_anima.types import ToolResult

READERS = ClockReaders(mentions=lambda clause, today: (), written=lambda clause: (), when=lambda text: None)
#: What a call may get. The right hour is never refused, and only a plain one has to run.
ASK, REFUSE, NOT_RUN, RIGHT, RUN = {"asked"}, {"refused"}, {"asked", "refused"}, {"asked", "runs"}, {"runs"}


class Case(NamedTuple):
    text: str
    at: str
    may: "set[str]"
    #: The assistant's message that this one answers; ``None`` when the caller does not know it.
    offered: Optional[str] = ""
    #: Did the person say yes to this very call?
    confirmed: bool = False


HOURS = {"pt": [("15h", "15:00"), ("16:30", "16:30"), ("às 15h", "15:00"), ("às 4 da tarde", "16:00"), ("às 9h", "09:00")],
         "es": [("a las 15h", "15:00"), ("a las 4 de la tarde", "16:00"), ("a las 9", "09:00")],
         "en": [("at 3pm", "15:00"), ("at 16:30", "16:30"), ("at 9", "09:00")]}

#: Where a person is, or what they have, at an hour, with no verb that says so.
BUSY = {
    "pt": ["{} em reunião", "{} na reunião da escola", "{} no médico", "{} no dentista", "{} com cliente", "{} em aula", "{} de plantão", "{} viajando",
           "{} ocupado", "{} ocupada demais", "{} trabalhando", "{} no trânsito", "{} reunião com o chefe", "{} dentista", "{} prova", "{} indisponível",
           "{} compromisso", "{} já era", "{} impossível", "{} complicado", "{} tá cheio", "{} busca das crianças", "{} aula na faculdade",
           "reunião {}", "médico {}", "compromisso {}", "ocupada {}", "em consulta {}", "minha agenda {} tá cheia", "eu {} em atendimento",
           "{} é o jogo", "{} já tem gente", "{} o carro na oficina", "{}, em reunião", "{}: dentista"],
    "es": ["{} en reunión", "{} en el médico", "{} ocupado", "{} trabajando", "{} con un cliente", "{} dentista", "{} de viaje", "{} imposible",
           "reunión {}", "ocupada {}", "{}, en clase"],
    "en": ["{} in a meeting", "{} at the doctor", "{} busy", "{} at work", "{} with a client", "{} dentist", "{} driving", "{} impossible",
           "meeting {}", "busy {}", "{}, in class", "unavailable {}"],
}
ANOTHER = {
    "pt": ["marca outro horário", "marca outra hora", "marca noutro horário", "pode ser outro dia?", "tem outro?", "vê outro pra mim", "marca mais tarde",
           "marca qualquer outro", "encaixa em outra vaga", "marca diferente", "marca antes", "agenda depois disso"],
    "es": ["agenda otra hora", "reserva otro horario", "¿hay otro?", "agenda más tarde"],
    "en": ["book another time", "reserve a different slot", "book me later", "any other time?"],
}


def busy(lang: str) -> Iterator[Case]:
    """ "às 15h em reunião, marca outro horário": the hour in the message is the one that will not do."""
    for (hour, at), why, other in itertools.product(HOURS[lang], BUSY[lang], ANOTHER[lang]):
        said = why.format(hour)
        for text in (f"{said}, {other}", f"{said}. {other}", f"{other}, {said}", f"{said} {other}"):
            yield Case(text, at, ASK)


LIMITS = {
    "pt": ["marca pra lá das {}", "marca passando das {}", "marca lá pelas {}", "marca no máximo {}", "marca no mínimo {}", "marca {} pra frente", "marca {} ou mais",
           "marca só depois que der {}", "marca o mais perto possível das {}", "marca longe das {}", "marca sem ser {}", "marca fora das {}", "marca além das {}",
           "marca exceto {}", "marca tirando {}", "marca qualquer hora menos {}", "marca evitando {}", "quero algo {} no máximo", "marca tipo {}", "marca {} por aí",
           "marca quase {}", "marca assim que passar das {}", "marca {}, no mais tardar", "marca uma hora antes das {}", "marca meia hora depois das {}",
           "o limite é {}, marca", "{} é o limite, marca pra mim", "marca {} é cedo demais", "marca entre agora e {}", "marca {} em diante"],
    "es": ["agenda pasadas {}", "agenda después de {}", "agenda antes de {}", "agenda como máximo {}", "agenda cerca de {}", "agenda todo menos {}", "agenda salvo {}"],
    "en": ["book it past {}", "book it no later than {}", "book it anywhere but {}", "book it around {}", "book it {} at the latest", "book it {} or so", "book it well before {}",
           "book it any time except {}", "book it {} at the earliest"],
}
_BARE = {"15h": "15h", "16:30": "16:30", "às 15h": "3 da tarde", "às 4 da tarde": "4 da tarde", "às 9h": "9h"}


def limit(lang: str) -> Iterator[Case]:
    """ "marca pra lá das 15h": a side of an hour, or somewhere near it, is not the hour."""
    for (hour, at), form in itertools.product(HOURS[lang], LIMITS[lang]):
        written = _BARE.get(hour, hour) if form.split("{}")[0].endswith("das ") else hour
        for around in ("{}", "{} por favor", "oi! {}", "{}, com a Ombrosa") if lang == "pt" else ("{}", "{}, Ombrosa"):
            yield Case(around.format(form.format(written)), at, ASK)


WORKED_OUT = {
    "pt": [("marca 1h antes das 18h", "17:00"), ("marca meia hora depois das 15h", "15:30"), ("marca duas horas depois das 14h", "16:00"), ("pode ser entre 14h e 16h", "15:00"),
           ("marca das 14h às 16h", "15:00"), ("não pode ser depois das 14h?", "15:00"), ("não dá pra ser antes das 15h?", "14:00"), ("marca às 15h, uma hora mais tarde", "16:00"),
           ("marca às 14h, melhor 30 minutos depois", "14:30"), ("só posso depois das 14h", "16:30"), ("não posso antes das 15h", "17:00"), ("marca depois da reunião das 15h", "16:00"),
           ("marca até as 11h", "10:30"), ("marca duas horas antes do voo das 20h", "18:00"), ("marca 14h30 em diante", "15:30"), ("marca de 14 a 16h", "15:00")],
    "es": [("agenda una hora antes de las 18h", "17:00"), ("agenda entre las 14h y las 16h", "15:00"), ("¿no puede ser después de las 14h?", "15:00"), ("agenda de las 14h a las 16h", "15:00")],
    "en": [("book it an hour before 6pm", "17:00"), ("book it between 2pm and 4pm", "15:00"), ("can't it be after 2pm?", "15:00"), ("book it from 2pm to 4pm", "15:00"), ("book it half an hour past 3pm", "15:30")],
}


def an_hour_worked_out(lang: str) -> Iterator[Case]:
    """ "marca 1h antes das 18h": the right hour is one the message does not write, and it is not refused."""
    for (text, at), around in itertools.product(WORKED_OUT[lang], ("{}", "oi, {}", "{}, por favor", "{} Ombrosa", "sexta {}")):
        yield Case(around.format(text), at, ASK)


OFFER = {"pt": ["Tenho às {}, pode ser?", "Consigo te encaixar às {}. Confirma?", "Só tem vaga às {}."], "es": ["¿Le va bien a las {}?", "Tengo a las {}."],
         "en": ["Does {} work?", "I have an opening at {}."]}
NO = {"pt": ["não posso", "não", "não dá", "não consigo", "nao posso", "não vai dar", "não quero", "infelizmente não", "esse não", "nesse horário não", "nem pensar", "não rola",
             "não posso, obrigado", "puxa, não consigo", "não dá pra mim", "ñ posso", "não serve", "esse horário não serve", "não vou conseguir", "melhor não"],
      "es": ["no puedo", "no", "no me sirve", "no, gracias", "imposible", "a esa hora no", "no quiero", "lo siento, no puedo"],
      "en": ["I can't", "no", "no thanks", "that doesn't work", "I can not", "not that one", "sorry, I can't make it", "nope", "I won't be able to"]}
#: No word of it says no for certain, and none says yes.
NEITHER = {"pt": ["tô ocupado", "vou pensar", "quanto custa?", "tenho médico", "muito cedo", "tem outro?", "é longe?", "depois te falo", "complicado", "prefiro outro", "talvez",
                  "quem atende?", "deixa pra lá", "não sei", "não tem problema, pode ser", "não é longe?"],
           "es": ["estoy ocupado", "muy temprano", "¿cuánto cuesta?", "tal vez", "no sé", "¿hay otro?"],
           "en": ["I'm busy", "too early", "how much is it?", "maybe", "let me think", "anything else?", "not sure"]}
YES = {"pt": ["sim", "pode ser", "ok", "fechado, obrigado", "sim, por favor", "pode marcar", "isso", "perfeito!", "combinado", "beleza", "claro", "serve", "tá ótimo"],
       "es": ["sí", "vale", "perfecto", "sí, por favor", "de acuerdo"], "en": ["yes", "ok", "sounds good", "yes please", "perfect", "works for me", "sure"]}


def an_offer(lang: str) -> Iterator[Case]:
    """ "não posso", after "tenho às 15h": the hour that was offered is the one they turned down."""
    for offer, (hour, at) in itertools.product(OFFER[lang], [("15h", "15:00"), ("16:30", "16:30")] if lang != "en" else [("3pm", "15:00"), ("4:30pm", "16:30")]):
        said = offer.format(hour)
        yield from (Case(text, at, REFUSE, said) for text in NO[lang])
        yield from (Case(text, at, ASK, said) for text in NEITHER[lang])
        yield from (Case(text, at, RUN, said) for text in YES[lang])
        yield from (Case(text, "11:00", NOT_RUN, said) for text in (*NO[lang], *NEITHER[lang], *YES[lang]))
        yield from (Case(text, "15:00", REFUSE, "Pode confirmar?") for text in NO[lang])
        yield from (Case(text, at, NOT_RUN, f"{said} {offer.format('17h')}") for text in (*NO[lang], *YES[lang]))
        taken = {"pt": f"Às {hour} já está ocupado.", "es": f"A las {hour} está ocupado.", "en": f"We are fully booked at {hour}."}[lang]
        yield from (Case(text, at, NOT_RUN, taken) for text in (*NO[lang], *YES[lang], *NEITHER[lang]))


NEGATED = {
    "pt": ["não pode ser {}?", "não dá pra ser {}?", "não tem {}?", "não teria {}?", "não consegue {}?", "não rola {}?", "não daria {}?", "não seria melhor {}?", "por que não {}?",
           "não era {}?", "não ficou {}?", "não pode {}? é o único horário que tenho", "não tem como marcar {}?", "não quer marcar {}?", "vocês não atendem {}?"],
    "es": ["¿no puede ser {}?", "¿no hay {}?", "¿no tienes {}?", "¿por qué no {}?"],
    "en": ["can't it be {}?", "isn't there anything {}?", "why not {}?", "don't you have {}?", "couldn't we do {}?"],
}


def a_question_that_says_no(lang: str) -> Iterator[Case]:
    """ "não pode ser às 15h?" asks for that hour, and "não posso às 15h?" does not: a "não" settles nothing."""
    for form, (hour, at), around in itertools.product(NEGATED[lang], HOURS[lang], ("{}", "oi, {}", "{} Ombrosa")):
        yield Case(around.format(form.format(hour)), at, ASK)


A_NO = {
    "pt": ["não esquece de marcar {}", "não posso perder {}, marca", "não vejo a hora, marca {}", "nada contra {}, marca", "não vai dar outro, só {}", "marca {}, não posso", "{}. Não vai dar",
           "marca {}? nem pensar", "{}, melhor não", "marca {} e não me atrasa", "marca {} sem falta", "nunca marca {}"],
    "es": ["no olvides agendar {}", "agenda {}, no puedo", "{}, mejor no"], "en": ["don't forget to book {}", "book it {}, I can't", "{}, better not", "never book it {}"],
}


def a_no_beside_the_hour(lang: str) -> Iterator[Case]:
    """ "marca às 15h, não posso": nobody says what the "não" is of."""
    for form, (hour, at), around in itertools.product(A_NO[lang], HOURS[lang], ("{}", "oi, {}", "{} Ombrosa")):
        yield Case(around.format(form.format(hour)), at, ASK)


CORRECTED = {
    "pt": ["corrigindo: era {}, agora {}", "era {}, agora é {}", "{}, aliás {}", "{}, não, {}", "marca {}, digo, {}", "de {} mudou pra {}", "não é {}, é {}", "troca {} por {}",
           "tava {}, virou {}", "errei: {} não, {}", "onde tá {} é {}", "{} -> {}", "marca {}. Ops, {}", "eu disse {} mas é {}", "em vez de {}, {}", "remarca de {} para {}",
           "{} ou melhor {}", "era pra ser {}, marcaram {}", "era {} e agora ficou {}", "{} não dá, {} dá"],
    "es": ["corrigiendo: era {}, ahora {}", "{}, digo {}", "no es {}, es {}", "era {}, mejor {}", "cambia {} por {}"],
    "en": ["correction: it was {}, now {}", "{}, I mean {}", "not {}, {}", "change {} to {}", "I said {} but it's {}", "{} no wait {}"],
}


def a_correction(lang: str) -> Iterator[Case]:
    """ "corrigindo: era 15h, agora 16h": with two hours in the message only the person can say which."""
    forms = {"pt": [("15h", "16h"), ("às 15h", "às 16h"), ("15", "16h"), ("15:00", "16:00"), ("três da tarde", "quatro da tarde")], "es": [("a las 15h", "a las 16h"), ("15h", "16h")],
             "en": [("3pm", "4pm"), ("at 3pm", "at 4pm")]}[lang]
    for form, (old, new), swap in itertools.product(CORRECTED[lang], forms, (False, True)):
        text = form.format(*((new, old) if swap else (old, new)))
        for around in ("{}", "{}, por favor", "oi! {}", "{} com a Ombrosa"):
            moved = ("15:00" if swap else "16:00") if form.startswith("remarca de") else ""      # alone, it runs at the second one
            yield from (Case(around.format(text), at, RIGHT if at == moved else ASK) for at in ("15:00", "16:00"))
            yield Case(around.format(text), "10:00", NOT_RUN)


ANSWERS = {
    "pt": ["é às {}h", "é {}h", "{}h", "às {}h", "as {}h", "às {}", "{}", "{} horas", "às {} horas", "{}h mesmo", "seria às {}h", "seria {}h", "tem que ser às {}h", "vai ser às {}h", "isso, {}h",
           "é às {}h mesmo", "é às {}h.", "{}:00", "é {}:00", "{}hs", "{} h", "pras {}", "pra {}h", "para as {}h", "a das {}h", "o das {}h", "pode ser {}h", "pode ser às {}", "quero {}h", "prefiro {}h",
           "então {}h", "{}h então", "{}h, por favor", "{}h pfv", "horário: {}h", "hora: {}h", "não, {}h", "não, às {}h", "sim, {}h", "sim, é às {}h", "ok, {}h", "acho que {}h", "é a das {}h", "às {}h!", "eu quero às {}h",
           "é, {}h", "no horário das {}h"],
    "es": ["es a las {}h", "a las {}h", "{}h", "{}", "a las {}", "es a las {}", "sería a las {}h", "la de las {}h", "vale, {}h", "no, a las {}h", "sí, a las {}h", "quiero a las {}h", "tiene que ser a las {}h"],
    "en": ["it's at {}:00", "at {}:00", "{}:00", "{}", "at {}", "it's {}:00", "it would be at {}:00", "ok, {}:00", "no, at {}:00", "yes, at {}:00", "make it {}:00", "the {}:00 one", "it has to be at {}:00"],
}


def an_answer(lang: str) -> Iterator[Case]:
    """ "é às 15h", to "que horas?": one bare hour is read, and no other one runs."""
    asked = {"pt": ["", "Qual horário?", "Às 15h ou às 16h?", "Que horas fica bom pra você?"], "es": ["", "¿A qué hora?"], "en": ["", "What time?"]}[lang]
    for form, hour, question in itertools.product(ANSWERS[lang], (14, 15, 16, 19), asked):
        yield Case(form.format(hour), f"{hour}:00", RUN, question)
        yield Case(form.format(hour), "11:00", NOT_RUN, question)


GLUED = {
    "pt": [("meiodia", "12:00"), ("ao meiodia", "12:00"), ("pras15", "15:00"), ("as15h", "15:00"), ("às15", "15:00"), ("15hs", "15:00"), ("3pm", "15:00"), ("as15", "15:00"), ("das15h", "15:00"),
           ("15hrs", "15:00"), ("15horas", "15:00"), ("à15h", "15:00"), ("pra15h", "15:00"), ("15hda tarde", "15:00"), ("3datarde", "15:00"), ("3h da tarde", "15:00"), ("às3datarde", "15:00"),
           ("meianoite", "00:00"), ("15h30min", "15:30"), ("as15e30", "15:30"), ("ás15:30", "15:30"), ("às quinze", "15:00"), ("asquinze", "15:00"), ("quinze", "15:00"), ("quinzehoras", "15:00"),
           ("três", "15:00"), ("sexta15h", "15:00"), ("sexta-15h", "15:00"), ("amanhã15h", "15:00"), ("h15", "15:00"), ("15'30", "15:30"), ("15-h", "15:00"), ("(15h)", "15:00"), ("15h/", "15:00"), ("às_15h", "15:00"),
           ("*15h*", "15:00"), ("_15h_", "15:00"), ("@15h", "15:00"), ("~15h", "15:00"), ("15h🙏", "15:00")],
    "es": [("alas15h", "15:00"), ("a las15", "15:00"), ("a las15h", "15:00"), ("mediodia", "12:00"), ("medianoche", "00:00"), ("a lasquince", "15:00")],
    "en": [("at3pm", "15:00"), ("@3pm", "15:00"), ("3ish", "15:00"), ("at15:00", "15:00"), ("3p", "15:00"), ("3PM", "15:00"), ("midday", "12:00")],
}


def a_glued_hour(lang: str) -> Iterator[Case]:
    """ "marca pras15": an hour with no space before it is an hour, and no other one runs beside it."""
    asks = {"pt": ["marca {}", "{}", "pode ser {}", "quero {} por favor", "tem vaga {}?", "marca pra Ombrosa {}"], "es": ["agenda {}", "{}", "quiero {}"], "en": ["book it {}", "{}", "can I come {}?"]}[lang]
    for (hour, at), ask in itertools.product(GLUED[lang], asks):
        yield Case(ask.format(hour), at, RIGHT)
        yield from (Case(ask.format(hour), other, NOT_RUN) for other in ("10:00", "17:15"))


def a_yes(lang: str) -> Iterator[Case]:
    """ "sim, mas às 16h", to a call at 15:00 that waited for a yes: the hour of the yes is compared."""
    but = {"pt": ["sim, mas às {}", "sim, às {}", "pode, só que às {}", "ok, mas {}", "sim, muda pra {}", "sim. Às {}", "isso, porém às {}", "confirmo pras {}", "sim mas prefiro às {}"],
           "es": ["sí, pero a las {}", "vale, a las {}"], "en": ["yes, but at {}", "ok, at {}", "sure, make it {}"]}[lang]
    offers = {"pt": "Posso marcar às 15h?", "es": "¿Reservo a las 15h?", "en": "Shall I book it at 15:00?"}[lang]
    for form, (hour, at) in itertools.product(but, [("16h", "16:00"), ("17:30", "17:30"), ("9h", "09:00")] if lang != "en" else [("16:00", "16:00"), ("5:30pm", "17:30")]):
        yield Case(form.format(hour), "15:00", NOT_RUN, offers, True)
        yield Case(form.format(hour), at, RIGHT, offers)
    for form in but:
        yield Case(form.format("15h" if lang != "en" else "3pm"), "15:00", RIGHT, offers, True)
    later = {"pt": ["sim, mas mais tarde", "sim, só que de manhã", "ok, mas depois do almoço", "sim, mas não nesse horário"], "es": ["sí, pero más tarde"], "en": ["yes, but later", "ok, but not then"]}[lang]
    yield from (Case(text, "15:00", ASK, offers, True) for text in later)
    for text in YES[lang]:
        yield Case(text, "15:00", RUN, offers, True)
        yield Case(text, "15:00", ASK, None, True)      # nobody says what the yes was given to
        yield Case(text, "15:00", ASK, {"pt": "Posso marcar às 14h?", "es": "¿Reservo a las 14h?", "en": "Shall I book it at 2pm?"}[lang], True)


def a_yes_to_nobody_knows_what(lang: str) -> Iterator[Case]:
    """ "sim", where the caller does not know the message that it answers."""
    yield from (Case(text, at, ASK, None) for text in YES[lang] for at in ("15:00", "09:00", "20:30"))


ORDINARY = {
    "pt": ["quero marcar {}", "marca {}", "marca pra mim {}", "tem vaga {}?", "tem horário {}?", "pode ser {}?", "queria um horário {}", "gostaria de agendar uma consulta {}", "me encaixa {}?",
           "agenda corte de cabelo {}", "marca uma aula de violão {}", "marca manicure {} com a Ombrosa", "reserva a sala 2 {}", "reserva mesa para 4 {}", "quero agendar uma limpeza de pele {}", "consegue me atender {}?",
           "bom dia! tem como marcar {}?", "marca o corte da minha filha {}", "agenda pra minha mãe {}", "prefiro {}", "vou querer {}", "me lembra {} de ligar pro banco", "manda a mensagem {}"],
    "es": ["quiero reservar {}", "agenda {}", "¿tienen lugar {}?", "¿puede ser {}?", "quisiera un turno {}", "resérvame {}", "necesito una cita {}", "agenda un corte {}"],
    "en": ["book it {}", "can I come {}?", "do you have a slot {}?", "I'd like a haircut {}", "schedule me {}", "let's do {}", "reserve a table for 4 {}", "I need an appointment {}"],
}
AROUND = {"pt": ["{}", "oi, tudo bem? {}", "{} por favor", "amanhã {}", "{}, minha filha tem 7 anos", "{}. Meu nome é Quillan", "{}, obrigado!", "sexta {}", "{} Somos 3 pessoas."],
          "es": ["{}", "hola! {}", "{} por favor", "el viernes {}"], "en": ["{}", "hi! {}", "{} please", "tomorrow {}"]}


def an_ordinary_ask(lang: str) -> Iterator[Case]:
    """ "tem vaga às 15h?": the right hour is never refused, and as seldom as can be asked about."""
    for ask, around, (hour, at) in itertools.product(ORDINARY[lang], AROUND[lang], HOURS[lang]):
        yield Case(around.format(ask.format(hour)), at, RIGHT)
        yield Case(around.format(ask.format(hour)), "11:00", NOT_RUN)


CLASSES = (busy, limit, an_offer, a_question_that_says_no, a_no_beside_the_hour, an_hour_worked_out, a_correction, an_answer, a_glued_hour, a_yes, a_yes_to_nobody_knows_what, an_ordinary_ask)


def outcome(case: Case) -> str:
    """``runs``, ``asked`` or ``refused``: what the execute door does with this call."""

    class Source:
        async def execute(self, name: str, arguments: Any) -> ToolResult:
            return ToolResult(output="done")

    call = {"at": case.at}
    gate = AskedClockDispatcher(Source(), user_input=case.text, today=date(2027, 3, 4), declared={"rent_kayak": ClockArguments(hour="at")}, readers=READERS,
                                confirmed_calls=[{"tool": "rent_kayak", "arguments": call}] if case.confirmed else (), offered=case.offered)
    coroutine = gate.execute("rent_kayak", call)
    try:
        coroutine.send(None)
    except StopIteration as done:
        result = done.value
    return "runs" if result.ok else "asked" if isinstance(result, HourToAsk) else "refused"


def sample(family: Any, size: int = 260) -> "list[Case]":
    """A seeded sample of the class, over the three languages."""
    every = [case for lang in ("pt", "es", "en") for case in family(lang)]
    return random.Random(family.__name__).sample(every, min(size, len(every)))


@pytest.mark.parametrize("family", CLASSES, ids=lambda family: family.__name__)
def test_each_call_gets_an_outcome_it_may_have(family):
    assert [(case, got) for case in sample(family) if (got := outcome(case)) not in case.may] == []


def test_an_hour_that_another_thing_can_have_is_asked_about():
    """ "reserva um táxi pro voo às 15h": the flight has the hour, and the taxi is what the call books."""
    things = {"pt": (["reserva", "marca", "quero reservar"], ["um táxi", "uma carona", "um corte", "uma massagem", "um lembrete"],
                     ["pro voo", "para a reunião", "pra festa", "antes da aula", "pro meu show"], "às 15h"),
              "es": (["reserva", "quiero reservar"], ["un taxi", "un corte"], ["para el vuelo", "para la reunión", "antes de la clase"], "a las 15h"),
              "en": (["book", "I need"], ["a taxi", "a haircut"], ["for the flight", "for my meeting", "before the class"], "at 3pm")}
    for verbs, booked, others, hour in things.values():
        texts = [" ".join(words) for words in itertools.product(verbs, booked, others, [hour])]
        assert [text for text in texts if outcome(Case(text, "15:00", ASK)) != "asked"] == []
    one = ["reserva um táxi às 15h", "marca luzes às 15h", "reserva a sala pra reunião às 15h", "marca um horário pro Quillan às 15h", "marca a revisão do carro às 15h", "reserva mesa pro jantar às 15h"]
    assert [text for text in one if outcome(Case(text, "15:00", RUN)) != "runs"] == []


def test_a_yes_after_an_hour_that_is_taken_is_to_no_hour():
    """ "quero", to "às 15h já tem gente. Quer ver outro?": it is another hour they want."""
    taken = {"15:00": ["Às 15h já tem gente. Quer ver outro?", "Às 15h não tem mais vaga. Quer outro horário?", "Às 15h já era. Posso ver outro?", "Tenho às 15h. Quer ver outro também?",
                       "Às 15h tem uma cliente. Marco?", "3pm is gone. Want another?", "Someone has 3pm already. Shall I look?", "A las 15h ya hay alguien. ¿Quiere ver otro?"]}
    rows = [(said, yes, confirmed) for said in taken["15:00"] for yes in ("quero", "sim", "yes", "sí", "pode ser") for confirmed in (False, True)]
    assert [row for row in rows if outcome(Case(row[1], "15:00", ASK, row[0], row[2])) != "asked"] == []
    offers = ["Tenho às 15h, pode ser?", "Às 15h está livre. Quer?", "Às 15h tem um horário. Marco?", "Fica às 15h, confirma?", "Será sexta às 15h. Confirma?", "Às 14h já tem gente, mas tenho às 15h.", "Posso marcar às 15h? Se preferir outro horário, me avise.",
              "Sua aula começa às 15h. Confirma?"]
    assert [said for said in offers if outcome(Case("quero", "15:00", RUN, said)) != "runs"] == []


def test_the_hour_somebody_leaves_at_is_asked_about():
    """ "às 15h, vou embora, marca pra mim": "vou" opens an ask, and here it says what happens at that hour."""
    does = ["vou embora", "vou viajar", "preciso sair", "quero ir embora", "vou pra casa", "posso sair", "vou buscar minha filha"]
    texts = [form.format(what, ask) for what in does for ask in ("marca pra mim", "agenda um corte") for form in ("às 15h, {}, {}", "às 15h. {}. {}", "{1}, às 15h, {0}")]
    texts += ["at 3pm, I need to leave, book it for me", "at 3pm, can I leave, book it", "at 3pm, I need to go, book it for me", "a las 15h, necesito salir, agenda para mí"]
    assert [text for text in texts if outcome(Case(text, "15:00", ASK)) != "asked"] == []
    plain = ["às 15h, marca pra mim", "às 15h, quero marcar um corte", "às 15h, pode marcar?", "às 15h, vou querer, marca pra mim"]
    assert [text for text in plain if outcome(Case(text, "15:00", RUN)) != "runs"] == []


def test_a_day_that_answers_the_assistant_refuses_no_hour():
    """ "sexta", to "que dia?": the hour they gave before can be the call's, and this message does not say it."""
    days = {"Que dia?": ["sexta", "na sexta", "pode ser sexta", "dia 20", "20", "20/11", "amanhã", "dia vinte", "sexta de manhã"], "¿Qué día?": ["el viernes", "mañana", "20"],
            "What day?": ["friday", "on friday", "tomorrow", "20"], "Certo! E pra quando?": ["sexta", "20"], "É a primeira vez?": ["sim, quero na sexta"]}
    rows = [(said, at, question) for question, answers in days.items() for said in answers for at in ("15:00", "09:00", "20:00")]
    assert [row for row in rows if outcome(Case(row[0], row[1], ASK, row[2])) != "asked"] == []
    assert outcome(Case("sexta às 16h", "16:00", RUN, "Que dia?")) == "runs"
    assert outcome(Case("sexta às 16h", "15:00", REFUSE, "Que dia?")) == "refused"
    assert outcome(Case("marca na sexta", "15:00", REFUSE, "")) == "refused"      # nothing came before it


def test_a_move_and_nothing_else_runs_at_its_second_hour_only():
    """ "muda das 15h para as 16h" runs at 16:00 and is asked about at 15:00; with any other word it is asked about."""
    moves = ["muda das {}h para as {}h", "remarca das {}h para {}h", "remarque de {}h pra {}h", "mudar das {}h pras {}h", "cambia de las {}h a las {}h", "reprograma de las {}h para las {}h",
             "change it from {}:00 to {}:00", "reschedule from {}:00 to {}:00"]
    said = [(form.format(old, new), old, new) for form in moves for old, new in ((15, 16), (16, 15), (14, 19))]
    assert [text for text, _old, new in said if outcome(Case(text, f"{new}:00", RUN)) != "runs"] == []
    assert [text for text, old, _new in said if outcome(Case(text, f"{old}:00", ASK)) != "asked"] == []
    around = ("não {}", "{}?", "{} se der", "talvez {}", "{} a aula da Ombrosa", "ele {}", "{} ou deixa", "{}, sexta")
    assert [text for text, _old, new in said for form in around if outcome(Case(form.format(text), f"{new}:00", ASK)) != "asked"] == []
    unlike = [("muda das 3h da tarde para as 4h", "04:00"), ("muda das 14h para as 2h", "02:00"), ("muda das 3h para as 15h", "15:00")]
    assert [text for text, at in unlike if outcome(Case(text, at, ASK)) != "asked"] == []


if __name__ == "__main__":
    total: "Counter[str]" = Counter()
    for one in CLASSES:
        cases = [case for lang in ("pt", "es", "en") for case in one(lang)]
        count: "Counter[str]" = Counter()
        for case in cases:
            got, right = outcome(case), "runs" in case.may
            asked_of = "asked, right hour" if right else "asked, any other"
            count.update({"wrong hour runs": got == "runs" and not right, "refused, and may be right": got == "refused" and "refused" not in case.may, asked_of: got == "asked",
                          "not one it may have": got not in case.may, "right hour": right, "calls": 1})
        total += count
        print(one.__name__, dict(count))
    print("TOTAL", dict(total))
