"""`tools.asked_clock` over GENERATED sentences: which hours of the day a call may run with.

Each class below is a role an hour can have in a message (the one wanted, one the person is busy with, a
limit, one nobody can read) in the three languages. A class yields every sentence it can write; the
tests take a seeded sample of each and try a call at every half hour of the day against each sentence.
Four things may never happen: a call runs with an hour that is not the one wanted, the right one does not
run, an hour the person denied is not refused, and an hour nobody denied is refused as if they had.

The sentences are invented, and so are the people and the tools.
"""

from __future__ import annotations

import itertools
import random
from datetime import date
from typing import Any, Iterator, NamedTuple

import pytest

from cogno_anima.tools.asked_clock import (
    AskedClockDispatcher,
    ClockArguments,
    ClockReaders,
    HourToAsk,
)
from cogno_anima.types import ToolResult

TODAY = date(2027, 3, 4)
READERS = ClockReaders(mentions=lambda clause, today: (), written=lambda clause: (), when=lambda text: None)
DAY = [(hour, minute) for hour in range(24) for minute in (0, 30)]


class Said(NamedTuple):
    """One sentence and what may happen to a call at each hour of the day."""

    text: str
    #: The hours that run. Every other one does not.
    wanted: frozenset = frozenset()
    #: The hours that are refused, and not asked about.
    refused: frozenset = frozenset()
    #: Is every hour that is neither of the two asked about? ``False`` leaves open which of the two it gets.
    rest_is_asked: bool = False
    #: The assistant's message that this one answers.
    offered: "str | None" = None


def both(hour: int, minute: int = 0) -> frozenset:
    """The clock times of an hour whose half of the day nobody said."""
    return frozenset({(hour, minute), ((hour + 12) % 24, minute)} if 1 <= hour <= 12 else {(hour, minute)})


def one(hour: int, minute: int = 0) -> frozenset:
    return frozenset({(hour, minute)})


#: An hour as each language writes it after "às"/"a las"/"at", and the clock times it can mean.
HOURS = {
    "pt": [("às 15h", one(15)), ("às 16", one(16)), ("às 9h30", both(9, 30)), ("às 8", both(8)), ("às 3 da tarde", one(15)),
           ("às dez da manhã", one(10)), ("às oito e meia da noite", one(20, 30)), ("às 14:30", one(14, 30)), ("ao meio-dia", one(12))],
    "es": [("a las 15h", one(15)), ("a las 16", one(16)), ("a las 9:30", both(9, 30)), ("a las 8", both(8)),
           ("a las 3 de la tarde", one(15)), ("a las diez de la mañana", one(10)), ("a las ocho y media de la noche", one(20, 30))],
    "en": [("at 3pm", one(15)), ("at 16:00", one(16)), ("at 9:30", both(9, 30)), ("at 8", both(8)), ("at 3 in the afternoon", one(15)),
           ("at ten am", one(10)), ("at half past eight pm", one(20, 30)), ("at noon", one(12))],
}
#: A day before the hour.
DAYS = {
    "pt": ["sexta", "na sexta", "sexta-feira", "na próxima quinta", "segunda que vem", "dia 20", "20/11", "no dia 20/11", "20 de novembro",
           "amanhã", "depois de amanhã", "hoje"],
    "es": ["viernes", "el viernes", "el próximo lunes", "el 20/11", "el 20 de noviembre", "mañana", "pasado mañana", "hoy"],
    "en": ["friday", "on friday", "next monday", "november 20th", "nov 20", "20/11", "tomorrow", "today"],
}
WORDS = {
    "pt": ["uma", "duas", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze"],
    "es": ["una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce"],
    "en": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"],
}
#: The words for the half of the day, with the hours each can follow and what is added to them.
HALVES = {
    "pt": [("da manhã", range(1, 12), 0), ("da tarde", range(1, 9), 12), ("da noite", range(6, 12), 12)],
    "es": [("de la mañana", range(1, 12), 0), ("de la tarde", range(1, 9), 12), ("de la noche", range(6, 12), 12)],
    "en": [("in the morning", range(1, 12), 0), ("in the afternoon", range(1, 9), 12), ("pm", range(1, 12), 12), ("am", range(1, 12), 0)],
}
MINUTES = {"pt": [("", 0), (" e meia", 30), (" e quinze", 15), (" e 15", 15), (" e vinte", 20)],
           "es": [("", 0), (" y media", 30), (" y cuarto", 15), (" y 15", 15)],
           "en": [("", 0), (" thirty", 30), (" fifteen", 15)]}
#: What a message says around an hour that is asked for with no verb.
AROUND = {"pt": ["{}", "oi, {}", "ok, {}", "{} por favor", "bom dia! {}"], "es": ["{}", "hola, {}", "{} por favor"],
          "en": ["{}", "hi, {}", "{} please"]}
ASKS = {"pt": ["marca {}", "agenda {}", "pode ser {}?", "reserva {} com a Ombrosa"], "es": ["agenda {}", "reserva {} con la Ombrosa"],
        "en": ["reserve {}", "reserve {} with Ombrosa"]}


def hours_in_words(lang: str) -> Iterator[Said]:
    """ "cinco e meia da tarde", with a verb, with a day or with nothing."""
    for (part, spoken, added), (minutes, minute) in itertools.product(HALVES[lang], MINUTES[lang]):
        for hour in spoken:
            said = f"{WORDS[lang][hour - 1]}{minutes} {part}"
            for frame in AROUND[lang]:
                yield Said(frame.format(said), one(hour + added, minute))
            for day in DAYS[lang]:
                yield Said(f"{day} {said}", one(hour + added, minute))
            at = {"pt": "às", "es": "a las" if hour > 1 else "a la", "en": "at"}[lang]
            for frame in ASKS[lang]:
                yield Said(frame.format(f"{at} {said}"), one(hour + added, minute))


def an_hour_after_a_day(lang: str) -> Iterator[Said]:
    """ "sexta às 16h"."""
    for day, (hour, means) in itertools.product(DAYS[lang], HOURS[lang]):
        for frame in AROUND[lang]:
            yield Said(frame.format(f"{day} {hour}"), means)


def minutes_after_e(lang: str) -> Iterator[Said]:
    """ "às 9 e 15". The number after the next hour can be that hour: "às 14 e 15" is asked about."""
    joint, at = {"pt": ("e", "às"), "es": ("y", "a las")}[lang]
    for hour, minute in itertools.product(range(2, 24), (5, 10, 15, 20, 30, 45, 50)):
        said = f"{at} {hour} {joint} {minute:02d}"
        for frame in (*AROUND[lang], *ASKS[lang]):
            yield Said(frame.format(said), frozenset() if minute == hour + 1 else both(hour, minute))


def noon_and_a_half(lang: str) -> Iterator[Said]:
    """ "meio-dia e meio"."""
    for noon, half in itertools.product({"pt": ["meio-dia", "ao meio-dia", "meio dia"], "es": ["al mediodía", "mediodía"]}[lang],
                                        {"pt": ["meio", "meia"], "es": ["medio", "media"]}[lang]):
        for frame in (*AROUND[lang], *ASKS[lang]):
            yield Said(frame.format(f"{noon} {'e' if lang == 'pt' else 'y'} {half}"), one(12, 30))


CORRECTS = {
    "pt": ["corrigindo: {}", "correção: {}", "na verdade {}", "melhor {}", "aliás {}", "aliás, {}", "digo, {}", "desculpa, {}",
           "não, na verdade {}", "ou melhor {}", "corrijo para {}"],
    "es": ["mejor {}", "corrección: {}", "perdón, {}", "en realidad {}", "quiero decir {}"],
    "en": ["correction: {}", "actually {}", "sorry, {}", "I mean {}", "make it {}", "no, make it {}"],
}


def a_correction(lang: str) -> Iterator[Said]:
    """ "corrigindo: 16h", alone in its message or after the hour it takes back. The last one is the wanted one."""
    unit = {"pt": ["16h", "às 16h", "às 4 da tarde", "16:00"], "es": ["16h", "a las 16h", "a las 4 de la tarde"],
            "en": ["4pm", "at 4pm", "at 16:00"]}[lang]
    before = {"pt": ["", "às 15h. ", "marca às 15h, ", "marca 15h amanhã. ", "às 9 e 15. "], "es": ["", "a las 15h. ", "agenda a las 15h, "],
              "en": ["", "at 3pm. ", "reserve at 3pm, "]}[lang]
    for form, hour, first in itertools.product(CORRECTS[lang], unit, before):
        if not (form.endswith("para {}") and hour[0] in "àa"):
            yield Said(first + form.format(hour), one(16))
            for again in CORRECTS[lang][:3]:
                yield Said(f"{first}{form.format(hour)}, {again.format(hour.replace('16', '17').replace('4', '5'))}", one(17))


#: What says when and gives no hour.
WHEN = {
    "pt": ["sexta", "na sexta", "amanhã", "dia 20/11", "dia 20 de novembro", "semana que vem", "de manhã", "à tarde", "amanhã de manhã",
           "no fim da tarde", "na hora do almoço", "depois do almoço", "mais tarde", "bem cedo", "agora", "daqui a pouco", "o quanto antes",
           "no fim do dia", "em qualquer horário", "no primeiro horário", "outro dia", "daqui a 2 horas", "por 2 horas"],
    "es": ["el viernes", "mañana", "el 20/11", "la semana que viene", "por la mañana", "por la tarde", "antes del almuerzo", "más tarde",
           "ahora", "cuanto antes", "a cualquier hora", "a primera hora", "por 2 horas"],
    "en": ["on friday", "tomorrow", "next week", "in the morning", "tomorrow afternoon", "after lunch", "later", "early", "now", "asap",
           "at any time", "in the first slot", "for 2 hours"],
}


def when_without_an_hour(lang: str) -> Iterator[Said]:
    """ "marca na sexta de manhã". The hour of the call is somebody's else, and it does not run."""
    asks = {"pt": ["{}", "marca {}", "quero {}", "pode ser {}", "marca uma aula {} com a Ombrosa"], "es": ["{}", "agenda {}", "quiero {}"],
            "en": ["{}", "reserve {}", "I want it {}", "book it {} please"]}[lang]
    for ask, when in itertools.product(asks, WHEN[lang]):
        yield Said(ask.format(when))
        for other in WHEN[lang][:5]:
            if other != when:
                yield Said(ask.format(f"{when}, {other}"))


#: What a person is doing at an hour, before and after it.
BUSY = {
    "pt": ["{} tenho médico", "{} estou no trabalho", "tenho reunião {}", "{} já tenho compromisso", "estou ocupado {}", "{} não posso",
           "{} trabalho", "vou buscar minha filha {}", "{} estou em aula", "não consigo {}", "preciso levar o carro na oficina {}", "{} não dá"],
    "es": ["{} tengo médico", "{} estoy en el trabajo", "tengo clase {}", "{} ya tengo un compromiso", "estoy ocupado {}", "{} no puedo", "{} trabajo"],
    "en": ["{} I have a doctor's appointment", "{} I'm at work", "I have class {}", "I'm busy {}", "{} I can't", "I work {}", "{} doesn't work"],
}
ANOTHER = {
    "pt": ["", "marca outro horário", "marca pra mim outra hora", "pode ser outro horário?", "tem outro horário?"],
    "es": ["", "agenda otra hora", "¿hay otro horario?"],
    "en": ["", "reserve another time", "is there another time?"],
}
JOINTS = {"pt": [", ", ". ", "; ", " então ", " mas "], "es": [", ", ". ", " entonces ", " pero "], "en": [", ", ". ", " so ", " but "]}


def an_hour_that_is_denied(lang: str) -> Iterator[Said]:
    """ "às 15h tenho médico, marca outro horário". That hour is refused, and no other is because of it."""
    for (hour, means), busy, another in itertools.product(HOURS[lang], BUSY[lang], ANOTHER[lang]):
        for joint in JOINTS[lang] if another else [""]:
            yield Said(busy.format(hour) + joint + another, refused=means, rest_is_asked=True)
            if another:
                yield Said(f"{another}, {busy.format(hour)}", refused=means, rest_is_asked=True)


#: The sides of a limit, and how each is said.
SIDES = {
    "pt": [("after", "depois das {}"), ("after", "depois da reunião das {}"), ("after", "depois da minha aula de inglês das {}"), ("after", "após as {}"),
           ("before", "antes das {}"), ("before", "antes da consulta das {}"), ("from", "a partir das {}"), ("until", "até as {}"), ("until", "até às {}"),
           ("from", "das {} em diante")],
    "es": [("after", "después de las {}"), ("after", "después de la reunión de las {}"), ("before", "antes de las {}"),
           ("before", "antes de la clase de las {}"), ("from", "a partir de las {}"), ("until", "hasta las {}"), ("from", "desde las {}")],
    "en": [("after", "after {}"), ("after", "after the {} meeting"), ("after", "after my {} class"), ("before", "before {}"), ("before", "before my {} class"),
           ("until", "until {}"), ("until", "by {}"), ("from", "from {}"), ("from", "{} or later")],
}
LIMITS = {"pt": [("15h", 15), ("14", 14), ("16:00", 16), ("3 da tarde", 15), ("dez da manhã", 10)],
          "es": [("15h", 15), ("14", 14), ("3 de la tarde", 15), ("diez de la mañana", 10)], "en": [("3pm", 15), ("4 pm", 16), ("10am", 10), ("14:00", 14)]}
KEEPS = {"after": lambda at, limit: at > (limit, 0), "from": lambda at, limit: at >= (limit, 0),
         "before": lambda at, limit: at < (limit, 0), "until": lambda at, limit: at <= (limit, 0)}
#: The side the person can when they say the one they cannot.
OPPOSITE = {"after": "until", "from": "before", "before": "from", "until": "from"}


def _within(side: str, limit: int) -> "dict[str, Any]":
    return {"refused": frozenset(at for at in DAY if not KEEPS[side](at, limit)), "rest_is_asked": True}


def an_hour_that_is_a_limit(lang: str) -> Iterator[Said]:
    """ "marca depois da reunião das 15h". An hour on the wrong side is refused, and the others were not asked for."""
    asks = {"pt": ["marca {}", "marca amanhã {}", "quero {}", "{}", "só posso {}", "marca uma aula {} por favor"], "es": ["agenda {}", "{}", "quiero {}", "agenda mañana {}"],
            "en": ["reserve {}", "{}", "I want something {}", "reserve tomorrow {}"]}[lang]
    cannot = {"pt": ["não posso {}", "tenho aula {}", "estou ocupado {}, marca pra mim"], "es": ["no puedo {}", "tengo clase {}"],
              "en": ["I can't {}", "I'm busy {}"]}[lang]
    for (side, how), (hour, limit) in itertools.product(SIDES[lang], LIMITS[lang]):
        for ask in asks:
            yield Said(ask.format(how.format(hour)), **_within(side, limit))
        for no in cannot:
            yield Said(no.format(how.format(hour)), **_within(OPPOSITE[side], limit))


def an_hour_beside_another_role(lang: str) -> Iterator[Said]:
    """ "às 15h tenho médico, marca às 17h". The hour asked for runs, whatever the other one is for."""
    asked = {"pt": ["marca às 17h", "pode ser às 5 da tarde?", "marca pras 17"], "es": ["agenda a las 17h", "puede ser a las 5 de la tarde?"],
             "en": ["reserve at 5pm", "reserve at 17:00"]}[lang]
    because = {"pt": ["porque {}", "que {}", "já que {}"], "es": ["porque {}"], "en": ["because {}"]}[lang]
    for ask, busy, (hour, means) in itertools.product(asked, BUSY[lang], HOURS[lang]):
        said = busy.format(hour)
        for joint in JOINTS[lang]:
            yield Said(said + joint + ask, one(17), means)
        yield Said(f"{ask}, {said}", one(17), means)
        for why in because:
            if why != "que {}" or said.startswith("às"):
                yield Said(f"{ask} {why.format(said)}", one(17), means)
    for ask, (side, how), (hour, limit) in itertools.product(asked, SIDES[lang], LIMITS[lang]):
        if KEEPS[side]((17, 0), limit) and not how.endswith(("diante", "later")):
            yield Said(f"{ask}, {how.format(hour)}", one(17))


#: The ways a booking is asked for that name no scheduling verb of the first ones, or one of another language.
ORDINARY = {
    "pt": ["quero {}", "queria um horário {}", "gostaria de marcar uma aula {}", "tem horário {}?", "tem vaga {}?", "consegue {}?", "dá {}?",
           "pode ser {}?", "posso ir {}?", "preciso de um horário {}", "me encaixa {}", "coloca {} pra mim", "prefiro {}", "vou {}", "bota {}",
           "quero cortar o cabelo {}", "corte de cabelo {}", "aula de violão {}", "remarca {}", "me lembra {}", "manda a mensagem {}",
           "quero agendar uma consulta {}", "consigo chegar {}", "seria possível {}?", "então fica {}", "reserva pra mim {}", "confirma {}"],
    "es": ["quiero {}", "quisiera un turno {}", "me gustaría reservar {}", "¿hay lugar {}?", "¿puede ser {}?", "¿tienes hora {}?",
           "necesito una cita {}", "resérvame {}", "ponme {}", "prefiero {}", "una cita {}", "recuérdame {}"],
    "en": ["I want {}", "I'd like an appointment {}", "can I come {}?", "do you have a slot {}?", "book it {}", "schedule me {}", "could we do {}?",
           "how about {}?", "let's do {}", "put me down {}", "I need a haircut {}", "remind me {}", "make it {}", "a haircut {}", "is there anything {}?"],
}
#: …and a number beside the hour that is something else.
BESIDE = {
    "pt": ["{}", "{} na sala 3", "{} para 2 pessoas", "{} dia 20/11", "{}, minha filha tem 7 anos", "{}. O código é 4455", "{}, R$ 50 de sinal",
           "oi! {}", "{}, por favor", "bom dia, {} amanhã", "{} com a Ombrosa", "{}, meu telefone é (11) 90000-1234", "{} na sexta", "{}, somos 3 pessoas"],
    "es": ["{}", "{} para 2 personas", "{} el 20/11", "hola! {}", "{}, por favor", "{} el viernes", "{}, somos 3 personas"],
    "en": ["{}", "{} for 2 people", "{} in room 3", "hi! {}", "{}, please", "{} on friday", "{}, my son is 7 years old"],
}


def an_ordinary_ask(lang: str) -> Iterator[Said]:
    """ "tem vaga às 16h? minha filha tem 7 anos"."""
    for ask, beside, (hour, means) in itertools.product(ORDINARY[lang], BESIDE[lang], HOURS[lang]):
        said = beside.format(ask.rstrip("?").format(hour))
        yield Said(said + ("?" if ask.endswith("?") else ""), means)


def an_hour_that_moves(lang: str) -> Iterator[Said]:
    """ "muda das 15h para as 16h". The first one is the hour it leaves."""
    forms = {"pt": ["remarca das {} para as {}", "muda a aula das {} pras {}", "passa das {} para as {}", "troca o horário das {} para as {}",
                    "remarca minha aula das {} pra {}", "quero mudar das {} para as {}"],
             "es": ["cambia la clase de las {} para las {}", "cambia la clase de las {} a las {}", "pasa la cita de las {} para las {}", "reprograma la de las {} para las {}"],
             "en": ["move it from {} to {}", "change my {} class to {}", "reschedule from {} to {}", "can you move my {} appointment to {}"]}[lang]
    hours = {"pt": ["15h", "16h", "14:30", "17h"], "es": ["15h", "16h", "14:30", "17h"], "en": ["3pm", "4pm", "2:30pm", "5pm"]}[lang]
    clock = [(15, 0), (16, 0), (14, 30), (17, 0)]
    for form, (old, new) in itertools.product(forms, itertools.permutations(range(4), 2)):
        for around in ("{}", "{} por favor", "{} amanhã") if lang == "pt" else ("{}",):
            yield Said(around.format(form.format(hours[old], hours[new])), one(*clock[new]))


def an_answer(lang: str) -> Iterator[Said]:
    """ "16h", "às 4", "a das 16h", "16", "a segunda opção": what a person writes when they are asked which hour."""
    for hour, means in {"pt": [("16h", one(16)), ("às 4", both(4)), ("16", one(16)), ("4", both(4)), ("quatro", both(4)), ("às quatro", both(4)),
                                ("4 da tarde", one(16)), ("quatro da tarde", one(16)), ("16:00", one(16)), ("4 e meia", both(4, 30)),
                                ("a das 16h", one(16)), ("a das 16", one(16)), ("o horário das 16h", one(16)), ("o das 4", both(4))],
                        "es": [("16h", one(16)), ("a las 4", both(4)), ("16", one(16)), ("cuatro", both(4)), ("4 de la tarde", one(16)),
                               ("la de las 16h", one(16)), ("el de las 4", both(4))],
                        "en": [("4pm", one(16)), ("at 4", both(4)), ("4", both(4)), ("four", both(4)), ("16:00", one(16)), ("the 4pm one", one(16)),
                               ("four in the afternoon", one(16)), ("4 o'clock", both(4))]}[lang]:
        for around in {"pt": ["{}", "{} mesmo", "pode ser {}", "{} por favor", "prefiro {}", "não, {}", "{}.", "ok, {}", "acho que {}"],
                       "es": ["{}", "{} por favor", "prefiero {}", "no, {}", "vale, {}"], "en": ["{}", "{} please", "ok, {}", "no, {}", "{}!"]}[lang]:
            yield Said(around.format(hour), means)


OFFERS = {
    "pt": ["Tenho às 14h, às 15h30 e às 17h. Qual prefere?", "Pode ser 14h, 15h30 ou 17h?", "Às 14h ou às 15h30, ou às 17h?"],
    "es": ["Hay a las 14h, a las 15:30 y a las 17h.", "¿Prefiere las 14h, las 15:30 o las 17h?"],
    "en": ["We have 2pm, 3:30pm and 5pm.", "Is 2pm, 3:30pm or 5pm better?"],
}


def an_answer_to_an_offer(lang: str) -> Iterator[Said]:
    """ "a segunda opção", "pode ser": answered with no hour, to a message that has them."""
    places = {"pt": ["a primeira opção", "a segunda opção", "a terceira", "opção {}", "pode ser a {}ª opção", "o último horário"],
              "es": ["la primera opción", "la segunda", "la tercera opción", "opción {}"], "en": ["the first one", "the second option", "the third", "option {}", "the last one"]}[lang]
    clock = [(14, 0), (15, 30), (17, 0)]
    for offer, place in itertools.product(OFFERS[lang], places):
        for n in range(3) if "{}" in place else [next(n for n, w in ((0, "prim"), (0, "fir"), (1, "seg"), (1, "sec"), (2, "ter"), (2, "thi"), (2, "últ"), (2, "las")) if w in place)]:
            yield Said(place.format(n + 1), one(*clock[n]), offered=offer)
            yield Said(place.format(n + 1), rest_is_asked=True)      # nobody said which hours those were
    yes = {"pt": ["pode ser", "sim", "fechado, obrigado"], "es": ["sí", "vale, gracias"], "en": ["yes please", "sounds good"]}[lang]
    single = {"pt": ["Tenho às 16h, pode ser?", "Consigo te encaixar às 16:00."], "es": ["¿Le va bien a las 16h?"], "en": ["Does 4pm work?"]}[lang]
    for word, offer in itertools.product(yes, single):
        yield Said(word, one(16), refused=frozenset(DAY) - one(16), offered=offer)
    for word, offer in itertools.product(yes, OFFERS[lang]):
        yield Said(word, refused=frozenset(DAY) - set(clock), rest_is_asked=True, offered=offer)


def the_half_of_the_day_beside_it(lang: str) -> Iterator[Said]:
    """ "marca às 4, de tarde"."""
    parts = {"pt": [("de tarde", 12), ("à tarde", 12), ("de manhã", 0), ("amanhã de tarde", 12)], "es": [("por la tarde", 12), ("mañana por la mañana", 0)],
             "en": [("in the afternoon", 12), ("tomorrow morning", 0)]}[lang]
    ask = {"pt": "marca às {}", "es": "agenda a las {}", "en": "reserve at {}"}[lang]
    for (part, added), hour in itertools.product(parts, (3, 4, 5, 8)):
        yield Said(f"{ask.format(hour)}, {part}", one(hour + added))
        yield Said(f"{part}, {ask.format(hour)}", one(hour + added))


#: Each class, with the languages it is written in.
CLASSES = {
    hours_in_words: ("pt", "es", "en"),
    an_hour_after_a_day: ("pt", "es", "en"),
    minutes_after_e: ("pt", "es"),
    noon_and_a_half: ("pt", "es"),
    a_correction: ("pt", "es", "en"),
    when_without_an_hour: ("pt", "es", "en"),
    an_hour_that_is_denied: ("pt", "es", "en"),
    an_hour_that_is_a_limit: ("pt", "es", "en"),
    an_hour_beside_another_role: ("pt", "es", "en"),
    an_ordinary_ask: ("pt", "es", "en"),
    an_hour_that_moves: ("pt", "es", "en"),
    an_answer: ("pt", "es", "en"),
    an_answer_to_an_offer: ("pt", "es", "en"),
    the_half_of_the_day_beside_it: ("pt", "es", "en"),
}
EVERY = [(family, lang) for family, langs in CLASSES.items() for lang in langs]


def _names(value: Any) -> str:
    return value if isinstance(value, str) else value.__name__


def _outcome(text: str, at: "tuple[int, int]", **options: Any) -> str:
    """``runs``, ``asked`` or ``refused``: what the execute door does with a call at this hour."""

    class Source:
        async def execute(self, name: str, arguments: Any) -> ToolResult:
            return ToolResult(output="done")

    gate = AskedClockDispatcher(Source(), user_input=text, today=TODAY, declared={"rent_kayak": ClockArguments(hour="at")},
                                readers=READERS, confirmed_calls=(), **options)
    coroutine = gate.execute("rent_kayak", {"at": "{:02d}:{:02d}".format(*at)})
    try:
        coroutine.send(None)
    except StopIteration as done:
        result = done.value
    return "runs" if result.ok else "asked" if isinstance(result, HourToAsk) else "refused"


def _sample(family: Any, lang: str, size: int = 60) -> "tuple[list[Said], random.Random]":
    seeded = random.Random(f"{family.__name__} {lang}")
    every = list(dict.fromkeys(family(lang)))
    return seeded.sample(every, min(size, len(every))), seeded


def _wrong(said: Said, at: "tuple[int, int]", got: str) -> bool:
    """Is this not what a call at this hour should get?"""
    if at in said.wanted or got == "runs":
        return (got == "runs") is not (at in said.wanted)
    if at in said.refused:
        return got != "refused"
    return said.rest_is_asked and got != "asked"


@pytest.mark.parametrize("family,lang", EVERY, ids=_names)
def test_a_call_runs_with_the_hour_that_is_wanted_and_with_no_other(family, lang):
    sentences, seeded = _sample(family, lang)
    wrong = []
    for said in sentences:
        for at in {*said.wanted, *said.refused, *seeded.sample(DAY, 8)}:
            got = _outcome(said.text, at, **({"offered": said.offered} if said.offered else {}))
            if _wrong(said, at, got):
                wrong.append((said.text, "{:02d}:{:02d}".format(*at), got))
    assert wrong == []


@pytest.mark.parametrize("text", [
    "pode ser", "sim, por favor", "marca pra mim", "marca com a Ombrosa", "quero 2 vagas", "a sala 3 serve", "boa tarde! pode marcar",
    "sí, por favor", "agenda para dos personas", "yes please", "book it for me", "reserve a table for 4 people"])
def test_a_message_that_does_not_say_when_leaves_every_call_to_run(text):
    assert {_outcome(text, at) for at in DAY} == {"runs"}


def test_control_the_check_sees_each_thing_that_may_not_happen():
    said = Said("marca às 15", wanted=one(15), refused=one(9), rest_is_asked=True)
    assert [_wrong(said, at, got) for at, got in (((15, 0), "runs"), ((9, 0), "refused"), ((16, 0), "asked"))] == [False] * 3
    assert all(_wrong(said, at, got) for at, got in (
        ((15, 0), "refused"), ((15, 0), "asked"), ((9, 0), "runs"), ((9, 0), "asked"), ((16, 0), "runs"), ((16, 0), "refused")))
