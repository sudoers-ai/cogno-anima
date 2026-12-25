"""`tools.asked_clock`: a write's hour and date are the ones the person asked for.

Three things are pinned here: which forms of an hour and a date count as the ONE value a message
asks for, what happens to a call that carries another one (at the execute door and at the hold
door), and what happens when nobody can tell. That last part is refused by default, so every path
to it has its twin with ``pass_unchecked=True``.

The date reader below is a small one written for these tests; a host brings its own. The tools,
people and values are invented.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima.tools import ToolPolicyDispatcher
from cogno_anima.tools import asked_clock as ac
from cogno_anima.tools.asked_clock import (
    CLOCK_NOT_COMPARED,
    HOUR_NOT_WRITTEN,
    HOUR_TO_ASK,
    AskedClockDispatcher,
    ClockArguments,
    ClockReaders,
    ClockUnreadable,
    Divergence,
    DivergenceWording,
    HourNotRead,
    HourNotWritten,
    HourToAsk,
    asked_date,
    asked_hour,
    asked_time,
    day_is_grounded,
    divergence,
    executor_refusal,
    held_proposal,
    meant_times,
    named_divergence,
)
from cogno_anima.types import ToolResult

#: A Thursday.
TODAY = date(2027, 3, 4)

RENT = "rent_kayak"          # an hour and a date, in two arguments
SEND = "launch_flare"        # both in one argument
DECLARED = {RENT: ClockArguments(hour="at", date="day"),
            SEND: ClockArguments(hour="when", date="when"),
            "open_gate": ClockArguments(hour="at"), "close_pier": ClockArguments(date="day")}

_DIGITS = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b")


def _written(clause: str) -> "set[tuple[int, int, int | None]]":
    return {(int(d), int(m), int(y) if y else None) for d, m, y in _DIGITS.findall(clause)
            if 1 <= int(d) <= 31 and 1 <= int(m) <= 12}


def _mentions(clause: str, today: date) -> "list[date]":
    named = [today + timedelta(days=n) for word, n in (("hoje", 0), ("amanhã", 1))
             if word in clause]
    return named + [date(y or today.year, m, d) for d, m, y in _written(clause)]


def _when(text: str) -> "datetime | None":
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M")
    except ValueError:
        return None


READERS = ClockReaders(mentions=_mentions, written=_written, when=_when)


def _broken(*_args: Any) -> Any:
    raise RuntimeError("Quillan Ombrosa")


BROKEN = ClockReaders(mentions=_broken, written=_broken, when=_broken)


def _call(at: Any = "16:00", day: Any = "2027-03-05") -> dict:
    return {"at": at, "day": day, "renter": "Quillan Ombrosa"}


def _differs(tool: str, arguments: Any, text: str, **options: Any) -> "Divergence | None":
    options = {"today": TODAY, "declared": DECLARED, "readers": READERS, "offered": "", **options}
    return divergence(tool, arguments, text, **options)


# ── the reading: the ONE hour a message asks for ────────────────────────────────────────────

@pytest.mark.parametrize("text,asked", [
    ("Agenda pra mim às 16", (16, 0)),
    ("reserva um caiaque às 8h20", (8, 20)),
    ("pode ser 9:45?", (9, 45)),
    ("quero marcar pras 7", (7, 0)),
    ("marque 5 da tarde", (17, 0)),
    ("marque às 5 da manhã", (5, 0)),
    ("agende 9 da noite", (21, 0)),
    ("agende 12 da noite", (0, 0)),
    ("agende 1 da tarde", (13, 0)),
    ("agende 11 da noite", (23, 0)),
    ("agende 2 da madrugada", (2, 0)),
    ("às 11", (11, 0)),
    ("ok, às 11h", (11, 0)),
    ("sim amanhã às 18:30", (18, 30)),
    ("08:20", (8, 20)),
    ("22h", (22, 0)),
    ("dia 9/3 às 10h", (10, 0)),
    ("as 10 com a Ombrosa", (10, 0)),
    ("ÀS 16H", (16, 0)),
    ("às 23:59", (23, 59)),
    ("às 0h", (0, 0)),
])
def test_the_hour_asked_for(text, asked):
    assert asked_time(text) == asked and asked_hour(text) == asked[0]


@pytest.mark.parametrize("text", [
    "", "bom dia", "amanhã", "3 à tarde",
    # the hour of something else
    "cheguei às 9h", "tenho aula às 9h, agenda no fim do dia",
    # refused
    "às 9 não dá", "às 9 não posso", "marcar às 9 fica ruim",
    "às 9 não", "marca às 9 não", "às 9h nao", "às 9:30 da manhã não", "marca às 9 não quero", "às 9 não rola",
    "às 9 nem pensar", "às 9 eu não vou poder", "não marca às 9", "não me agende às 9", "não às 9",
    "não pode ser às 9", "não precisa marcar às 9",
    "a las 9 no", "agenda a las 9 no puedo", "a las 9h no me sirve", "no agendes a las 9", "no a las 9",
    "at 9 no", "reserve at 9 doesn't work", "at 9 won’t work", "at 9 is no good", "not at 9",
    "don't reserve at 9", "at 9 I can't", "at 9 or not",
    # …and "instead" is nothing without a refusal before it, or with more after it
    "só às 16", "só às 16 saio do trabalho", "às 9 não, só às 16 saio do trabalho",
    # denied and affirmed in one breath, and nobody can tell which is which
    "às 15 não às 16", "marca às 16 e não às 15", "a las 3 no a las 4", "reserve at 4 not at 3",
    # not a point
    "marca antes das 9", "marca depois das 9h", "marca até as 9", "marca a partir das 9",
    "marca por volta das 9", "marca entre as 9 e as 11", "marca das 9 às 11", "marca 9-11h",
    "marca às 9 ou 10", "book around 9:00, pode ser from 9:00",
    "marca das 15.30 às 16.30", "marca entre 15,30 e 16,30", "marca depois das quinze pras 4", "marca até às 15.30",
    "marca às 9, 10 ou 11", "marca às 9h, 10h e 11h", "agenda a las 9, 10 o 11", "marca às 15h/16h",
    "marca às 3 p.m. ou às 5 p.m.", "reserve at 3.30 p.m. or 4.30 p.m.", "marca às 9:30 da noite, 10:30 da noite ou 11:30 da noite",
    "marca às 14.30, 15.30 ou 16.30", "marca das 15 30 às 16 30", "marca das 3h pm às 4h pm",
    "agenda a las 3 horas de la tarde o 4", "marca às 9 da manhã ou da noite", "marca às 9 mais ou menos", "marca umas 9h", "marca às 9%",
    # a quantity
    "remarca as 2 aulas", "marca as 3 pessoas",
    # two
    "marca às 9 e às 10", "marca às 9, marca às 10", "o almoço das 13h foi longo, agenda às 16", "cheguei às 9h. Marca às 10h",
    "às 9 não consigo, marca às 10", "marca às 10, se lotar às 12",
    # not a time of day
    "marca às 24h", "marca às 9:75", "marca às 9:60",
])
def test_no_single_hour_is_asked_for(text):
    assert asked_time(text) is None and asked_hour(text) is None


@pytest.mark.parametrize("text,runs", [
    # nothing says when: a greeting, a count, a price, a code, a telephone, an ordinal
    *((text, True) for text in ("pode ser", "sim", "sim, com a Ombrosa", "ok, boa tarde", "marca na sala 3", "quero 2 vagas", "marca 1 aula",
                                "R$ 50 de sinal, fechado", "50 reais tá bom", "meu telefone é (11) 98888-7777, pode marcar", "código 1234",
                                "a 3ª aula está ótima", "tenho 12 anos", "marca uma aula de violão", "100% de certeza")),
    # a day, a part of it, or a word that says when
    *((text, False) for text in ("marca na sexta", "marca dia 20", "marca de manhã", "marca mais tarde", "marca na hora do almoço",
                                 "marca depois da aula", "o quanto antes", "qualquer horário", "marca no fim do dia", "marca agora",
                                 "marca daqui a 2 horas", "marca uma hora de massagem", "agenda por la tarde", "agenda lo antes posible, mañana",
                                 "reserve on monday", "reserve after lunch", "a 3ª opção está ótima", "reserve asap", "reserve for later", "marca semana que vem")),
    # a number that can be an hour, whatever follows it
    *((text, False) for text in ("marca 15", "marca 16 acho bom", "a las 15 llueve", "quero 4", "marca 15.30", "marca 1530", "16 works", "marca 16 mas confirma")),
    ("bom dia", True), ("remarca as 2 aulas", True), ("marca as 3 pessoas", True), ("marca pra mim", True),
                                       ("amanhã", False), ("3 à tarde", False), ("cheguei às 9h", False), ("às 9 não dá", False),
                                       ("marca antes das 9", False), ("marca às 9 ou 10", False), ("marca às 9%", False)])
def test_only_a_message_that_does_not_say_when_leaves_a_call_uncompared(text, runs):
    for at in ("07:07", "09:00", "21:00"):
        assert _run(_gate(_Source(), text), "open_gate", _call(at=at)).ok is runs


@pytest.mark.parametrize("text", ["marca às 9 horas", "marca as 9 horas", "marca as 9 pra mim",
                                  "marca as 9 amanhã"])
def test_a_word_that_follows_an_hour_does_not_make_it_a_quantity(text):
    assert asked_time(text) == (9, 0)


# ── an hour written with its minutes is read whole, or not at all ───────────────────────────

@pytest.mark.parametrize("text,asked", [
    # beside a word that says the half of the day
    ("marca às 3:30 da tarde", (15, 30)), ("marca às 3h30 da tarde", (15, 30)),
    ("3:30 da tarde", (15, 30)), ("marca às 3h 30 da tarde", (15, 30)),
    ("marca às 3:30h da tarde", (15, 30)), ("marca às 3:30 horas da tarde", (15, 30)),
    ("marca às 15:30 da tarde", (15, 30)), ("marca às 12:30 da tarde", (12, 30)),
    ("marca às 7:30 da tarde", (19, 30)), ("marca às 1:05 da tarde", (13, 5)),
    ("marca às 6:30 da noite", (18, 30)), ("marca às 11:45 da noite", (23, 45)),
    ("marca às 20:30 da noite", (20, 30)), ("marca às 0h30 da noite", (0, 30)),
    ("marca às 8:05 da manhã", (8, 5)), ("marca às 11:30 da manha", (11, 30)),
    ("marca às 0:30 da manhã", (0, 30)), ("marca às 2:30 da madrugada", (2, 30)),
    ("marca às 3:00 da tarde", (15, 0)), ("marca às 13:30 da tarde", (13, 30)),
    ("marca às 23:30 da noite", (23, 30)),
    # am and pm
    ("marca às 3:30pm", (15, 30)), ("marca 3:30 pm", (15, 30)), ("marca às 3h30PM", (15, 30)),
    ("marca às 11:59pm", (23, 59)), ("marca às 1:00pm", (13, 0)), ("marca às 12:30pm", (12, 30)),
    ("marca às 15:30pm", (15, 30)), ("marca às 3:30am", (3, 30)), ("marca às 12:30am", (0, 30)),
    ("marca às 0:30am", (0, 30)), ("marca às 11:30am", (11, 30)),
    # a unit after the minutes
    ("marca às 15:30h", (15, 30)), ("marca às 15:30hs", (15, 30)), ("marca às 15:30hrs", (15, 30)),
    ("marca às 15:30horas", (15, 30)), ("marca às 15h30min", (15, 30)),
    ("marca às 15h30m", (15, 30)), ("marca às 15h30minutos", (15, 30)),
    ("marca pra as 15:30h", (15, 30)), ("marca a das 15:30h", (15, 30)),
    ("marca à 1h30min", (1, 30)), ("marca as 3:30h", (3, 30)), ("marca pras 3:30h", (3, 30)),
    ("marca pra as 3:30h", (3, 30)), ("marca a das 3:30h", (3, 30)), ("marca 15:30h", (15, 30)), ("marca 15h30min", (15, 30)),
    ("marca 3:30h da tarde", (15, 30)), ("marca 3:30h pm", (15, 30)), ("marca 6:00h", (6, 0)), ("marca 0:00h", (0, 0)), ("marca 4:30 h", (4, 30)),
    ("marca às 15:10h dia 18/3", (15, 10)), ("marca 18/3 às 15:05h", (15, 5)),
    # as before: nothing follows them
    ("marca às 15h30", (15, 30)), ("marca 15 : 30", (15, 30)), ("marca às 15:30:00", (15, 30)),
])
def test_the_minutes_are_kept_whatever_follows_them(text, asked):
    assert asked_time(text) == asked
    right, whole_hour = f"{asked[0]:02d}:{asked[1]:02d}", f"{asked[0]:02d}:00"
    assert _differs("open_gate", _call(at=right), text) is None
    if asked[1]:
        assert _differs("open_gate", _call(at=whole_hour), text).asked_time == asked


@pytest.mark.parametrize("text", [
    # the word beside it contradicts it, or leaves two readings
    "marca às 15:30 da manhã", "marca às 12:30 da manhã", "marca às 13:30 da madrugada",
    "marca às 3:30 da noite", "marca às 5:30 da noite", "marca às 11:30 da tarde",
    "marca às 0:30 da tarde", "marca às 15:30 da manha", "marca às 13:30am", "marca às 0:30pm",
    # …without minutes too, and in the other two languages
    "marca às 15 da manhã", "marca às 3 da noite", "marca às 10h da tarde", "marca às 12 da manhã",
    "marca às 9 de madrugada", "agenda a las 15 de la mañana", "agenda a las 2 de la noche",
    "reserve at 14 in the morning", "reserve at 3 at night", "reserve at 2 in the evening",
    # no such minute
    "marca às 9.75", "marca às 15.5", "marca às 9,10,11", "marca às 15.10.2027", "marca às 10,15 pessoas",
    "agenda a las 15,3", "reserve at 3.50 dollars",
    "marca às 9:75", "marca às 15:75h", "marca às 15:3", "marca às 15:305", "marca às 15h30min30",
    # numbers that can be the minutes or something else
    "marca às 14 e 15", "marca às 9 e 10", "marca às 15 e 32", "marca às 9 e 22 pra mim", "marca às 3h 15 da tarde",
    "marca 1h 10 da manhã", "marca às 9 e dez pessoas vão", "marca às 15 30 pessoas", "marca às 15h 30 pessoas",
    "marca às 14 15", "marca às 15 32", "marca às 3 e meia dúzia de pessoas", "marca às 3 e vinte e dois",
    "marca às 3 e pouco", "marca às 20 e um quarto pra 2", "agenda a las 3 y un cuarto", "agenda a las 14 y 15",
    "reserve at 3 and a half", "reserve at 3 and 20",
    # …or a day: no space, or a month whose short name is another word
    "marca às 15h20 de novembro", "marca às 15h 20 dez", "reserva para 4 às 6", "agenda para 4 a las 6h", "reserve at 15 30 may I bring a friend",
    # "eight and seven", and which "half seven" it is
    "marca às 9 e 5", "marca às oito e sete", "marca às três e pouco", "reserve half seven", "reserve at half 7",
    # people for an hour, or minutes before it
    "marca 15 para as oito", "marca dez pras oito", "agenda diez para las ocho", "marca dez pra oito", "marca oito às dez",
    "marca 15 pro meio-dia", "marca dez para o meio-dia", "reserve five to eight",
    # minutes before an hour, or people for it
    "marca 15 pras 4", "marca às 15 pras 4", "reserva dez pras 4", "marca às 20 pra 2", "marca dez pra 4",
    "marca um quarto pras 4", "pode ser um quarto pras 4", "agenda 15 para las 4", "agenda un cuarto para las 4",
    "reserve quarter to 12pm", "marca às quinze pras 13 da tarde",
    # denied, or something else is
    "marca às 15 não esquece", "às 15 não sei", "agenda a las 15 no hay problema",
    # a word said before the hour that cannot be its own
    "marca amanhã de manhã às 20", "marca a prova de manhã às 15", "reserve tonight at 5",
    # …and one nobody could read is not covered up by another
    "marca às 14 e 15, marca às 4",
])
def test_an_hour_with_minutes_nobody_can_read_is_not_an_hour_nobody_asked_for(text):
    assert asked_time(text) is None and asked_hour(text) is None
    for at in ("15:00", "06:41"):
        with pytest.raises((HourNotRead, HourNotWritten)):
            _differs(RENT, _call(at=at), text)
        assert _differs(RENT, _call(at=at), text, pass_unchecked=True) is None
        assert _held(_call(at=at), text).startswith("confira a hora — ")
        source = _Source()
        assert not _run(_gate(source, text), RENT, _call(at=at)).ok and source.calls == []
    assert _differs(RENT, {"day": "2027-03-05"}, text) is None      # the call carries no hour
    assert _differs("close_pier", _call(), text) is None            # nor does the tool declare one


#: What somebody writes, an hour they may mean, and one they do not: ``""`` where a word of it leaves every hour open.
_NOT_CERTAIN = [
    # pt
    ("marca às 14 e 15", "14:15", "10:00"), ("marca às 14 e 15", "15:00", "16:00"), ("marca às 3 e pouco", "15:10", "09:00"),
    ("marca às 15h20 de novembro", "15:20", "14:00"), ("marca 15 pras 4", "15:45", "10:00"), ("marca 15 para as oito", "07:45", "10:00"),
    ("marca às oito e sete", "20:07", "10:00"), ("reserva para 4 às 6", "18:00", "09:00"), ("às 15, não 16", "16:00", ""),
    ("marca às 3 da noite", "03:00", "20:00"), ("marca dez para o meio-dia", "11:50", "15:00"), ("às 15, aliás 16 ou 17", "17:00", ""),
    ("marca às vinte e três ou não às vinte e um e 5, marca às vinte e duas e 7", "22:07", ""),
    # es
    ("agenda a las 14 y 15", "14:15", "10:00"), ("agenda a las 2 de la noche", "02:00", "20:00"), ("agenda diez para las ocho", "07:50", "15:00"),
    ("agenda a las 4 menos algo", "03:50", ""),
    # four digits, and the hour before midnight
    ("marca às 1530", "15:30", "10:00"), ("marca às 930", "21:30", "10:00"), ("marca 15 pra meia-noite", "23:45", "10:00"),
    ("agenda a las 1530h", "15:30", "10:00"), ("reserve at 1530", "15:30", "10:00"), ("reserve at 330 pm", "15:30", "10:00"),
    # en
    ("reserve at half seven", "18:30", "10:00"), ("reserve five to eight", "19:55", "10:00"), ("reserve at 3 and 20", "15:20", "10:00"),
    ("reserve quarter to 12pm", "11:45", "15:00"), ("reserve at 15 30 may I come", "15:30", "10:00"),
]


@pytest.mark.parametrize("text,may_be,is_not", _NOT_CERTAIN)
def test_only_an_hour_the_person_wrote_is_asked_about_and_neither_runs(text, may_be, is_not):
    source = _Source()
    gate = _gate(source, text)
    with pytest.raises(HourNotRead) as read:
        _differs("open_gate", _call(at=may_be), text)
    assert read.value.call_time == may_be and str(read.value) == ""
    asked, other = _run(gate, "open_gate", _call(at=may_be)), _run(gate, "open_gate", _call(at=is_not or "10:00"))
    assert isinstance(asked, HourToAsk) and (asked.error, asked.call_time) == (HOUR_TO_ASK, may_be)
    assert isinstance(other, HourToAsk) is (is_not == "") and other.error == (HOUR_NOT_WRITTEN if is_not else HOUR_TO_ASK)
    for result in (asked, other):
        assert (result.ok, result.side_effect, result.needs_confirmation, result.output) == (False, False, False, "")
    assert source.calls == []


@pytest.mark.parametrize("text", sorted({text for text, _may_be, _is_not in _NOT_CERTAIN}))
def test_no_hour_of_the_day_runs_when_nobody_can_read_the_messages(text, caplog):
    source = _Source()
    gate = _gate(source, text)
    for hour in range(24):
        for minute in (0, 30, 45):
            assert not _run(gate, "open_gate", _call(at=f"{hour:02d}:{minute:02d}")).ok
    assert source.calls == [] and "asked_clock_passed_unchecked" not in caplog.text


def test_the_two_outcomes_are_told_apart_in_the_log_and_by_the_callers_sentences(caplog):
    caplog.set_level(logging.INFO)
    gate = _gate(_Source(), "marca às 14 e 15", ask_refusal="which one?", not_written_refusal="not that one")
    assert _run(gate, RENT, _call("14:15")).error == "which one?"
    assert _run(gate, RENT, _call("10:00")).error == "not that one"
    assert [r.getMessage() for r in caplog.records if r.name == ac.log.name] == [
        "event=asked_clock_hour_to_ask tool=rent_kayak reason=two_readings",
        "event=asked_clock_refused_at_execute tool=rent_kayak part=hour_not_written"]


def test_the_opt_out_runs_what_nobody_compared_and_writes_one_line_for_each(caplog):
    source = _Source()
    gate = _gate(source, "marca às 14 e 15", pass_unchecked=True)
    for at, reason in (("14:15", "hour_to_ask"), ("10:00", "hour_not_written"), ("de tarde", "not_readable")):
        caplog.clear()
        assert _run(gate, RENT, _call(at)).ok
        assert [r.getMessage() for r in caplog.records if r.name == ac.log.name] == [
            f"event=asked_clock_passed_unchecked tool=rent_kayak part=call reason={reason} hours=2 days=0"]
    caplog.clear()
    loud = [(RENT, "16:00", "marca às 16"), (RENT, 0, "marca às 16"), ("read_tides", 0, "marca às 16"), (RENT, None, "marca às 16")]
    for tool, at, text in loud:
        assert _run(_gate(source, text, pass_unchecked=True), tool, _call(at)).ok
    assert caplog.text.count("event=asked_clock_passed_unchecked") == 1      # the 0 it takes for no value
    assert _run(_gate(source, "marca às 16", pass_unchecked=True), RENT, "at 16").ok
    assert day_is_grounded("logo", "marca amanhã", [], readers=READERS, pass_unchecked=True)
    assert caplog.text.count("event=asked_clock_passed_unchecked") == 3


def test_the_date_is_compared_before_anybody_is_asked_about_the_hour(caplog):
    text = "marca 18/3 às 14 e 15"
    source = _Source()
    gate = _gate(source, text)
    assert isinstance(_run(gate, RENT, _call("14:15", "2027-03-18")), HourToAsk)
    assert "18/03 (day/month)" in _run(gate, RENT, _call("14:15", "2027-03-19")).error
    # the date of the call cannot be read, and another call's could be
    assert _run(gate, RENT, _call(day="logo")).error == CLOCK_NOT_COMPARED
    assert _run(_gate(source, text, readers=BROKEN), RENT, _call()).error == CLOCK_NOT_COMPARED
    assert source.calls == []


def test_a_date_that_differs_is_said_beside_an_hour_nobody_can_read():
    found = _differs(RENT, _call(day="2027-03-19"), "marca 18/3 às 14 e 15")
    assert found is not None and found.part == "date"


@pytest.mark.parametrize("text,asked", [
    # "1h30min" beside the hour asked for is how long it takes
    ("marca uma aula de 1h30min às 15", (15, 0)), ("marca às 15 uma aula de 2:30hs", (15, 0)),
    ("marca às 15h30 aula com 1h30min", (15, 30)), ("marca às 9 o turno de 12:30hs", (9, 0)),
    ("marca uma aula de 1h30min", None), ("marca 5:59h de aula", None),
    # another number beside the hour is not its minutes
    ("marca às 3: 5 pessoas", (3, 0)), ("marca às 9 e 2 pessoas vão", None),
    ("marca às 9h e 18/3", None),
    ("marca no horário:5 da tarde", (17, 0)), ("marca às 8h30 da manhã - 2 pessoas", (8, 30)),
    ("marca às 8h30 da manhã - 18/3", (8, 30)), ("marca às 8h30 da manhã a 2ª aula", None),
    ("marca 10:3 da tarde", None),
    ("marca o turno de 15hs", (15, 0)),
    # two hours, or a range
    ("marca 14h 16h", None), ("marca às 14 16h", None), ("marca às 9 e 10h", None),
    ("marca às 9 e 18/3", None), ("marca às 15:30h e às 17", None),
    ("marca das 3:30pm às 5pm", None), ("marca 3:30pm e 5pm", None), ("marca 3:30pm-5", None),
    ("marca 14:30hs a 16 horas", None), ("marca das 14:30hs às 16hs", None),
    ("marca das 14hs às 15:30hs", None),
    ("marca às 15:30 a aula das 5pm", None),
])
def test_what_is_beside_an_hour_with_minutes_is_told_apart_from_it(text, asked):
    assert asked_time(text) == asked
    if asked is None:
        assert _means(text) == {"none"}
    else:
        assert _differs("open_gate", _call(at="{:02d}:{:02d}".format(*asked)), text) is None


def test_the_words_are_read_in_any_letter_case_and_none_is_no_message():
    assert asked_time("MARCA ÀS 16") == (16, 0)
    assert asked_time(None) is None and asked_date(None, TODAY, readers=READERS) is None


# ── the reading: the ONE date ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,asked", [
    ("marca amanhã", (5, 3, None)),
    ("marca dia 18/3", (18, 3, None)),
    ("marca dia 18/3/2027", (18, 3, 2027)),
    ("marca hoje, pode ser 4/3", (4, 3, None)),
    ("agenda 18/3. Pode ser 18/3/2027", (18, 3, 2027)),
    ("dia 18/3 não dá, marca 19/3", (19, 3, None)), ("dia 18/3 não, marca 19/3", (19, 3, None)),
    # the date after an hour with a dot is still of its clause
    ("marca às 3 p.m. amanhã", (5, 3, None)), ("marca às 15.30 dia 18/3", (18, 3, None)),
    ("marca 18/3, 15h ou 16h", (18, 3, None)), ("marca 18/3 o 2º turno", (18, 3, None)),
])
def test_the_date_asked_for(text, asked):
    assert asked_date(text, TODAY, readers=READERS) == asked


@pytest.mark.parametrize("text", [
    "", "marca às 9", "o passeio foi 18/3", "marca hoje, marca amanhã", "marca 18/3 ou 19/3",
    "marca dias 18 e 19/3", "marca 18 a 20/3", "marca antes do dia 18/3", "18/3 não serve",
])
def test_no_single_date_is_asked_for(text):
    assert asked_date(text, TODAY, readers=READERS) is None


def test_two_written_years_of_one_day_leave_the_year_out():
    text = "marca 18/3/2027, pode ser 18/3/2028"
    readers = ClockReaders(mentions=lambda c, t: [date(2027, 3, 18)], written=_written, when=_when)
    assert asked_date(text, TODAY, readers=readers) == (18, 3, None)


def test_a_year_written_for_another_day_is_not_this_ones():
    readers = ClockReaders(mentions=lambda c, t: [date(2027, 3, 18)],
                           written=lambda c: [(18, 3, None), (18, 4, 2031), (17, 3, 2031)],
                           when=_when)
    assert asked_date("marca dia 18/3", TODAY, readers=readers) == (18, 3, None)


# ── the comparison ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("asked,meant", [
    ((3, 0), {(3, 0), (15, 0)}), ((11, 0), {(11, 0), (23, 0)}), ((1, 0), {(1, 0), (13, 0)}),
    ((3, 30), {(3, 30), (15, 30)}), ((12, 0), {(12, 0), (0, 0)}), ((12, 30), {(12, 30), (0, 30)}),
    ((0, 0), {(0, 0)}), ((0, 30), {(0, 30)}), ((13, 0), {(13, 0)}), ((15, 30), {(15, 30)}),
])
def test_an_hour_whose_half_of_the_day_nobody_said_has_both(asked, meant):
    assert meant_times(asked) == meant


def _means(text: str) -> "set[str]":
    """The hours that agree with the message, asked of a call at an hour that no message here asks
    for; ``{"any"}`` when that one agrees too, and ``{"none"}`` when no hour of the day does."""
    try:
        found = _differs("open_gate", _call(at="07:07"), text)
    except (HourNotRead, HourNotWritten):
        return {"none"}
    return {"any"} if found is None else {f"{h:02d}:{m:02d}" for h, m in meant_times(found.asked_time)}


@pytest.mark.parametrize("text", ["marca às 3:30", "marca às 3:30 da manhã", "marca às 16", "às 12", "bom dia"])
def test_the_calls_that_pass_are_those_hours_and_no_other(text):
    day = {f"{h:02d}:{m:02d}" for h in range(24) for m in range(60)}
    passes = {at for at in day if _differs("open_gate", _call(at=at), text) is None}
    assert passes == (day if _means(text) == {"any"} else _means(text))


@pytest.mark.parametrize("text,meant", [
    ("marca às 3:30", {"03:30", "15:30"}), ("marca às 3h30", {"03:30", "15:30"}), ("3:30", {"03:30", "15:30"}),
    ("marca às 03:30", {"03:30", "15:30"}), ("marca às 12:30", {"12:30", "00:30"}),
    ("reserva 3:30", {"03:30", "15:30"}), ("agenda 11:45", {"11:45", "23:45"}),
    ("reserve 3:30", {"03:30", "15:30"}), ("reserve 9:15 please", {"09:15", "21:15"}),
    # said, or written in 24 hours
    ("marca às 3:30 da tarde", {"15:30"}), ("marca às 3:30 da manhã", {"03:30"}),
    ("marca às 8:30 da noite", {"20:30"}), ("marca às 2:30 da madrugada", {"02:30"}),
    ("reserve 3:30pm", {"15:30"}), ("reserve 3:30 am", {"03:30"}), ("reserve 12:30am", {"00:30"}),
    ("marca às 15:30", {"15:30"}), ("marca às 0:30", {"00:30"}),
    # said once, of an hour written twice
    ("marca às 3:30, pode ser 3:30 da tarde", {"15:30"}), ("marca às 3:30, pode ser 15:30", {"15:30"}),
    ("marca às 3, pode ser às 3", {"03:00", "15:00"}),
])
def test_the_hours_of_a_call_that_agree_with_the_message(text, meant):
    assert _means(text) == meant


_IN_THE_AFTERNOON = {
    "marca às": ["da tarde", "de tarde", "à tarde", "a tarde", "na tarde", "pela tarde", "amanhã à tarde",
                 "pm"],
    "agenda a las": ["de la tarde", "por la tarde", "en la tarde", "mañana por la tarde", "esta tarde", "pm"],
    "reserve at": ["in the afternoon", "tomorrow afternoon", "this afternoon", "pm"],
}


@pytest.mark.parametrize("ask,part", [(ask, part) for ask, parts in _IN_THE_AFTERNOON.items()
                                      for part in parts])
@pytest.mark.parametrize("hour,at", [("3", "15:00"), ("3h", "15:00"), ("3 h", "15:00"), ("3hs", "15:00"),
                                     ("3:30", "15:30"), ("3h30", "15:30"), ("3:30h", "15:30")])
def test_whatever_joins_it_to_the_hour_the_word_leaves_one_reading(ask, part, hour, at):
    assert _means(f"{ask} {hour} {part}") == {at}


@pytest.mark.parametrize("text,meant", [
    ("marca às 8h da noite", {"20:00"}), ("marca às 8 de noite", {"20:00"}), ("marca às 8 à noite", {"20:00"}),
    ("marca às 3 da manhã", {"03:00"}), ("marca às 3h de manhã", {"03:00"}), ("marca às 3 pela manhã", {"03:00"}),
    ("marca às 2 de madrugada", {"02:00"}), ("marca às 8 da tarde", {"20:00"}), ("marca às 12 da noite", {"00:00"}),
    ("marca às 8:30 da tarde", {"20:30"}), ("marca às 12:30 da noite", {"00:30"}), ("marca 8h da noite", {"20:00"}),
    ("agenda a las 8 de la noche", {"20:00"}), ("agenda a las 8h de la mañana", {"08:00"}),
    ("agenda para las 8 de noche", {"20:00"}), ("agenda a la 1 de la tarde", {"13:00"}),
    ("reserve at 8 in the morning", {"08:00"}), ("reserve at 8 in the evening", {"20:00"}),
    ("reserve at 8 at night", {"20:00"}), ("reserve at 8pm", {"20:00"}), ("reserve 8 am", {"08:00"}),
    ("reserve at 12pm", {"12:00"}), ("reserve at 12am", {"00:00"}),
    # nobody said it: "de mañana" is of tomorrow, "da tarde toda" is no hour's
    ("agenda a las 8 de mañana", {"08:00", "20:00"}), ("agenda a las 8", {"08:00", "20:00"}),
    ("reserve at 8", {"08:00", "20:00"}), ("reserve at 8 o'clock", {"08:00", "20:00"}), ("at 8", {"08:00", "20:00"}),
    ("a las 8", {"08:00", "20:00"}), ("marca às 8 a noite toda", {"none"}),
    # said just before the hour…
    ("marca hoje à tarde às 3", {"15:00"}), ("marca amanhã de manhã às 8:30", {"08:30"}),
    ("agenda mañana por la mañana a las 8", {"08:00"}), ("reserve tomorrow evening at 8", {"20:00"}),
    # …and of something else
    ("marca a aula da manhã às 3", {"03:00", "15:00"}), ("marca a aula da manhã às 15", {"15:00"}),
])
def test_the_half_of_the_day_in_the_three_languages(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text,meant", [
    ("marca às 3 e meia", {"03:30", "15:30"}), ("marca às 15h e meia", {"15:30"}), ("marca 15h e meia", {"15:30"}),
    ("marca às 3 e meia da tarde", {"15:30"}), ("marca 3 e meia da tarde", {"15:30"}),
    ("marca pras 3 horas e meia", {"03:30", "15:30"}), ("marca às 15 e quinze", {"15:15"}),
    ("marca às 9 e vinte e cinco da noite", {"21:25"}), ("marca às 15 horas e 30 minutos", {"15:30"}),
    ("às 9 e 15", {"09:15", "21:15"}), ("marca às 15 e 30", {"15:30"}), ("marca às 15 e 05", {"15:05"}), ("marca às 9 e 20 pra mim", {"09:20", "21:20"}),
    ("marca às 9 e 15 da noite", {"21:15"}), ("agenda a las 15 y 30", {"15:30"}), ("marca às cinco e 15 da tarde", {"17:15"}),
    ("marca às 15 30", {"15:30"}), ("marca às 3 30 da tarde", {"15:30"}), ("marca às 15 30 com a Ombrosa", {"15:30"}),
    ("marca às 15 menos dez", {"14:50"}), ("marca às 15 trinta", {"15:30"}),
    ("agenda a las 3 y media de la tarde", {"15:30"}), ("agenda a las 15 y cuarto", {"15:15"}),
    ("agenda a las 4 menos cuarto", {"03:45", "15:45"}), ("agenda a las 4 menos 10 de la tarde", {"15:50"}),
    ("agenda a la 1 menos cuarto", {"12:45", "00:45"}), ("agenda a la 1 menos cuarto de la tarde", {"12:45"}),
    ("agenda a las 15 30", {"15:30"}), ("reserve at 3 thirty pm", {"15:30"}), ("reserve at 15 30", {"15:30"}),
    # before the hour
    ("marca às quinze pras 4", {"03:45", "15:45"}), ("quinze pras 4", {"03:45", "15:45"}),
    ("pode ser quinze pras 4 da tarde?", {"15:45"}), ("marca às dez para as 16", {"15:50"}),
    ("marca faltando 5 pras 4", {"03:55", "15:55"}), ("marca às cinco minutos pras 12 da noite", {"23:55"}),
    ("marca às quinze pra 1", {"12:45", "00:45"}), ("agenda a las cuarto para las 4", {"03:45", "15:45"}),
    ("reserve at quarter to 4", {"03:45", "15:45"}), ("reserve at a quarter to 4pm", {"15:45"}),
    ("reserve quarter to 4 in the afternoon", {"15:45"}), ("reserve half past 3 pm", {"15:30"}),
    ("reserve at 10 past 3", {"03:10", "15:10"}),
    # the number is a day, a room or people, and the hour is what it was
    ("marca dia 15 pras 4", {"04:00", "16:00"}), ("marca 18/3 pras 4", {"04:00", "16:00"}),
    ("reserva às 20 um quarto pra 2", {"none"}), ("marca às 20 pra 2 pessoas", {"20:00"}),
    ("marca às 9 20 de março", {"09:00", "21:00"}), ("marca 3 pras 16", {"none"}),
])
def test_minutes_said_in_words_or_apart_are_never_left_behind(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text,meant", [
    # pt
    ("marca às 15h 20 de novembro", {"15:00"}), ("marca 15h 20 de novembro", {"15:00"}), ("15h 20 de novembro", {"15:00"}),
    ("marca às 15 20 de novembro", {"15:00"}), ("marca às 15h 20 nov", {"15:00"}), ("marca às 15 h 10 de março", {"15:00"}),
    ("marca às 15h 20/11", {"15:00"}), ("marca às 15h vinte de novembro", {"15:00"}), ("marca às 15h 20 do 11", {"15:00"}),
    ("marca às 15h vinte e um de novembro", {"15:00"}), ("marca às 9h 10 de março", {"09:00", "21:00"}),
    ("marca às 15h30 20 de novembro", {"15:30"}), ("marca 20 de novembro às 15h", {"15:00"}),
    # es
    ("agenda a las 15h 20 de noviembre", {"15:00"}), ("agenda a las 15 20 de noviembre", {"15:00"}),
    ("agenda a las 15h veinte de enero", {"15:00"}), ("agenda a las 15h 20 del 11", {"15:00"}),
    # en
    ("reserve at 15h 20 november", {"15:00"}), ("reserve at 15 20 november", {"15:00"}), ("reserve at 3pm 20 nov", {"15:00"}),
    ("reserve at 15h 20 of november", {"15:00"}), ("reserve at 15h 20th of november", {"15:00"}),
    # and no month follows
    ("marca às 15h 20", {"15:20"}), ("marca às 15h 20 amanhã", {"15:20"}),
    ("marca às 15h e vinte", {"15:20"}), ("agenda a las 15h 20 del jueves", {"15:20"}),
])
def test_a_number_before_a_month_is_a_day_and_not_the_minutes(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("ask,at,sentence", [
    ("marca", "às", ["uma aula de {}", "por {}", "durante {}", "{} de duração", "uma sessão com {} de duração",
                     "{} de aula", "daqui a {}", "mais {}", "em {}"]),
    ("agenda", "a las", ["una clase de {}", "por {}", "durante {}", "{} de duración", "{} de clase", "en {}"]),
    ("reserve", "at", ["for {}", "a kayak for {}", "a class of {} long", "in {}"]),
], ids=["pt", "es", "en"])
@pytest.mark.parametrize("length", ["1h", "2 h", "2 horas", "2 hours", "1h30", "1h30min", "1:30h", "12h", "3h e meia"])
def test_a_length_of_time_is_not_an_hour(ask, at, sentence, length):
    for form in sentence:
        said = form.format(length)
        assert asked_time(f"{ask} {said}") is None
        assert _means(f"{ask} {said}") == {"none"}      # and the hour is not said
        assert _means(f"{ask} {at} 15 {said}") in ({"15:00"}, {"none"})      # "reserve at 15 a kayak for 1h" is asked about
        # Before the hour it can be the first end of a range ("de 1h às 15"): that is not compared.
        assert asked_time(f"{ask} {said} {at} 15") in (None, (15, 0))
        assert _means(f"{ask} {said}, {at} 15") == {"15:00"}


@pytest.mark.parametrize("text,meant", [
    ("marca a aula de 15h", {"15:00"}), ("marca a aula de 8h30", {"08:30", "20:30"}), ("marca 15h de amanhã", {"15:00"}),
    ("marca no horário de 3h", {"none"}), ("marca 3h de sexta", {"03:00", "15:00"}),
    ("marca a de 3:30", {"03:30", "15:30"}), ("marca a aula de 3h da tarde", {"15:00"}),
    ("reserve for 3:30", {"03:30", "15:30"}), ("reserve for 3pm", {"15:00"}), ("marca 3h", {"03:00", "15:00"}),
])
def test_what_looks_like_a_length_and_is_an_hour(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("ask", ["marca às", "marca as", "marca pras", "às", "agenda a las", "a las",
                                 "reserva para las", "reserve at", "at"])
@pytest.mark.parametrize("hour,meant", [
    ("15.30", {"15:30"}), ("15,30", {"15:30"}), ("3.30", {"03:30", "15:30"}), ("15.30h", {"15:30"}),
    ("9,05", {"09:05", "21:05"}), ("15.00", {"15:00"}), ("3.30pm", {"15:30"}), ("3:30 p.m.", {"15:30"}),
    ("3:30 p. m.", {"15:30"}), ("3 p.m.", {"15:00"}), ("3h p.m", {"15:00"}), ("3:30 a.m.", {"03:30"}),
    ("3.30 P.M.", {"15:30"}), ("12.30 a. m.", {"00:30"}),
])
def test_a_dot_or_a_comma_inside_an_hour_does_not_end_it(ask, hour, meant):
    assert _means(f"{ask} {hour}") == _means(f"{ask} {hour} com a Ombrosa") == meant


@pytest.mark.parametrize("ask", ["marca às {}", "às {}", "marca amanhã às {} com a Ombrosa", "agenda a las {}", "a las {}",
                                 "reserve at {}", "at {} please"])
@pytest.mark.parametrize("hour", ["15:30h", "15h30", "15.30", "15:30 hs", "15:30 h", "15:30hrs", "15h30min", "15,30h", "3:30pm",
                                  "3:30 pm", "3.30 p.m.", "3h30 p.m."])
def test_the_minutes_before_a_unit_are_the_hours_whatever_the_writing(ask, hour):
    text = ask.format(hour)
    assert _means(text) == {"15:30"}
    source = _Source()
    assert not _run(_gate(source, text), "open_gate", _call("15:00")).ok and source.calls == []
    assert _run(_gate(source, text), "open_gate", _call("15:30")).ok


def test_a_long_number_that_counts_is_no_hour():
    for text in ("marca as 1500 pessoas às 9", "marca as 300 pessoas às 9"):
        assert _means(text) != {"15:00"} and not isinstance(_run(_gate(_Source(), text), "open_gate", _call("09:00")), HourToAsk)


@pytest.mark.parametrize("text,meant", [
    ("marca às 3.30 da tarde", {"15:30"}), ("marca 3,30 da tarde", {"15:30"}), ("marca 15.30h", {"15:30"}),
    ("agenda a las 3,30 de la tarde", {"15:30"}), ("reserve at 3.30 in the afternoon", {"15:30"}),
    ("3:30 p.m.", {"15:30"}), ("marca a das 15.30", {"15:30"}),
    # the dot that ends the sentence too
    ("marca às 3 p.m. Tenho aula às 9", {"none"}), ("marca às 15.30. Obrigado", {"15:30"}),
    ("marca às 3 p.m., com a Ombrosa", {"15:00"}),
    ("marca o da tarde às 15", {"15:00"}), ("si a las 15 llueve", {"none"}),
    # a comma or a dot that is not inside the hour
    ("marca às 15, 30 pessoas", {"15:00"}), ("marca às 15, 2 ou 3 pessoas", {"15:00"}),
    ("marca às 15, 18/3 ou 19/3", {"none"}), ("marca umas 3 aulas às 15", {"none"}),
    ("às 15 fica complicado, melhor às 16", {"none"}), ("marca às 10. 15 pessoas vão", {"10:00", "22:00"}),
    ("marca às 10 o jantar de 15,30", {"none"}),
])
def test_what_else_a_dot_or_a_comma_does(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("denied", [
    "às 15 não", "às 15h não", "às 15:30 não", "às 15 da tarde nao", "marca às 15 não", "às 15 não dá", "não às 15",
    "não marca às 15", "às 15 não rola", "a las 15 no", "agenda a las 15 no", "a las 15 no puedo", "no a las 15",
    "at 15 no", "at 15 doesn't work", "not at 15", "reserve at 15 no",
])
@pytest.mark.parametrize("instead", ["às 16", "só às 16", "melhor às 16", "prefiro às 16h", "quero às 16 então",
                                     "marca às 16", "a las 16", "solo a las 16", "mejor a las 16", "at 16",
                                     "only at 16", "rather at 16 please", "às 4 da tarde", "só às 4 da tarde"])
def test_an_hour_beside_one_that_is_denied_is_asked_about(denied, instead):
    for stop in (", ", ". ", "; ", " mas ", " pero ", " but "):
        assert _means(f"{denied}{stop}{instead}") == {"none"}
    assert _means(f"{instead}, {denied}") == _means(f"{denied}, desculpa, {instead}") == {"none"}
    assert isinstance(_run(_gate(_Source(), f"{denied}, {instead}"), "open_gate", _call("16:00")), HourToAsk)


@pytest.mark.parametrize("said,back,instead", [
    *(("{}às 15{} " + back + " {}", back, at) for at in ("16", "às 16", "16h", "dezesseis") for back in (
        "aliás", "alias", "na verdade", "melhor", "ou melhor", "digo", "quer dizer", "desculpa", "ops", "aliás,", "não,",
        "não, desculpa,", "digo,", "perdão,")),
    *(("{}a las 15{} " + back + " {}", back, at) for at in ("16", "a las 16", "16h", "dieciséis") for back in (
        "mejor", "digo", "perdón,", "no,", "mejor dicho", "quiero decir", "en realidad")),
    *(("{}at 15{} " + back + " {}", back, at) for at in ("16", "at 16", "4pm", "sixteen") for back in (
        "I mean", "sorry,", "no,", "no wait,", "actually", "make it", "or rather")),
])
def test_a_correction_with_two_hours_is_asked_about(said, back, instead):
    for stop in (",", ".") if back.endswith(",") else (",", ".", ""):      # "às 15 não" is a denial
        for ask in ("", "reserva ", "reserve "):
            assert _means(said.format(ask, stop, instead)) == {"none"}
            assert isinstance(_run(_gate(_Source(), said.format(ask, stop, instead)), "open_gate", _call("16:00")), HourToAsk)


@pytest.mark.parametrize("text,meant", [
    ("às 15 não, 16", {"none"}), ("a las 15 no, 16", {"none"}), ("at 15 no, 16", {"none"}), ("às 15 não dá, melhor 16", {"none"}),
    ("marca às 15, não, marca às 16", {"none"}), ("marca às 15, aliás marca às 16", {"none"}), ("às 15, aliás 16h30 com a Ombrosa", {"none"}),
    ("às 15, aliás 16, digo 17", {"none"}), ("às 15 e 30, aliás 16", {"none"}), ("às 15 ou 16, aliás 17", {"none"}),
    ("marca uma aula, melhor às 15", {"15:00"}),
    # near the hour it takes the place of, in the same half of the day or in the next one
    ("às 3 da tarde, aliás 4", {"none"}), ("às 11 da manhã, aliás 1", {"none"}), ("at 3pm, I mean 4", {"none"}), ("às 15, aliás 3:30", {"none"}),
    ("às 8 da manhã, aliás 2", {"none"}), ("at 3, I mean 4", {"none"}), ("às 3 da tarde, aliás 9 da manhã", {"none"}),
    # nothing that is an hour takes its place
    ("às 15, melhor 16 pessoas", {"15:00"}), ("às 15, não, 16 pessoas", {"none"}), ("às 15, melhor sexta", {"15:00"}),
    ("às 15, aliás 16/3", {"none"}), ("às 15, aliás 16 de março", {"none"}), ("às 15, não?", {"none"}), ("às 15, aliás 20 reais", {"none"}),
    ("às 15, melhor às 16 não", {"none"}), ("às 16, não às 15", {"none"}), ("às 15, desculpa a demora", {"none"}),
    # …nor does it take the place of an hour
    ("não, 16", {"none"}), ("marca 3 aulas, não, 4", {"none"}),
])
def test_what_takes_back_an_hour_and_what_does_not(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text", ["às 15, aliás 16 ou 17", "às 15, aliás 30", "às 15, aliás 16 e 5",
                                  "às 15, não 16", "a las 15, no 16"])
def test_an_hour_that_was_taken_back_is_not_asked_for_when_nobody_can_read_the_other(text):
    with pytest.raises(HourNotRead):
        _differs("open_gate", _call(at="15:00"), text)


_H = "{:02d}:00".format


@pytest.mark.parametrize("text,runs,refused,asked", [
    # busy, denied, or the one to avoid
    ("às 15h tenho médico, marca outro horário", [], [], [15, 16, 9]), ("às 15h tenho médico marca às 17h", [], [], [17, 15, 16]),
    ("marca às 16h porque às 15h tenho médico", [], [], [16, 15, 17]), ("marca às 16h que às 15h eu tenho médico", [], [], [16, 15]),
    ("não posso às 15h nem às 16h", [], [], [15, 16, 17]), ("às 3 tenho médico", [], [], [3, 15, 16]),
    ("em vez de 15h marca às 16h", [], [], [16, 15]), ("marca às 16h em vez das 15h", [], [], [16, 15]),
    ("marca qualquer horário menos às 15h", [], [], [15, 16]), ("a las 3 tengo médico, agenda a las 5", [], [], [5, 17, 3, 15]),
    ("at 3pm I have a doctor's appointment, reserve another time", [], [], [15, 16]), ("marca às 15h, tenho médico às 15h", [], [], [15, 16]),
    # a limit, which the call has to respect, and which is not the hour asked for
    ("marca depois da reunião das 15h", [], [], [14, 15, 16]), ("marca depois das 15h", [], [], [15, 9, 16]), ("marca antes das 15h", [], [], [15, 16, 14]),
    ("marca a partir das 15h", [], [], [14, 15, 16]), ("marca até as 15h", [], [], [16, 15, 14]), ("marca depois das 3", [], [], [3, 2, 4, 15, 16]),
    ("reserve after my 3pm class", [], [], [15, 9, 16]), ("agenda antes de la reunión de las 15", [], [], [15, 14]), ("marca das 15h em diante", [], [], [14, 15, 16]),
    ("marca depois das 14h e antes das 17h", [], [], [14, 17, 9, 15, 16]), ("marca antes das 15h ou depois das 17h", [], [], [16, 15, 17]),
    ("não posso antes das 15h", [], [], [14, 15, 16]), ("estou ocupado até as 15h, marca pra mim", [], [], [14, 15, 16]),
    ("trabalho até às 18h, marca às 19h", [], [], [19, 17, 20]), ("marca às 4, só posso depois das 14h", [], [], [16, 4, 15]),
    ("marca às 16h antes da aula das 17h", [], [], [16, 17, 15]),
    # the hour is somebody else's, or it can be of either
    ("às 15h começa a reunião, marca pra mim", [], [], [16, 15]), ("o ônibus passa às 15h, marca a aula", [], [], [16, 15]),
    ("marca depois da aula às 15h", [], [], [16, 15]), ("reserve after lunch at 3pm", [], [], [16, 15]),
    ("reserve from 7 o'clock in the afternoon to 8 o'clock in the afternoon", [], [], [9, 7, 19, 20]), ("marca antes das 22 05pm", [], [], [9, 22, 17]),
    ("marca as 1 não dá", [], [], [1, 13, 16]), ("às 10 horas menos quinze da manhã", [], [10, 22, 9], []), ("marca às 1 horaspm", [13], [1], []),
    # …and it is the one asked for
    ("às 15h tá bom", [15], [16], []), ("às 15h fica ótimo", [15], [16], []), ("às 15h tenho livre", [15], [16], []), ("at 3pm is fine", [15], [16], []),
    ("marca depois de amanhã às 15h", [15], [16], []), ("marca às 15h depois da aula", [], [], [16, 15]), ("marca às 15h que depois tenho médico", [], [], [16, 15]),
    ("marca às 15h com a Ombrosa que trabalha à tarde", [], [], [16, 15]), ("marca às 15h antes que lote", [], [], [16, 15]),
])
def test_what_each_hour_of_the_message_is_for(text, runs, refused, asked):
    got = {"runs": [], "refused": [], "asked": []}
    for hour in (*runs, *refused, *asked):
        result = _run(_gate(_Source(), text), "open_gate", _call(at=_H(hour)))
        got["runs" if result.ok else "asked" if isinstance(result, HourToAsk) else "refused"].append(hour)
    assert (got["runs"], got["refused"], got["asked"]) == (runs, refused, asked)


def test_the_class_of_a_refusal_is_in_the_log(caplog):
    caplog.set_level(logging.INFO)
    for text, at in (("marca de manhã", "09:00"), ("marca às 14 e 15", "10:00"), ("às 15h tenho médico", "15:00"), ("marca depois das 15h", "15:00"),
                     ("às 15h tenho médico", "16:00"), ("cheguei às 9h", "09:00")):
        _run(_gate(_Source(), text), "open_gate", _call(at=at))
    assert [r.getMessage().removeprefix("event=asked_clock_") for r in caplog.records if r.name == ac.log.name] == [
        "refused_at_execute tool=open_gate part=hour_never_said", "refused_at_execute tool=open_gate part=hour_not_written",
        "hour_to_ask tool=open_gate reason=denied", "hour_to_ask tool=open_gate reason=denied",
        "hour_to_ask tool=open_gate reason=no_hour_asked_for", "hour_to_ask tool=open_gate reason=not_the_one_asked_for"]


def test_an_hour_that_a_limit_takes_back_is_asked_about():
    for text in ("às 15, melhor depois das 16", "marca às 15, só posso depois das 16"):
        with pytest.raises(HourNotRead) as read:
            _differs("open_gate", _call(at="15:00"), text)
        assert read.value.reason == "denied"
        with pytest.raises(HourNotRead):
            _differs("open_gate", _call(at="17:00"), text)


@pytest.mark.parametrize("text,asked", [
    ("marca dia 18/3, aliás 19/3", (19, 3, None)), ("marca dia 18/3, não, 19/3", (19, 3, None)), ("marca amanhã às 15, aliás 16", (5, 3, None)),
    ("marca amanhã, aliás hoje", (4, 3, None)), ("marca dia 18/3 às 15, digo, 19/3", (19, 3, None)),
])
def test_a_date_that_was_taken_back_is_not_the_one_asked_for(text, asked):
    assert asked_date(text, TODAY, readers=READERS) == asked


def test_a_date_taken_back_leaves_one_written_date():
    assert day_is_grounded("2027-03-19", "marca dia 18/3, aliás 19/3", [], readers=READERS)


@pytest.mark.parametrize("text,meant", [
    # the comma after the words that take back, and none before them
    ("às 19 digo, 8", {"none"}), ("às 21 desculpa, às 3", {"none"}), ("a las 9 perdón, 10", {"none"}),
    ("at 21 sorry, 8", {"none"}),
    # a length just before the hour is no end of a range
    ("marca uma aula de 1h às 15", {"15:00"}), ("marca uma aula de 1h30min às 15", {"15:00"}), ("marca por 2 horas às 9", {"09:00", "21:00"}),
    ("agenda una clase de 2 horas a las 21", {"21:00"}), ("reserve the room, for 10h at 9:30", {"09:30", "21:30"}),
    ("marca uma aula de uma hora e meia às 15", {"15:00"}), ("marca a aula, dura 2h às 15", {"15:00"}), ("reserve 10 to 12", {"none"}), ("marca de 1h às 3", {"none"}), ("marca de 9h às 11h", {"none"}),
    # the unit between the hour in words and its minutes, and an hour of two words
    ("marca dez horas e meia da noite", {"22:30"}), ("agenda doce horas y media de la tarde", {"12:30"}),
    ("reserve at twenty two thirty", {"22:30"}),
    # the minutes apart in each member of a list
    ("marca às 2 15 da tarde, 3 15 da tarde ou 4 15 da tarde", {"none"}),
])
def test_what_stands_between_the_words_of_an_hour_does_not_change_it(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text", ["às 15 não às 16", "marca às 16 e não às 15", "a las 3 no a las 4", "reserve at 4 not at 3",
                                  "marca às 15 e às 16 não", "agenda a las 3 y a las 4 no", "reserve at 3 and at 4 no",
                                  # taken back, and no other hour said
                                  "às 8 da manhã, digo, da noite", "at 8 am, sorry, in the evening", "às 14h, melhor 30 minutos depois",
                                  "às 14h, melhor mais tarde", "a las 14h, mejor más tarde", "at 3, actually an hour later",
                                  "agenda trece menos diez de la noche", "reserve at 15 to 5am", "15 to 4", "at half 4", "para 8 às 9h"])
def test_two_readings_of_one_breath_are_not_nothing(text):
    with pytest.raises((HourNotRead, HourNotWritten)):
        _differs("open_gate", _call(at="13:13"), text)


def test_an_hour_affirmed_before_the_denied_one_is_asked_about():
    for text in ("marca às 16, às 15 não", "às 16, não às 15", "marca às 16, não marca às 15",
                 "agenda a las 16, a las 15 no", "reserve at 16, not at 15"):
        assert _means(text) == {"none"}


_HALF, _BOTH = {"20:00"}, {"08:00", "20:00"}


@pytest.mark.parametrize("text,meant", [
    # pt: after "às", with minutes, and with a word for the half of the day
    ("marca às oito", _BOTH), ("marca às oito horas", _BOTH), ("às oito", _BOTH), ("marca pras oito", _BOTH), ("marca as oito", _BOTH),
    ("marca às oito da noite", _HALF), ("marca oito da noite", _HALF), ("marca às oito à noite", _HALF), ("marca às vinte", _HALF),
    ("marca às vinte e duas", {"22:00"}), ("marca às dezesseis", {"16:00"}), ("marca às vinte e três", {"23:00"}),
    ("marca às zero horas", {"00:00"}), ("agenda a las cero horas", {"00:00"}), ("marca à uma", {"01:00", "13:00"}), ("marca uma da tarde", {"13:00"}), ("marca às duas e meia", {"02:30", "14:30"}),
    ("marca às oito e quinze", {"08:15", "20:15"}), ("oito e quinze", {"08:15", "20:15"}), ("marca oito e meia da noite", {"20:30"}),
    ("marca às vinte e cinco", {"20:05"}), ("marca às vinte e duas e quinze", {"22:15"}), ("marca às quinze e trinta", {"15:30"}),
    ("marca às três e vinte e cinco da tarde", {"15:25"}), ("pode ser 8 e meia?", {"08:30", "20:30"}),
    # pt: before the hour
    ("15 para as oito", {"07:45", "19:45"}), ("às 15 para as oito", {"07:45", "19:45"}), ("quinze para as oito", {"07:45", "19:45"}),
    ("marca às quinze para as oito", {"07:45", "19:45"}), ("marca às 15 pras oito da noite", {"19:45"}),
    ("marca às dez para as dezesseis", {"15:50"}), ("faltando cinco pras oito", {"07:55", "19:55"}),
    ("quinze para a uma", {"12:45", "00:45"}), ("dez pra uma", {"12:50", "00:50"}), ("quinze para a uma da tarde", {"12:45"}),
    # pt: noon and midnight, which leave one reading
    ("meio-dia", {"12:00"}), ("marca ao meio-dia", {"12:00"}), ("marca amanhã meio dia", {"12:00"}), ("meio-dia e meia", {"12:30"}),
    ("marca ao meio-dia e meia", {"12:30"}), ("marca meio dia e quinze", {"12:15"}), ("marca ao meio-dia e 20", {"12:20"}),
    ("meio dia e meio", {"12:30"}), ("marca ao meio-dia e meio", {"12:30"}), ("marca à meia-noite e meio", {"00:30"}),
    ("agenda al mediodía y medio", {"12:30"}), ("marca à meia-noite", {"00:00"}), ("marca meia noite e meia", {"00:30"}),
    # pt: with no verb and nothing before it
    ("cinco da tarde", {"17:00"}), ("cinco e meia da tarde", {"17:30"}), ("cinco e 15 da tarde", {"17:15"}), ("5 da tarde", {"17:00"}),
    ("amanhã cinco da tarde", {"17:00"}), ("oi, oito da noite", {"20:00"}), ("marca às quinze para o meio-dia", {"11:45"}),
    ("dez para a meia-noite", {"23:50"}),
    # es
    ("agenda a las ocho", _BOTH), ("agenda a las ocho de la noche", _HALF), ("agenda ocho de la noche", _HALF), ("a la una", {"01:00", "13:00"}), ("cinco de la tarde", {"17:00"}),
    ("las ocho menos cuarto", {"07:45", "19:45"}), ("agenda a las ocho menos cuarto", {"07:45", "19:45"}),
    ("agenda a las ocho menos cuarto de la noche", {"19:45"}), ("agenda a las ocho y media", {"08:30", "20:30"}),
    ("las ocho y cuarto", {"08:15", "20:15"}), ("cuarto para las ocho", {"07:45", "19:45"}), ("agenda a las once", {"11:00", "23:00"}),
    ("agenda a la una menos cuarto", {"12:45", "00:45"}), ("agenda a las veintidós", {"22:00"}), ("agenda al mediodía", {"12:00"}),
    ("agenda al mediodía y media", {"12:30"}), ("agenda a medianoche", {"00:00"}), ("agenda al medio día", {"12:00"}),
    # en
    ("reserve at eight", _BOTH), ("reserve at eight pm", _HALF), ("reserve eight pm", _HALF), ("reserve eight o'clock", _BOTH), ("five in the afternoon", {"17:00"}), ("five pm", {"17:00"}),
    ("quarter to eight", {"07:45", "19:45"}), ("reserve at quarter to eight", {"07:45", "19:45"}), ("reserve at ten to eight", {"07:50", "19:50"}),
    ("half past seven", {"07:30", "19:30"}), ("reserve at half past seven pm", {"19:30"}), ("quarter past eight", {"08:15", "20:15"}),
    ("reserve at eight thirty", {"08:30", "20:30"}), ("reserve eight thirty pm", {"20:30"}), ("reserve at twenty past eight", {"08:20", "20:20"}),
    ("reserve at noon", {"12:00"}), ("reserve at midnight", {"00:00"}), ("reserve at quarter to noon", {"11:45"}),
])
def test_an_hour_in_words_is_read_as_the_same_one_in_digits(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text", [
    # a number in words that is no hour
    "marca as duas aulas", "marca vinte e cinco pessoas", "marca três aulas", "reserve at once", "agenda para las dos personas",
    "marca uma e quinze pessoas", "marca duas horas de aula", "marca uma aula de duas horas", "agenda por dos horas", "reserve for two hours",
    "marca meio dia de aula", "reserva por meio dia", "reserve a table for eight", "marca duas e meia horas de aula",
    # bounds, ranges and alternatives
    "marca antes das oito", "marca depois das oito e meia", "marca até às oito", "marca antes do meio-dia", "marca até o meio-dia",
    "marca perto do meio-dia", "agenda hasta el mediodía", "agenda antes de las ocho", "reserve before noon", "reserve after eight pm",
    "marca das oito às dez", "marca de oito às dez", "oito às dez", "marca entre as oito e as nove", "marca entre oito e dez",
    "agenda de las ocho a las diez", "agenda entre las ocho y media y las nueve", "reserve from eight to ten", "reserve between eight and ten",
    "marca às oito ou nove", "marca às 8 ou nove", "marca às oito, nove ou dez", "agenda a las ocho o nueve", "reserve at eight or nine",
    "marca às oito e às nove", "marca do meio-dia às 14",
])
def test_the_words_that_are_not_one_hour(text):
    counts = text in ("marca as duas aulas", "marca vinte e cinco pessoas", "marca três aulas", "reserve at once", "agenda para las dos personas",
                      "marca uma e quinze pessoas")      # "a table for eight" can be of eight people or at eight
    assert asked_time(text) is None and _means(text) == ({"any"} if counts else {"none"})


def test_an_hour_in_words_is_read_beside_a_number_that_is_not_one():
    for text in ("marca as duas aulas às oito", "marca uma às oito", "marca vinte e cinco pessoas às oito", "agenda dos clases a las ocho",
                 "reserve two seats at eight", "marca às oito, três pessoas"):
        assert _means(text) == _BOTH


@pytest.mark.parametrize("count,ask", [
    *((count, "{} às {}") for count in (
        "mesa para 4", "mesa pra 4", "mesa 4", "sala 3", "a sala nº 3", "quadra 2", "para 2 pessoas",
        "mesa para 4 ou 5", "mesa para 4 pessoas", "de 2 a 3 lugares", "2 ou 3 lugares", "mesa para quatro")),
    *((count, "{} a las {}") for count in (
        "mesa para 4", "una mesa para 4", "mesa 4", "sala 3", "habitación 12", "para 2 personas",
        "mesa para 4 o 5", "4 o 5 personas", "mesa para cuatro")),
    *((count, "{} at {}") for count in (
        "table for 4", "a table for 4", "room 3", "a party of 6", "for 2 people", "table for 4 or 5", "3 or 4 seats",
        "table for four")),
])
def test_a_count_is_not_an_hour_and_does_not_hide_the_one_beside_it(count, ask):
    for hour, meant in (("21h", {"21:00"}), ("21", {"21:00"}), ("21:30", {"21:30"}), ("9 pm", {"21:00"})):
        said = ask.format(count, hour)
        assert _means(f"reserva {said}") == _means(f"reserve {said}") == meant


@pytest.mark.parametrize("text,meant", [
    ("mesa para 4 a las 21h", {"21:00"}), ("mesa para 4 às 21h", {"21:00"}), ("table for 4 at 9pm", {"21:00"}),
    ("para 2 pessoas às 21h", {"21:00"}), ("reserva para 4 às 21h", {"21:00"}), ("reserva para 4 a las 21h", {"21:00"}),
    ("reserva mesa para 4 às 9", {"09:00", "21:00"}),
    ("marca a sala 3 das 15 às 16", {"none"}), ("marca a sala 3 às 15 ou 16", {"none"}),
    # the number is the hour
    ("reserva a sala 15h", {"15:00"}), ("reserva mesa para 8 da noite", {"20:00"}), ("reserva a sala 3:30", {"03:30", "15:30"}),
    ("reserve a table for 8pm", {"20:00"}), ("reserva a sala às 3", {"03:00", "15:00"}),
])
def test_a_place_and_an_hour_are_told_apart(text, meant):
    assert _means(text) == meant


@pytest.mark.parametrize("text", [
    # a price, a date or an amount, or nobody can tell
    "marca 15.30", "marca 15,30", "marca dia 15.10", "agenda o jantar de 15,30", "marca uma aula de 1,5h",
    "agenda una clase de 2,5 horas", "reserve it for 2.5 hours",
])
def test_a_number_with_a_dot_alone_is_no_hour(text):
    assert asked_time(text) is None and _means(text) == {"none"}


@pytest.mark.parametrize("text", [
    # a bare number and a word: three people in the afternoon, or at three
    "marca 3 à tarde", "agenda 3 por la tarde", "reserve 3 in the afternoon",
    # bounds, ranges, alternatives and quantities
    "agenda antes de las 3:30", "agenda después de las 3:30", "agenda hasta las 3h", "agenda sobre las 3:30",
    "agenda de 3 a las 5", "agenda de las 3 a las 5", "agenda a las 3 o 4", "agenda para las 2 personas",
    "agenda a las 3 o a las 4", "reserve at 3 or 4", "reserve 3pm to 5pm", "reserve 3pm-5pm",
    "reserve at 2 places", "reserve at 3 and at 4", "marca das 14hs às 16hs", "marca a aula das 5pm",
    "marca em 15 min", "marca daqui 15 minutos", "agenda en 8h30", "reserve for 8h30",
    # two hours of one clause, even when one could be the other's half of the day
    "marca às 3 e às 15",
])
def test_no_single_hour_is_asked_for_in_these_either(text):
    counts = text in ("agenda para las 2 personas", "reserve at 2 places")
    assert asked_time(text) is None and _means(text) == ({"any"} if counts else {"none"})


def test_the_time_asked_for_remembers_that_its_half_of_the_day_was_said():
    said, not_said = asked_time("marca às 3:30 da manhã"), asked_time("marca às 3:30")
    assert said == not_said == (3, 30)
    assert meant_times(said) == {(3, 30)} and meant_times(not_said) == {(3, 30), (15, 30)}
    found = _differs(RENT, _call(at="15:30"), "marca às 3:30 da manhã")
    assert "the hour asked for is 03:30 and the call has 15:30" in executor_refusal(found)
    assert _held(_call("15:30"), "marca às 3:30 da manhã") == f"pediu <03:30>, segue <15:30> — {SUMMARY}"


@pytest.mark.parametrize("text,at", [
    ("marca às 16", "16:00"), ("marca às 4", "16:00"), ("marca às 4", "04:00"),
    ("marca às 16", "16"), ("marca às 16", "16:00:00"), ("marca às 8h20", "08:20"),
    ("marca às 23:59", "23:59"), ("marca às 16", " 16:00 "), ("marca às 16", 16),
])
def test_an_hour_that_agrees(text, at):
    assert _differs(RENT, _call(at=at), text) is None


@pytest.mark.parametrize("text,at,said", [
    ("marca às 16", "14:00", "14:00"), ("marca às 16", "16:30", "16:30"),
    ("marca às 8h20", "08:00", "08:00"), ("marca às 8h20 da manhã", "20:20", "20:20"),
    ("marca às 16", "4:00", "04:00"), ("marca às 16", 9, "09:00"), ("marca às 16", 0, "00:00"),
])
def test_another_hour_is_a_difference(text, at, said):
    found = _differs(RENT, _call(at=at), text)
    assert found == Divergence(tool=RENT, asked_time=asked_time(text), call_time=said)
    assert found.part == "hour"


@pytest.mark.parametrize("text,day,differs", [
    ("marca amanhã", "2027-03-05", False), ("marca amanhã", "2027-03-06", True),
    ("marca amanhã", "2027-04-05", True), ("marca 18/3", "2027-03-18", False),
    ("marca 18/3", "2028-03-18", False), ("marca 18/3/2027", "2028-03-18", True),
    ("marca 18/3/2027", "2027-03-18", False), ("marca um dia", "2029-01-01", False),
])
def test_a_date_is_compared_by_day_and_month_and_by_a_written_year(text, day, differs):
    found = _differs(RENT, {"day": day}, text)
    assert (found is not None) is differs
    if found is not None:
        assert found.part == "date" and found.call_date == date.fromisoformat(day)


def test_both_can_differ_and_one_argument_can_carry_both():
    found = _differs(SEND, {"when": "2027-03-19 14:00"}, "agenda dia 18/3 às 16")
    assert found == Divergence(tool=SEND, asked_time=(16, 0), call_time="14:00",
                               asked_date=(18, 3, None), call_date=date(2027, 3, 19))
    assert found.part == "hour_and_date"
    assert _differs(SEND, {"when": "2027-03-18 16:00"}, "agenda dia 18/3 às 16") is None


def test_only_the_declared_argument_of_a_declared_tool_is_compared():
    text = "agenda dia 18/3 às 16"
    assert _differs("read_tides", _call("09:00", "2027-01-01"), text) is None
    assert _differs("open_gate", _call("16:00", "2027-01-01"), text) is None
    assert _differs("open_gate", _call("09:00"), text).part == "hour"
    assert _differs("close_pier", _call("09:00", "2027-03-18"), text) is None
    assert _differs("close_pier", _call("09:00", "2027-03-19"), text).part == "date"


def test_a_part_that_is_not_declared_is_not_even_read():
    no_dates = ClockReaders(mentions=_broken, written=_broken, when=_when)
    assert _differs("open_gate", _call("16:00"), "marca amanhã às 16", readers=no_dates) is None
    assert _differs("open_gate", None, "marca pra mim") is None
    assert _differs("close_pier", None, "marca às 16") is None


@pytest.mark.parametrize("arguments", [{}, {"at": None, "day": None}, {"at": "", "day": "  "}],
                         ids=["absent", "null", "blank"])
def test_a_call_that_carries_no_value_has_nothing_to_compare(arguments):
    readers = ClockReaders(mentions=_mentions, written=_written, when=_broken)
    assert _differs(RENT, arguments, "agenda dia 18/3 às 16", readers=readers) is None


# ── what cannot be read did not agree ───────────────────────────────────────────────────────

UNREADABLE = [
    ({"at": "de tarde"}, "marca às 16"), ({"at": "4pm"}, "marca às 16"),
    ({"at": "24:00"}, "marca às 16"), ({"at": "16:60"}, "marca às 16"),
    ({"at": float("nan")}, "marca às 16"), ({"at": False}, "marca às 16"),
    ({"at": -16}, "marca às 16"), ({"at": ["16:00"]}, "marca às 16"),
    ({"day": "amanhã"}, "marca amanhã"), ({"day": "05/03/2027"}, "marca amanhã"),
    ({"day": "2027-02-30"}, "marca amanhã"),
    ({"at": "de tarde", "day": "2027-03-05"}, "marca amanhã às 16"),
    ({"at": "16:00", "day": "logo"}, "marca amanhã às 16"),
    ({"at": "de tarde", "day": "logo"}, "marca amanhã às 16"),
    ({"at": "de tarde"}, "marca amanhã às 16"), ({"day": "logo"}, "marca amanhã às 16"),
    ("16:00", "marca às 16"), (None, "marca amanhã"),
]


@pytest.mark.parametrize("arguments,text", UNREADABLE, ids=[str(n) for n in range(len(UNREADABLE))])
def test_a_value_nobody_can_read_raises_unless_the_caller_passes_it(arguments, text):
    with pytest.raises(ClockUnreadable) as said:
        _differs(RENT, arguments, text)
    assert str(said.value) == ""
    assert _differs(RENT, arguments, text, pass_unchecked=True) is None
    for switch in (None, 0, 1, "true"):
        with pytest.raises(ClockUnreadable):
            _differs(RENT, arguments, text, pass_unchecked=switch)


def test_a_value_nobody_can_read_is_nothing_when_the_message_asks_for_none():
    assert _differs(RENT, _call("de tarde", "logo"), "marca pra mim") is None
    assert _differs(RENT, None, "marca pra mim") is None


@pytest.mark.parametrize("arguments", [_call("de tarde", "2027-03-19"), _call("14:00", "logo")],
                         ids=["the_date_differs", "the_hour_differs"])
@pytest.mark.parametrize("loose", [False, True])
def test_a_part_that_differs_is_said_even_when_the_other_cannot_be_read(arguments, loose):
    found = _differs(RENT, arguments, "agenda dia 18/3 às 16", pass_unchecked=loose)
    assert found is not None and found.part in ("hour", "date")


# ── the time zone of the call ───────────────────────────────────────────────────────────────

def _aware(text: str) -> "datetime | None":
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


#: Three hours behind.
HERE = timezone(timedelta(hours=-3))


@pytest.mark.parametrize("when,agrees", [
    ("2027-03-18T16:00", True), ("2027-03-18 16:00", True), ("2027-03-18T16:00-03:00", True), ("2027-03-18T19:00Z", True),
    ("2027-03-18T19:00:00+00:00", True), ("2027-03-19T04:00+09:00", True),
    ("2027-03-18T16:00Z", False), ("2027-03-18T16:00+02:00", False), ("2027-03-18T14:00", False),
])
def test_the_hour_of_a_call_is_the_one_on_the_persons_clock(when, agrees):
    readers = ClockReaders(mentions=_mentions, written=_written, when=_aware, zone=HERE)
    found = _differs(SEND, {"when": when}, "agenda dia 18/3 às 16", readers=readers)
    assert (found is None) is agrees
    source = _Source()
    assert _run(_gate(source, "agenda dia 18/3 às 16", readers=readers), SEND, {"when": when}).ok is agrees
    assert bool(source.calls) is agrees


def test_the_day_of_a_call_is_the_one_on_the_persons_clock():
    readers = ClockReaders(mentions=_mentions, written=_written, when=_aware, zone=HERE)
    late = {"when": "2027-03-19T01:30Z"}      # 22:30 of the day before
    assert _differs(SEND, late, "agenda dia 18/3 às 22:30", readers=readers) is None
    assert _differs(SEND, late, "agenda dia 19/3 às 22:30", readers=readers).part == "date"
    assert day_is_grounded(late["when"], "agenda amanhã", ["2027-03-18"], readers=readers)
    assert not day_is_grounded(late["when"], "agenda amanhã", ["2027-03-19"], readers=readers)


@pytest.mark.parametrize("when", ["2027-03-18T16:00-03:00", "2027-03-18T16:00Z", "2027-03-18T16:00+00:00"])
def test_a_time_zone_nobody_can_turn_into_the_persons_is_not_compared(when):
    ignores_it = ClockReaders(mentions=_mentions, written=_written, zone=HERE,
                              when=lambda text: datetime.strptime(text[:16], "%Y-%m-%dT%H:%M"))
    for readers in (ClockReaders(mentions=_mentions, written=_written, when=_aware), ignores_it):
        for text in ("agenda dia 18/3 às 16", "agenda às 16"):
            with pytest.raises(ClockUnreadable):
                _differs(SEND, {"when": when}, text, readers=readers)
            assert _run(_gate(_Source(), text, readers=readers), SEND, {"when": when}).error == CLOCK_NOT_COMPARED
        assert not day_is_grounded(when, "agenda amanhã", ["2027-03-18"], readers=readers)


def test_an_hour_with_a_time_zone_and_no_day_is_not_compared():
    for at in ("16:00Z", "16:00-03:00", "16:00 UTC", "16:00:00+00:00"):
        with pytest.raises(ClockUnreadable):
            _differs("open_gate", _call(at=at), "marca às 16")


def test_zero_is_a_value_and_only_the_loose_reading_takes_it_for_none():
    assert _differs(RENT, _call(at=0), "marca às 16").call_time == "00:00"
    assert _differs(RENT, _call(at=0), "marca às 16", pass_unchecked=True) is None


# ── a day that was resolved, not guessed ────────────────────────────────────────────────────

@pytest.mark.parametrize("when,text,grounded,answer", [
    ("2027-03-05 16:00", "avisa amanhã às 16", ["2027-03-05"], True),
    ("2027-03-05 16:00", "avisa amanhã às 16", ["2027-03-06"], False),
    ("2027-03-05", "avisa amanhã", {"2027-03-05"}, True),
    ("2027-03-05 16:00", "avisa amanhã às 16", [], False),
    ("2027-03-05 16:00", "avisa amanhã às 16", None, False),
    # the message writes the date: the comparison is `divergence`'s
    ("2027-03-05 16:00", "marca 5/3 às 16", [], True),
    ("2027-03-19 16:00", "marca 5/3 às 16", [], True),
    # …a booking ask, and one date
    ("2027-03-05 16:00", "o passeio foi 5/3", [], False),
    ("2027-03-05 16:00", "marca 5/3, marca 6/3", [], False),
    # no value
    ("", "marca amanhã", [], True), (None, "marca amanhã", [], True), ("  ", "marca", [], True),
])
def test_the_day_of_a_scheduled_call_was_resolved(when, text, grounded, answer):
    assert day_is_grounded(when, text, grounded, readers=READERS) is answer


@pytest.mark.parametrize("when", ["logo", "2027-02-30 10:00", 0, False], ids=repr)
def test_a_day_nobody_can_read_is_not_grounded_unless_the_caller_passes_it(when):
    assert day_is_grounded(when, "marca amanhã", ["2027-03-05"], readers=READERS) is False
    assert day_is_grounded(when, "marca amanhã", [], readers=READERS, pass_unchecked=True) is True
    assert day_is_grounded(when, "marca amanhã", [], readers=READERS, pass_unchecked=1) is False


# ── the hold door ───────────────────────────────────────────────────────────────────────────

WORDING = DivergenceWording(
    hour="pediu {asked}, segue {proposed}", date="pediu {asked}, segue {proposed}",
    both="pediu {asked_date} {asked_hour}, segue {date} {hour}",
    show_time=lambda hhmm: f"<{hhmm}>", unchecked="confira a hora")
SUMMARY = "alugo o caiaque {verde}"


def _held(arguments: Any, text: str, *, tool: str = RENT, readers: ClockReaders = READERS,
          wording: DivergenceWording = WORDING) -> str:
    return held_proposal(tool, arguments, SUMMARY, text, today=TODAY, declared=DECLARED,
                         readers=readers, wording=wording)


@pytest.mark.parametrize("arguments,text,clause", [
    (_call("14:00"), "marca às 16", "pediu <16:00>, segue <14:00>"),
    (_call("14:30"), "marca às 4", "pediu <16:00>, segue <14:30>"),
    (_call("05:00"), "marca às 4", "pediu <04:00>, segue <05:00>"),
    (_call("10:00"), "marca às 4", "pediu <04:00>, segue <10:00>"),
    (_call("10:10"), "marca às 4", "pediu <16:00>, segue <10:10>"),
    (_call(day="2027-03-19"), "marca dia 8/3", "pediu 08/03, segue 19/03"),
    (_call("14:00", "2027-03-19"), "marca dia 18/3 às 16",
     "pediu 18/03 <16:00>, segue 19/03 <14:00>"),
])
def test_the_proposal_says_the_difference_before_the_summary(arguments, text, clause):
    assert _held(arguments, text) == f"{clause} — {SUMMARY}"


@pytest.mark.parametrize("arguments,text", [
    (_call(), "marca amanhã às 16"), (_call("09:00"), "marca pra mim"), ({}, "marca às 16")])
def test_the_proposal_is_the_summary_when_nothing_differs(arguments, text):
    assert _held(arguments, text) == SUMMARY
    assert _held(_call("09:00"), "marca às 16", tool="read_tides") == SUMMARY


def test_the_summary_is_untouched_when_there_is_no_difference_to_name():
    assert named_divergence(None, SUMMARY, wording=WORDING) == SUMMARY
    for half in ({}, {"asked_date": (18, 3, None)}, {"call_date": TODAY}):
        assert named_divergence(Divergence(tool=RENT, **half), SUMMARY, wording=WORDING) == SUMMARY


_SILENT = DivergenceWording(hour="{asked}", date="{asked}", both="{date}",
                            show_time=lambda hhmm: hhmm, unchecked="")


@pytest.mark.parametrize("readers,arguments", [(BROKEN, _call()), (READERS, _call("de tarde"))],
                         ids=["a_reader_raises", "unreadable"])
def test_a_proposal_that_was_not_compared_says_so(readers, arguments, caplog):
    text = "marca amanhã às 16"
    assert _held(arguments, text, readers=readers) == f"confira a hora — {SUMMARY}"
    assert "event=asked_clock_check_failed tool=rent_kayak error=" in caplog.text
    assert "Ombrosa" not in caplog.text
    assert _held(arguments, text, readers=readers, wording=_SILENT) == SUMMARY


def test_a_sentence_that_breaks_never_stops_the_question():
    broken = DivergenceWording(hour="{nobody}", date="", both="", show_time=str, unchecked="?")
    assert _held(_call("14:00"), "marca às 16", wording=broken) == f"? — {SUMMARY}"


def test_the_sentences_have_no_default():
    with pytest.raises(TypeError):
        DivergenceWording()      # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ClockReaders()      # type: ignore[call-arg]


# ── the execute door ────────────────────────────────────────────────────────────────────────

class _Source:
    pier = "an attribute of the source"

    def __init__(self) -> None:
        self.calls: "list[tuple[str, Any]]" = []

    def tools_schema(self) -> "list[dict]":
        return [{"type": "function", "function": {"name": RENT}}]

    async def execute(self, name: str, arguments: Any) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(output="done", side_effect=True)


class _SourceWithPolicy(_Source):
    def is_mutating(self, name: str) -> bool:
        return True

    def requires_confirmation(self, name: str) -> bool:
        return False


def _gate(source: Any, text: Any, **options: Any) -> AskedClockDispatcher:
    options = {"today": TODAY, "declared": DECLARED, "readers": READERS, "confirmed_calls": (),
               "offered": "", **options}
    return AskedClockDispatcher(source, user_input=text, **options)


def _run(gate: Any, name: str, arguments: Any) -> ToolResult:
    return asyncio.run(gate.execute(name, arguments))


def test_another_hour_is_refused_and_the_corrected_call_runs():
    source = _Source()
    gate = _gate(source, "marca amanhã às 16")
    refused = _run(gate, RENT, _call("14:00"))
    assert (refused.ok, refused.side_effect, refused.needs_confirmation) == (False, False, False)
    assert refused.error == (
        "NOT EXECUTED: the hour asked for is 16:00 and the call has 14:00. Nothing was written. "
        "Send the values the user asked for. When they are not available, write nothing else in "
        "their place: say so in the reply and offer the alternatives there.")
    assert source.calls == []
    corrected = _call("16:00")
    assert _run(gate, RENT, corrected).ok
    assert source.calls == [(RENT, corrected)] and source.calls[0][1] is corrected


def test_the_reason_carries_both_values_of_each_part():
    both = _differs(RENT, _call("14:00", "2027-03-19"), "marca 18/3/2027 às 4")
    assert ("the hour asked for is 04:00 or 16:00 and the call has 14:00, and the date asked for "
            "is 18/03/2027 (day/month) and the call has 2027-03-19.") in executor_refusal(both)
    day = _differs(RENT, _call(day="2027-03-19"), "marca 18/3")
    assert executor_refusal(day).startswith("NOT EXECUTED: the date asked for is 18/03 (day/month)")


@pytest.mark.parametrize("half", [{"asked_date": (18, 3, None)}, {"call_date": TODAY}],
                         ids=["asked", "called"])
def test_half_a_date_is_not_said(half):
    said = executor_refusal(Divergence(tool=RENT, asked_time=(16, 0), call_time="14:00", **half))
    assert "date" not in said and "the call has 14:00. Nothing was written." in said


@pytest.mark.parametrize("name,arguments,text", [
    (RENT, _call(), "marca amanhã às 16"), (RENT, _call("09:00"), "marca pra mim"),
    ("read_tides", _call("09:00"), "marca às 16"),
    ("read_tides", _call("09:00"), None), ("read_tides", _call("09:00"), ""),
], ids=["agrees", "nothing_asked", "not_declared", "not_declared_nor_compared", "not_declared_and_no_message"])
def test_every_other_call_is_handed_over(name, arguments, text):
    source = _Source()
    assert _run(_gate(source, text), name, arguments).ok and source.calls == [(name, arguments)]


def test_a_confirmed_call_passes_once_and_only_that_call():
    held = [{"tool": RENT, "arguments": _call("14:00")}]
    source = _Source()
    gate = _gate(source, "sim, pode ser", confirmed_calls=held, offered="Posso marcar às 14h ou às 16h?")
    assert not _run(gate, RENT, _call("13:00")).ok
    assert _run(gate, RENT, _call("14:00")).ok
    assert not _run(gate, RENT, _call("14:00")).ok
    assert len(source.calls) == 1


@pytest.mark.parametrize("text,outcome", [
    ("sim", "runs"), ("sim, às 14h", "runs"), ("", "runs"), ("sim, mas às 16h", "refused"), ("sim, mas mais tarde", "asked"),
    ("sim, amanhã", "asked"), ("não", "refused"),
])
def test_a_yes_that_says_when_is_compared_too(text, outcome):
    """The call that waited has the hour the assistant proposed, and a yes with an hour of its own is not to that one."""
    held = [{"tool": "open_gate", "arguments": {"at": "14:00"}}]
    result = _run(_gate(_Source(), text, confirmed_calls=held, offered="Posso marcar às 14h?"), "open_gate", {"at": "14:00"})
    assert ("runs" if result.ok else "asked" if isinstance(result, HourToAsk) else "refused") == outcome


def test_a_yes_to_what_the_caller_did_not_bring_is_asked_about(caplog):
    caplog.set_level(logging.INFO)
    held = [{"tool": RENT, "arguments": _call("14:00")}]
    for text, offered in (("sim", None), ("", None), ("sim", "Posso marcar às 15h?")):
        source = _Source()
        assert isinstance(_run(_gate(source, text, confirmed_calls=held, offered=offered), RENT, _call("14:00")), HourToAsk) and source.calls == []
        assert _run(_gate(source, text, confirmed_calls=held, offered=offered, pass_unchecked=True), RENT, _call("14:00")).ok
    assert [r.getMessage().rpartition("reason=")[2] for r in caplog.records if "hour_to_ask" in r.getMessage()] == [
        "offer_not_known", "offer_not_known", "not_an_answer"]
    # a tool with no hour, and a call with none, have nothing that was offered
    for tool, call in (("close_pier", _call()), ("open_gate", {})):
        assert _run(_gate(_Source(), "sim", confirmed_calls=[{"tool": tool, "arguments": call}], offered=None), tool, call).ok


def test_no_confirmed_calls_exempt_nothing():
    assert not _run(_gate(_Source(), "marca às 16", confirmed_calls=None), RENT, _call("14:00")).ok


def test_a_confirmed_row_that_is_not_a_mapping_exempts_nothing():
    row = SimpleNamespace(tool=RENT, arguments=_call("14:00"))
    assert not _run(_gate(_Source(), "marca às 16", confirmed_calls=[row, None]), RENT,
                    _call("14:00")).ok


def test_the_confirmed_call_is_compared_by_the_callers_form():
    gate = _gate(_Source(), "sim", canonical=lambda a: str(a.get("renter")),
                 confirmed_calls=[{"tool": RENT, "arguments": _call("14:00")}])
    assert _run(gate, RENT, _call("13:00")).ok


@pytest.mark.parametrize("readers,arguments,text", [
    (BROKEN, _call(), "marca amanhã às 16"), (READERS, _call("de tarde"), "marca às 16"),
    (READERS, "at 16", "marca às 16"), (READERS, _call(), None), (READERS, _call(), b"16h"),
], ids=["a_reader_raises", "unreadable", "no_arguments", "no_message", "bytes"])
def test_a_call_that_could_not_be_compared_is_refused(readers, arguments, text, caplog):
    source = _Source()
    refused = _run(_gate(source, text, readers=readers), RENT, arguments)
    assert (refused.ok, refused.side_effect, refused.error) == (False, False, CLOCK_NOT_COMPARED)
    assert source.calls == []
    assert "event=asked_clock_check_failed tool=rent_kayak error=" in caplog.text
    assert "Ombrosa" not in caplog.text and "tarde" not in caplog.text
    for switch in (None, 0, 1, "true"):
        assert not _run(_gate(source, text, readers=readers, pass_unchecked=switch), RENT,
                        arguments).ok
    assert _run(_gate(source, text, readers=readers, pass_unchecked=True), RENT, arguments).ok
    assert len(source.calls) == 1


@pytest.mark.parametrize("text", [None, "", " ", "\t\n", "\u00a0", "\u200b", "\u200b \ufeff\n", 0, b"16h"], ids=ascii)
def test_a_turn_with_no_message_runs_no_declared_write(text, caplog):
    source = _Source()
    for name, arguments in ((RENT, _call()), (RENT, {}), (SEND, {"when": "2027-03-05 16:00"}), ("close_pier", _call())):
        refused = _run(_gate(source, text), name, arguments)
        assert (refused.ok, refused.side_effect, refused.error) == (False, False, CLOCK_NOT_COMPARED)
        with pytest.raises(ClockUnreadable):
            _differs(name, arguments, text)
        assert _held(arguments, text, tool=name) == f"confira a hora — {SUMMARY}"
    assert source.calls == [] and "asked_clock_passed_unchecked" not in caplog.text
    # What a yes was given to runs, and so does what the caller chose by name, with its line in the log.
    held = [{"tool": RENT, "arguments": _call()}]
    assert _run(_gate(source, text, confirmed_calls=held), RENT, _call()).ok
    assert _run(_gate(source, text, pass_unchecked=True), RENT, _call()).ok
    assert caplog.text.count("event=asked_clock_passed_unchecked") == 1


def test_a_message_of_one_sign_is_a_message():
    for text in ("ok", "?", "\N{THUMBS UP SIGN}", "."):
        assert _run(_gate(_Source(), text), RENT, _call()).ok


@pytest.mark.parametrize("tool,arguments,text,lines", [
    # every part agrees
    (RENT, _call(), "marca amanhã às 16", []),
    # the message does not say when, or not on which day
    (RENT, _call(), "pode ser", ["part=hour reason=nothing_said hours=0 days=0", "part=date reason=nothing_said hours=0 days=0"]),
    (RENT, _call(), "marca às 16", ["part=date reason=nothing_said hours=1 days=0"]),
    (RENT, _call(), "marca às 16. Dias 20/3 e 21/3", ["part=date reason=not_one_date hours=1 days=2"]),
    ("open_gate", _call(), "manda 2 convites", ["part=hour reason=nothing_said hours=0 days=0"]),
    # the call carries no value
    (RENT, {"at": "16:00"}, "marca amanhã às 16", ["part=date reason=no_value hours=1 days=1"]),
    (RENT, {"day": "2027-03-05"}, "marca amanhã às 16", ["part=hour reason=no_value hours=1 days=1"]),
    (RENT, None, "pode ser", ["part=call reason=nothing_said hours=0 days=0"]),
    # the caller's catalogue does not hold it
    ("read_tides", _call(), "marca às 16", []), ("open_gate", _call(), "marca amanhã às 16", []),
])
def test_every_part_that_runs_uncompared_writes_one_line_with_its_class(tool, arguments, text, lines, caplog):
    caplog.set_level(logging.INFO)
    source = _Source()
    assert _run(_gate(source, text), tool, arguments).ok and len(source.calls) == 1
    written = [r for r in caplog.records if r.name == ac.log.name]
    assert [r.getMessage() for r in written] == [f"event=asked_clock_passed_unchecked tool={tool} {line}" for line in lines]
    assert {r.levelno for r in written} <= {logging.INFO}      # a warning is for what `pass_unchecked` lets run
    caplog.clear()
    _held(arguments, text, tool=tool)
    assert caplog.text == ""      # nothing runs at the hold door


def test_a_confirmed_call_runs_uncompared_and_says_so(caplog):
    caplog.set_level(logging.INFO)
    held = [{"tool": RENT, "arguments": _call("14:00")}]
    assert _run(_gate(_Source(), "sim", confirmed_calls=held), RENT, _call("14:00")).ok
    assert [r.getMessage() for r in caplog.records if r.name == ac.log.name] == [
        "event=asked_clock_passed_unchecked tool=rent_kayak part=call reason=confirmed hours=0 days=0"]


def test_a_call_that_does_not_run_is_not_counted_as_one_that_did(caplog):
    caplog.set_level(logging.INFO)
    for text in ("marca às 15", "marca de tarde", "marca às 14 e 15"):      # the date is not compared either
        assert not _run(_gate(_Source(), text), RENT, _call("20:00")).ok
    assert "asked_clock_passed_unchecked" not in caplog.text


def test_a_check_that_raised_is_logged_when_the_call_runs_too(caplog):
    gate = _gate(_Source(), "marca amanhã às 16", readers=BROKEN, pass_unchecked=True)
    assert _run(gate, RENT, _call()).ok
    assert "event=asked_clock_passed_unchecked tool=rent_kayak part=call reason=reader_failed hours=0 days=0" in caplog.text
    assert "Ombrosa" not in caplog.text


def test_pass_unchecked_never_lets_a_known_difference_through():
    source = _Source()
    for refusal in (_broken, lambda _div: "", lambda _div: None):
        gate = _gate(source, "marca às 16", pass_unchecked=True, refusal=refusal)
        assert _run(gate, RENT, _call("14:00")).error == CLOCK_NOT_COMPARED
    assert source.calls == []


def test_the_refusals_are_the_callers_when_it_brings_them():
    gate = _gate(_Source(), "marca às 16", refusal=lambda div: f"not {div.call_time}",
                 unchecked_refusal="cannot tell")
    assert _run(gate, RENT, _call("14:00")).error == "not 14:00"
    assert _run(gate, RENT, _call("tarde")).error == "cannot tell"


def test_what_decides_the_comparison_has_no_default():
    """Each of these left out would make the gate compare nothing, and look the same."""
    required = {n for n, p in inspect.signature(AskedClockDispatcher).parameters.items()
                if p.default is inspect.Parameter.empty}
    assert required == {"inner", "user_input", "today", "declared", "readers", "confirmed_calls", "offered"}
    assert inspect.signature(divergence).parameters["offered"].default is inspect.Parameter.empty


def test_the_policy_is_the_sources_and_absent_when_the_source_has_none():
    gate = _gate(_SourceWithPolicy(), "")
    assert isinstance(gate, ToolPolicyDispatcher) and gate.is_mutating(RENT)
    for member in ("is_mutating", "requires_confirmation"):      # as Python 3.12 probes them
        assert inspect.getattr_static(gate, member)
    assert not isinstance(_gate(_Source(), ""), ToolPolicyDispatcher)


def test_the_surface_and_every_other_attribute_are_the_sources():
    gate = _gate(_Source(), "")
    assert gate.tools_schema() == _Source().tools_schema()
    assert gate.pier == "an attribute of the source"
    with pytest.raises(AttributeError):
        AskedClockDispatcher.__new__(AskedClockDispatcher).pier


def test_the_log_lines_carry_the_tool_and_the_part_and_no_value(caplog):
    caplog.set_level(logging.INFO)
    _run(_gate(_Source(), "marca às 16"), RENT, _call("14:00"))
    _held(_call("14:00", "2027-03-19"), "marca 18/3 às 16")
    assert [r.getMessage() for r in caplog.records if r.name == ac.log.name] == [
        "event=asked_clock_refused_at_execute tool=rent_kayak part=hour",
        "event=asked_clock_divergence_named tool=rent_kayak part=hour_and_date"]


# ── the cost ────────────────────────────────────────────────────────────────────────────────

#: What a message of this length may cost. A reading that costs its length takes under a second on a
#: desk and two or three on a slow shared runner; one that costs its square takes minutes. The bound
#: sits between the two, far from both, so the machine never decides the test.
_LINEAR_S = 20.0

#: Pieces of another clause or role, and the ones of an hour.
_ROLES = ("20 de ", "aliás 4 ", "não, ", "sexta ", "na sexta ", "sim ", "pode ser ", "dia 20 ", "depois da ", "antes das 3 ", "tenho ",
          "às 3 tenho ", "vou ", "quero ", "remarca ", "para as 3 ", "a segunda ", "ou às 4 ", "em vez de ", "porque ")
_CLOCK = (" ", "marca ", "às 1 ", "as 2  ", "1", " mas", "depois ", "\t\n",
          "3:30 ", "1h ", "às 3 e ", "5pm ", "3 p. ", "p.m.", "15.30", "1,", "às 3 não ",
          "e vinte ", "quinze pras ", "15 pras 4 ", "de 1h ", "à tarde ", "não ",
          "às oito, ", "8, ", "oito e ", "vinte e ", "ou oito ", "meio-dia ", "mesa para 4 ")


@pytest.mark.parametrize("opening,piece", [
    *itertools.product(("marca", "marca às 3", "marca às 3h", "marca 3:30", "marca 3:30h e"), _CLOCK),
    *itertools.product(("marca", "às 3"), _ROLES)], ids=repr)
def test_a_long_message_costs_its_length(opening, piece):
    """A pattern whose cost grew with the square of the length would need minutes here."""
    text = opening + piece * (40_000 // len(piece)) + "às 9 x"
    start = time.perf_counter()
    asked_time(text)
    asked_date(text, TODAY, readers=ClockReaders(mentions=lambda c, t: (), written=lambda c: (),
                                                 when=_when))
    assert time.perf_counter() - start < _LINEAR_S


@pytest.mark.parametrize("form", ["marca às 9 {}zz", "marca {}às 9", "às 9 {}zz", "{} a das 9h", "às 9h. {}. marca"])
@pytest.mark.parametrize("piece", ["sala 3 ", "na sexta ", "com a Ombrosa ", "a ", "amanhã à tarde ", "mesa para 4 ", "marca ", "aula de ", "me avisa ", "é ", "oi, "])
def test_a_long_message_of_the_words_of_a_booking_costs_its_length(form, piece):
    """Each of these words can be read in more than one way, and no two of them are tried together."""
    start = time.perf_counter()
    asked_time(form.format(piece * (40_000 // len(piece))))
    assert time.perf_counter() - start < _LINEAR_S
