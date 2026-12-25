"""
cogno_anima.tools.asked_clock — a write's hour and date are the ones the person asked for.

A person writes "às 15", the executor calls a booking tool with ``14:00``, and nothing between the
two compares them. This module does, by code: it reads the ONE hour and the ONE date the message
asks for and compares them with the arguments of a write the host declared.

**Two doors, one predicate.** The question is asked through :func:`divergence` in both places:

* **Execute** — :class:`AskedClockDispatcher`, a wrapper for one turn. A declared write RUNS when it
  agrees with the message. One with another hour or another date is REFUSED recoverably
  (``ok=False``, no side effect, both values in the reason), so the executor corrects itself. One
  whose hour only the person can settle comes back to be ASKED (:class:`HourToAsk`), and does not
  run either. A call the person already confirmed runs on a yes that says nothing about when: they saw its
  values. A yes with an hour of its own ("sim, mas às 16h") is compared like any other message.
* **Hold** — :func:`held_proposal`. A write that is held for confirmation never reaches
  ``execute``, so its proposal is where the difference is said. The two causes cannot be told
  apart there (the executor chose the wrong value, or the one asked for was taken and another is
  being offered), and naming both values is right for either.

**The rule.** An hour runs a call only when it is PLAIN, and whatever is not plain is asked about: a wrong hour
that runs books the wrong time, a right one that is refused blocks the person, and a question costs one message.
Plain means all of this:

* the message writes ONE hour, and no other number of it can be one. "às 15h, aliás 16h", "às 15 ou 16" and
  "troca as 15h por 16h" write two, and are asked about whichever one the message seems to settle on. One form is not:
  "muda das 15h para as 16h", with no other word in it, runs a call at 16:00, and any other is not run;
* a clause that is a BOOKING ASK has it: one with a scheduling verb ("marca", "agenda", "pode ser"), a wish, a
  question or an order ("tem vaga amanhã às 16h?", "can I come at 4pm", "ponme a las 16"), or one that opens with
  a time or a date;
* that clause is made only of the words of a booking, and of at most one thing that is booked before the hour
  ("reserva um táxi às 15h"). The words are a list, and one that is not on it can make the
  hour somebody else's: "a loja fecha às 16h", "quero estar em casa às 16h", "às 15h em reunião". So can a second
  thing ("um táxi pro voo às 15h") and a clause beside a bare hour that asks for no booking ("às 15h, vou embora, marca pra mim");
* no word of the message denies, limits, corrects or replaces an hour: "não", "exceto", "ocupado", "depois das",
  "antes de", "até", "outro horário", "corrigindo". It does not matter which clause has the word, nor what it is about.

With a plain hour, a call at that hour runs and any other is refused. With one that is not plain, a call at an hour
the message writes is asked about. So is any call at all where a word says no, gives a limit or measures from
another hour, because the right one can then be an hour nobody wrote ("1h antes das 18h", "das 14h às 16h").

A date has a rule of its own, and corrections count there: the last day said wins where it takes the first one
back. A value that is not a point does not count: a bound, an approximation, an alternative, a range, several days,
a quantity ("remarca as 2 consultas"). What is left must be exactly ONE date.

* The comparison is by hour AND minute. An hour of 1 to 12 with no word for its half of the day has
  both readings ("às 3" agrees with ``03:00`` and ``15:00``, "3:30" with ``03:30`` and ``15:30``).
  A word that says the half leaves one: "3:30 da manhã" does not agree with ``15:30``, whatever
  joins the two ("8h da noite", "3 de tarde", "a las 3 de la tarde", "3 in the afternoon", "3pm").
  Where the word contradicts the hour or leaves two readings ("15h da manhã", "3 da noite"), the
  message asks for an hour nobody could read.
* An hour written with minutes is read whole ("3:30 da tarde", "3:30pm", "15:30h", "15h30min") or
  not at all. "15.30" and "15,30" are hours beside "às", a unit or a word for the half of the day,
  and "p.m." does not end the clause; "marca 15.30" could be a price or a date, and asks for nothing.
  "15h e meia", "às 15 30", "às 15 e 30" and "quinze pras 4" are 15:30 and 3:45; where the minutes can be
  something else ("às 14 e 15", "às 9 e dez pessoas", "marca 15 pras 4"), nobody could read the hour.
* An hour in words is read as the same one in digits, where what stands beside it makes it an hour:
  "às oito e quinze", "15 para as oito" (7:45), "meio-dia e meia" and "meio dia e meio" (12:30), "las ocho menos cuarto", "half past
  seven". "half seven" is 7:30 for some and 6:30 for others: nobody could read it.
* A number that is something else is no hour, no minutes and no end of a range: a length ("uma aula de
  1h", "por 2 horas", "for 2 hours"), the day of a month ("15h 20 de novembro" is 15:00), who or what
  it counts or names ("mesa para 4 às 21h", "sala 3", "table for 4").
* A date is compared by day and month, and by year only when the message writes one.
* A call whose value carries a time zone is compared by the clock of ``ClockReaders.zone``. With no zone
  there, nobody can read such a value.

**An answer to a question** is read by the same reader: "16h", "às 4", "a das 16h". A message that is one
number ("16", "quatro mesmo") lets a call at that hour run and refuses any other. It is not said to
DIFFER from it, because it could be a day. "a segunda opção" and "pode ser" write no hour. The message they
answer has it, and the caller brings it: ``offered``, the assistant's last message. With an hour in it:

* a yes and nothing else ("pode ser", "sim, por favor") runs a call at the one hour that was offered, is asked
  about when several were, and refuses a call at any other. An option is the hour in that place;
* a no and nothing else ("não posso", "no thanks") refuses the call;
* what is neither ("vou pensar", "quanto custa?", "não tem problema") is asked about;
* an hour it gives as taken is not offered, and neither is any hour of a message that asks about another one: "quero",
  to "às 15h já tem gente. Quer ver outro?", is asked about;
* a day and no hour ("sexta", or "20" to "que dia?") is asked about at any hour, because the hour can be in an earlier message.

``offered=""`` says that the assistant wrote nothing before this message, and ``None`` that the caller does not
know. The second is the stricter one: a message that says nothing about when then runs no hour, and is asked about.

**One message is read, and not the conversation.** An hour the person gave in an EARLIER message is not
seen. A caller that knows which messages make one request can pass them joined by a line break, in their
order. Two hours in them are asked about.

The hour is read in Portuguese, Spanish and English, and so are the words that ask for it. All of it is
data, and nothing in it is shown to anybody. A form the reader does not know ("na hora do almoço") is an
hour nobody can read. It is a different reader from
:mod:`cogno_anima.explicit_values`, which finds EVERY time a text states: that is the right question
for a judge comparing two texts, and the wrong one for a gate, which has to know which of them was
the request.

**What the caller brings, all of it required.** Which writes are compared and which argument holds
each value (``declared``: a tool that is not there is never compared, and none is guessed from a
name). How a date is read (:class:`ClockReaders`: relative days, week days and written months need
a calendar and a language, and a host already has one reader for them). Today, by the clock of the
person's own zone. The calls the person confirmed, and the message they answer (``offered``). And, for the hold door, the sentences (:class:`DivergenceWording`).

**A comparison that cannot be made is not an agreement.** When a reader raises, or the message asks
for a value and nobody can read the one in the call, the execute door refuses the call and the hold
door says ``DivergenceWording.unchecked``.

**A message that says when, and asks for no hour anybody can read, runs no call either.** "às 14 e 15"
is 14:15, or two hours. A call at 10:00 is neither: its hour is none of the numbers the person wrote,
in digits or in words, and it is refused (:class:`HourNotWritten`). A call at 14:15 may be the right one,
and only the person can say so: the execute door answers :class:`HourToAsk` (:class:`HourNotRead` from
:func:`divergence`), and the caller, or the executor that reads its reason, asks. It is the same for an
hour the message writes and does not ask for ("cheguei às 9h"), for a message that names a day or a part
of one and no hour ("marca na sexta de manhã"), and for a number that can be an hour ("marca 15"). The
hold door says ``unchecked`` for all of them, because there a person reads the value.

**What runs with no comparison, and all of it.** Each writes a line in the log,
``event=asked_clock_passed_unchecked``, with the class of the reason and never a word of the message:

* ``nothing_said``: for the hour, the message says nothing about when ("marca pra mim"), and the assistant's message,
  which the caller brought, writes no hour. The call runs at ANY hour. For the date, the message names no day, and
  the call runs on any;
* ``not_one_date``: the message names days and asks for no single one ("dias 20 e 21"), or names one in a
  clause that is no ask. The call runs on ANY date, one the message does not name included. Its hour is compared;
* ``no_value``: the call carries no hour, or no date, and runs without it, even where the message writes one.
  Whether the call had to carry it is the tool's schema to say;
* ``confirmed``: the person said yes to this very call, in a message that says nothing about when, and its hour is
  one the assistant's message offered, or no hour can be read there as offered;
* ``hour_to_ask``, ``hour_not_written``, ``not_readable``, ``message_absent`` and ``reader_failed``:
  only with ``pass_unchecked=True``, which runs everything this module could not compare.

A tool that is not in ``declared``, and an argument that its entry leaves out, are outside this module:
they run, and write no line.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, tzinfo
from typing import Any, Callable, Iterable, Optional

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.confirmed_calls import (
    Canonical,
    canonical_arguments,
    confirmed_rows,
    take_confirmed,
)
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = [
    "ClockArguments",
    "ClockReaders",
    "ClockUnreadable",
    "HourNotRead",
    "HourNotWritten",
    "HourToAsk",
    "Divergence",
    "DivergenceWording",
    "CLOCK_NOT_COMPARED",
    "HOUR_NOT_WRITTEN",
    "HOUR_TO_ASK",
    "asked_time",
    "asked_hour",
    "asked_date",
    "meant_times",
    "day_is_grounded",
    "divergence",
    "named_divergence",
    "held_proposal",
    "executor_refusal",
    "AskedClockDispatcher",
]

#: ``(hour, minute)``.
_Time = tuple[int, int]
#: ``(day, month, year)``, the year ``None`` when nobody wrote one.
_Date = tuple[int, int, Optional[int]]


class _Said(tuple):
    """An ``(hour, minute)`` whose half of the day the message SAYS, so that it has one reading. It
    is equal to the plain one, and only :func:`meant_times` tells them apart."""


@dataclass(frozen=True)
class ClockArguments:
    """Which argument of a write carries its hour (``HH:MM``) and which its date
    (``YYYY-MM-DD``). ``""`` means the write has none. One argument that carries both
    (``YYYY-MM-DD HH:MM``) is named in both fields."""

    hour: str = ""
    date: str = ""


@dataclass(frozen=True)
class ClockReaders:
    """How the caller reads a date. Three functions, and no default: a reader that found nothing
    would make every message ask for nothing."""

    #: ``mentions(clause, today)``: every date the clause NAMES, relative days included, resolved
    #: against ``today``.
    mentions: "Callable[[str, date], Iterable[date]]"
    #: ``written(clause)``: the dates written in digits, as ``(day, month, year or None)``.
    written: "Callable[[str], Iterable[_Date]]"
    #: ``when(text)``: a date and an hour in ONE argument, or ``None`` when it is not one. One with no
    #: time zone is taken as the clock of the person's own.
    when: "Callable[[str], Optional[datetime]]"
    #: The person's own time zone, for a call whose value carries one: "2027-03-05T19:00:00Z" is 16:00
    #: for somebody three hours behind. Without it such a value is one nobody can read.
    zone: Optional[tzinfo] = None


@dataclass(frozen=True)
class DivergenceWording:
    """What the hold door says to the person. No default: these sentences are read by the person
    who asked, in their language, so they are the caller's."""

    #: The hour differs: ``{asked}`` and ``{proposed}``.
    hour: str
    #: The date differs: ``{asked}`` and ``{proposed}``.
    date: str
    #: Both differ: ``{asked_date}``, ``{asked_hour}``, ``{date}`` and ``{hour}``.
    both: str
    #: ``HH:MM`` in the way the sentence writes an hour.
    show_time: "Callable[[str], str]"
    #: The comparison could not be made. ``""`` says nothing, and the person then reads the
    #: proposal as if it had been compared.
    unchecked: str


class ClockUnreadable(ValueError):
    """The message asks for a value and the call carries one that cannot be read, or it is the
    message's own hour that cannot be (:class:`HourNotRead`). It has no message of its own to
    quote: the value is whatever the model or the person wrote."""


class HourNotWritten(ClockUnreadable):
    """The message says when and nobody can read one hour asked for in it, and the call's is none of
    the numbers the person wrote: it is not the one asked for, whichever that is."""

    def __init__(self, part: str = "hour_not_written") -> None:
        super().__init__()
        #: Why, from a closed list: ``hour_not_written``, or ``hour_never_said`` when the message says
        #: when ("sexta", "de manhã") and no number of it can be an hour, ``hour_not_offered`` when the message
        #: takes up what the assistant offered and it is none of those hours, ``offer_declined`` when the message is
        #: a no and nothing else ("não posso").
        self.part = part


class HourNotRead(ClockUnreadable):
    """The message says when and nobody can read one hour asked for in it, and the call's may be it:
    it is one of the numbers the person wrote. Only the person can tell."""

    def __init__(self, call_time: str = "", reason: str = "not_the_one_asked_for") -> None:
        super().__init__()
        #: The call's hour as ``HH:MM``.
        self.call_time = call_time
        #: Why, from a closed list: ``two_readings`` when the hour asked for can be read in more than one
        #: way, ``denied`` when a word of the message is against it ("às 15h tenho médico", "depois das 15h") or may
        #: be ("não pode ser às 15h?"), ``not_the_one_asked_for`` when the message does not ask for the hour it writes, or asks
        #: for no single one, ``no_hour_asked_for`` when a word of it says no, gives a limit or measures from
        #: another hour ("1h antes das 18h") and this hour is none that it writes, ``several_offered`` when the message accepts an offer of more than one,
        #: ``an_option`` when it picks one by its place and nobody knows the hours, ``not_an_answer`` when it is
        #: neither a yes nor a no to what was offered, or answers with a day and no hour, ``offer_not_known`` when it says nothing about when and the
        #: caller did not bring the message that it answers.
        self.reason = reason


class HourToAsk(ToolResult):
    """What the execute door answers for :class:`HourNotRead`: the call did not run, and it is
    neither right nor wrong until the person says which hour they mean. ``error`` tells the executor
    to ask. A caller that asks by itself tells this result from a refusal by its type, and turns it
    into its own question (a proposal with ``needs_confirmation=True``, for one)."""

    #: The call's hour as ``HH:MM``, for a question that offers it.
    call_time: str = ""


#: What the executor reads when a declared write could not be compared with the message.
CLOCK_NOT_COMPARED = (
    "NOT EXECUTED: the hour or the date of this call could not be compared with what the user "
    "asked for. Nothing was written. Send the hour as HH:MM and the date as YYYY-MM-DD. If it is "
    "refused again, stop and tell the user it was not done.")

#: What the executor reads when the call's hour is none of the numbers the person wrote.
HOUR_NOT_WRITTEN = (
    "NOT EXECUTED: the hour of this call is not one the user gave. Nothing was written. Send the hour "
    "the user asked for. If you cannot tell which it is, do not choose one: ask the user.")

#: What the executor reads when only the person can say which hour they mean.
HOUR_TO_ASK = (
    "NOT EXECUTED: the hour the user gave can be read in more than one way. Nothing was written. Do "
    "not send another hour: ask the user which hour they mean.")

# ── the reading ──────────────────────────────────────────────────────────────────────────────
#: Clause separators. A message reaches these patterns through :func:`_in_one_writing`: in lower
#: case and with ONE space for a run of blanks, so a long run costs its length and not its square.
#: A clause that gives the reason or the condition of another is one of its own: "marca às 16h porque às 15h
#: tenho médico".
_CLAUSE_SPLIT_RE = re.compile(
    r"[.?!;,]+| (?:mas|porém|porem|pero|(?<!anything )(?<!anywhere )(?<!nothing )(?<!everything )(?<!anytime )(?<!any time )(?<!all )(?<!any )but|porque|pois|j[áa] que|pq|because|since(?! \d)|ya que|pues|puesto que|"
    r"(?:ent[ãa]o|portanto|por isso|entonces|por eso|so)(?= [^\W\d]*(?:marc|agend|reserv|quer|quier|pode|book|sched|make))|"
    r"(?:s[óo] )?que(?= (?:às|ás|a las?) \d)) ")

#: A scheduling verb makes a clause a booking ask.
_SCHEDULE_VERB_RE = re.compile(
    r"\b(?:marca|marque|marcar|marco|agenda|agende|agendar|agendo|reserva|reserve|reservar|"
    r"reservo|pode ser|podemos marcar|pode marcar)\b")

#: What stands before an hour somebody asks for. "ás" is a common way to type "às".
_AT = r"(?:às|ás|as|à|pras|pra as|para as|a las?|para las?|at)"

#: Who a number counts, and what a number names: "para 4 pessoas", "mesa para 4", "sala 3".
_PEOPLE = (r"(?:pessoas?|personas?|people|persons?|guests?|convidad[oa]s?|invitad[oa]s?|lugar(?:es)?|adult[oa]?s?|"
           r"crian[çc]as?|ni[ñn][oa]s?|kids|children|cadeiras?|sillas?|seats?|places?|vagas?|alun[oa]s?|"
           r"alumn[oa]s?|comensales|pax)\b")
_PLACE = (r"(?:mesas?|apto\.?|apartamento|casa|bloco|salas?|quadras?|turmas?|grupos?|cabines?|consult[óo]rios?|habitaci[óo]n|canchas?|"
          r"sal(?:[ãa]o|[óo]n)|tables?|rooms?|courts?|party|groups?|lanes?|studios?)")
#: What `_in_one_writing` leaves where such a number was: no hour, no end of a range and no
#: alternative, so that the hour beside it is read.
_COUNT = "#"

#: The clause refuses its value: with a verb ("às 15 não dá", "at 3 doesn't work"), with a negation
#: that ends it ("às 15 não"), or with one before the ask or the hour ("não marca às 15", "not at 3").
#: Any other "não" is not here: "não sei" keeps the ask.
_REFUSAL_RE = re.compile(
    r"\bn[ãa]o (?:d[áa]|posso|consigo|serve|vai dar|tenho|pode|podemos|quero|queria|vou|vamos|rola|"
    r"funciona|estou|estarei|cabe|encaixa)\b|\bruim\b|\bnem pensar\b|\b(?:detest[oa]|odeio|odio|hate)\b"
    r"|\b(?:fica|é|es|est[áa]|queda) (?:complicado|dif[íi]cil|imposs[íi]vel|imposible)\b"
    r"|\bno (?:puedo|puede|podemos|quiero|tengo|voy|sirve|funciona|good|way|me (?:sirve|va|viene|queda))\b"
    r"|\b(?:can(?:no|['’])?t|(?:wo|does|is)n['’]?t|not|don['’]?t (?:book|reserve|schedule))\b"
    r"|\b(?:n[ãa]o|no|nunca|jamais|never) ?$"
    rf"|\bn[ãa]o (?:(?:me|nos|o|a|precisa|é|era) )*(?:(?:marc|agend|reserv)\w+|{_AT} \d)"
    r"|\bno (?:me )?(?:agend|reserv)\w+|\bno (?:a|para) las? \d")
#: What follows "tenho" in somebody who is FREE: "tenho livre às 15h", "I have time at 3".
_FREE = (r"(?:livre|dispon\w+|tempo|como\b|hor[áa]rios?\b|vagas?\b|espa[çc]o|interesse|prefer\w+|(?:que|de) ser\b|encaixe|brecha|"
         r"um (?:hor|espa|encaixe)|uma (?:vaga|brecha|janela)|libre|tiempo|(?:un )?hueco|espacio|inter[ée]s|time\b|free\b|"
         r"availab\w+|an? (?:opening|slot|gap)|às|ás|as\b|a las?\b|at\b|\d|para\b|pra\b|for\b)")
#: …and "estou", "I'm".
_WILLING = (r"(?:livre|dispon\w+|pensando|querendo|precisando|procurando|interessad\w+|bem\b|aqui\b|pronto|a fim|com (?:vontade|interesse)|"
            r"libre|pensando|buscando|interesad\w+|bien\b|free\b|available|looking|thinking|hoping|interested|good\b|ok\b|okay\b|fine\b|"
            r"happy|trying|flexible|coming|there at\b)")
#: Infinitives that are the booking itself: "preciso marcar às 15h", and not "preciso buscar o bolo às 15h".
_TO_BOOK = (r"(?:(?:re)?(?:marcar|agendar|programar)|reservar|ser|estar|ficar|fazer|confirmar|poder|conseguir|ter|hacer|quedar|"
            r"mudar|trocar|cambiar|mover|querer|fechar|combinar|deixar|"
            r"(?:ir|vir|venir|chegar|passar|aparecer|llegar)(?= (?:às|ás|as|a[íi]|a las?|hoje|amanh|hoy|ma[ñn]ana|\d)))\b")
#: The person is doing something else then: "às 15h tenho médico", "a las 3 trabajo", "at 3 I have class".
_BUSY_RE = re.compile(
    rf"\b(?:(?:tenho|temos|terei|teremos|(?:vou|vamos) ter|tengo|tenemos|tendr[ée]|tendremos|voy a tener) (?!{_FREE})\w"
    rf"|(?:estou|tô|estarei|(?:vou|vamos) estar|estamos|estaremos|estoy|estar[ée]|voy a estar) (?!{_WILLING})\w"
    rf"|(?:vou|vamos|preciso|precisamos|devo|(?:tenho|temos|tengo) que|voy a|vamos a|debo|necesito) (?!{_TO_BOOK})\w+[aeiô]r\b"
    r"|(?<!\bdo )(?<!\bno )(?<!\bde )(?<!\bdel )(?<!\bel )(?<!\bo )(?:trabalho|trabajo)\b|trabalhamos|trabajamos|viajo\b|viajamos"
    r"|ocupad[oa]s?\b|comprometid[oa]s?\b|indispon[íi]vel|lotad[oa]\b|cheia\b|llen[oa]\b|busy\b|unavailable|booked up|fully booked"
    rf"|(?:i|we)(?:['’]ve| have|['’]ll have| will have)(?: got)?(?: (?:already|an?|my|the|to))* (?!{_FREE}|to\b)\w"
    rf"|(?:i['’]?m|i am|(?:i|we)['’]ll be|(?:i|we) will be|we['’]re|we are) (?!{_WILLING})\w"
    r"|(?:i|we) (?:work|travel)\b)")
#: "…marca às 16h", in the same breath as why another hour will not do.
_THEN_ASKS_RE = re.compile(
    r"(?<!\bn[ãa]o)(?<!\bno)(?<!\bnot)(?<!n['’]t)(?<!\bnunca)(?<!\bnever)(?: e| y| and)?"
    r" (?=(?:me )?(?:marca|marque|agenda|agende|reserva|reserve|remarca|remarque|book|schedule|quero|prefiro|quiero|prefiero|pode ser|puede ser)\b)")
#: What a clause that opens with an hour says when the hour is somebody else's: "às 15h começa a aula".
_WELL = (r"(?:(?:muito|mais|super|very|muy|the|o|el) )?(?:[óo]tim[oa]|bo[am]\b|melhor|perfeit[oa]|ok\b|okay|ideal|poss[íi]vel|tranquil[oa]|bem\b|de boa|"
         r"certo|good|fine|great|perfect|better|best|bien\b|buen[oa]?\b|mejor|posible|livre|free|open|available|dispon\w+|libre|marcado|confirmado)")
_ELSEWHERE_RE = re.compile(
    rf"\b(?:(?:é|era|ser[áa]|est[áa]|t[áa]|fica|is|was|es|queda) (?!{_WELL})\w"
    rf"|tem (?!{_FREE})\w|hay (?!{_FREE})\w"
    r"|come[çc][ao]\b|come[çc]am|termin[ao]\b|terminam|acab[ao]\b|acabam|fecha\b|fecham|abre\b|abrem|sai\b|saio|sa[íi]mos|"
    r"cheg(?:a|o|am|amos|uei|ou)\b|entr[ao]\b|volt[ao]\b|pass[ao]\b|busco|levo|pego|almo[çc]amos|durmo|acordo|acordei|"
    r"desmarc\w+|desmarque\w*|cancel\w*|anul[ae]\w*|v(?:ou|amos) (?:ao|à|no|na|pr[oa]|para [oa])\b|voy (?:al|a la)\b|"
    r"esquec\w+|perd[iey]\w*\b|dormi\b|olvid\w+|forgot|missed|slept|"
    r"foi\b|fui\b|teve|tive\b|tinha|marquei|agendei|marcou|agendou|"
    r"had\b|has\b|was\b|have been|starts?\b|ends?\b|opens?\b|closes?\b|begins?\b|leaves?\b|arrives?\b|finish\w*|gets? (?:off|out|home)|got\b|pick up|"
    r"empieza\w*|empiezo|termin[ae]\b|cierra\w*|sale\b|salgo|salimos|lleg[oa]\w*|recojo|fue\b|tuve\b)")
_A_NUMBER_NEXT_RE = re.compile(r" \d")
_A_SECOND_END_RE = re.compile(r" (?:to|until|till|at[ée]|hasta|às|as|a|a las?) ")
#: The hours a person gives in another role than the one they want: a side of it, or the one to avoid. What
#: stands between can be the event the hour is of: "depois da reunião das 15h", "after my 3pm class".
_ROLES = ("after", "from", "before", "until", "but")
_ROLE_RE = re.compile(
    r"\b(?:(?P<after>depois(?! de amanh)|ap[óo]s|mais tarde (?:do )?que|after(?! tomorrow)|later than|despu[ée]s(?! de ma[ñn]ana)|m[áa]s tarde (?:de|que))"
    r"|(?P<from>a partir|partir|desde|from|starting|since)"
    r"|(?P<before>antes|mais cedo (?:do )?que|before|earlier than|prior to|m[áa]s temprano (?:de|que))"
    r"|(?P<until>at[ée]|hasta|until|till|by|no m[áa]ximo|at most)"
    r"|(?P<but>(?:em vez|ao inv[ée]s|no lugar|en vez|en lugar|instead|sem ser|tirando|exceto|excepto|salvo|except|rather than|(?:anything|any ?time|all|any|todo) but)|(?<!\d )(?<!h )(?<!\d hora )(?<!\d horas )menos(?= (?:(?:às|ás|as|a las?|at) )?\d)))"
    r" (?P<event>(?:(?!(?:às|ás|at|marc\w*|agend\w*|reserv\w*)\b)[^\W\d][\w’'-]* ){0,6}?)"
    rf"(?=(?:(?:{_AT}|das|de las|de) )?\d)")
#: The words of that place that name no event.
_NO_EVENT = frozenset("de da do das dos del a as o os la las el the my que um uma for of".split())
_OTHER_SIDE = {"after": "until", "from": "before", "before": "from", "until": "from"}
_OPEN_ENDED_RE = re.compile(
    r" (?:(?P<from>em diante|p(?:a)?ra (?:frente|cima|tr[áa]s)|ou (?:mais tarde|depois)|en adelante|o (?:m[áa]s tarde|despu[ée]s)|"
    r"onwards?|or (?:later|after))|ou (?:mais cedo|antes)|no m[áa]ximo|o (?:m[áa]s temprano|antes)|como m[áa]ximo|or (?:earlier|before)|at (?:the )?latest|tops)\b")
#: "das 14 até as 16", "from 3 until 5": the first end of a range is not the hour asked for.
_FROM_TO_RE = re.compile(rf"\b(?:das|de las?|de|desde|from|between|entre) \d[^,.;]{{0,24}}? (?:at[ée]|hasta|until|till|to|and|e|y) (?:{_AT} |the )?\d")
_OPENS_WITH_A_LIMIT_RE = re.compile(
    r" ?(?:(?:s[óo]|somente|apenas|solo|only|quero|queria|prefiro|pode ser|posso|consigo|quiero|prefiero|puedo|puede ser|i can|i['’]d prefer|"
    r"i want|any ?time|qualquer (?:hora|hor[áa]rio)|algo|alguma coisa|something|um hor[áa]rio|outro hor[áa]rio|otro horario|another time|"
    r"amanh[ãa]|hoje|hoy|ma[ñn]ana|today|tomorrow|ok|sim|sí|yes|melhor|ali[áa]s|digo|na verdade|mejor|better|actually|(?:n[ao] |on )?(?:segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo|\w+day)) ){0,4}"
    r"(?:(?:depois|ap[óo]s|a partir|desde|antes|at[ée]|after|from|before|until|till|by|despu[ée]s|hasta|menos|exceto|except|tirando|sem ser|em vez)\b"
    r"|(?:(?:das|às|at|a las|from) )?\d)")
_OR_ALONE_RE = re.compile(r" ?(?:ou|or|o|u|e|y|and|,)(?: (?:as|às))? ?")
_OR_RE = re.compile(r" (?:ou|or|u) (?!(?:mais tarde|mais cedo|depois|antes|later|earlier|after|before)\b(?! (?:d|às|as|a las|\d|the|my)))")
#: The negation comes first, and holds for every hour after it: "não posso às 15h nem às 16h".
_DENIES_ALL_RE = re.compile(r" ?(?:eu |mas |yo |i )?(?:n[ãa]o|no|can['’]?t|cannot|don['’]?t|nem)\b(?:(?! (?:só|somente)\b)[^\d])*\d")
#: What takes back the hour just said, for the one that follows: "às 15, aliás 16", "at 3, I mean 4".
_TAKE_BACK = (
    r"(?:ali[áa]s|na verdade|quer dizer|quero dizer|ou melhor|melhor dizendo|melhor|digo|ops|opa|corrigindo|"
    r"corrijo|corre[çc][ãa]o|corrigiendo|correcci[óo]n|correction|desculp[ae]|perd[ãa]o|errei|me enganei|espera|prefiro|"
    r"i mean|i meant|actually|sorry|oops|wait|or rather|rather|better|make (?:it|that)|i(?:['’]d)? prefer|"
    r"o mejor|mejor dicho|mejor|quiero decir|en realidad|m[áa]s bien|perd[óo]n|prefiero)\b")
_TAKEN_BACK_RE = re.compile(rf" ?(?:(?:e|y|and) )?(?:(?:(?:n[ãa]o|no) )?{_TAKE_BACK}:? )+(?:(?:é|era|it['’]?s|es) )?(?:(?:para|pra|to) (?=\d))?(?=\S)")
#: A clause that is only that, or a "não" of its own: "às 15, não, 16".
_ONLY_TAKES_BACK_RE = re.compile(rf" ?(?:(?:n[ãa]o|no|nope|nah|{_TAKE_BACK}) ?)+$")
#: "às 15, não 16": it denies the 16, or it takes the 15 back.
_NO_AND_A_NUMBER_RE = re.compile(r" ?(?:n[ãa]o|no)(?= \d)")
#: What opens the clause that says the hour INSTEAD of a refused one, and the little that may close it.
#: Without a refusal before it "só às 16" may be anything: "só às 16 saio do trabalho".
_INSTEAD_RE = re.compile(
    r" ?(?:(?:s[óo]|somente|apenas|melhor|prefiro|quero|solo|mejor|prefiero|quiero|sino|only|just|"
    r"better|rather|make it) )+")
_AND_NO_MORE_RE = re.compile(
    r"(?: (?:amanh[ãa]|hoje|ent[ãa]o|sim|por favor|obrigad[oa]|hoy|ma[ñn]ana|entonces|tomorrow|today|"
    r"then|please))* ?$")
#: A negation right after the hour that does not end the clause: "às 15 não esquece", "às 15 não às 16".
_NO_AFTER_RE = re.compile(r" (?:n[ãa]o|not)\b")

#: Denied and affirmed in one breath, and nobody can tell which is which: "às 15 não às 16". Two hours
#: in a clause that refuses are the same ("às 15 e às 16 não").
_DENIED_AND_SAID_RE = re.compile(
    rf"\b{_AT} \d[^,.;]{{0,30}}? (?:(?:n[ãa]o|no|not) (?:é )?{_AT} \d|(?:e|y|and) {_AT} \d[^,.;]{{0,30}}? (?:n[ãa]o|no|not) ?$)")

#: Minutes in words, as they are said after an hour or before the next one.
_NUMBERS = {"cinco": 5, "five": 5, "dez": 10, "diez": 10, "ten": 10, "quinze": 15, "quince": 15,
            "fifteen": 15, "vinte": 20, "veinte": 20, "twenty": 20, "veinticinco": 25, "trinta": 30,
            "treinta": 30, "thirty": 30, "quarenta": 40, "cuarenta": 40, "forty": 40,
            "cinquenta": 50, "cincuenta": 50, "fifty": 50}
_FRACTIONS = {"meia": 30, "media": 30, "half": 30, "cuarto": 15, "quarter": 15}
#: "meio-dia e meio", which only noon and midnight are said with.
_NOON_AND_A_HALF = {"meio": 30, "medio": 30}
#: The hours in words, by language: "at once" is not eleven o'clock.
_HOURS_PT = {
    "zero": 0, "uma": 1, "duas": 2, "três": 3, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
    "dez": 10, "onze": 11, "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15, "dezesseis": 16,
    "dezasseis": 16, "dezessete": 17, "dezassete": 17, "dezoito": 18, "dezenove": 19, "dezanove": 19, "vinte": 20,
    "vinte e uma": 21, "vinte e um": 21, "vinte e duas": 22, "vinte e dois": 22, "vinte e três": 23, "vinte e tres": 23}
_HOURS_ES = {
    "cero": 0, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciséis": 16, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuna": 21, "veintiuno": 21,
    "veintidós": 22, "veintidos": 22, "veintitrés": 23, "veintitres": 23}
_HOURS_EN = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty one": 21, "twenty two": 22, "twenty three": 23}
_HOURS = {**_HOURS_PT, **_HOURS_ES, **_HOURS_EN}


def _any_of(words: "Iterable[str]") -> str:
    """One pattern for any of these words, the longest first: "vinte e duas" is not "vinte"."""
    return rf"(?:{'|'.join(sorted(words, key=len, reverse=True))})\b"


_IN_WORDS = _any_of(_HOURS)
#: The words that say the half of the day of the hour before them: "da tarde", "de tarde", "à tarde",
#: "de la tarde", "in the afternoon", "amanhã à tarde". "de mañana" is not one: it says tomorrow.
_PART = (
    r"(?:(?:(?:hoje|amanh[ãa]|hoy|ma[ñn]ana|today|tomorrow) )?"
    r"(?:(?:d[ao]|de|à|á|a|na|pela) (?:manh[ãa]|tard(?:e|inha)|noit(?:e|inha)|madrugada)"
    r"|(?:de|por|en|a) la (?:ma[ñn]ana|tarde|noche|madrugada)|de noche"
    r"|in the (?:morning|afternoon|evening)|at night)"
    r"|(?:this|tomorrow) (?:morning|afternoon|evening|night)|tonight"
    r"|esta (?:manh[ãa]|ma[ñn]ana|tarde|noite|noche))\b(?! (?:tod|inteir|enter)[ao]\b)")
#: The same with no day before it, so that a day and a part beside each other are read in one way.
_PART_ALONE = _PART.replace("(?:(?:hoje|amanh[ãa]|hoy|ma[ñn]ana|today|tomorrow) )?", "", 1)
#: The ones that make an hour of a bare number: "marca 3 da tarde" is an hour, and "marca 3 à tarde"
#: may be three people in the afternoon.
_OF_THE_PART = ("da ", "do ", "de la ")
_PART_OF = r"d[ao] (?:manh|tarde|noite|madrugada)"

#: What makes a DAY of the number before it: "20 de novembro", "20 nov", "20 of november", "20 del 11".
_MONTH = (r"(?:jan(?:eiro|uary)?|ene(?:ro)?|fe[vb](?:ereiro|rero|ruary)?|mar(?:[çc]o|zo|ch)?|a[bp]r(?:il)?|"
          r"mayo?|maio?|jun(?:ho|io|e)?|jul(?:ho|io|y)?|ago(?:sto)?|aug(?:ust)?|set(?:embro|iembre)?|"
          r"sept?(?:iembre|ember)?|out(?:ubro)?|oct(?:ubre|ober)?|nov(?:embro|iembre|ember)?|"
          r"de[zc](?:embro|ember)?|dic(?:iembre)?)\b")
#: …whose name, with no "de" before it, is another word: "at 3 30 may I come", "15h 20 dez".
_MAYBE_A_MONTH = r"(?:may|mar|set|out|dez)\b"
_OF_A_MONTH = (rf"(?: (?:(?:de|do|del|of) |(?!{_MAYBE_A_MONTH})){_MONTH}"
               r"| (?:de|do|del) (?:\d|m[êe]s\b|corrente\b))")

_WEEKDAY = (r"(?:segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo|lunes|martes|mi[ée]rcoles|jueves|viernes|monday|"
            r"tuesday|wednesday|thursday|friday|saturday|sunday)\b(?:[- ]feira\b)?(?! (?:op|vez|aula|clase|one\b))")
#: A day by its name or by its number: "na próxima sexta", "sexta que vem", "dia 20", "20/11", "nov 20th".
_NAMED_DAY = (rf"(?:(?:n[ao]|para|pra|on|for|el|la|o|a|este|esta|nesta|this|next|pr[óo]xim[ao]) ){{0,3}}"
              rf"(?:{_WEEKDAY}(?: (?:que vem|que viene|pr[óo]xim[ao]))?"
              rf"|(?:d[ií]a )?\d{{1,2}}(?:/\d{{1,2}}(?:/\d{{2,4}})?|{_OF_A_MONTH})|d[ií]a \d{{1,2}}(?![\w:/])"
              rf"|{_MONTH} \d{{1,2}}(?:st|nd|rd|th)?(?![\w:/]))")
#: What may stand before the hour of a clause that opens with it.
_OPENERS = (r"(?:amanh[ãa]|hoje|depois de amanh[ãa]|pode ser|por favor|pode|sim|ok|okay|t[áa]|ent[ãa]o|"
            r"beleza|blz|(?:pasado )?ma[ñn]ana|hoy|puede ser|sí|vale|tomorrow|today|yes|please|acho que|creo que|i think|"
            r"oi|ol[áa]|bom dia|boa (?:tarde|noite)|hola|buen[oa]s (?:d[ií]as|tardes|noches)|buenas|hi|hello|hey|"
            r"good (?:morning|afternoon|evening))")
#: "é às 15h", "tem que ser 15h", "it's at 3": what opens an answer that is one hour.
_IT_IS = (r"(?:é|es|it['’]?s|seria|ser[íi]a|ser[áa]|vai ser|va a ser|(?:tem|tiene) que ser|it (?:would|will|has to) be|has to be)(?= (?:às|ás|as|a las?|at|a|o|la|el|the|\d))")
#: A clause that OPENS with a time or a date is a booking ask with no verb. Fillers and a day may come
#: first ("sexta às 16h"), and so may who it is for: "mesa para 4 às 21h".
_LED_RE = re.compile(
    rf"^ ?(?:(?:{_IT_IS}|(?:para|pra|for)(?= \d{{1,2}} ?(?:h|:|[ap]m))|(?:hora|hor[áa]rio|horario|time):?|{_OPENERS}|{_NAMED_DAY}|{_PART_ALONE}|(?:pra|para) mim|para m[íi]|for me|o melhor (?:(?:pra|para) mim )?é|is) )*"
    rf"(?:(?:(?:uma?|una?|a|the) )?(?:{_PLACE} )?(?:(?:para|pra|for|of|de|por|durante|dura) )?{_COUNT} (?:{_PEOPLE} )?(?:(?:{_OPENERS}|{_NAMED_DAY}) )*)?"
    rf"(?:{_AT} \d|(?:1[3-9]|2[0-3]) horas\b|\d{{1,2}} ?[:h] ?\d{{2}}(?!\d)|\d{{1,2}} ?(?:h(?:s|rs?)?|[ap]m|o['’]?clock)\b|\d{{1,2}}(?: [ey] \d{{2}})? (?:{_PART_OF}|de la )|"
    r"(?:d[ií]a )?\d{1,2}/\d{1,2})")

#: "vinte", "vinte e cinco", "forty five", and not the first half of "vinte e dois".
_NUMBER = (rf"(?:{'|'.join(_NUMBERS)})\b(?: (?:[ey] )?(?:cinco|five)\b)?"
           r"(?! [ey] (?:um|dois|tr[êe]s|quatro|seis|sete|oito|nove|un[oa]|dos|cuatro|siete|ocho|nueve)\b)")
#: "vinte e um de novembro", which is no minute either.
_DAY_IN_WORDS = (rf"(?:{'|'.join(_NUMBERS)})(?: (?:[ey] )?(?:um|dois|tr[êe]s|quatro|cinco|seis|sete|oito|nove|"
                 rf"uno|dos|cuatro|siete|ocho|nueve|one|two|three|four|five|six|seven|eight|nine))?{_OF_A_MONTH}")
_FRACTION = rf"(?:{'|'.join(_FRACTIONS)})\b(?! (?:hora|d[úu]zia|docena)\b)"

#: What may close an hour: a unit, the half of the day, or both.
_CLOSED = (rf"(?:(?:h(?:oras?|ours?|rs?|s)?|m(?:in(?:uto)?s?)?)(?: ?[ap]m| {_PART})?|[ap]m|{_PART})")

#: What stands before a length of time and never before an hour.
_SPAN = (r"(?:por|durante|during|dura|dure|(?:dura[cç][ãa]o|duraci[óo]n):?(?: de)?|mais|m[áa]s|cada|every|"
         r"daqui(?: a)?|dentro de|h[áa]|hace)")
#: What it is a length OF: "1h de aula", "2h long". An hour is only "of" a day: "15h de amanhã".
_OF_WHAT = (
    r" (?:de (?!hoje\b|amanh|depois\b|prefer|segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo|"
    r"hoy\b|ma[ñn]ana|lunes|martes|mi[ée]rcoles|jueves|viernes)[a-zà-ÿ]|long\b)")
_OF_WHAT_RE = re.compile(_OF_WHAT)

#: An hour and all that belongs to it: what stands before it, its minutes, in digits or in words, a
#: unit, and the half of the day. It is ONE pattern because an hour read without one of them is
#: another hour. "14h 16h" is two hours and not one with minutes, and "1h 10 da manhã" can be either.
_HOUR_RE = re.compile(
    rf"(?:\b(?:(?P<at>{_AT}|hor[áa]rio de)|(?P<of>das|de las)|(?P<span>{_SPAN})|"
    r"(?P<length>de|com|con|with|em|en|in|within|for)) )?"
    r"(?<!\w)(?<!\d[:/.,])(?<!h/)(?P<hour>\d{1,2})"
    rf"(?: ?(?P<colon>:|h(?! (?:1\d|2[0-4])(?: ?h| {_PART_OF}))(?! \d\d{_OF_A_MONTH})) ?(?P<minute>\d{{2}})(?::\d{{2}})?)?"
    r"(?P<unit> ?(?:h(?:oras?|ours?|rs?|s)?|o['’]?clock|m(?:in(?:uto)?s?)?))?"
    r"(?(minute)|(?:"
    rf"(?! {_DAY_IN_WORDS})(?: [ey])? (?P<number>{_NUMBER})| [ey] (?P<fraction>{_FRACTION})"
    r"| (?:[ey]|and) (?P<counted>\d{1,2}) ?min(?:utos?|utes)?"
    # "às 9 e 15". "e 16h" and "e 18/3" are another hour and a day.
    rf"| [ey] (?P<ends>0[05]|[1-5][05])(?![\d:/%]| ?h|{_OF_A_MONTH})"
    rf"| menos (?P<less>{_NUMBER}|{_FRACTION}|[0-5]?\d)"
    # "às 15 30". A number that is itself an hour, or a day of a month, is not its minutes.
    r"|(?(at) (?P<second>(?:[01]\d|2[0-3])(?! ?h)|2[4-9]|[3-5]\d)(?![\d:/])"
    rf"(?!{_OF_A_MONTH})(?! de (?!la |manh|tard|noit|noch|madrug|hoje|amanh))(?: ?h(?:oras?|rs?|s)?)?|(?!)))?)"
    rf"(?: ?(?P<half>[ap]m)| (?P<part>{_PART}))?"
    r"(?!\w)(?!/\d)(?! ?%)")
#: "1h antes das 18h": so much away from it.
_AWAY_FROM_RE = re.compile(rf"(?<!\w)(?P<at>{_AT} )?[1-5] ?h(?:oras?|ours?|rs?)?(?= (?:antes|depois|before|after|despu[ée]s)\b)")
_OF_A_MONTH_RE = re.compile(_OF_A_MONTH)
_MAYBE_A_MONTH_RE = re.compile(f" {_MAYBE_A_MONTH}")
#: The half of the day said just before the hour: "hoje à tarde às 3", "tomorrow morning at 8".
_PART_BEFORE_RE = re.compile(rf"(?<!\w)({_PART}) $")
#: Minutes this reader does not read, after an hour that came without them: "às 15 e 30", "às 15:3",
#: "às 3 e pouco".
_UNREAD_MINUTES_RE = re.compile(
    rf" ?[:h]\d|(?<=h) [0-5]\d(?![\w:/]| ?h|{_OF_A_MONTH})"
    rf"|(?! {_DAY_IN_WORDS}) (?:(?:[ey]|and) )?(?:{'|'.join(_NUMBERS)})\b"
    rf"| (?:[ey]|and|menos) (?:(?:um |un |a )?(?:quarto|{'|'.join(_FRACTIONS)})|[0-5]\d(?!/)|"
    r"pouco|tanto|pico|algo)\b")
#: "às 9 e 5", "às oito e sete": minutes too, unless they count what follows them ("às 9 e 2 pessoas").
_UNREAD_UNITS_RE = re.compile(rf" (?:[ey]|and) (?:\d|{_IN_WORDS})(?![\d:/]| ?h)")
#: The same, where the hour cannot be told from what follows it ("às 15h30min30") or from its minutes
#: ("às 1530").
_CUT_RE = re.compile(rf"\b{_AT} (?:\d{{1,2}} ?[:h]\d|\d{{3,4}} ?(?:h(?:oras?|rs?|s)?\b|[ap]m\b)?(?![\w:/%ªº]|[.,]\d))")

_WRITTEN_IN_24H = {hour: hour for hour in range(13, 24)}
_BEFORE_NOON = {hour: hour for hour in range(12)}
_AFTERNOON = {**{hour: hour + 12 for hour in range(1, 9)}, 12: 12, **_WRITTEN_IN_24H}
_NIGHT = {**{hour: hour + 12 for hour in range(6, 12)}, 0: 0, 12: 0, **_WRITTEN_IN_24H}
#: The hour of the day meant by one with each of these words beside it. An hour that is not here
#: contradicts the word or has two readings ("15:30 da manhã", "3:30 da noite"), and is not read.
_HOUR_BESIDE = {
    "am": {**_BEFORE_NOON, 12: 0},
    "pm": {**{hour: hour + 12 for hour in range(1, 12)}, 12: 12, **_WRITTEN_IN_24H},
    "madrugada": {hour: hour for hour in range(7)},
    **dict.fromkeys(("manhã", "manha", "mañana", "manana", "morning"), _BEFORE_NOON),
    **dict.fromkeys(("tarde", "tardinha", "afternoon"), _AFTERNOON),
    **dict.fromkeys(("noite", "noitinha", "noche", "night", "tonight"), _NIGHT),
    "evening": {**{hour: hour + 12 for hour in range(5, 12)}, **_WRITTEN_IN_24H},
}

#: A bound, an approximation or one of several alternatives.
_NOT_A_POINT_RE = re.compile(
    r"\b(?:antes|depois|até|ate|após|apos|partir|desde|volta|pel[ao]s?|entre|perto|cerca|longe|lejos|near|far|"
    r"despu[ée]s|hasta|alrededor|sobre|before|after|until|till|from|around|(?<!how )(?<!what )about|by|between) "
    r"(?:(?:d[aoe]s?|às|as|à|a|ao?|os?|the|at|del?|el|al) )?(?:las? )?(?:dia )?\d"
    r"|\b(?:ou|or) (?:(?:às|as|à|a|at) )?\d"
    # In Spanish "o" is an alternative, and in Portuguese it is the article of "o 2º turno".
    rf"|\d(?: ?{_CLOSED})? [ou] (?:a las? )?\d(?!\d?[ºª°])"
    rf"|\b(?:ou|or) {_PART}|\bo (?:de|por|en) la (?:ma[ñn]ana|tarde|noche)\b"
    r"|\b(?:mais ou menos|m[áa]s o menos|aproximadamente|(?:umas|unas) \d{1,2} ?h)\b")
#: A range whose first end is a bare number: "das 14 às 16", "14-16h". Not after a slash, "dia " or
#: "el ", where that number is a date. Where a unit or a word closes the first end, the second is a
#: range only when it can be an hour: "3:30pm-5" is one, "8h30 da manhã - 2 pessoas" is not.
_RANGE_RE = re.compile(
    r"(?<![/:\d])(?<!d[ií]a )(?<! el )\b\d{1,2}(?:[:h]\d{2}|h)? ?"
    r"(?:às|as|à|a las?|a|até|ate|hasta|to|till|until|-|–) ?\d"
    rf"|\d ?{_CLOSED} ?(?:a|to|-|–) ?"
    r"\d{1,2}(?![\d/ªº°]|a\b| (?!h(?:oras?|ours?|rs?|s)?\b)[a-zà-ÿ])"
    rf"|\b(?:das|de las) \d{{1,2}}(?:[:h ] ?\d{{2}})?(?: ?{_CLOSED})? (?:às|as|a las?) \d"
    r"|\bde \d{1,2}:\d{2} ?h(?:oras?|rs?|s)? (?:às|as) \d")
#: Several days: "dias 20 e 21", "20 e 21/11".
_DAYS_RE = re.compile(r"\bdias\b|\b\d{1,2} ?(?:a|até|ate|e|-|–) ?\d{1,2}/\d")
#: A word that cannot follow an hour, so that the number before it counts something.
_COUNTED = (
    r" (?!(?:h(?:oras?|ours?|rs?|s)?|amanh\w*|hoje|ent[ãa]o|"
    r"certo|mesmo|beleza|blz|obrigad\w*|valeu|pode|por|para|pra|pro|com|de|da|do|no|na|em|e|ou|"
    r"se|t[áa]|ok|tudo|d[ií]a|sim|à|a|pela|esta|y|o|con|en|el|del|hoy|ma[ñn]ana|gracias|[ap]m|"
    r"o['’]?clock|in|on|for|with|at|and|or|to|this|today|tomorrow|tonight|please|thanks|sharp|"
    r"segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo|menos|uma?|una?|an|the|minha|meu|mi|my|"
    r"durante|during|porque|que|si|if|because|às|ás|as|at[ée]|hasta|until|till|mais|m[áa]s|"
    rf"{'|'.join(_NUMBERS)})\b)[a-zà-ÿ]")
_COUNTED_RE = re.compile(_COUNTED)
#: What a number counts for certain. Any other word after it ("16 acho bom") leaves it a number that can be
#: an hour: here the error to avoid is to take an hour for a count.
_A_COUNT = (rf"(?={_COUNTED}) (?!(?:works|sounds|fits|suits|is|was|has|does|depois|antes|mas|pois|vamos|podemos|temos|estamos|queremos|"
            r"somos|estaremos|despu[ée]s|nos|eles|elas|ellos|ellas|us|vemos|nas|dos|das)\b)"
            r"(?:\w+s|people|gente|children|women|men|pax|kg|km|cm|real|euro|ano|a[ñn]o)\b")
_A_COUNT_RE = re.compile(_A_COUNT)
#: An article before a quantity ("as 2 consultas", "para las 2 personas"), which the hour reader reads
#: as "às 2". Only without the accent.
_COUNT_RE = re.compile(rf"\b(?:as|a las?|para las?|at) \d{{1,2}}{_COUNTED}")

#: "p.m.", "p. m." and "a.m" beside an hour. The last dot still ends the clause when nothing follows
#: it, or a capital: "às 3 p.m. Obrigado".
_DOTTED_HALF_RE = re.compile(r"(?<![^\W\d])([apAP]) ?\. ?[mM]\b(?:\.(?= ?[^\sA-ZÀ-Ý]))?")
#: "Dra. Ombrosa": that dot ends no sentence.
_TITLE_RE = re.compile(r"\b(dra?|sra?|srta|profa?|mr|mrs|ms|av|st)\.(?= ?[^\W\d])")
#: "15.30" and "15,30", with what tells an hour from a price or a date: "às" before it, or a unit or
#: the half of the day after it.
_DOTTED_MINUTES_RE = re.compile(
    rf"(?P<at>\b(?:{_AT}|das|de las|hor[áa]rio de) )?(?<![\w.,:/])(?P<hour>\d{{1,2}})[.,]"
    r"(?P<minute>\d+)(?P<more>(?:[.,/]\d+)*)"
    rf"(?=(?P<after> ?(?:h(?:oras?|ours?|rs?|s)?\b|[ap]m\b|{_PART}))?)"
    rf"(?=(?P<other>{_COUNTED}| ?(?:reais\b|euros?\b|pesos\b|d[óo]lar|dollar|each\b|[€$%]))?)")
#: "quinze pras 4", "quinze para as oito", "cuarto para las 4", "quarter to eight", "half past 3".
_FROM_THE_HOUR_RE = re.compile(
    rf"(?:\b(?P<at>às|ás|as|à|a las?|at|das|de las) )?(?:\b(?P<left>faltando|faltam|falta) )?"
    r"(?<!d[ií]a )(?<!from )(?<![\w/])(?:a (?=quarter))?"
    rf"(?P<minutes>(?:um |un )?(?:quarto\b|{_FRACTION}|{_NUMBER})|\d{{1,2}})(?: min(?:utos?|utes)?)? "
    r"(?P<side>pras|pra as?|para as?|pra|para|para las?|to|past) "
    rf"(?P<hour>\d{{1,2}}(?![\d/])|{_IN_WORDS}(?!/))"
    rf"(?! ?[:.,]\d)(?!{_COUNTED})(?=(?: ?(?P<beside>[ap]m\b|{_PART}))?)")
#: Noon and midnight, which are said and not numbered, with the minutes around them. "meio dia" without
#: its hyphen can be half a day ("meio dia de aula", "medio día"), and is left alone where it is.
_NOON_RE = re.compile(
    r"(?:(?:\b(?P<at>às|at|faltando|faltam|falta) )?(?:\ba (?=quarter))?"
    rf"(?<!d[ií]a )(?<![\w/])(?P<minutes>(?:um |un )?(?:quarto\b|{_FRACTION}|{_NUMBER})|\d{{1,2}})"
    r"(?: min(?:utos?|utes)?)? (?P<side>par[ao] [oa]|pr[oa]|pra [oa]|para el|para la|para|to|past) )?"
    r"(?:\b(?P<article>ao|a la|a|al|at|the|o|el|la) )?"
    r"(?<!\w)(?:(?P<noon>meio-dia|(?<!por )(?<!de )(?<!durante )meio dia"
    rf"(?!{_OF_WHAT})|mediod[íi]a|(?<=al )medio d[íi]a|noon|midday)|meia[- ]noite|media ?noche|midnight)"
    rf"(?:(?: (?:e|y|and))? (?P<after>{_FRACTION}|{_NUMBER}|(?:meio|medio)\b(?! d[ií]a))(?!{_COUNTED})"
    rf"| (?:e|y|and) (?P<digits>[0-5]\d)(?!\d|{_COUNTED})(?: ?min(?:utos?|utes)?)?)?(?!\w)")
#: "half seven" is 7:30 for some and 6:30 for others.
#: A clause whose hour nobody reads.
_UNREADABLE = "às 0:0x"
#: A date that opens a clause, for "dia 18/3, aliás 19/3".
_DATE_OPENS_RE = re.compile(
    rf" ?(?:(?:no|na|para|pra|el|on|the) )?(?:(?:d[ií]a )?\d{{1,2}}(?:/\d|{_OF_A_MONTH})|d[ií]a \d|hoje\b|amanh|depois de amanh|"
    r"hoy\b|ma[ñn]ana\b|pasado ma|today\b|tomorrow\b|(?:segunda|ter[çc]a|quarta|quinta|sexta|s[áa]bado|domingo|lunes|martes|"
    r"mi[ée]rcoles|jueves|viernes|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)")
#: A number that is only a number, where an hour is expected: the 16 of "às 15, aliás 16".
_BARE_NUMBER_RE = re.compile(rf" ?(?P<number>\d{{1,2}})(?![\w/:%ªº°]|[.,]\d|{_OF_A_MONTH}|{_COUNTED})")
#: What changes the hour just said and says no other: "melhor 30 minutos depois", "digo, da noite".
_MOVES_IT_RE = re.compile(
    r" ?(?:(?:[^\W_]+ ){0,3}(?:antes|depois|mais (?:tarde|cedo)|despu[ée]s|m[áa]s (?:tarde|temprano)|later|earlier)"
    rf"|{_PART}) ?$")
_BARE_WORD_RE = re.compile(
    rf"(?P<lead>\b(?:{_TAKE_BACK}:? (?:é )?|(?:n[ãa]o|no|{_TAKE_BACK}), ?))(?P<hour>{_IN_WORDS})(?!{_OF_A_MONTH}|{_COUNTED})")
#: The same words with no comma before them: "às 15 aliás 16".
_TAKEN_BACK_MIDWAY_RE = re.compile(
    rf"(\d(?: ?{_CLOSED})?) (?=(?:(?:e|y|and) )?(?:{_TAKE_BACK}[,:]? )+(?:é )?(?:{_AT} )?\d)")
_HALF_AN_HOUR_RE = re.compile(rf"\b(?:at )?half (?P<hour>\d{{1,2}}|{_any_of(_HOURS_EN)})(?!\w)")
#: An hour in words after what announces an hour. Only the accent tells "às duas" from "as duas" (both).
_SPELT_AFTER_AT_RE = re.compile(
    rf"\b(?P<lead>às|ás|à|pras|as|das) (?P<pt>{_any_of(_HOURS_PT)})|\b(?P<las>las?) (?P<es>{_any_of(_HOURS_ES)})"
    rf"|\b(?P<en_lead>at) (?P<en>{_any_of(_HOURS_EN)})")
#: What announces an hour or a length, so that the number after it is not read here.
_NOT_AFTER = "".join(rf"(?<!\b{word} )" for word in (
    "às", "ás", "as", "à", "la", "at", "de", "em", "com", "por", "en", "con", "for", "in", "dia", "día", "e", "y"))
#: An hour with its minutes in words and nothing before it: "oito e quinze", "las ocho menos cuarto",
#: "8 e meia", "eight thirty".
_SPELT_WITH_MINUTES_RE = re.compile(
    rf"(?<![\w:/.,])(?P<after>\d )?(?:(?<!a )(?<!de )(?<!para )las? |{_NOT_AFTER})(?<!twenty )"
    rf"(?:(?:(?P<hour>{_IN_WORDS})|(?P<digits>\d{{1,2}})(?= (?:[ey]|menos) {_FRACTION})) (?P<joint>[ey]|menos) "
    rf"(?P<minutes>{_FRACTION}|{_NUMBER})"
    rf"|(?P<en>{_any_of(_HOURS_EN)}) (?P<bare>(?:ten|fifteen|twenty|thirty|forty|fifty)\b(?: five\b)?))"
    rf"(?! horas?\b| hours?\b|{_OF_A_MONTH}|{_COUNTED})")
#: An hour in words that what follows it makes one: "oito da noite", "eight pm", "eight o'clock".
_SPELT_BEFORE_A_PART_RE = re.compile(
    rf"(?<!\w)(?<! [ey] )(?P<after>\d )?(?P<hour>{_IN_WORDS})(?= ?(?:horas? |hours? )?"
    rf"(?:[ey] (?:{_FRACTION}|{_NUMBER}|[0-5]\d) )?(?:[ap]m\b|o['’]?clock\b|{_PART}))")
#: "five in the afternoon", where it opens what is said: after a verb it may be five places.
_OPENS_IN_THE_RE = re.compile(
    rf"(?P<lead>(?:^|[.,;!?] ?)(?:(?:{_OPENERS}|{_NAMED_DAY}) )*)(?P<hour>\d{{1,2}}(?::\d{{2}})?)(?= in the (?:morn|aftern|even))")
#: The first end of a range, and then the second one or the other alternatives: "from eight to ten",
#: "às 8, nove ou dez". "às 8 e quinze" is one hour.
_SPELT_FIRST_END_RE = re.compile(
    rf"(?P<lead>\b(?:de|da|from|between|entre) )(?P<hour>{_IN_WORDS})(?= (?:às|as|a|à|to|until|till|até|hasta|e|y|and)\b)")
_SPELT_OTHERS_RE = re.compile(
    rf"(?<![\d/])\d{{1,2}}(?:[:h]\d\d)?(?: ?{_CLOSED})?(?:(?:, (?:{_AT} )?(?:{_IN_WORDS}|\d{{1,2}})){{1,5}} (?:ou|or|o|u|e|y|and)"
    rf"| (?:ou|or|o|u|to|until|till|até|hasta|-|–)) (?:{_AT} )?{_IN_WORDS}(?!\w|{_COUNTED})")
#: "oito às 10": a range, or eight people at ten.
_SPELT_BEFORE_AT_RE = re.compile(
    rf"(?P<before>^|[,.;!?] ?|\bser |(?P<ordered>\b(?:marc|agend|reserv)\w{{1,4}} ))(?P<hour>{_IN_WORDS})"
    r"(?= (?:às|ás|as|a las?) (?P<end>\d{1,2})(?!\d))")
#: A verb that takes a quantity: "reserva dez pras 4" may be ten places.
_VERB_BEFORE_RE = re.compile(r"\b(?:marc|agend|reserv)\w{1,4} $")
#: The commas of "às 3, 4 ou 5", which is one list of alternatives and not a clause for each.
_LISTED = rf"\d{{1,2}}(?:(?:[:h.] ?| )\d{{2}})?(?: ?{_CLOSED})?"
_LISTED_RE = re.compile(
    rf"(?<![\d/])(?<!d[ií]a )({_LISTED}), ?(?={_LISTED}(?:, ?{_LISTED}){{0,3}} "
    rf"(?:ou|or|o|e|y|and) (?:{_AT} )?{_LISTED}(?![\w/:]|{_COUNTED}))")
#: What may follow the hour that opens a clause, when it is the one asked for. After any other word ("às 15h
#: chove") nobody knows whose hour it is, and it is only written.
_AFTER_THE_HOUR_RE = re.compile(
    rf" ?(?:$|[^\w ]|{_COUNT}|\d|(?:{_WEEKDAY}|{_AT}|{_PART})"
    r"|(?:com|para|pra|pro|por|n[ao]s?|em|de|d[ao]s?|e|ou|or|o|y|and|se|ent[ãa]o|mesmo|certo|certinho|pfv?|pls|por favor|obrigad[oa]|valeu|hoje|amanh[ãa]|"
    r"depois de amanh[ãa]|depois|antes|dia|sim|ok|okay|beleza|blz|combinado|fechado|fechou|confirmado|marcado|perfeito|[óo]timo|bom|melhor|ainda|tamb[ée]m|quero|"
    r"prefiro|queria|gostaria|marc\w+|agend\w+|reserv\w+|s[óo]|em ponto|est[áa]|t[áa]|pode|podem|poderia|d[áa]|serve|seria|rola|consegue|consigo|posso|"
    rf"cabe|funciona|é|fica|que|desculp[ae]|digo|ali[áa]s|na verdade|(?:tenho|tem|teria|voc[êe]s? tem|vcs? tem|tengo|hay|tienen?s?|i have|i['’]m|estou|estoy)(?= {_FREE}| ?$| ?\?)|"
    r"eu (?:quero|posso|consigo|prefiro|queria|topo|gostaria|tenho|vou querer)|"
    r"con|en|el|si|por la|gracias|hoy|ma[ñn]ana|mejor|puede|puedes|es|queda|sirve|bien|me (?:sirve|va|viene|queda)|perfecto|"
    r"please|with|for|on|in|at|if|is|works?|would|sounds|today|tomorrow|tonight|thanks|sharp|then|instead|sorry|not|no|n[ãa]o|actually|i mean|better|"
    r"(?:(?:a|o|uma?|una?|el|la|the|an) )?(?:aulas?|consultas?|cortes?|hor[áa]rio|sess[ãa]o|visita|mesas?|salas?|reserva|avalia[çc][ãa]o|treino|massagem|"
    r"manicure|unhas?|barba|cabelo|exame|passeio|quadra|clase|cita|sesi[óo]n|class|appointment|haircut|session|visit|lesson|table|room|massage))(?!\w))")
#: What makes the hour of a clause a question about it, or one that is over: "quem dá aula às 16h?", "às 16h de ontem".
_ABOUT_RE = re.compile(r"\b(?:ontem|ayer|yesterday|quem|quanto(?! antes)|quantos|quantas|who|how (?:much|many)|qui[ée]n|cu[áa]nt[oa]s?)\b")
#: A question that is answered and not booked: "que horas são? 16h?", "às 16h estou livre?".
_ASKS_THE_TIME_RE = re.compile(r"\b(?:que horas? (?:s[ãa]o|é|es|son) ?[?,]|what time is it|"
                               r"(?:que horas?|a qu[ée] hora|what time)\b[^?.!]{0,60}\b(?:abre|fecha|come[çc]a|termina|sai|chega|passa|cierra|empieza|sale|"
                               r"llega|opens?|closes?|starts?|ends?|leaves?)|(?:estou|estoy|am i) (?:livre|libre|free)[^?.!]{0,40}\?)")
#: A wish, a question or an order that asks for the hour after it. ``send`` says when to send, and not of which
#: event ("me lembra da aula das 15h").
_REQUEST_RE = re.compile(
    r"\b(?:quero|queria|quer[ií]amos|queremos|gostaria|gostar[ií]amos|prefiro|preferia|aceito|topo|escolho|confirm[ao]|"
    r"registr[ae]|combin[ae]|public?[ae]|publique|post[ae]|dispar[ae]|adicion[ae]|cri[ae]|bloquei[ae]|anot[ae]|inclu[ia]|add|create|block|coloca|coloque|encaixa|encaixe|bota|p[õo]e|deixa|consegue|consigo|conseguimos|dá|da(?= (?:pra|para) )|rola|posso|pode|podemos|poderia|podia|"
    r"seria|vamos|bora|fica|fico|serve|se (?:der|puder|tiver|rolar)|i can|"
    rf"(?:tem|teria|haveria|hay|tienes?|tienen|do you have|have you got|is there|are there|any) (?={_FREE}|\d|das? \d|de las? \d|anything|algo|room|hora\b|lugar\b|mesa\b|sitio|turno)|"
    r"quiero|quisiera|querr[íi]a|me gustar[íi]a|prefiero|puedo|puedes?|podr[íi]a|ponme|me das?|ap[úu]nta(?:me|nos)|an[óo]ta(?:me|nos)|dame|d[ée]jame|"
    r"programa|res[ée]rva(?:me|nos)|ag[ée]nda(?:me|nos)|reservar|agendar|(?:una|otra) cita|un turno|"
    r"book|booking|schedule|i want|(?:i|we)(?:['’]d| would) (?:like|love)|(?:i|we)(?:['’]d)? (?:prefer|rather)|would (?=\d)|can (?:i|we|you)|could (?:i|we|you)|may i|let['’]?s|"
    r"how about|what about|put me|sign me up|set|make it|squeeze me in|pencil me in|get me|i['’]ll (?:take|come|go with|be there)|an appointment|"
    r"preciso|precisava|precisamos|vou|necesito|necesitamos|i need|we need|"
    r"(?P<send>avis[ae]|avisar|lembr[ae]|lembrar|mand[ae]|mandar|envi[ae]|enviar|cham[ae]|acord[ae]|lig(?:a|ue)|recu[ée]rda(?:me|le|les|nos)?|"
    r"av[íi]sa(?:me|le|les|nos)|env[íi]a(?:me|le|les|nos)?|ll[áa]ma(?:me|le|les|nos)|remind|send|notify|text|email|wake me|call me))\b")
#: A verb between the wish and the hour, that the hour is of: "quero buscar o bolo às 15h", "I need to pick her up at 3".
_OTHER_VERB_RE = re.compile(
    r"\b(?!(?:(?:re)?(?:marcar|agendar|programar)|reservar|ser|estar|ficar|fazer|confirmar|poder|conseguir|ter|ir|vir|venir|hacer|quedar|"
    r"encaixar|colocar|deixar|chegar|passar|comparecer|aparecer|participar|experimentar|jantar|almo[çc]ar|jogar|treinar|cortar|pintar|lavar|alugar|testar|iniciar|come[çc]ar|falar|conversar|discutir|alinhar|revisar|ver|tratar|resolver|apresentar|hablar|comer|cenar|jugar|probar|asistir|atender|cambiar|mudar|trocar|querer|fechar|combinar|"
    r"lugar|qualquer|cualquier|mulher|mujer|celular|bar|par|lar|mar|corner|dinner|hair|chair|member|number|over|her|later|after|summer|water)\b)"
    r"\w{2,}[aei]r\b|\bto (?!(?:book|schedule|reserve|come|go|have|get|make|set|be|do|see|visit|play|try|drop by|stop by|the|a|an)\b)[a-z]+")
#: The words of a booking, which are all that may stand between a wish and its hour. With any other word the hour
#: can be of something else ("quero estar em casa às 15h", "preciso ir ao médico às 15h"), and it is asked about.
_A_BOOKED = (r"(?:aulas?|consultas?|cortes?|cabelo|hor[áa]rios?|sess[ãa]o|visitas?|mesas?|reservas?|avalia[çc][ãa]o|treino|massagem|manicure|pedicure|"
             r"unhas?|barba|exame|encaixe|vagas?|passeio|quadra|salas?|limpeza|retorno|encontro|reuni[ãa]o|reuni[óo]n|liga[çc][ãa]o|call|evento|"
             r"lembrete|aviso|mensagem|mensaje|recordatorio|post|e?-?mail|hora|agenda|atendimento|servi[çc]o|nome|lugar|clases?|citas?|sesi[óo]n|turnos?|"
             r"masaje|class|appointment|haircut|session|visit|lesson|table|room|massage|checkup|meeting|slot|spot|opening|time|reminder|message|"
             r"booking|event|dentista|dentist|anything|something|algo)")
_A_BOOKING_WORD = (
    rf"(?: |:|{_COUNT}|{_OPENERS}|{_NAMED_DAY}|{_PART}|\d{{1,3}}\b|{_PEOPLE}|{_PLACE} (?={_COUNT}|\d)"
    rf"|{_A_BOOKED}(?: (?:de|do|da|of) (?!{_AT} |\w+[aei]r\b)[^\W\d]+| (?!que\b|when\b|that\b)\w+(?:al|ente|iva|ivo)\b)?(?!\w)"
    r"|(?:com|con|with) (?:(?:o|a|os|as|el|la|the|my|meu|minha|seu|sua|dra?|sra?|do[uc]tora?|prof\w*) ){0,2}[^\W\d]+(?!\w)"
    r"|(?:um|uns|umas?|unas?|unos|os?|as?|n[ao]s?|pr[oa]s?|para|por|em|d[eao]s?|del|al|à|ao|me|nos|mim|m[íi]|te|lo|las?|le|el|en|the|an?|for|"
    r"in|on|to|at|of|us|it|you|i|we|my|our|eu|voc[êe]s?|vcs?|gente|ela|ele|her|him|minha|meu|nossa|nosso|mi|su|sua|seu|"
    r"filh[oa]s?|m[ãa]e|pai|espos[oa]|marido|mulher|irm[ãa]o?|amig[oa]s?|hij[oa]s?|madre|padre|herman[oa]s?|son|daughter|wife|husband|mom|dad|friend|"
    r"(?:re)?(?:marcar|agendar|programar)|reservar|encaixar|colocar|deixar|atender|ser|ter|ir|vir|venir|fazer|hacer|tener|poder|conseguir|confirmar|"
    r"experimentar|chegar|passar|aparecer|mudar|trocar|cambiar|mover|querer|fechar|cortar|pintar|book|schedule|reserve|have|get|make|come|do|be|go|see|meet|"
    r"livre|libre|free|dispon\w+|available|experimental|urgente|nov[oa]|nuev[oa]|new|outra|otra|another|primeir[oa]|s[óo]|only|just|mesmo|mais|m[áa]s|"
    r"j[áa]|aqui|a[íi]|semana|week|next|pr[óo]xim[oa]|que (?:vem|viene)|saber se|como|also|tamb[ée]m|tambi[ée]n|there|hj|se ver|ver(?! se\b)|marcad[oa]|poss[íi]vel|posible|possible|down|in)(?!\w))")
_OF_A_BOOKING_RE = re.compile(f"{_A_BOOKING_WORD}*")
#: Another hour than the one that follows, or what happens at it.
_ANOTHER_RE = re.compile(
    r"\b(?:outr[oa] (?:hor[áa]rio|hora|dia)|otr[oa] (?:hora|horario|d[íi]a)|(?:another|other|different) (?:time|hour|slot|day)|"
    r"que (?!vem\b|v[êe]m\b|viene\b|seja\b|sea\b|d[êe]\b)\w+|quando|when|cuando|enquanto|while|mientras|assim que|once the)\b")
#: A verb that moves a booking from one hour to another. ``again`` can say the new one with "às".
_MOVES_RE = re.compile(
    r"\b(?:(?P<again>remarc\w*|remarque\w*|reagend\w*|reprogram\w*|reschedul\w*)|mud(?:a|e|ar)|pass(?:a|e|ar)|troc(?:a|ar)|troque|transf\w+|adi(?:a|e|ar)|"
    r"adiant(?:a|e|ar)|alter(?:a|e|ar)|antecip\w+|mov(?:e|er|a)|(?P<cambia>c[áa]mbi(?:a|e|ar)\w*|mu[ée]v[ea]\w*)|p[áa]sa(?:r|la|lo|me|nos)?|change|switch|push|bring|shift)\b")
_TOWARDS_RE = re.compile(r"\b(?:para|pra|pro|to|for|until)(?: (?:o|a|as|the))? $")
#: One of the hours that were offered, by its hour: "a das 16", "the 4pm one".
_PICKS_RE = re.compile(
    rf" ?(?:(?:{_IT_IS}|{_OPENERS}|mas|e|y|and) )*(?:(?:fico com|vou (?:de|com|querer)|quero|prefiro|pode ser|escolho|me quedo con|prefiero|"
    r"quiero|i['’]ll take|i take|take) )?"
    r"(?:(?:(?:n?[oa]|el|la|the) )?(?:(?:hor[áa]rio|hora|op[çc][ãa]o|vaga|turno|opci[óo]n|slot|one|sess[ãa]o|aula|clase|class) )?(?:d[aeo]s?|de las?|at) |the )(?=\d)")
_PICKED_RE = re.compile(
    r"(?: (?:one|slot|works|sounds|is|fine|good|great|please|mesmo|ent[ãa]o|por favor|ok|okay|t[áa]|[óo]timo|bom|melhor|obrigad[oa]|gracias|thanks|"
    r"est[áa]|bien|mejor|perfeito|perfecto|perfect))* ?$")
#: A booking by its name, at the opening of the message.
_A_BOOKING_RE = re.compile(
    rf" ?(?:(?:{_OPENERS}) )*(?:(?:uma?|una?|an?|mais uma?) )?"
    r"(?:aula|consulta|corte|hor[áa]rio|sess[ãa]o|visita|mesa|reserva|avalia[çc][ãa]o|treino|massagem|manicure|unhas?|barba|cabelo|exame|encaixe|vaga|"
    r"passeio|quadra|clase|cita|sesi[óo]n|turno|masaje|class|appointment|haircut|session|visit|lesson|table|massage|checkup)\b")
#: "marca amanhã de manhã, às 8": the half of the day in the clause before the hour's.
_PART_OF_THE_ASK_RE = re.compile(rf"(?<!\w)(?!{_PART_OF}|de la ){_PART}(?= ?$)")
#: One of the hours that were offered, by its place among them.
_OPTION_RE = re.compile(
    r"\b(?:(?P<first>primeir[oa]|primera?|first|1[ªº°a])|(?P<second>segund[oa]|second|2[ªº°a])|(?P<third>terceir[oa]|tercera?|third|3[ªº°a])|(?P<last>[úu]ltim[oa]|last))"
    r" (?:op[çc][ãa]o|opci[óo]n|option|hor[áa]rio|one|vaga|slot|alternativa)\b|\b(?:op[çc][ãa]o|opci[óo]n|option|alternativa) (?P<number>[1-9])\b")
_ONLY_AN_OPTION_RE = re.compile(
    r" ?(?:(?:pode ser|prefiro|quero|fico com|prefiero|quiero|i['’]ll take|sim|ok|sí|yes) )*(?:o|a|el|la|the) "
    r"(?:(?P<first>primeir[oa]|primera?|first)|(?P<second>segund[oa]|second)|(?P<third>terceir[oa]|tercer[oa]?|third)|(?P<last>[úu]ltim[oa]|last))[ .!]*$")
#: A message that is one number and nothing else: "16", "pode ser 4", "não, quatro".
_ONLY_A_NUMBER_RE = re.compile(
    rf"[ ,.!?]*(?:(?:{_OPENERS}|n[ãa]o|no|quero|prefiro|prefiero|quiero|melhor|mejor|marca|agenda|i['’]d say)[ ,.!:]+)*"
    rf"(?P<number>\d{{1,2}}|{_IN_WORDS})(?: (?:mesmo|ent[ãa]o|por favor|please|obrigad[oa]|gracias|thanks|horas?))*[ .!?]*$")


#: A number that counts people or names a place, and the second one of "4 ou 5". Never one that a unit,
#: minutes or a word for the half of the day make an hour ("a sala 15h", "mesa para 8 da noite"), and
#: never one that "às" announces: "às 15 30 pessoas" may be half past three.
_HOW_MANY = (r"\d{1,3}(?![\d%]|[/.,:]\d| ?(?:h(?:oras?|ours?|rs?|s)?\b|h\d|:|[ap]m\b|o['’]?clock)"
             rf"| {_PART_OF}| de la (?:ma[ñn]ana|tarde|noche|madrugada)"
             rf"| [ey] (?:{'|'.join([*_FRACTIONS, *_NUMBERS])}|\d\d)\b)")
_HOW_MANY_OR = rf"{_HOW_MANY}(?: ?(?:ou|or|o|a|to|e|y|and|-|–) {_HOW_MANY})?"
_COUNT_OF_RE = re.compile(
    rf"(?P<place>\b{_PLACE} (?:n[ºo°]\.? ?|n[úu]mero |number )?(?:(?:(?<=mesa )(?:para|pra)|p/|for|of|de) )?){_HOW_MANY_OR}"
    r"(?! (?:e|y|and) (?:às|as|a las?|at) )"
    rf"|(?P<before>\b(?:para|pra|for|of|de|com|con|with|somos|seremos|s[ãa]o|we are) ){_HOW_MANY_OR}(?= {_PEOPLE})"
    r"|(?<![\w:/.,])(?<!às )(?<!ás )(?<!as )(?<!à )(?<!at )(?<!\d )(?<!\dh )(?<! h )(?<!hs )(?<!ras )(?<! [ey] )(?<!and )"
    rf"{_HOW_MANY_OR}(?= {_PEOPLE})")
#: "para 4 às 21h", with no table and nobody: four people, or the first end of a range.
_FOR_SOME_RE = re.compile(
    rf"(?P<before>\b(?:para|pra) )(?P<many>{_HOW_MANY})(?= (?:às|ás|as|a las?) (?P<hour>\d{{1,2}})(?!\d))")


#: A length just before the hour: "uma aula de 1h às 15", "por 2 horas às 9". After "de" it can be the
#: first end of a range ("de 1h às 3").
_LENGTH_BEFORE_RE = re.compile(
    rf"(?P<before>\b(?:(?P<span>{_SPAN}|for)|de|com|con|with) )(?P<many>\d{{1,2}})"
    r"(?: ?h(?:oras?|ours?|rs?|s)?(?: ?[0-5]\d(?: ?min(?:utos?|utes)?)?)?|[:h][0-5]\d ?(?:h(?:oras?|rs?|s)?|min))"
    rf"(?: (?:e|y|and) {_FRACTION})?(?= (?:às|ás|as|a las?|at) (?P<hour>\d{{1,2}})(?!\d))")


def _length_before(m: "re.Match[str]") -> str:
    """The length as a count, unless it can be an end of a range."""
    if not m["span"] and 0 < int(m["hour"]) - int(m["many"]) <= 8 or int(m["many"]) > 12:
        return m[0]
    return m["before"] + _COUNT


def _for_some(m: "re.Match[str]") -> str:
    """The number of "para 4 às 21h" as a count: nobody books 17 hours. Where the two are near ("para 4
    às 6") it can be the end of a range too, and it is left in a form that no hour has."""
    if 0 < int(m["hour"]) - int(m["many"]) <= 8:
        return f"às {m['many']}:0x"
    return m["before"] + _COUNT


def _hour_said(words: str) -> int:
    """"vinte e duas" as 22, "8" as 8."""
    return int(words) if words.isdigit() else _HOURS[words]


def _minutes_said(words: str) -> int:
    """"vinte e cinco" as 25, "cuarto" as 15, "10" as 10."""
    said = {**_NUMBERS, **_FRACTIONS, **_NOON_AND_A_HALF}
    return int(words) if words.isdigit() else sum(said.get(word, 0) for word in words.split(" "))


def _from_the_hour(m: "re.Match[str]") -> str:
    """"quinze pras 4" as "às 3:45". Where the first number can count something ("marca 15 pras 4",
    "reserva dez pras 4", "às 20 pra 2"), where "um quarto" can be a room, and where the word after
    it can be of either hour ("quarter to 12pm"), it is left in a form that no hour has. An hour in
    words is somebody telling the time: "às 15 para as oito" is 7:45."""
    words, side, hour = m["minutes"], m["side"], _hour_said(m["hour"])
    spelt = not m["hour"].isdigit()
    minutes, digits, beside = _minutes_said(words), words.isdigit(), m["beside"] or ""
    singular, room = side in ("pra", "para"), words.endswith(("quarto", "un cuarto"))
    announced = m["at"] or m["left"]
    if hour > 24 or (room and singular):
        return m[0]
    if digits and ((side == "to" and not spelt) or minutes not in (5, 10, 15, 20, 25)):
        a_range = 0 < hour - int(words) <= 8 and not m["at"]      # "10 to 12", and never "at 15 to 5am"
        told = announced if spelt else side == "to" and minutes in (5, 10, 15, 20, 25) and not a_range
        return f"às {hour}:0x" if told else m[0]
    ordered = _VERB_BEFORE_RE.search(m.string[max(0, m.start() - 20):m.start()])
    counts = (digits and side != "past" and not m["left"] and (not spelt or (ordered and not announced))) or (
        singular and not announced and not (spelt and hour == 1)) or (
        not announced and side != "past" and words != "quarter" and ordered)
    if counts or room or (hour == 12 and beside in ("am", "pm")) or (hour == 13 and beside):
        return f"às {hour}:0x"
    at = hour * 60 + (minutes if side == "past" else -minutes)
    return f"{'at' if m['at'] == 'at' else 'às'} {at // 60 % 24 or 12 * (hour == 1)}:{at % 60:02d}"


def _noon(m: "re.Match[str]") -> str:
    """"meio-dia e meia" as "12:30 da tarde", and "quinze para a meia-noite" as "às 23:45"."""
    before, after, at = m["minutes"], m["after"] or m["digits"], 12 * 60 if m["noon"] else 0
    lead = f"{m['article']} " if m["article"] else ""
    if before:
        ordered = _VERB_BEFORE_RE.search(m.string[max(0, m.start() - 20):m.start()])
        if after or before.endswith("quarto") or not m["at"] and m["side"] != "past" and (
                before.isdigit() or (ordered and before != "quarter")):
            return "às 12:0x"
        at += _minutes_said(before) * (1 if m["side"] == "past" else -1)
    elif after:
        at += _minutes_said(after)
    if before or m["article"] in ("ao", "a", "a la", "al", "at"):
        lead = "at " if "at" in (m["at"], m["article"]) else "às "
    hour, minute = divmod(at % (24 * 60), 60)
    return f"{lead}{hour}:{minute:02d}" + {11: " da manhã", 12: " da tarde"}.get(hour, "")


def _in_digits(m: "re.Match[str]") -> str:
    """"às oito" as "às 8". "as duas aulas" counts them, and stays as it is."""
    lead, words = m["lead"] or m["las"] or m["en_lead"], m["pt"] or m["es"] or m["en"]
    if lead not in ("às", "ás", "à", "pras") and _COUNTED_RE.match(m.string, m.end()):
        return m[0]
    return f"{lead} {_HOURS[words]}"


#: A day by its number, which an hour in words may follow: "20/11 cinco da tarde", "nov 20 five pm".
_ENDS_IN_A_DAY_RE = re.compile(rf"(?<!\w){_NAMED_DAY} $")


def _after_a_number(m: "re.Match[str]") -> bool:
    """Does the hour in words come after a number that is not a day? "15 thirty" is one hour."""
    return bool(m["after"]) and not _ENDS_IN_A_DAY_RE.search(m.string[max(0, m.start() - 30):m.end("after")])


def _before_a_part(m: "re.Match[str]") -> str:
    """"oito da noite" as "8 da noite"."""
    return m[0] if _after_a_number(m) else f"{m['after'] or ''}{_HOURS[m['hour']]}"


def _with_its_minutes(m: "re.Match[str]") -> str:
    """"oito e quinze" as "8:15", and not the number "vinte e cinco"."""
    if _after_a_number(m):
        return m[0]
    before = m["after"] or ""
    hour, minutes = _hour_said(m["hour"] or m["digits"] or m["en"]), _minutes_said(m["minutes"] or m["bare"])
    if hour > 23 or (hour == 20 and minutes < 10):
        return m[0]
    if m["joint"] == "menos" and hour > 12:      # "trece menos diez de la noche"
        return f"{before}às {hour}:0x"
    if m["joint"] == "menos":
        hour, minutes = (hour - 1) % 24 or 12 * (hour == 1), 60 - minutes
    return f"{before}{hour}:{minutes:02d}"


def _end_or_count(m: "re.Match[str]") -> str:
    """The first number of "oito às 10". One or two are people, and so is what no range begins with."""
    hour = _HOURS[m["hour"]]
    if hour < 3 or not 0 < int(m["end"]) - hour <= 8:
        return m[0]
    return f"{m['before']}às {hour}:0x" if m["ordered"] else f"{m['before']}{hour}"


def _word_in_digits(word: "re.Match[str]") -> str:
    return str(_HOURS[word[0]])


def _spelt_in_digits(text: str) -> str:
    """The hours the message writes in words, in digits, where what stands beside them makes them
    hours. Any other number in words stays as it is."""
    text = _SPELT_WITH_MINUTES_RE.sub(_with_its_minutes, text)
    text = _SPELT_AFTER_AT_RE.sub(_in_digits, text)
    text = _SPELT_BEFORE_A_PART_RE.sub(_before_a_part, text)
    text = _SPELT_FIRST_END_RE.sub(lambda m: f"{m['lead']}{_HOURS[m['hour']]}", text)
    text = _SPELT_OTHERS_RE.sub(lambda m: re.sub(_IN_WORDS, _word_in_digits, m[0]), text)
    text = _BARE_WORD_RE.sub(lambda m: f"{m['lead']}{_HOURS[m['hour']]}", text)
    text = _OPENS_IN_THE_RE.sub(lambda m: f"{m['lead']}at {m['hour']}", text)
    return _SPELT_BEFORE_AT_RE.sub(_end_or_count, text)


def _with_a_colon(m: "re.Match[str]") -> str:
    """"15.30" as "15:30". Where what follows the dot cannot be its minutes ("às 9,10,11", "às 15.5",
    "às 10,15 pessoas"), it is left in a form that no hour has, and nobody reads it as one."""
    if not (m["at"] or m["after"]):
        return m[0]
    whole = len(m["minute"]) == 2 and not m["more"] and not m["other"]
    return f"{m['at'] or ''}{m['hour']}:{m['minute'] if whole else m['minute'][0] + 'x'}"


#: "pras15", "às15h", "alas15h": what announces an hour, with no space before it.
_GLUED_RE = re.compile(r"(?<!\w)(?:(?P<las>alas|a las|para las|las)|(?P<at>às|ás|as|à|pras|das|pra|para|at))(?=\d)")


def _in_one_writing(text: str) -> str:
    """The message in lower case, with one space for a run of blanks, and with its hours in one
    writing: the dots and commas that belong to one would end its clause in the middle of it, "quinze
    pras 4" names an hour that is not the one asked for, and "mesa para 4 às 21h" is no range."""
    text = _TITLE_RE.sub(r"\1", _DOTTED_HALF_RE.sub(r"\1m", " ".join(text.split())).lower())
    text = _GLUED_RE.sub(lambda m: f"{'a las' if m['las'] == 'alas' else m[0]} ", text)
    text = re.sub(r"(?<!\w)meiodia(?!\w)", "meio-dia", re.sub(r"(?<!\w)meianoite(?!\w)", "meia-noite", text))
    text = _COUNT_OF_RE.sub(lambda m: (m["place"] or m["before"] or "") + _COUNT, text)
    text = _HALF_AN_HOUR_RE.sub(lambda m: f"às {_hour_said(m['hour'])}:0x", _NOON_RE.sub(_noon, text))
    text = _FROM_THE_HOUR_RE.sub(_from_the_hour, _DOTTED_MINUTES_RE.sub(_with_a_colon, text))
    text = _FOR_SOME_RE.sub(_for_some, _LENGTH_BEFORE_RE.sub(_length_before, _spelt_in_digits(text)))
    return _LISTED_RE.sub(r"\1 ou ", _TAKEN_BACK_MIDWAY_RE.sub(r"\1, ", text))


def _is_the_hour_instead(clause: str) -> bool:
    """"só às 16", and nothing more: what follows a refused hour to say the one that is asked for."""
    opens = _INSTEAD_RE.match(clause)
    hour = _HOUR_RE.match(clause, opens.end()) if opens else None
    return hour is not None and _AND_NO_MORE_RE.match(clause, hour.end()) is not None


def _said_instead(rest: str, after_an_hour: bool, after_a_value: bool = True) -> Optional[str]:
    """``rest``, what follows the words that take a value back, where it opens with the value that
    takes its place. A number alone is an hour only there, and only after an hour. When this message
    says no value before it (``after_a_value``), what is taken back is in an earlier one, and only an
    hour is read: "corrigindo: 16h"."""
    if after_a_value and _DATE_OPENS_RE.match(rest):
        return rest
    bare = _BARE_NUMBER_RE.match(rest) if after_an_hour else None
    if bare:
        return f"às {rest.lstrip()}" if int(bare["number"]) < 24 else _UNREADABLE
    opens = 1 if rest.startswith(" ") else 0
    hour = _HOUR_RE.match(rest, opens)
    if hour is not None and _time_of(hour, rest) != []:
        return rest
    other = after_an_hour and (_NOT_A_POINT_RE.match(rest, opens) or _RANGE_RE.match(rest, opens)
                               or _MOVES_IT_RE.match(rest))
    return _UNREADABLE if other else None      # "às 15, melhor depois das 16"


@dataclass
class _Clauses:
    """The message by what each of its hours is for."""

    #: The clauses that REQUEST a value, each with whether it takes back what the ones before it asked for.
    asks: "list[tuple[str, bool]]"
    #: The hours the person cannot or will not have.
    denied: "set[_Time]"
    #: The hours they give as a limit, each with its side of it: ``after``, ``from``, ``before`` or ``until``.
    limits: "list[tuple[str, _Time]]"
    #: The half of the day said in a clause of its own: "marca às 4, de tarde".
    parts: "set[str]"


def _clauses_of(text: str) -> "Iterable[str]":
    """The clauses of a message. One that says why an hour will not do and then asks ("às 15h tenho médico
    marca outro horário") is two."""
    for clause in _CLAUSE_SPLIT_RE.split(_in_one_writing(text)):
        busy, digit = _BUSY_RE.search(clause), re.search(r"\d", clause)
        cut = None
        if digit and (busy or _REFUSAL_RE.search(clause) or _ELSEWHERE_RE.search(clause)):
            cut = _THEN_ASKS_RE.search(clause, digit.end())
        if busy and digit and digit.start() < busy.start() and not cut and (
                _SCHEDULE_VERB_RE.search(clause, 0, digit.start()) or _REQUEST_RE.search(clause, 0, digit.start())):
            cut = busy      # "marca às 16h que vou buscar minha filha às 15h"
        yield from (clause,) if cut is None else (clause[:cut.start()], clause[cut.start():])


def _limit_of(m: "re.Match[str]", clause: str, named: bool) -> "Optional[list[_Time]]":
    """:func:`_time_of`, for an hour that a limit is said with: "after 3" and "depois das 14" need no unit
    there, unless what stands between can make a day of the number ("depois do dia 14")."""
    found = _time_of(m, clause)
    if found != [] or m["minute"] or m["part"] or (m["unit"] or "").strip():
        return found
    hour = int(m["hour"])
    if m["half"]:
        return [_Said((_HOUR_BESIDE[m["half"]].get(hour, hour), 0))]
    a_count = _COUNTED_RE.match(clause, m.end()) or _OF_A_MONTH_RE.match(clause, m.end())
    return [] if a_count or hour > 23 or (named and not m["of"]) else [(hour, 0)]


def _roles(clause: str) -> "tuple[str, list[tuple[str, _Time]], bool]":
    """The clause without the hours that are a limit or the one to avoid, those hours with their role, and
    whether one of them cannot be read for certain. "marca depois da reunião das 15h" asks for no hour,
    and "marca às 16h, antes da aula das 17h" asks for 16:00. "depois da aula às 15h" can be either."""
    roles: "list[tuple[str, _Time]]" = []
    kept: "list[str]" = []
    last, unread = 0, False
    for m in _ROLE_RE.finditer(clause):
        hour = _HOUR_RE.match(clause, m.end())
        if hour is None or m.start() < last:
            continue
        role = next(k for k in _ROLES if m[k])
        named = any(word not in _NO_EVENT for word in m["event"].split())
        found = _limit_of(hour, clause, named)
        if found == []:
            continue
        if found is None or (named and hour["at"]):
            unread = True
        else:
            roles.append((role, found[0]))
        kept.append(clause[last:m.start()])
        last = hour.end()
        if _A_NUMBER_NEXT_RE.match(clause, last) or (role == "from" and _A_SECOND_END_RE.match(clause, last)):
            # "antes das 22 05pm", "from 7 in the evening to 8 in the evening"
            unread, last = True, len(clause)
    rest = "".join((*kept, clause[last:]))
    for hour in _HOUR_RE.finditer(rest):      # "das 15h em diante", "3pm or later"
        side = _OPEN_ENDED_RE.match(rest, hour.end())
        found = _limit_of(hour, rest, False) if side else None
        if side and found:
            roles.append(("from" if side["from"] else "until", found[0]))
            return rest[:hour.start()] + rest[side.end():], roles, unread
    return rest, roles, unread


def _read_clauses(text: str) -> _Clauses:
    """Every clause by what its hours are for. The ones that REQUEST a value are a booking ask, not refused,
    and a point; "às 15, aliás 16" asks for 16:00."""
    out = _Clauses([], set(), [], set())
    found = out.asks
    refused_before = taken_back = hour_before = False
    for clause in _clauses_of(text):
        busy = _BUSY_RE.search(clause) is not None
        refused = busy or _REFUSAL_RE.search(clause) is not None
        if _ONLY_TAKES_BACK_RE.match(clause):
            taken_back, refused_before = True, refused_before or refused
            continue
        clause, moved = (clause, False) if refused else _moved_to(clause)
        clause = _AWAY_FROM_RE.sub(lambda m: m[0] if m["at"] else f" {_COUNT}", clause)
        a_range = _RANGE_RE.search(clause) or _FROM_TO_RE.search(clause)
        whole = clause
        if not refused and not re.search(r"\d", clause) and not _ELSEWHERE_RE.search(clause):
            part = re.fullmatch(rf" ?{_PART} ?", clause) or _PART_OF_THE_ASK_RE.search(clause)
            if part:
                out.parts.add(part[0].strip().split(" ")[-1])
        if not a_range:
            clause, roles, unread = _roles(clause)
            out.denied.update(*(meant_times(time) for role, time in roles if role == "but"))
            limits = [(_OTHER_SIDE[role] if refused else role, time) for role, time in roles if role != "but"]
            opens = _SCHEDULE_VERB_RE.search(whole) or _OPENS_WITH_A_LIMIT_RE.match(whole)
            if (refused or opens) and not _OR_RE.search(whole):
                out.limits += limits
            if unread and (refused or opens):
                found.append((_UNREADABLE, False))
        led = None if refused else _TAKEN_BACK_RE.match(clause)
        instead = None
        if not refused and (led or (taken_back and (hour_before or found))):
            instead = _said_instead(clause[led.end():] if led else clause, hour_before, bool(hour_before or found))
        picked = None if refused else _picked(clause)
        asks = bool(instead) or (not _ABOUT_RE.search(clause) and bool(
            picked or moved or _is_scheduled(clause) or _is_led(clause) or _is_requested(clause)
            or (refused_before and _is_the_hour_instead(clause))))
        corrects = bool(led or taken_back)
        times = _clause_times(clause, denied=refused)
        has_hour = times != []
        if refused and not busy and (len(set(times or ())) > 1 or _DENIED_AND_SAID_RE.search(clause)) and not _DENIES_ALL_RE.match(clause):
            found.append((_UNREADABLE, bool(corrects)))
        elif refused and not a_range:
            out.denied.update(*map(meant_times, times or ()))
        no = _NO_AND_A_NUMBER_RE.match(clause)
        if no and hour_before and _BARE_NUMBER_RE.match(clause, no.end()):
            found.append((_UNREADABLE, True))
        refused_before = refused or (refused_before and not asks)
        taken_back = refused and has_hour
        hour_before = hour_before or ((asks or refused) and has_hour)
        if refused or not asks:
            continue
        if a_range or any(rx.search(clause) for rx in (_NOT_A_POINT_RE, _DAYS_RE, _COUNT_RE)):
            if instead and corrects:      # "às 15, aliás 16 ou 17": 15 is no longer asked for
                found.append((_UNREADABLE, True))
            continue
        found.append((instead or picked or clause, corrects))
    if not found and not out.denied and not out.limits:
        out.asks += _a_booking_alone(text)
    if _ASKS_THE_TIME_RE.search(_in_one_writing(text)):
        out.asks.clear()
    return out


def _first_hour(clause: str) -> "Optional[re.Match[str]]":
    return next((m for m in _HOUR_RE.finditer(clause) if _time_of(m, clause) != []), None)


def _is_scheduled(clause: str) -> bool:
    """Does a scheduling verb ask for the hour of the clause? Not where the hour is of what happens between
    the two: "marca quando acabar a aula às 15h", "marca a aula que começa às 15h"."""
    verb = _SCHEDULE_VERB_RE.search(clause)
    if verb is None:
        return False
    hour = _first_hour(clause)
    if hour is None:
        return True
    between = clause[verb.end() if verb.end() <= hour.start() else 0:hour.start()][-200:]
    return not (_ELSEWHERE_RE.search(between) or _ANOTHER_RE.search(between) or _OTHER_VERB_RE.search(between))


def _is_requested(clause: str) -> bool:
    """Is the hour of the clause what a wish, a question or an order is about: "quero uma aula às 16h", "tem
    horário às 16h?", "can I come at 4pm", "me avisa às 16h"? "quero buscar o bolo às 16h" is not."""
    hour = _first_hour(clause)
    if hour is None:
        return False
    asks = None
    for m in _REQUEST_RE.finditer(clause, max(0, hour.start() - 100)):
        if m.start() >= hour.start():
            break
        asks = m
    if asks is None or (asks["send"] and hour["of"]):      # "me lembra da reunião das 15h"
        return False
    between = clause[asks.end():hour.start()]
    if hour["of"] and (_MOVES_RE.search(between) or asks[0].startswith("confirm")):      # "quero mudar a aula das 15h"
        return False
    return _OF_A_BOOKING_RE.fullmatch(between) is not None and not (
        _ELSEWHERE_RE.search(clause[:asks.start()] + between) or _ANOTHER_RE.search(clause, 0, hour.start()))


def _moved_to(clause: str) -> "tuple[str, bool]":
    """A clause that moves a booking, without the hour it leaves, and whether it says where it goes: "muda das
    15h para as 16h" asks for 16:00, and "remarca a das 15h" for no hour."""
    verb = _MOVES_RE.search(clause)
    if verb is None:
        return clause, False
    hours = list(_HOUR_RE.finditer(clause, verb.end()))
    to = [m for m in hours if (m["at"] or "").startswith("p") or _TOWARDS_RE.search(clause[max(0, m.start() - 10):m.start()])]
    if not to:
        to = [m for m in hours if (verb["again"] or verb["cambia"]) and m["at"] and not m["of"]]
    if not to or _COUNTED_RE.match(clause, to[-1].end()) and to[-1]["at"] == "as":
        return clause, False
    kept, last = [], 0
    for m in hours:
        if m not in to:
            kept.append(clause[last:m.start()])
            last = m.end()
    return "".join((*kept, clause[last:])), True


def _picked(clause: str) -> Optional[str]:
    """The hour of a clause that picks one of those offered, as an hour asked for: "a das 16", "fico com o das
    16h", "the 4pm one"."""
    pick = _PICKS_RE.match(clause)
    hour = _HOUR_RE.match(clause, pick.end()) if pick else None
    if pick is None or hour is None or not _PICKED_RE.match(clause, hour.end()):
        return None
    return f"às {clause[pick.end():hour.end()]}"


def _a_booking_alone(text: str) -> "list[tuple[str, bool]]":
    """The clause of a message that asks for nothing else and names a booking and its hour: "corte de cabelo
    sexta às 16h"."""
    alone = [clause for clause in _clauses_of(text) if _first_hour(clause)]
    hour = _first_hour(alone[0]) if len(alone) == 1 and _A_BOOKING_RE.match(alone[0]) else None
    if hour is None or not hour["at"] or not _OF_A_BOOKING_RE.fullmatch(alone[0], 0, hour.start()) or any(rx.search(alone[0]) for rx in (
            _NOT_A_POINT_RE, _RANGE_RE, _FROM_TO_RE, _DAYS_RE, _COUNT_RE, _ELSEWHERE_RE, _ROLE_RE)):
        return []
    return [(alone[0], False)]


def _is_led(clause: str) -> bool:
    """Does the clause open with the hour somebody asks for, and not with the one of something else ("às 15h
    começa a aula", "at 3 I leave work")?"""
    led = _LED_RE.match(clause)
    if led is None:
        return False
    hour = _first_hour(clause)
    if hour is None:      # it opens with a day
        return not _ELSEWHERE_RE.search(clause, led.end())
    return not _ELSEWHERE_RE.search(clause, hour.end()) and _AFTER_THE_HOUR_RE.match(clause, hour.end()) is not None


# ── the plain message ────────────────────────────────────────────────────────────────────────
#: A number in words that can be an hour. "uma", "um" and "one" are articles more often, and "once" and "dos" are
#: words of two languages; "mesa para quatro" counts people.
_A_NUMBER_IN_WORDS_RE = re.compile(
    rf"(?<![\w-])(?<!para )(?<!pra )(?<!for )(?!(?:uma|una|one|once|dos)\b){_IN_WORDS}(?!(?: [ey] {_IN_WORDS})?{_COUNTED})")
_NAMED_DAYS_RE = re.compile(
    rf"\bd[ií]as \d{{1,2}}(?: ?(?:e|y|a|ou|o|,|-) ?\d{{1,2}})*|\d{{1,2}} (?:de|do|del) \d{{1,2}}(?!\d)|\d{{1,2}}(?:st|nd|rd|th)(?: of {_MONTH})?|{_DAY_IN_WORDS}|{_NAMED_DAY}")


def _says_one_hour(clauses: "list[str]") -> bool:
    """Is there exactly one hour in these clauses, however often it is said, and no other number that can be one?"""
    times: "list[_Time]" = []
    for clause in clauses:
        clause = _picked(clause) or clause
        for m in _HOUR_RE.finditer(clause):
            found = _time_of(m, clause, denied=True)
            if found is None:
                return False
            times += found
        rest = _HOUR_RE.sub(lambda m: ";" if m["minute"] or (m["unit"] or "").strip() or _time_of(m, clause) != [] else m[0], clause)
        rest = _NAMED_DAYS_RE.sub(";", rest)
        if _numbers_that_can_be_hours(rest) or _A_NUMBER_IN_WORDS_RE.search(rest):
            return False
    return bool(times) and bool(frozenset.intersection(*map(meant_times, times)))


#: A word that leaves the hour of the message in doubt, wherever it stands: it denies, it says another one, it
#: gives a limit or something near, or what it speaks of is over. What it does there is not worked out. The call
#: is asked about, which costs one message.
_DOUBT_RE = re.compile(
    r"\b(?:n[ãa]o|ñ|nn?|naum|num|nem|nunca|jamais|nada|nenhum\w*|sem|sin|ni|tampoco|not|never|none|nor|neither|without|cannot|\w+n['’]t|dont|cant|wont|"
    r"no(?! (?:(?:meu|seu|nosso|pr[óo]ximo|mesmo|primeiro) )?(?:dia\b|s[áa]bado|domingo|feriado|hor[áa]rio|nome|sal[ãa]o|consult[óo]rio|est[úu]dio|site|app|apto|apartamento|"
    r"per[íi]odo|centro|comput\w+|zap|whats\w*|\d{1,2}/\d))|"
    r"n?outr[oa]s?|otr[oa]s?|another|other|different\w*|diferente\w*|"
    r"antes|depois(?! de amanh)|ap[óo]s|at[ée]|a partir|partir|desde|entre|menos|exceto|excepto|except|salvo|tirando|fora|al[ée]m|em vez|ao inv[ée]s|no lugar|en vez|en lugar|"
    r"no m[áa]ximo|no m[íi]nimo|como m[áa]ximo|no mais tardar|em diante|en adelante|(?:pra|para) (?:frente|cima|tr[áa]s|l[áa])|l[áa] (?:pel[ao]s|pr?as|para)|limite|"
    r"mais (?:tarde|cedo|ou menos|perto|longe|pr[óo]xim\w+|p|pr[aoe]s?|para)|quando|cuando|when|m[áa]s (?:tarde|temprano|o menos|cerca)|perto|cerca|longe|lejos|pr[óo]xim[oa]s? (?:das|de las|às)|volta das|umas|unas|por a[íi]|quase|casi|tipo|"
    r"assim que|passa(?:r|ndo|do|das?|dos)? d[aeo]s?|pasad[ao]s|evit\w*|avoid|alrededor|sobre (?:las|\d)|después|despu[ée]s|hasta|"
    r"after|before|until|till|by|since|around|(?<!how )(?<!what )about|between|near|later|latest|earlier|earliest|past|but|instead|rather than|at most|at least|onwards?|or so|"
    r"era|eram|foi|foram|tava|estava|tinha|was|were|had|fue|estaba|ontem|ayer|yesterday|agora|ahora|now|j[áa] (?:s[ãa]o|[ée]|era|tem|foi)|"
    r"(?:pra|para|to) (?:eu|que|make sure)|com (?:fim|t[ée]rmino|in[ií]cio|atraso|anteced\w+)|de (?:anteced\w+|folga)|colad[oa]|grudad[oa]|passad[oa]|igual|brinca\w*|mentira|pensando bem|sei l[áa]|"
    r"ou|or|talvez|tal vez|quizá\w*|maybe|perhaps|"
    r"desmarc\w*|cancel\w*|desist\w*|esque[cç]\w*|olvid\w*|forg[eo]t|perd[iey]\w*|errei|"
    r"ocupad[oa]s?|indispon\w+|imposs[íi]vel|imposible|impossible|unavailable|busy|lotad[oa]s?|chei[oa]s?|llen[oa]s?|full|complicad[oa]|dif[íi]cil|ruim|p[ée]ssim[oa]|odei?o|detesto|hate|puxado|apertado|"
    r"infelizmente|unfortunately|demais|demasiado|too|muito (?:cedo|tarde)|muy (?:temprano|tarde)|compromiss?o|conflito|plant[ãa]o|viaj\w+|viagem|viaje|tr[âa]nsito|tr[áa]fico|traffic|driving|working|trabalh\w+|trabaj\w+|"
    r"(?:em|na|no|en|en la|en el|in|in a|in an|at|at the|at my) (?:reuni\w+|aula|clase|class|consulta|atendimento|servi[çc]o|trabalho|trabajo|work|school|escola|faculdade|m[ée]dico|dentista|doctor|dentist|meeting|call|prova))\b"
    r"|[<>≥≤~≈]|\+(?! ?55)|\?\?")
#: A message that opens with "não," or "aliás" takes back what was said before it, and not its own hour: "não, 16h".
_OPENS_WITH_NO_RE = re.compile(rf"^[ ,.!]*(?:(?:(?:n[ãa]o|no|nope|nah)[,.;:!]+|(?!prefi|make|i(?:['’]d)? prefer){_TAKE_BACK}[,.;:!]*) ?)+(?=.*\d)")
#: What a person says of themselves beside the ask, with an "é" or a "tem" that is not of the hour.
_ABOUT_THEM_RE = re.compile(
    r" ?(?:e |y |and )?(?:(?:(?:o|a|el|la|the|meu|minha|mi|my) ){0,2}(?:nome|nombre|name|cep|c[óo]digo|code|telefone|tel[ée]fono|phone|n[úu]mero|number|e-?mail|cpf|endere[çc]o) (?:é|es|is)\b.*"
    r"|.*\b(?:tem|tenho|tiene|tengo|is|am) (?:\d{1,2}|#) ?(?:anos|años|anios|years?)\b.*|(?:n[óo]s )?(?:somos|seremos|we are|we['’]re) (?:#|\d{1,2}).*)")
#: What may follow the hour in its clause. Any other word can say whose hour it is: "às 15h em reunião".
_KINDLY = (r"(?:por favor|por gentileza|se (?:der|puder|poss[íi]vel|rolar|tiver)|pfv?r?|pls|please|obrigad[oa]|valeu|gracias|thanks|thank you|em ponto|sharp|ent[ãa]o|entonces|then|mesmo|msm|certo|certinho|one|slot|acho|creo|i think|isso|eso|that|pensei (?:melhor|bem)|mudei de ideia|de dura\w+|"
           r"sim|s[íi]|yes|ok|okay|combinado|fechado|fechou|confirmado|marcado|beleza|blz|ainda tem|voc[êe]s? tem|vcs? tem|ainda|tamb[ée]m|tambi[ée]n|also|hj|horas|hours|kkk*|rs|"
           r"(?:pode(?:m)?|puede|d[áa]|serve|rola|cabe|funciona|consegue|works?|is|t[áa]|está|est[áa]|é|es|fica|seria|sounds|would (?:be|work)|me (?:sirve|va|viene|queda)) ?"
           r"(?:ser|marcar|bem|bien|bom|bueno|bo[am]|[óo]tim[oa]|perfeit[oa]|perfect[oa]?|melhor|mejor|livre|libre|free|fine|good|great|ok|certo|de boa|tranquil[oa]|marcado)?|"
           r"(?:[óo]tim[oa]|bom(?! dia)|melhor|perfeit[oa]|perfect[oa]?|great|fine|good(?! (?:morn|after|even)))|(?:tenho|tengo|i['’]?m|i have|estou|estoy) (?:livre|libre|free|time|tempo)|"
           r"eu (?:quero|posso|consigo|prefiro|queria|topo|fico com esse)|eu|me|(?:for|para|pra) (?:me|mim|m[íi]|you|ti|usted(?:es)?|voc[êe]s?|vcs?)|"
           r"(?:chamad[oa]|llamad[oa]|called|named|com o nome|em nome de|a nombre de|in the name of) \w+)\b")
#: …and a thumb up, or thanks, in a sign.
_KIND_WORD_RE = re.compile(rf"(?:[ !:)\]\-\U0001F44D\U0001F44C\U0001F64F\U0001F642\U0001F60A\u2705\U0001F3FB-\U0001F3FF]|{_PLACE} {_COUNT}|(?:(?:e |and |y )?(?:somos|seremos|we are|para|pra|for|por|durante|during|dura) )?{_COUNT}(?: {_PEOPLE})?"
                                    rf"|(?:{_KINDLY}|{_OPENERS}|{_DAY_IN_WORDS}|{_NAMED_DAY}|{_PART}|\d{{1,2}}(?:st|nd|rd|th)(?: of {_MONTH})?)(?!\w))")
_WITH_SOMEBODY_RE = re.compile(r" ?(?:com|con|with) (?:(?:o|a|el|la|the|my|meu|minha|mi|dra?|sra?|do[uc]tora?|prof\w*) ){1,2}[^\W\d]+(?!\w)")
#: Where a verb before the hour already asked for it, who and what the booking is for can follow.
_FOR_WHOM_RE = re.compile(r" ?(?:(?:é|es|it['’]s|is) )?(?:para|pra|pro|for) (?:(?:o|a|os|as|el|la|the|my|meu|minha|mi|noss[oa]) ){0,2}[^\W\d]+(?!\w)")
_A_BOOKING_WORD_RE = re.compile(_A_BOOKING_WORD)
_ORDERED_RE = re.compile(r"\b(?:me |nos )?(?:avis|lembr|mand|envi|remind|send|notif|text|recu[ée]rd|chama)\w*")
_WHAT_TO_SAY_RE = re.compile(r" (?:(?:pra|para|que|de|to|about|the|o|a) .*)?")
#: "a das 15h", "marca a aula de inglês das 15h", and not "marca a reposição da aula das 15h".
_WHOSE_HOUR_RE = re.compile(
    rf"(?:^(?: ?(?:{_IT_IS}|{_OPENERS}))*|\b(?:marc|agend|reserv|encaix|confirm)\w*|\b(?:quero|prefiro|quiero|prefiero|pode ser|puede ser|fico com|escolho|vou querer|me quedo con))(?: (?:me|pra mim|para mim|n[ao]|pr[ao]|para|{_OPENERS}|{_NAMED_DAY}))*"
    rf"(?: ?(?:a|o|el|la|as|los|n[ao]|pr[ao]))?(?: ?{_A_BOOKED}(?: de [^\W\d]+)?)? ?$")
#: Whose clause it is: "ele pode às 15h".
_SOMEBODY_ELSE_RE = re.compile(r" ?(?:ele|ela|eles|elas|él|ella|ellos|he|she|they)\b")


#: "esta tarde", "hay lugar", "is there": no "está" and no "is" that says what happens at an hour.
_NOT_A_COPULA_RE = re.compile(rf"^(?: ?{_OPENERS})* ?{_IT_IS}|{_PART_ALONE}|\bmelhor (?:(?:para|pra) mim )?é\b|\bhay lugar\b|\b(?:é|es|is) (?:para|pra|for)\b|\b(?:is|are) there\b(?= any| a\b| an\b| room| time)")


def _is_plain(text: str) -> bool:
    """Does the message ask for its hour with nothing in it that denies, limits, corrects or attaches it to something
    else? Only then a call is compared with that hour, and runs or is refused. Any other message is asked about."""
    said = _OPENS_WITH_NO_RE.sub("", _in_one_writing(text))
    clauses = [clause for clause in _clauses_of(said) if not (_ABOUT_THEM_RE.fullmatch(clause) and not _first_hour(clause))]
    if not _says_one_hour(clauses) or any(map(_leaves_a_doubt, clauses)):
        return False
    timed, others = [clause for clause in clauses if _first_hour(clause)], [clause for clause in clauses if not _first_hour(clause)]
    asked = any(map(_first_ask, others))
    fillers = [clause for clause in others if _is_made_of(clause, _KIND_WORD_RE)]
    known = len(fillers) == len(others) if not asked else not any(_ORDERED_RE.search(clause) for clause in others) and all(
        clause in fillers or _asks_for_a_booking(clause) for clause in others)
    return all(_is_plainly_asked(clause, asked, known) for clause in timed)


#: A yes to what was offered. A word that is not here leaves the answer open.
_YES_RE = re.compile(
    r" ?(?:sim|s[íi]|sip|isso|eso|claro|com certeza|certeza|con gusto|perfeit[oa]|perfect[oa]?|fechad[oa]|fechou|combinado|beleza|blz|top|show|maravilha|excelente|[óo]tim[oa]|serve|sirve|aceito|acepto|"
    r"confirm[aoe]d?[oa]?|pode(?: (?:ser|marcar|agendar|confirmar|reservar|fechar|deixar))?|puede ser|quero|quiero|marca|marque|agenda|agende|reserva|reserve|topo|vamos|bora|dale|vale|de acuerdo|por supuesto|"
    r"sounds (?:good|great)|that works|works(?: for (?:me|us))?|sure|yes|yep|yeah|yup|great|deal|book it|do it|go ahead|let['’]s do it|agreed|of course|it|that)(?!\w)")
#: …and a no, with what may stand around it and says nothing else. "não tem problema" is not made of these.
_SAYS_NO_RE = re.compile(
    r"(?<!\w)(?:n[ãa]o|ñ|naum|nope|nah|no|not|nem pensar|nunca|jamais|never|imposs[íi]vel|imposible|impossible|can['’]?t|cannot|won['’]?t|doesn['’]?t|don['’]?t)(?!\w)")
_NO_RE = re.compile(
    rf" ?(?:{_SAYS_NO_RE.pattern}|(?:posso|podemos|d[áa]|consigo|conseguimos|quero|queremos|serve|rola|vou|vai|dar|conseguir|poder|funciona|cabe|puedo|podemos|quiero|queremos|sirve|me|va|voy a|"
    r"can|be able to|work|works|want|make|do|it|that|one|then|good|"
    r"infelizmente|unfortunately|desculp[ae]|sorry|lo siento|perd[óo]n|puxa|poxa|ah|oh|oi|obrigad[oa]|gracias|thanks|thank you|eu|a gente|yo|i|we|esse|essa|este|esta|ese|esa|"
    r"hor[áa]rio|horario|hora|nesse|neste|a ess?a|(?:para|pra) (?:mim|m[íi])|for me|melhor|mejor|better|mesmo|por favor|please)(?!\w)|[ !])")


def _is_made_of(text: str, *words: "re.Pattern[str]") -> bool:
    """Is there nothing in the text but these words? One after the other, and no word is tried in two ways."""
    at = 0
    while at < len(text):
        word = next(filter(None, (rx.match(text, at) for rx in words)), None)
        if word is None or word.end() == at:
            return False
        at = word.end()
    return True


def _leaves_a_doubt(clause: str) -> bool:
    """Is there a word in the clause that leaves the hour of the message in doubt? The words of the hour itself and of
    a day do not ("às 4 menos dez", "depois de amanhã")."""
    rest = _HOUR_RE.sub(lambda m: " ; " if _time_of(m, clause) != [] else m[0], clause)
    return bool(
        _DOUBT_RE.search(_NAMED_DAYS_RE.sub(" ", rest)) or _REFUSAL_RE.search(clause) or _BUSY_RE.search(clause) or _ELSEWHERE_RE.search(_NOT_A_COPULA_RE.sub(";", clause)))


def _first_ask(clause: str) -> "Optional[re.Match[str]]":
    """Where the clause begins to ask for something."""
    found = [_SCHEDULE_VERB_RE.search(clause), _REQUEST_RE.search(clause), _MOVES_RE.search(clause) if _moved_to(clause)[1] else None]
    return min((m for m in found if m), key=lambda m: m.start(), default=None)


#: What has an hour of its own, and is not what a call books: "um táxi pro voo às 15h", "a taxi for the party at 3".
_WITH_ITS_OWN_HOUR = (r"(?:v[ôo]os?|festas?|casamento|jogo|shows?|provas?|viagem|embarque|trem|[ôo]nibus|avi[ãa]o|filme|cinema|teatro|concerto|eventos?|formatura|aeroporto|missa|batizado|anivers[áa]rio|"
                      r"palestra|entrevista|audi[êe]ncia|vuelo|fiesta|boda|partido|examen|viaje|tren|autob[úu]s|avi[óo]n|pel[íi]cula|cine|concierto|aeropuerto|cumplea[ñn]os"
                      r"flight|party|wedding|game|match|exam|trip|train|bus|plane|movie|concert|event|airport|birthday|interview|ceremony)")
_THE = r"(?:(?:o|a|os|as|el|la|los|las|the|my|our|an?|um|uma|una?|meus?|minhas?|noss[oa]s?|mi|seu|sua) ){0,2}"
_FOR_A_THING_RE = re.compile(rf"\b(?:para|pra|pro|pr[ao]s|for|to|before|de|d[ao]s?|del|of|n[ao]s?|en|in|at|ao|à|al) {_THE}{_WITH_ITS_OWN_HOUR}(?!\w)")
#: …and a booking that another thing is for. "uma vaga pra aula às 15h" is one thing, and "um corte pra reunião às 15h" is two.
_FOR_A_BOOKING_RE = re.compile(
    rf"\b(?:para|pra|pro|for|before|d[ao]s?|del|of the|of my) {_THE}(?:aulas?|consultas?|reuni[ãa]o|reuni[óo]n|sess[ãa]o|exame|treino|visita|encontro|liga[çc][ãa]o|dentista|almo[çc]o|jantar|almuerzo|cena|lunch|dinner|clases?|citas?|sesi[óo]n|class|lesson|meeting|appointment|session|visit|call|dentist)(?!\w)")
_ROOM_FOR_IT_RE = re.compile(
    rf"(?: |{_OPENERS}|{_NAMED_DAY}|(?:um|uma?|una?|o|a|os|as|el|la|the|an?|my|me|nos|meu|minha|mi|de|com|hor[áa]rios?|horario|vagas?|encaixe|salas?|quadra|mesas?|lugar|turno|hora|room|table|slot|spot|opening|time|cita|"
    r"marcar|agendar|reservar|encaixar|confirmar|mudar|trocar|cambiar|book|schedule|reserve|make|get|have)(?!\w))")
#: A person, and not a thing, after "for my": "pro meu sobrinho".
_THEIRS_RE = re.compile(
    r"\b(?:para|pra|pro|for) (?:(?:o|a|os|as) )?(?:meus?|minhas?|noss[oa]s?|mis?|my|our|the|el|la) "
    r"(?!(?:sobrin|net|av[óôo]|cliente|paciente|namorad|noiv|ti[oa]|prim[oa]|sogr|cachorr|gat[oa]|pet|chefe|beb[êe]|crian|filh|m[ãa]e|pai|espos|marid|mulher|irm|amig|car|"
    r"hij|madre|padre|herman|abuel|novi[oa]|perr|son|daughter|wife|husband|mom|dad|friend|neph|niece|grand|client|patient|boss|dog|cat|kid|brother|sister|mother|father|partner)\w*)(?P<what>[^\W\d]+)")
#: A whole word of a booking, and not the "ta" of "table".
_A_WHOLE_BOOKING_WORD_RE = re.compile(rf"[ :]|{_A_BOOKING_WORD}(?!\w)")
_A_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_JOINED_RE = re.compile(r" (?:(?:e|y|and|de|d[aeo]s?|del|of|sobre|about) (?:(?:o|a|el|la|the) )?)?(?=[^\W\d_])")


def _is_one_booking(said: str, things: int = 1) -> bool:
    """Is what an ask says before its hour made of the words of a booking and at most one thing that is booked ("reserva um
    táxi")? With another beside it ("um táxi pro voo às 15h") nobody says which of them has the hour."""
    beside = _FOR_A_BOOKING_RE.search(said)
    if _FOR_A_THING_RE.search(said) or (beside and not _is_made_of(said[:beside.start()], _ROOM_FOR_IT_RE)):
        return False
    theirs = _THEIRS_RE.search(said)
    if theirs and not _A_WHOLE_BOOKING_WORD_RE.fullmatch(theirs["what"]):
        return False
    at = found = 0
    while at < len(said):
        known = _WITH_SOMEBODY_RE.match(said, at) or _A_WHOLE_BOOKING_WORD_RE.match(said, at) or _KIND_WORD_RE.match(said, at)
        if known and known.end() > at:
            at = known.end()
            continue
        word = _A_WORD_RE.match(said, at)
        if word is None:      # a sign, or a number
            at += 1
            continue
        if word[0] not in ("e", "y", "and", "sobre", "about"):
            found += 1
        at = word.end()
        while (joined := _JOINED_RE.match(said, at)) and not _A_WHOLE_BOOKING_WORD_RE.match(said, joined.end()):
            at = _A_WORD_RE.match(said, joined.end()).end()  # type: ignore[union-attr]  # it looked ahead to a letter
    return found <= things


#: "vou", "preciso", "can I": the first word of an ask, and of what a person is about to do.
_ABOUT_TO_RE = re.compile(r"(?:vou|vamos|bora|posso|pode|podemos|poderia|podia|consigo|conseguimos|fico|fica|puedo|puedes?|can i|can we|could (?:i|we)|may i|let['’]?s|i['’]ll \w+)$")
_TO_DO_RE = re.compile(r" (?:(?:de|to|me|que) )?(?:\w*[aeiô]r(?:me|se)?\b|go\b|leave\b|run\b|pick\b)")
_GOES_AWAY_RE = re.compile(r"\bembora\b|\b(?:to|gotta) (?:go|run) ?$")
_TO_BOOK_IT_RE = re.compile(r" (?:(?:de|to|me|como) )*(?:(?:re)?(?:marcar|agendar|programar)|reservar|encaixar|fazer|hacer|book|schedule|reserve|get|have)\b")


def _asks_for_a_booking(clause: str) -> bool:
    """Does a clause with no hour ask for a booking, and say nothing else? "vou embora" and "preciso sair" open like an
    ask, and give the hour beside them another owner: "às 15h, vou embora, marca pra mim"."""
    clause = _HOUR_RE.sub(_COUNT, clause)      # a length: "marca uma aula de 1h"
    ask = _first_ask(clause)
    if ask is None or _GOES_AWAY_RE.search(clause):
        return False
    rest = clause[ask.end():]
    does = not _TO_BOOK_IT_RE.match(rest) and (_ABOUT_TO_RE.match(ask[0]) or _TO_DO_RE.match(rest))
    return _is_one_booking(clause[:ask.start()], 0) and _is_one_booking(rest, 0 if does else 1)


def _is_plainly_asked(clause: str, asked: bool, known: bool) -> bool:
    """Is the hour of this clause the object of its ask, or the whole of the clause? ``asked``: another clause asks for
    something, and then an hour with no verb of its own can be what that one is about, or what is in its way. It is
    plain only when nothing else is there (``known``)."""
    hours = [m for m in _HOUR_RE.finditer(clause) if _time_of(m, clause) != []]
    before, after = clause[:hours[0].start()], _HOUR_RE.sub(lambda m: f" {_COUNT}" if m["unit"] or m["minute"] else m[0], clause[hours[-1].end():])
    if _SOMEBODY_ELSE_RE.match(clause) or (_MOVES_RE.search(before) and not _moved_to(clause)[1]):
        return False
    ask = _first_ask(clause)
    ask = ask if ask and ask.start() < hours[0].start() else None if asked else _A_BOOKING_RE.match(before)
    of = hours[0]["of"] or hours[0]["length"] == "de"
    if of and not (len(before) < 80 and _WHOSE_HOUR_RE.search(before)) and not (ask and not hours[0]["of"] and before[ask.end():].strip() == ""):
        return False
    if ask is None:
        whom = None if asked else _WITH_SOMEBODY_RE.match(after)
        return known and _is_made_of(after[whom.end():] if whom else after, _KIND_WORD_RE)
    if not _is_one_booking(before[ask.start() if ask.re is _A_BOOKING_RE else ask.end():]) or (
            _ORDERED_RE.search(before) and _FOR_A_BOOKING_RE.search(before)):      # "me lembra da reunião às 15h"
        return False
    return _is_made_of(before[:ask.start()].replace("¿", " "), _A_BOOKING_WORD_RE) and (
        _is_made_of(after, _WITH_SOMEBODY_RE, _FOR_WHOM_RE, _KIND_WORD_RE, _A_BOOKING_WORD_RE)
        or (_ORDERED_RE.search(before) is not None and _WHAT_TO_SAY_RE.fullmatch(after) is not None))


def _ask_clauses(text: str) -> "list[tuple[str, bool]]":
    """The clauses that request a value (:func:`_read_clauses`)."""
    return _read_clauses(text).asks


def _minutes_of(m: "re.Match[str]", clause: str) -> Optional[int]:
    """The minutes of an hour, below zero for "4 menos 10", or ``None`` when there are some and nobody
    can read them for certain."""
    minute, second, ends = m["minute"], m["second"], m["ends"]
    words = m["number"] or m["fraction"] or m["counted"] or m["less"]
    apart = words or second or ends or (minute and clause[m.start("minute") - 1] == " ")
    if apart and not (m["counted"] or m["fraction"] or m["half"] or m["part"]) and _A_COUNT_RE.match(clause, m.end()):
        return None     # "às 15 30 pessoas", "às 9 e dez pessoas"
    if (apart and _MAYBE_A_MONTH_RE.match(clause, m.end())) or (
            m["colon"] == "h" and _OF_A_MONTH_RE.match(clause, m.end())):
        return None     # "at 3 30 may I come"; "15h20 de novembro", with or without its space
    if second:
        # Two hours can be written so: "às 14 15", or "às 3h 15 da tarde".
        two = int(second) % 5 or int(second) == int(m["hour"]) + 1 or (
            m["unit"] and int(second) < 24 and (m["half"] or m["part"]))
        return None if two else int(second)
    if ends:      # "às 14 e 15" can be the two hours
        return None if int(ends) == int(m["hour"]) + 1 else int(ends)
    if words:
        minutes = _minutes_said(words)
        return -minutes if m["less"] else minutes
    if minute is None:
        units = _UNREAD_UNITS_RE.match(clause, m.end())
        if _UNREAD_MINUTES_RE.match(clause, m.end()) or (
                units and not _COUNTED_RE.match(clause, units.end())):
            return None
    return int(minute or 0)


def _is_a_length(m: "re.Match[str]", clause: str) -> bool:
    """Is this a length of time and not an hour? "1h", "1h30min" and "1:30h" are written for both. What
    stands around it tells: "por 2h", "uma aula de 1h", "1h de aula". So does "às", or a word for the
    half of the day, that it is an hour. No length here has 13 hours: "de 15h" names the one at 15h."""
    unit, written = m["unit"] or "", m["minute"] or m["fraction"] or m["number"]
    if m["half"] or m["part"] or (m["at"] and m["at"] != "as"):
        return False
    if m["span"]:
        return True
    minutes = int(m["hour"]) * 60 + (int(m["minute"] or 30) if written else 0)
    if not (unit or m["colon"] == "h") or minutes >= 13 * 60:
        return False
    if _OF_WHAT_RE.match(clause, m.end()):
        return True
    if m["length"]:
        return bool(unit) or m["length"] != "de" or minutes < 6 * 60      # "a aula de 8h30" is an hour's
    attached = unit and unit[0] != " "
    return bool(written and attached and not m["at"] and not m["of"] and 0 < minutes < 6 * 60)


def _time_of(m: "re.Match[str]", clause: str, denied: bool = False) -> "Optional[list[_Time]]":
    """The clock time of one match of ``_HOUR_RE``: a list of one, an empty one when the number is
    not an hour, or ``None`` when it is and nobody can tell which. A "não" after it makes the hour
    unreadable, except where the clause is known to deny it (``denied``)."""
    unit = (m["unit"] or "").strip()
    part = m["part"] or ""
    beside = m["half"] or part.split(" ")[-1]
    if not (m["at"] or m["minute"] or m["half"] or unit in ("h", "hs", "hr", "hrs", "o'clock") or (unit == "horas" and int(m["hour"]) > 12)
            or part.startswith(_OF_THE_PART)):
        return []
    if m["minute"] is None and (unit.startswith("m") or (m["of"] and m["half"])):
        return []       # "em 15 min"; and "a aula das 5pm" names a class, not the hour asked for
    if _is_a_length(m, clause):
        return []
    if not denied and (_NO_AFTER_RE.match(clause, m.end()) or (
            (m["at"] or "").startswith(("a la", "para la")) and clause.startswith(" no ", m.end()))):
        return None     # "no" is a negation in Spanish, and "in the" in Portuguese
    hour, minute = int(m["hour"]), _minutes_of(m, clause)
    if beside:
        hour = _HOUR_BESIDE[beside].get(hour, -1)
    if hour < 0 or minute is None or minute > 59:
        return None
    if minute < 0:      # "4 menos cuarto"; of 1 it is 12:45, which has both halves too
        hour, minute = (hour - 1) % 24 or 12 * (hour == 1 and not beside), minute + 60
    if beside or hour > 23:
        return [_Said((hour, minute))] if hour <= 23 else []
    before = _PART_BEFORE_RE.search(clause[max(0, m.start() - 40):m.start()])
    if before and not before[1].startswith(_OF_THE_PART):
        meant = _HOUR_BESIDE[before[1].split(" ")[-1]].get(hour)
        return None if meant is None else [_Said((meant, minute))]
    return [(hour, minute)]


def _clause_times(clause: str, denied: bool = False) -> "Optional[list[_Time]]":
    """Every clock time written in a clause, as ``(hour, minute)``. ``None`` when one of them cannot
    be read whole for certain: it is never read without its minutes, or its half of the day."""
    out: "list[_Time]" = []
    for m in _HOUR_RE.finditer(clause):
        found = _time_of(m, clause, denied)
        if found is None:
            return None
        out += found
    left = _HOUR_RE.sub(";", clause)
    return None if any(not _COUNTED_RE.match(left, cut.end()) for cut in _CUT_RE.finditer(left)) else out


def _the_one(times: "list[_Time]") -> Optional[_Time]:
    """The one time that every writing of it can mean, or ``None`` when there is none in common."""
    if len(times) < 2:
        return times[0] if times else None
    common = frozenset.intersection(*map(meant_times, times))
    return _Said(*common) if len(common) == 1 else times[0] if common else None


def _beside(new: "list[_Time]", old: Optional[_Time]) -> "list[_Time]":
    """The hour that takes the place of ``old``, in the half of the day that leaves it near: the 4 of
    "às 3 da tarde, aliás 4" is 16:00. Where neither half is near, or both, it keeps the two."""
    if old is None or len(new) != 1 or len(meant_times(old)) != 1:
        return new
    near = [(hour, minute) for hour, minute in meant_times(new[0])
            if abs((hour - old[0]) * 60 + minute - old[1]) <= 180]
    return [_Said(near[0])] if len(near) == 1 else new


#: A greeting names a part of the day and says nothing about when.
_GREETING_RE = re.compile(
    r"\b(?:bom dia|boa (?:tarde|noite)|buen[oa]s (?:d[ií]as|tardes|noches)|good (?:morning|afternoon|evening|night))\b")
_A_MEAL = r"(?:almo[çc]o|jantar?|lanche|caf[ée]|lunch|dinner|breakfast|almuerzo|cena|desayuno|expediente|trabalho|work|trabajo)\b"
#: What says WHEN and is not a number: a part of the day, "hora do almoço", "mais tarde", "daqui a pouco",
#: a length of time, another hour. It names an hour that this reader does not turn into one.
_SAYS_WHEN_RE = re.compile(
    r"\b(?:manh[ãa]s?|manh[ãa]zinha|tardes?|tardinha|tardezinha|noites?|noitinha|madrugada|ma[ñn]anas?|noches?|"
    r"mornings?|afternoons?|evenings?|nights?|tonight|noon|midday|midnight|meio[- ]dia|meia[- ]noite|"
    r"medio ?d[ií]a|mediod[ií]a|media ?noche|"
    r"agora|cedo|cedinho|daqui|ahora|temprano|now|later|soon|early|earlier|asap|imediat\w+|de inmediato|"
    r"quanto antes|cuanto antes|em seguida|enseguida|"
    r"horas|hours?|minut\w+|min|(?:uma|meia|um quarto de|una|media) hora|"
    rf"(?:antes|depois|ap[óo]s|at[ée]|durante|despu[ée]s|hasta|after|before|during|until|till|n[ao]|en|at|for|by) "
    rf"(?:(?:d[aoe]l?|[ao]|e?l|la|the|my|meu|minha) )?{_A_MEAL}|"
    rf"(?:hora|hor[áa]rio) d[aoe]l? {_A_MEAL}|"
    r"(?:antes|depois|ap[óo]s|despu[ée]s) d[aoe]s?l?\b|a partir\b|(?:after|before|until|till) (?:the|my|our|your)\b|"
    r"(?:fim|final|in[ií]cio|come[çc]o|meio|fin|principio|mitad) d[aoe]l? (?:dia|d[ií]a)|(?:end|middle|start) of (?:the )?day|"
    r"(?:primeir[oa]s?|[úu]ltim[oa]s?|pr[óo]xim[oa]s?|qualquer|outr[oa]s?|primera?|cualquier|otr[oa]s?|first|last|next|"
    r"any|another|other|different) (?:available )?(?:hor[áa]rios?|horas?|vagas?|brechas?|time|hours?|slots?|openings?|turno|hueco|thing|dias?|d[ií]as?|days?))\b"
    r"|\b(?:mais|bem|m[áa]s|muito|muy) (?:tarde|cedo|temprano)\b|\banytime\b")
#: What names a DAY, with a number or with none.
_SAYS_A_DAY_RE = re.compile(
    rf"\b(?:hoje|amanh[ãa]|ontem|hoy|ayer|today|tomorrow|yesterday|{_WEEKDAY}|feriado|holiday|weekend|fds|"
    r"(?:fim|final) de semana|fin de semana|(?:esta|nesta|pr[óo]xima|essa|this|next|a|la) (?:semana|week)|semana que v(?:em|iene)|"
    r"(?:este|neste|pr[óo]ximo|this|next) (?:m[êe]s|month)|m[êe]s que v(?:em|iene)|janeiro|fevereiro|mar[çc]o|abril|maio|junho|"
    r"julho|agosto|setembro|outubro|novembro|dezembro|enero|febrero|marzo|mayo|junio|julio|septiembre|octubre|noviembre|"
    r"diciembre|january|february|april|june|july|august|september|october|november|december)\b"
    rf"|\bd[ií]as? \d|(?<![\d/])\d{{1,2}}/\d{{1,2}}(?!\d)|\b\d{{1,2}}(?:st|nd|rd|th)\b|\b\d{{1,2}}{_OF_A_MONTH}")
_ONE_OF_THEM_RE = re.compile(rf"(?<![\w.,:/])1(?! ?h\w*[ap]m\b){_COUNTED}")
#: A number, with what says that it is no hour: a price, a percentage, an ordinal, a code, a telephone.
_A_NUMBER_RE = re.compile(
    r"(?<![\w.,/:#$€£-])(?P<number>\d{1,4})(?![\dªº°%$€£]|[.,/-]\d|º|\) ?\d| \d{4,5}-?\d{4}(?!\d))"
    rf"(?!{_A_COUNT})")
_NAMES_A_THING_RE = re.compile(
    r"(?:\br\$|\bus\$|\bn[ºo°]\.?|\bn[úu]mero|\bnumber|\bid|\bc[óo]digo|\bcode|\bprotocolo|\bpedido|\bapto\.?|\bapartamento|"
    r"\bcasa|\bandar|\bbloco|\bcep|\bcpf|\btel(?:efone)?|\bfone|\bphone|\bramal) ?$")
#: "15.30" and "15,30" alone: an hour, a date or a price, and nobody can tell which.
_DOTTED_ALONE_RE = re.compile(rf"(?<![\w.,/$€£-])(?P<number>(?:[01]?\d|2[0-4])[.,][0-5]\d)(?![\d.,/%$€£]|{_A_COUNT})")
#: A number with a letter or a sign against it, "sexta15h", "3ish", and an hour in words that counts nothing: "marca
#: três". Nobody reads an hour there, and nobody can say that there is none.
_MAY_WRITE_AN_HOUR_RE = re.compile(
    rf"[^\W\dªº]\d{{1,2}}(?!\d)|(?<!\d)\d{{1,2}}[^\W\dªº]|[@~*_(\[]\d{{1,2}}(?!\d|\) ?\d)|(?<!\d)\d{{1,2}}['’_*]"
    rf"|(?<!\w)(?:às|as|a las?|at|pras|das|las?){_IN_WORDS}|(?<!\w){_any_of(w for w in _HOURS if w not in ('uma', 'una', 'one', 'once', 'dos'))[:-2]}(?:horas?|hs?)\b"
    rf"|(?<![\w-])(?!(?:uma|una|one|once|dos)\b){_IN_WORDS}(?!(?: [ey] {_IN_WORDS})?{_COUNTED})"
    r"|\b(?:hor[áa]rio|hora|time) (?:de sempre|normal|usual|habitual)\b|\b(?:mesm[oa]|mism[oa]|same|usual) (?:hor[áa]rio|horario|hora|time)\b")
_AN_HOUR_FOR_CERTAIN_RE = re.compile(rf"\b(?:às|ás|à) \d|\d ?(?:[:h]\d?|[ap]m\b)|\b{_AT} \d{{1,2}}(?!\d|{_A_COUNT})")


@dataclass(frozen=True)
class _Reading:
    """What the message says about the hour."""

    text: str
    #: The one hour asked for.
    asked: Optional[_Time] = None
    #: Does it ask for one that nobody can read for certain?
    unread: bool = False
    #: How many numbers of it can be an hour, and how many days it names.
    hours: int = 0
    days: int = 0
    #: Does it say when, in any form at all? Only a message that does not leaves a call uncompared.
    says_when: bool = False
    #: The hours it gives as not wanted, and whether it gives one as a limit (:class:`_Clauses`).
    denied: "frozenset[_Time]" = frozenset()
    limited: bool = False
    #: The one number of a message that is nothing else. It is the hour, or the day somebody was asked for.
    number: Optional[_Time] = None
    #: The hours the assistant offered, when the message picks one of them by its place, or none.
    offered: "tuple[_Time, ...]" = ()
    an_option: bool = False
    #: Is there a word in it that leaves its hour in doubt, or a range of hours?
    doubt: bool = False
    #: Is it a no to what the assistant offered, and nothing else, or a yes and nothing else?
    declines: bool = False
    accepts: bool = False
    #: Did the assistant's message write an hour that is not one of those offered for certain?
    unclear: bool = False
    #: Did it say that one is taken, or ask about another? A yes is then to no hour of it.
    taken: bool = False
    #: Does it answer the assistant with a day, and with no hour?
    a_day_alone: bool = False
    #: The second hour of a message that is "muda das 15h para as 16h" and nothing else.
    moved_to: Optional[_Time] = None

    @property
    def says_nothing(self) -> bool:
        """Is there nothing to compare a call with, in the message or in the one it answers?"""
        return not (self.says_when or self.offered or self.declines or self.doubt or self.unclear)

    def against(self, time: _Time, called: str) -> Optional[ClockUnreadable]:
        """Why a call at this hour does not run when the message asks for no single hour that can be
        read, or ``None`` when it says nothing about when."""
        if self.moved_to is not None and time in meant_times(self.moved_to):
            return None
        among = any(time in meant_times(said) for said in self.offered)
        if self.declines:
            return HourNotWritten("offer_declined")
        if self.a_day_alone:      # "sexta", to "que dia?": the hour can be one they gave before
            return HourNotRead(called, "not_an_answer")
        if not self.says_when and not self.offered:
            return HourNotRead(called, "denied" if self.doubt else "not_an_answer") if self.doubt or self.unclear else None
        if self.an_option or not self.says_when:
            if self.accepts and self.offered and not among:
                return HourNotWritten("hour_not_offered")
            if self.accepts and len(self.offered) == 1:
                return None
            return HourNotRead(called, "an_option" if self.an_option else "several_offered" if self.accepts else "not_an_answer")
        if among and time[0] not in _hours_written(self.text):      # "sexta", to "tenho às 16h"
            return HourNotRead(called, "not_an_answer")
        if self.number is not None:
            return None if time in meant_times(self.number) else HourNotWritten()
        if time[0] in _hours_written(self.text):
            return HourNotRead(called, "denied" if time in self.denied or self.limited else "two_readings" if self.unread else "not_the_one_asked_for")
        if self.doubt:      # "1h antes das 18h", "das 14h às 16h": the right one can be an hour nobody wrote
            return HourNotRead(called, "no_hour_asked_for")
        return HourNotWritten("hour_not_written" if self.hours else "hour_never_said")


def _numbers_that_can_be_hours(said: str) -> int:
    """How many numbers can be an hour. A price, a code or "2 aulas" is not one; "marca 3" may be."""
    found = 0
    for m in (*_A_NUMBER_RE.finditer(said), *_DOTTED_ALONE_RE.finditer(said)):
        digits = re.sub(r"\D", "", m["number"])
        hour, minute = (int(digits), 0) if len(digits) < 3 else (int(digits[:-2]), int(digits[-2:]))
        found += hour <= 24 and minute < 60 and not _NAMES_A_THING_RE.search(said[max(0, m.start() - 14):m.start()])
    return found


#: What the assistant says of an hour that is no longer there.
_TAKEN_RE = re.compile(
    r"\b(?:ocupad|lotad|chei[oa]|preenchid|indispon|reservad|llen[oa]|busy|unavailable|booked|taken|full\b|tomad[oa]|esgot|agotad|comprometid|(?:est[áa]|estamos|agenda|tudo) fechad[oa]|cerrad[oa]|closed|gone\b|sold out|"
    r"j[áa] (?:foi|era|foram|marcaram|pegaram|reservaram)|ya (?:hay|est[áa]|tiene|fue|no)\b|(?:fecham|abrim|cerram)os|closes?\b|opens?\b|"
    rf"(?:t[êe]m|hay) (?!{_FREE}|s[óo]\b|mais\b|m[áa]s\b|{_PART}|{_NAMED_DAY})\w|"
    r"n[ãa]o\b|sem\b|sin\b|nenhum|ningu[ée]m|nadie|nobody|someone|somebody|no (?:hay|tengo|tenemos|queda|longer|one|opening|slot|room|vacanc\w+)\b|not\b|already)|n['’]t\b")
#: "Quer ver outro?": a yes to it is to another hour, whichever one the message writes.
_ASKS_ABOUT_ANOTHER_RE = re.compile(
    r"^(?! ?(?:se|caso|si|if|qualquer coisa)\b).*\b(?:n?outr[oa]s?|otr[oa]s?|another|others?|different|diferente|mais (?:tarde|cedo)|m[áa]s (?:tarde|temprano)|later|earlier|alternativ\w+|em vez|instead)\b")


def _times_offered(text: Optional[str]) -> "tuple[_Time, ...]":
    """The hours an assistant's message offers, in its order. None for the ones it says are taken, or that are the
    ends of a range, and none at all when one of them cannot be read for certain or when the message asks about another
    hour ("quer ver outro?")."""
    offered: "list[_Time]" = []
    clauses = list(_clauses_of(text)) if isinstance(text, str) else []
    if any(map(_ASKS_ABOUT_ANOTHER_RE.search, clauses)):
        return ()
    for clause in clauses:
        if _REFUSAL_RE.search(clause) or _TAKEN_RE.search(clause) or _RANGE_RE.search(clause) or _FROM_TO_RE.search(clause):
            continue
        beside = 0
        for hour in _HOUR_RE.finditer(clause):
            found = _time_of(hour, clause)
            if found == [] and beside and _OR_ALONE_RE.fullmatch(clause, beside, hour.start()) and int(hour["hour"]) < 24:
                found = [(int(hour["hour"]), 0)]      # "às 15 ou 16"
            if found is None:
                return ()
            offered += found
            beside = hour.end() if found else 0
    return tuple(dict.fromkeys(offered))


def _the_option(said: str, offered: "tuple[_Time, ...]") -> "tuple[bool, Optional[_Time]]":
    """Does the message pick an hour by its place among the offered ones, and which is it?"""
    m = _OPTION_RE.search(said) or _ONLY_AN_OPTION_RE.match(said)
    if m is None:
        return False, None
    place = int(m["number"]) - 1 if "number" in m.re.groupindex and m["number"] else (
        next(n for n, k in ((0, "first"), (1, "second"), (2, "third"), (-1, "last")) if m[k]))
    return True, offered[place] if place < len(offered) and offered else None


def _in_the_half(asked: _Time, parts: "set[str]") -> "tuple[Optional[_Time], bool]":
    """An hour with both halves, in the one that a clause beside it says. One that cannot be in that half is an hour
    nobody can read: "marca às 15h. Pensando bem, de manhã"."""
    if len(meant_times(asked)) == 1:
        within = all(asked[0] in _HOUR_BESIDE[part].values() for part in parts)
        return (asked, False) if within else (None, True)
    if len({id(_HOUR_BESIDE[part]) for part in parts}) != 1:
        return asked, False
    hour = _HOUR_BESIDE[next(iter(parts))].get(asked[0])
    return (None, True) if hour is None else (_Said((hour, asked[1])), False)


_AN_HOUR_TO_MOVE = r"(\d{1,2}(?: ?[:h] ?\d{2})?(?: ?hs?)?(?: ?[ap]m)?(?: (?:da manh[ãa]|da tarde|da noite|de la ma[ñn]ana|de la tarde|de la noche))?)"
_MOVES_EXACTLY_RE = re.compile(
    r"[ ¡]*(?:(?:mud|remarc|alter|pass)(?:a|ar)|mude|remarque|altere|passe|reagend[ae]r?|cambi(?:a|ar|e)|c[áa]mbi[ae]l[ao]|muev[ea]|mover|reprogram[ae]r?|change|move|reschedule)(?: (?:it|isso|me))?"
    rf" (?:das?|de|de las?|from) {_AN_HOUR_TO_MOVE} (?:para(?: as?| las?)?|pra(?: as?)?|pras|às|a las?|to) {_AN_HOUR_TO_MOVE}[ .!]*")


def _moved_exactly(said: str) -> Optional[_Time]:
    """Where a message that is one move and nothing else takes a booking: the 16:00 of "muda das 15h para as 16h". Any
    other word in it, or two hours that can be the same or that do not say the half of the day alike, gives ``None``."""
    move = _MOVES_EXACTLY_RE.fullmatch(said)
    if move is None:
        return None
    left, new = (_clause_times(f"às {hour}") or [] for hour in move.groups())
    if len(left) != 1 or len(new) != 1 or len(meant_times(left[0])) != len(meant_times(new[0])) or meant_times(left[0]) & meant_times(new[0]):
        return None
    return new[0]


#: "20", to it, is a day.
_ASKS_THE_DAY_RE = re.compile(
    r"\b(?:(?:que|qual|quais|qu[ée]|cu[áa]l|what|which)(?: (?:é|es|is|seria|o|a|el|la|the|melhor|mejor|best)){0,3} (?:dias?|d[ií]as?|datas?|fechas?|days?|dates?)|(?:pra|para) (?:quando|cu[áa]ndo)|when)\b", re.IGNORECASE)


def _read(text: str, offered: Optional[str] = None) -> _Reading:
    """What the message says about the hour. An hour nobody could read is never nothing. ``offered`` is the
    assistant's message that this one answers."""
    clauses = _read_clauses(text)
    asked, unread = _the_time_asked_for(clauses.asks)
    if asked is not None and clauses.parts:
        asked, unread = _in_the_half(asked, clauses.parts)
    reading = _Reading(text, denied=frozenset(clauses.denied), limited=bool(clauses.limits))
    if asked is not None and not _is_plain(text):
        asked, unread = None, True
    said = _in_one_writing(text)
    number, choices = None, _times_offered(offered)
    an_option, picked = _the_option(said, choices)
    clauses_said = [clause for clause in _clauses_of(text) if _first_hour(clause) or not _ABOUT_THEM_RE.fullmatch(clause)]
    doubt = bool(clauses.denied or clauses.limits) or any(map(_leaves_a_doubt, clauses_said)) or any(
        rx.search(clause) for clause in clauses_said for rx in (_RANGE_RE, _FROM_TO_RE))
    if an_option and asked is None and not unread and not doubt:
        asked = picked
    elif asked is None and not unread:
        alone = _ONLY_A_NUMBER_RE.match(said)
        number = (_hour_said(alone["number"]), 0) if alone and _hour_said(alone["number"]) < 24 else None
    said = _ONE_OF_THEM_RE.sub(_COUNT, _GREETING_RE.sub(" ", said))
    hours, days = _numbers_that_can_be_hours(said), len(_SAYS_A_DAY_RE.findall(said))
    says_when = bool(asked is not None or unread or clauses.denied or clauses.limits or an_option or number or hours
                     or days or _SAYS_WHEN_RE.search(said) or _AN_HOUR_FOR_CERTAIN_RE.search(said))
    if not says_when and not choices:      # an "é" or a "tenho" says something of an hour only where there is one
        doubt = any(_DOUBT_RE.search(clause) or _REFUSAL_RE.search(clause) for clause in clauses_said)
        if _MAY_WRITE_AN_HOUR_RE.search(said):
            doubt = says_when = True
    answers = "?" not in text and bool(clauses_said)
    accepts = answers and not doubt and (an_option or all(
        _is_made_of(clause, _YES_RE, _WITH_SOMEBODY_RE, _FOR_WHOM_RE, _KIND_WORD_RE) for clause in clauses_said))
    declines = answers and not says_when and all(_is_made_of(clause, _NO_RE) for clause in clauses_said) and any(map(_SAYS_NO_RE.search, clauses_said))
    unclear = not choices and any(_first_hour(clause) or _numbers_that_can_be_hours(clause) for clause in _clauses_of(offered or ""))
    taken = unclear and any(rx.search(clause) for clause in _clauses_of(offered or "") for rx in (_TAKEN_RE, _ASKS_ABOUT_ANOTHER_RE))
    no_hour = asked is None and not unread and not _AN_HOUR_FOR_CERTAIN_RE.search(said)
    a_day_alone = no_hour and not choices and (offered is None or bool(offered.strip())) and (
        _ASKS_THE_DAY_RE.search(offered or "") is not None or (days > 0 and not _numbers_that_can_be_hours(_NAMED_DAYS_RE.sub(";", said))))
    return replace(reading, moved_to=_moved_exactly(_in_one_writing(text)), doubt=doubt, unclear=unclear, a_day_alone=a_day_alone and says_when, taken=taken, accepts=accepts, declines=declines, asked=asked, unread=unread, hours=hours, days=days, says_when=says_when, number=number,
                   offered=choices, an_option=an_option)


def _the_time_asked_for(asks: "list[tuple[str, bool]]") -> "tuple[Optional[_Time], bool]":
    """The ONE time these clauses ask for, or ``None``, and whether that is because they write an
    hour that nobody can read for certain. The last one said wins where it takes the others back."""
    times: "list[_Time]" = []
    unread = several = False
    for clause, corrects in asks:
        found = _clause_times(clause)
        if corrects and found != []:
            found = found and _beside(found, _the_one(times))
            times, unread, several = [], False, False
        unread = unread or found is None
        several = several or len(set(found or ())) > 1
        times += found or ()
    return (None if unread or several else _the_one(times)), unread


_NOON_WORDS_RE = re.compile(r"meio[- ]?dia|medio ?d[ií]a|noon|midday")
_MIDNIGHT_WORDS_RE = re.compile(r"meia[- ]?noite|media ?noche|midnight")


def _hours_written(text: str) -> "set[int]":
    """Every hour of the day that a number of the message can be, in digits or in words, whatever it
    counts there. One that is not among them is not what the person asked for."""
    text = " ".join(text.lower().split())
    numbers = {int(part) for digits in re.findall(r"\d+", text) if len(digits) <= 4
               for part in (digits, digits[:-2], digits[-2:]) if part}
    numbers |= {_HOURS[words] for words in re.findall(rf"{_any_of(_HOURS)[:-2]}(?=h|\b)", text)}
    twelve = ({12} if _NOON_WORDS_RE.search(text) else set()) | ({0} if _MIDNIGHT_WORDS_RE.search(text) else set())
    numbers |= twelve
    hours = {number % 24 for number in numbers if number <= 24}
    if twelve or " menos " in text or _HALF_AN_HOUR_RE.search(text) or _FROM_THE_HOUR_RE.search(text):
        hours |= {(hour - 1) % 24 for hour in hours}      # said from the next one: "15 pras 4"
    return hours | {(hour + 12) % 24 for hour in hours if hour <= 12}


def asked_time(text: str) -> Optional[_Time]:
    """The ONE ``(hour, minute)`` the message asks for, or ``None``: none, two, a value that is
    not a point, one that belongs to another clause, one that is not plain (the module says what is), or one that
    cannot be read for certain (:func:`divergence` tells those last cases from the others).

    The pair remembers whether the message said the half of the day, and :func:`meant_times` reads
    that from it: pass it on as it came, not a copy."""
    return _read(str(text or "")).asked


def asked_hour(text: str) -> Optional[int]:
    """The hour of :func:`asked_time`, or ``None``."""
    asked = asked_time(text)
    return asked[0] if asked is not None else None


def _days_of(clauses: "list[tuple[str, bool]]",
             named_in: "Callable[[str], Iterable[tuple[int, int]]]") -> "set[tuple[int, int]]":
    """The days the clauses name, without the ones a later clause takes back."""
    days: "set[tuple[int, int]]" = set()
    for clause, corrects in clauses:
        named = set(named_in(clause))
        days = named if corrects and named else days | named
    return days


def asked_date(text: str, today: date, *, readers: ClockReaders) -> Optional[_Date]:
    """The ONE date the message asks for as ``(day, month, year or None)``, or ``None``.

    Every date a booking ask names counts, relative days included. The year is there only when the
    message WRITES it: the year a reader chose to complete "20/11" is not something the person
    asked for, and is never compared."""
    clauses = _ask_clauses(str(text or ""))
    days = _days_of(clauses, lambda clause: ((d.day, d.month) for d in readers.mentions(clause, today)))
    if len(days) != 1:
        return None
    (day, month), = days
    years = {y for clause, _corrects in clauses for d, m, y in readers.written(clause)
             if y is not None and (d, m) == (day, month)}
    return day, month, (next(iter(years)) if len(years) == 1 else None)


def _writes_one_date(text: str, readers: ClockReaders) -> bool:
    """Does a booking ask write exactly one date in DIGITS? A relative day does not count."""
    return len(_days_of(_ask_clauses(str(text or "")),
                        lambda clause: ((d, m) for d, m, _y in readers.written(clause)))) == 1


# ── what the call carries ────────────────────────────────────────────────────────────────────
def _carried(raw: Any, *, loose: bool) -> str:
    """The text of an argument, or ``""`` when the call carries no value there."""
    if loose:
        return str(raw or "").strip()
    return "" if raw is None else str(raw).strip()


#: The time zone at the end of a value: "16:00Z", "16:00 UTC", "2027-03-05T16:00-03:00".
_WRITES_A_ZONE_RE = re.compile(r"\d:\d{2}(?::\d{2}(?:[.,]\d+)?)? ?(?:z|utc|gmt|[+\-−]\d{1,2}(?::?\d{2})?)$", re.IGNORECASE)


def _moment_of(text: str, readers: ClockReaders) -> Optional[datetime]:
    """The date and hour of an argument by the clock of the person's zone, or ``None``: it is not one, or
    it carries a time zone and nobody can tell which hour that is for the person."""
    moment = readers.when(text)
    if moment is None:
        return None
    if moment.utcoffset() is None:
        return None if _WRITES_A_ZONE_RE.search(text) else moment
    return moment.astimezone(readers.zone) if readers.zone is not None else None


def _call_time(text: str, readers: ClockReaders) -> Optional[_Time]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?", text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        return (hour, minute) if hour <= 23 and minute <= 59 else None
    moment = _moment_of(text, readers)
    return (moment.hour, moment.minute) if moment is not None else None


def _call_date(text: str, readers: ClockReaders) -> Optional[date]:
    try:
        return date.fromisoformat(text)
    except ValueError:
        moment = _moment_of(text, readers)
        return moment.date() if moment is not None else None


def day_is_grounded(when_raw: Any, text: str, grounded: "Iterable[str]", *, readers: ClockReaders,
                    pass_unchecked: bool = False) -> bool:
    """May a scheduled call go out on the day its ``when`` carries?

    :func:`divergence` compares a day with the one the message asks for. This asks where the day
    CAME from, for a message that names it relatively: "amanhã" has to have been resolved, not
    guessed. The day is grounded when it is one of ``grounded``, the ISO dates this turn resolved
    or a proposal still held carries. Those come from the caller; a date found in the text the call
    delivers is not one of them.

    ``True`` without looking at ``grounded`` in two cases: there is no value to ground, or the
    message writes one date in digits, and then the comparison is :func:`divergence`'s. A value
    that cannot be read as a day is ``False``; ``pass_unchecked=True`` (the literal) makes it
    ``True``, for a caller that refuses such a value somewhere else.
    """
    loose = pass_unchecked is True
    carried = _carried(when_raw, loose=loose)
    if not carried:
        return True
    day = _call_date(carried, readers)
    if day is None:
        if loose:
            _log_passed("-", _Passed("date", "not_readable"))
        return loose
    return _writes_one_date(text, readers) or day.isoformat() in set(grounded or ())


# ── the comparison ───────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Divergence:
    """What the message asked for and what the call carries, for the parts that DIFFER. Digits
    only: no field holds a word of the message."""

    tool: str
    asked_time: Optional[_Time] = None
    #: The call's hour as ``HH:MM``, whatever shape the argument had.
    call_time: str = ""
    asked_date: Optional[_Date] = None
    call_date: Optional[date] = None

    @property
    def part(self) -> str:
        """``hour``, ``date`` or ``hour_and_date``."""
        if self.asked_time is not None and self.asked_date is not None:
            return "hour_and_date"
        return "hour" if self.asked_time is not None else "date"


def meant_times(asked: _Time) -> "frozenset[_Time]":
    """The clock times an asked one can mean. An hour of 1 to 12 whose half of the day nobody said
    has two, in either half: "3:30" is 03:30 or 15:30. "às 15", "0h30" and "3:30 da manhã" have
    one. A zero before the hour ("03:30") says nothing about the half."""
    hour, minute = asked
    if isinstance(asked, _Said) or not 1 <= hour <= 12:
        return frozenset({(hour, minute)})
    return frozenset({(hour, minute), ((hour + 12) % 24, minute)})


def _is_absent(text: Any) -> bool:
    """Is there no message to compare with? ``None``, a value that is not text, and a text with nothing
    to see in it (blanks, invisible characters) are the same."""
    return not isinstance(text, str) or not any(char.isprintable() and not char.isspace() for char in text)


#: Why a part of a call ran with nothing to compare it with: the closed list of ``reason`` in the log.
NOTHING_SAID, NO_VALUE, NOT_ONE_DATE, CONFIRMED = "nothing_said", "no_value", "not_one_date", "confirmed"
#: …and the ones that only ``pass_unchecked=True`` lets run.
_OPTED_OUT = ("message_absent", "hour_to_ask", "hour_not_written", "not_readable", "reader_failed")


def _why_not_compared(exc: Exception) -> str:
    """The class of what stopped a comparison, for the log."""
    if isinstance(exc, HourNotRead):
        return "hour_to_ask"
    if isinstance(exc, HourNotWritten):
        return "hour_not_written"
    return "not_readable" if isinstance(exc, ClockUnreadable) else "reader_failed"


@dataclass(frozen=True)
class _Passed:
    """A part of a call that nobody compared, and that runs."""

    part: str
    reason: str
    hours: int = 0
    days: int = 0


def _compared(tool: str, arguments: Any, text: str, *, today: date, declared: "Mapping[str, ClockArguments]",
              readers: ClockReaders, loose: bool, offered: Optional[str], runs: bool = True) -> "tuple[Optional[Divergence], list[_Passed]]":
    """What differs, and every declared part that nobody compared. Raises what :func:`divergence` does. Where the call
    ``runs``, a message with nothing about when needs the one it answers."""
    spec = declared.get(str(tool or ""))
    if spec is None or not (spec.hour or spec.date):
        return None, []
    if _is_absent(text):
        if not loose:
            raise ClockUnreadable
        return None, [_Passed("call", "message_absent")]
    reading = _read(text, offered)
    wanted_date = asked_date(text, today, readers=readers) if spec.date else None
    nothing_said = reading.says_nothing and (offered is not None or not runs)
    if not isinstance(arguments, Mapping):
        if (not nothing_said if spec.hour else wanted_date is not None) and not loose:
            raise ClockUnreadable
        return None, [_Passed("call", "not_readable" if loose else NOTHING_SAID, reading.hours, reading.days)]
    not_compared: Optional[ClockUnreadable] = None
    differs: "dict[str, Any]" = {}
    passed: "list[_Passed]" = []

    def passes(part: str, reason: str) -> None:
        passed.append(_Passed(part, reason, reading.hours, reading.days))

    if spec.hour:
        carried = _carried(arguments.get(spec.hour), loose=loose)
        time = _call_time(carried, readers) if carried else None
        called = f"{time[0]:02d}:{time[1]:02d}" if time is not None else ""
        if time is None and not _carried(arguments.get(spec.hour), loose=False):
            passes("hour", NO_VALUE)
        elif nothing_said:
            passes("hour", NOTHING_SAID)
        elif time is None:
            not_compared = ClockUnreadable()
        elif reading.says_nothing:      # "sim", and nobody says to what
            not_compared = HourNotRead(called, "offer_not_known")
        elif reading.asked is None:
            not_compared = reading.against(time, called)
        elif time not in meant_times(reading.asked):
            differs.update(asked_time=reading.asked, call_time=called)
    if spec.date:
        carried = _carried(arguments.get(spec.date), loose=loose)
        day = _call_date(carried, readers) if carried and wanted_date is not None else None
        if not _carried(arguments.get(spec.date), loose=False):
            passes("date", NO_VALUE)
        elif wanted_date is None:
            passes("date", NOT_ONE_DATE if reading.days else NOTHING_SAID)
        elif day is None:
            not_compared = ClockUnreadable()
        elif (day.day, day.month) != wanted_date[:2] or wanted_date[2] not in (None, day.year):
            differs.update(asked_date=wanted_date, call_date=day)
    if differs:
        return Divergence(tool=str(tool), **differs), []
    if not_compared is not None and not loose:
        raise not_compared
    if not_compared is not None:
        passes("call", _why_not_compared(not_compared))
    return None, passed


def divergence(tool: str, arguments: Any, text: str, *, today: date,
               declared: "Mapping[str, ClockArguments]", readers: ClockReaders,
               offered: Optional[str], pass_unchecked: bool = False) -> Optional[Divergence]:
    """The parts of ``tool(arguments)`` that differ from what ``text`` asks for, or ``None``.

    ``None`` means that the parts agree or that there was nothing to compare, and each declared part
    nobody compared writes one line in the log with its reason:

    * ``nothing_said``: neither the message nor ``offered`` says anything about when. For the date it is
      that the message names no day;
    * ``not_one_date``: the message names days and asks for no single one ("dias 20 e 21");
    * ``no_value``: the call carries none there. Whether it had to is the tool's schema to say.

    An hour the message writes, or a word of it that says when, is never one of them. When no single
    hour asked for can be read, it raises :class:`HourNotWritten` for a call whose hour the person never
    wrote and :class:`HourNotRead` for one to ask about. A value of the call that nobody can read raises
    :class:`ClockUnreadable`, and so does a message that is not there. Another part that already differs is
    said instead of any of them. ``offered`` is the assistant's message that ``text`` answers: ``""`` when
    there was none, and ``None`` when nobody knows, which asks about a message that says nothing about when. ``pass_unchecked=True`` (the literal) takes all of these as agreeing, and
    logs each.
    """
    found, passed = _compared(tool, arguments, text, today=today, declared=declared, readers=readers,
                              loose=pass_unchecked is True, offered=offered)
    for part in passed:
        _log_passed(tool, part)
    return found


def _log_passed(name: str, passed: _Passed) -> None:
    """One line for each part that ran and nobody compared: the count of these lines is the count of
    those times. A warning for what only ``pass_unchecked`` lets run."""
    if passed.reason in _OPTED_OUT:
        log.warning("event=asked_clock_passed_unchecked tool=%s part=%s reason=%s hours=%d days=%d",
                    name, passed.part, passed.reason, passed.hours, passed.days)
    else:
        log.info("event=asked_clock_passed_unchecked tool=%s part=%s reason=%s hours=%d days=%d",
                 name, passed.part, passed.reason, passed.hours, passed.days)


# ── the hold door ────────────────────────────────────────────────────────────────────────────
def _asked_as_meant(asked: _Time, called: str) -> str:
    """The asked hour as ``HH:MM``. Of the two an "às 3" can mean, the one nearer the call's."""
    hours, _colon, minutes = called.partition(":")
    at = int(hours) * 60 + int(minutes)
    hour, minute = min(sorted(meant_times(asked)), key=lambda t: abs(t[0] * 60 + t[1] - at))
    return f"{hour:02d}:{minute:02d}"


def _day_and_month(day: int, month: int) -> str:
    return f"{day:02d}/{month:02d}"


def named_divergence(div: Optional[Divergence], summary: str, *,
                     wording: DivergenceWording) -> str:
    """``summary``, the proposal of one held call, with the difference said before it. The summary
    itself is untouched, and it is the whole answer when nothing differs."""
    hours: "dict[str, str]" = {}
    days: "dict[str, str]" = {}
    if div is not None and div.asked_time is not None:
        hours = {"asked": wording.show_time(_asked_as_meant(div.asked_time, div.call_time)),
                 "proposed": wording.show_time(div.call_time)}
    if div is not None and div.asked_date is not None and div.call_date is not None:
        days = {"asked": _day_and_month(*div.asked_date[:2]),
                "proposed": _day_and_month(div.call_date.day, div.call_date.month)}
    if hours and days:
        clause = wording.both.format(asked_date=days["asked"], asked_hour=hours["asked"],
                                     date=days["proposed"], hour=hours["proposed"])
    elif hours:
        clause = wording.hour.format(**hours)
    elif days:
        clause = wording.date.format(**days)
    else:
        return summary
    return f"{clause} — {summary}"


def held_proposal(tool: str, arguments: Any, summary: str, text: str, *, today: date,
                  declared: "Mapping[str, ClockArguments]", readers: ClockReaders,
                  wording: DivergenceWording, offered: Optional[str] = None) -> str:
    """The proposal of one HELD call as the person will read it: ``summary``, with the difference
    named before it when there is one, or ``wording.unchecked`` when nobody could tell. Never
    raises: the question has to reach the person."""
    name = str(tool or "")
    try:
        # Nothing runs here, so what the message left open is not a call that ran with no comparison.
        div, passed = _compared(tool, arguments, text, today=today, declared=declared, readers=readers,
                                loose=not wording.unchecked, offered=offered, runs=False)
        for part in passed:
            if part.reason in _OPTED_OUT:
                _log_passed(name, part)
        proposal = named_divergence(div, summary, wording=wording)
    except Exception as exc:      # noqa: BLE001 — see the docstring
        log.warning("event=asked_clock_check_failed tool=%s error=%s — proposal not compared",
                    name, type(exc).__name__)
        return f"{wording.unchecked} — {summary}" if wording.unchecked else summary
    if div is not None:
        log.info("event=asked_clock_divergence_named tool=%s part=%s", name, div.part)
    return proposal


# ── the execute door ─────────────────────────────────────────────────────────────────────────
def executor_refusal(div: Divergence) -> str:
    """The reason the EXECUTOR reads when a call is refused: both values, and what to do."""
    parts = []
    if div.asked_time is not None:
        meant = " or ".join(f"{h:02d}:{m:02d}" for h, m in sorted(meant_times(div.asked_time)))
        parts.append(f"the hour asked for is {meant} and the call has {div.call_time}")
    if div.asked_date is not None and div.call_date is not None:
        day, month, year = div.asked_date
        asked = _day_and_month(day, month) + (f"/{year}" if year else "")
        parts.append(f"the date asked for is {asked} (day/month) and the call has "
                     f"{div.call_date.isoformat()}")
    return (f"NOT EXECUTED: {', and '.join(parts)}. Nothing was written. Send the values the user "
            "asked for. When they are not available, write nothing else in their place: say so in "
            "the reply and offer the alternatives there.")


class AskedClockDispatcher:
    """A declared write whose hour or date is not the one the message asks for is refused, and the
    executor is told both values.

    One instance per turn. It only tightens: a call it refuses never reached the source, and one
    it passes is handed over unchanged. It changes no surface and claims no policy the source does
    not have (:func:`~cogno_anima.tools.binding.bind_delegated`). It goes below the recorders, so
    that they see a refusal as a call that did nothing.

    ``user_input`` is the message of THIS turn. A turn with none (``None``, ``""``, blanks) has nothing
    to compare a write with, and refuses every declared one the person did not confirm.
    ``confirmed_calls`` are the calls the person said yes to on it, as
    :func:`~cogno_anima.tools.confirm_args.held_calls` returns them. Each of those is recognised once,
    by ``canonical`` (:func:`~cogno_anima.tools.confirmed_calls.take_confirmed`), and runs when the message says
    nothing about when. A yes that does is compared, and so is one to a message that offered another hour.

    When the comparison cannot be made the call is refused with ``unchecked_refusal``. When the message
    says when and no hour asked for can be read in it, a call whose hour the person never wrote is refused
    with ``not_written_refusal``, and any other comes back as :class:`HourToAsk`, with ``ask_refusal`` for
    its reason. Neither runs. ``pass_unchecked=True`` runs all three instead, and only the literal ``True``
    arms it. Every declared call that runs with no comparison writes a line in the log (the module says
    which those are).

    ``offered`` is the assistant's message that ``user_input`` answers, and it has no default: ``""`` when there
    was none, and ``None`` when it is not known. A bare "sim" then lets no hour run, not even that of a call the
    person confirmed, and is asked about.
    """

    def __init__(
        self,
        inner: Any,
        *,
        user_input: str,
        today: date,
        declared: "Mapping[str, ClockArguments]",
        readers: ClockReaders,
        confirmed_calls: "Optional[Iterable[Any]]",
        offered: Optional[str],
        canonical: Canonical = canonical_arguments,
        refusal: "Callable[[Divergence], str]" = executor_refusal,
        unchecked_refusal: str = CLOCK_NOT_COMPARED,
        not_written_refusal: str = HOUR_NOT_WRITTEN,
        ask_refusal: str = HOUR_TO_ASK,
        pass_unchecked: bool = False,
    ) -> None:
        self._inner = inner
        self._user_input = user_input
        self._today = today
        self._declared = declared
        self._readers = readers
        self._canonical = canonical
        self._refusal = refusal
        self._unchecked_refusal = unchecked_refusal
        self._not_written_refusal = not_written_refusal
        self._ask_refusal = ask_refusal
        self._pass_unchecked = pass_unchecked is True
        self._offered = offered
        # Only the mappings `held_calls` returns: a row of any other shape exempts nothing here.
        self._confirmed = confirmed_rows(
            [row for row in confirmed_calls or () if isinstance(row, Mapping)],
            canonical=canonical)
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: Any) -> Any:
        if name in self._declared:
            confirmed = take_confirmed(self._confirmed, name, arguments, canonical=self._canonical)
            stopped = self._stop(name, arguments, confirmed)
            if stopped is not None:
                return stopped
        return await self._inner.execute(name, arguments)

    def _stop(self, name: str, arguments: Any, confirmed: bool) -> Optional[ToolResult]:
        """What this call gets instead of running, or ``None``."""
        try:
            reason = self._refuse(name, arguments, confirmed)
        except HourNotRead as to_ask:
            log.info("event=asked_clock_hour_to_ask tool=%s reason=%s", name, to_ask.reason)
            return HourToAsk(output="", ok=False, side_effect=False, error=self._ask_refusal,
                             call_time=to_ask.call_time)
        return None if reason is None else ToolResult(output="", ok=False, side_effect=False, error=reason)

    def _is_what_the_yes_was_to(self, name: str, arguments: Any) -> bool:
        """Does a call the person confirmed run on that yes? ``False`` sends it to the comparison: the yes says when
        too ("sim, mas às 16h"). A yes that says nothing about when is to what the assistant wrote, so a call at
        another hour, or an assistant's message the caller did not bring, raises :class:`HourNotRead`."""
        reading = _read("" if _is_absent(self._user_input) else self._user_input, self._offered)
        if reading.says_when or reading.doubt or reading.declines:
            return False
        spec, carried = self._declared[name], None
        if spec.hour and isinstance(arguments, Mapping):
            carried = _carried(arguments.get(spec.hour), loose=False)
        time = _call_time(carried, self._readers) if carried else None
        called = f"{time[0]:02d}:{time[1]:02d}" if time is not None else ""
        if carried and not self._pass_unchecked:
            if self._offered is None:
                raise HourNotRead(called, "offer_not_known")
            if reading.taken or (reading.offered and not any(time in meant_times(said) for said in reading.offered)):
                raise HourNotRead(called, "not_an_answer")
        _log_passed(name, _Passed("call", CONFIRMED))
        return True

    def _refuse(self, name: str, arguments: Any, confirmed: bool) -> Optional[str]:
        """Why this call must not run, or ``None``."""
        try:
            if confirmed and self._is_what_the_yes_was_to(name, arguments):
                return None
            div = divergence(name, arguments, self._user_input, today=self._today,
                             declared=self._declared, readers=self._readers,
                             pass_unchecked=self._pass_unchecked, offered=self._offered)
        except HourNotRead:
            raise
        except HourNotWritten as not_written:
            log.info("event=asked_clock_refused_at_execute tool=%s part=%s", name, not_written.part)
            return self._not_written_refusal
        except Exception as exc:      # noqa: BLE001 — what was not compared did not agree
            if self._pass_unchecked:
                _log_passed(name, _Passed("call", _why_not_compared(exc)))
                return None
            log.warning("event=asked_clock_check_failed tool=%s error=%s — the call was refused",
                        name, type(exc).__name__)
            return self._unchecked_refusal
        if div is None:
            return None
        log.info("event=asked_clock_refused_at_execute tool=%s part=%s", name, div.part)
        try:
            return self._refusal(div) or self._unchecked_refusal
        except Exception:      # noqa: BLE001 — a sentence that breaks does not run the call
            return self._unchecked_refusal

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's, as in the other wrappers of this package."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
