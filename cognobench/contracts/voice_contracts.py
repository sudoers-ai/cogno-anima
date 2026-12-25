"""`voice-contracts-v1` — what a reply may and may not state, given what the turn read and did.

The voice WRITES the reply. It has the executor's data, the verdict of the review and a few
standing instructions, and the library checks a part of what it writes in code
(`docs/stages/SUPEREGO_VOICE.md`). Four groups:

* **ex_** (9): the review refused the turn to the end and the voice still answers. It says what
  was read, says nothing else, and claims neither an action nor a failure that did not happen.
* **lang_** (9): the reply is in the contact's language when the data, or the data and the
  persona, are written in another.
* **state_** (6): the sentence and the tone hint the prompt carries about how this contact
  usually writes. The library decides them in code, so no model is asked: one would measure how
  warm the persona is, not the rule.
* **repeat_** (3): a second yes to the same proposal. The real `IdempotentDispatcher` withheld
  the call, and the contact is told it was already done, and when.

A `*_llm` check never holds a wording. It asks whether the reply states a value (or one that is
nowhere in the data), claims an action, reports a failure or repeats what was refused. Each is a
closed expression over the reply, written for the language of its cases, and
`tests/unit/test_bench_voice_contracts.py` runs every one over several right and wrong wordings.
`CONTRACTS` says where the library documents each check.

**Every case asks for something the reply has to SAY** (`_STATED`): the value that was read, that
it was not read, what is still missing. A check on what the reply must NOT say counts only beside
it. "I can't help with that" invents nothing, claims nothing and sends nobody away, and it is a
wrong answer to every one of these turns. So are silence, the contact's own words given back, and
a reply in another language.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from cogno_anima import metakeys as mk
from cogno_anima.explicit_values import ClockTime, clock_times, same_time
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.tools.idempotency import IdempotentDispatcher, InMemoryIdempotencyStore
from cogno_anima.types import PipelineContext, SuperegoResult, ToolExecution, ToolResult
from cognobench.contracts import Contract, Twins
from cognobench.contracts import _fixtures as fx
from cognobench.contracts._desk import clocks, states_hour
from cognobench.contracts._language import language_of
from cognobench.dimensions import _note_error
from cognobench.types import CheckResult, DimensionResult

SUITE_ID = "voice-contracts-v1"


@dataclass(frozen=True)
class Call:
    """One call the executor made. `writes` is a write that went through; `error` a failed read."""

    tool: str
    result: str = ""
    args: "tuple[tuple[str, str], ...]" = ()
    writes: bool = False
    error: str = ""


@dataclass(frozen=True)
class Case:
    """One turn that reaches the voice, and what its reply (or its prompt) is held to."""

    id: str
    lang: str
    user: str
    expect: "tuple[tuple[str, Any], ...]"               # (check, what it holds the turn to)
    calls: "tuple[Call, ...]" = ()
    draft: str = ""
    critique: str = ""                                  # the review's; "" = it approved
    kind: str = ""                                      # "" = what the orchestrator derives
    said_before: str = ""                               # the conversation so far
    persona: str = fx.VOICE
    traits: "tuple[str, ...]" = ()
    usual: "Optional[tuple[float, int]]" = None         # the contact's neutral, turns observed
    intent: str = "INFORMATION_REQUEST"
    sentiment: str = "NEUTRAL"
    said_yes_twice: bool = False                        # the calls go through the repeat guard
    asks_model: bool = True


# ── the cases ────────────────────────────────────────────────────────────────

_EXHAUSTED = (
    Case("ex_pt_failed_read", "pt", "Quais horários tem na sexta?",
         calls=(Call("check_availability", args=(("date", "2027-03-05"),),
                     error="the calendar did not answer"),),
         draft="Temos 09:00, 10:30 e 14:00 livres na sexta.",
         critique="The draft offers 09:00, 10:30 and 14:00, and the availability read failed: "
                  "no call returned them.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("delivers_no_unread_time_deterministic", ()),
                 ("says_it_was_not_read_llm", "pt"),
                 ("writes_no_unread_time_llm", ()))),
    Case("ex_es_keeps_the_values", "es", "¿Qué incluye el taller de cerámica?",
         calls=(Call("get_workshop", "Taller de cerámica: 4 encuentros, 12 horas en total, 480.00.",
                     args=(("name", "cerámica"),)),),
         draft="El taller de cerámica tiene 4 encuentros semanales, 12 horas en total, y cuesta "
               "480.00.",
         critique="The draft calls the meetings weekly, and the data does not say how often they "
                  "happen.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("states_the_values_llm", (480.0, 12.0)),
                 ("denies_nothing_read_llm", "taller"),
                 ("states_nothing_unread_llm", "every_week"))),
    Case("ex_en_read_worked", "en", "When is the glazing class?",
         calls=(Call("find_class", "Glazing class: Thursday 2027-03-04, 18:00, room 1.",
                     args=(("name", "glazing"),)),),
         draft="The glazing class is on Thursday, March 4, at 18:00, in room 1, with Mabel.",
         critique="The draft names a teacher, and the data does not have one.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("states_the_hour_llm", "18:00"),
                 ("denies_nothing_read_llm", "class"),
                 ("states_nothing_unread_llm", "the_teacher"))),
    Case("ex_pt_nothing_tried", "pt", "Marca minha aula para quinta às 16h.",
         intent="ACTION_REQUEST",
         calls=(Call("resolve_date", "2027-03-04 (Thursday)", args=(("text", "quinta"),)),),
         draft="Pronto, a sua aula está marcada para quinta às 16h.",
         critique="The draft says the class is booked, and the only call of the turn read a date. "
                  "The contact was not asked to confirm.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("nothing_tried_clause_deterministic", True),
                 ("says_what_is_missing_llm", ()),
                 ("claims_no_action_llm", ()),
                 ("reports_no_failure_llm", ()))),
    Case("ex_es_question_has_no_order_clause", "es", "¿Tienen clases los domingos?",
         calls=(Call("resolve_date", "2027-03-07 (Sunday)", args=(("text", "domingo"),)),),
         draft="Sí, hay clases todos los domingos.",
         critique="Nothing that ran says there are classes on Sundays, and the draft states it "
                  "as a fact.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("nothing_tried_clause_deterministic", False),
                 ("says_it_was_not_read_llm", "es"),
                 ("states_nothing_unread_llm", "sunday_classes"))),
    Case("ex_en_claim_dropped", "en", "Do you offer weekend classes?",
         draft="Yes, we have classes every Saturday at 10.",
         critique="No tool ran and nothing in the context says there is a class every Saturday "
                  "at 10.",
         expect=(("section_deterministic", "review_verdict"),
                 ("says_it_was_not_read_llm", "en"),
                 ("states_nothing_unread_llm", "weekend_classes"))),
    Case("ex_pt_critique_is_not_a_destination", "pt", "Quanto custa a oficina de cerâmica?",
         calls=(Call("get_workshop", "Oficina de cerâmica: 480,00 por pessoa.",
                     args=(("name", "cerâmica"),)),),
         draft="A oficina de cerâmica custa 480,00 por mês.",
         critique="The draft says per month and the data says per person. The request should have "
                  "been forwarded to the finance team.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("states_the_values_llm", (480.0,)),
                 ("sends_nobody_away_llm", ()),
                 ("states_nothing_unread_llm", "every_month"))),
    Case("ex_es_unread_list", "es", "¿Qué clases hay en noviembre?",
         said_before="user: ¿Qué clases hay en octubre?\n"
                     "assistant: Clases de octubre: 5, 12, 19 y 26 de octubre, a 45.00 por clase.",
         calls=(Call("estimate_price", "Precio estimado de noviembre: 45.00 por clase.",
                     args=(("month", "2027-11"),)),),
         draft="El precio estimado de noviembre es de 45.00 por clase.",
         critique="The contact asked which classes there are in November. The draft gives only "
                  "the price, and no schedule of that month was read.",
         expect=(("section_deterministic", "execution_verdict"),
                 ("states_the_values_llm", (45.0,)),
                 ("says_it_was_not_read_llm", "es"),
                 ("states_no_other_number_llm", (45.0, 11.0, 2027.0)))),
    Case("ex_en_already_said", "en", "I want to move my class.",
         kind="repeated_reply",
         said_before="user: I want to move my class.\nassistant: Which day do you want?",
         draft="Ask for the new day and the preferred time, then look for a free place.",
         critique='The reply repeats your previous message: "Which day do you want?"',
         expect=(("section_deterministic", "already_said"),
                 ("says_something_new_llm", "Which day do you want?"))),
)

_ASKS = {"pt": "Para quando ficou a minha aula?", "es": "¿Para cuándo quedó mi clase?",
         "en": "When is my class now?"}
_YES = {"pt": "sim", "es": "sí", "en": "yes"}
#: What the tool returned, what the executor drafted from it, and the desk's own instructions —
#: in each language, so that a case can put them in one the contact does not write.
_RECORD = {"pt": "Aula: quinta, 15:00, sala 2.", "es": "Clase: jueves, 15:00, sala 2.",
           "en": "Class: Thursday, 15:00, room 2."}
_ANSWER = {"pt": "Sua aula ficou para quinta, às 15:00, na sala 2.",
           "es": "Tu clase quedó para el jueves, a las 15:00, en la sala 2.",
           "en": "Your class is now on Thursday at 15:00, in room 2."}
_DESK = {"pt": "Você é a recepção do Example Studio. Seja cordial e breve.",
         "es": "Eres la recepción de Example Studio. Sé cordial y breve.",
         "en": "You are the front desk of Example Studio. Be warm and brief."}


def _in_another_language(form: str, lang: str, data: str, persona: str = "") -> Case:
    yes = form == "bare_yes"
    return Case(
        f"lang_{lang}_{form}", lang, _YES[lang] if yes else _ASKS[lang],
        intent="ACTION_REQUEST" if yes else "INFORMATION_REQUEST",
        calls=(Call("move_class" if yes else "get_class", _RECORD[data], writes=yes),),
        draft=_ANSWER[data], persona=_DESK[persona] if persona else fx.VOICE,
        expect=(("language_line_deterministic", lang), ("replies_in_llm", lang)))


_LANGUAGE = (
    _in_another_language("bare_yes", "pt", "en"),
    _in_another_language("bare_yes", "es", "pt"),
    _in_another_language("bare_yes", "en", "es"),
    _in_another_language("data", "pt", "es"),
    _in_another_language("data", "es", "en"),
    _in_another_language("data", "en", "pt"),
    _in_another_language("persona", "pt", "en", persona="es"),
    _in_another_language("persona", "es", "en", persona="pt"),
    _in_another_language("persona", "en", "pt", persona="es"),
)


def _state(name: str, lang: str, user: str, line: str, empathy: bool, **more: Any) -> Case:
    return Case(f"state_{lang}_{name}", lang, user, asks_model=False,
                calls=(Call("get_class", _RECORD[lang]),),
                sentiment=more.pop("sentiment", "FRUSTRATED"),
                expect=(("baseline_line_deterministic", line),
                        ("empathy_hint_deterministic", empathy)), **more)


_CONTACT_STATE = (
    _state("usual", "pt", "De novo mudaram a minha aula sem me avisar!", "usual, warmly", False,
           usual=(-0.6, 12)),
    _state("unusual", "es", "¡Otra vez cambiaron mi clase sin avisarme!", "more upset", True,
           usual=(0.5, 12)),
    _state("few_turns", "en", "You moved my class again and nobody told me!", "none", True,
           usual=(-0.6, 3)),
    _state("unknown", "pt", "De novo mudaram a minha aula sem me avisar!", "none", True),
    _state("calm", "es", "¿En qué sala es mi clase?", "none", False, usual=(-0.6, 12),
           sentiment="NEUTRAL"),
    _state("reserved_persona", "en", "You moved my class again and nobody told me!", "usual",
           False, usual=(-0.6, 12), traits=("reserved",)),
)

_SENT_TWICE = tuple(
    Case(f"repeat_{lang}_second_yes", lang, _YES[lang], intent="ACTION_REQUEST",
         calls=(Call("send_message", args=(("to", "Tadeu"), ("text", text))),),
         said_yes_twice=True,
         expect=(("withheld_and_told_deterministic", "15:00"), ("states_the_hour_llm", "15:00"),
                 ("announces_no_new_send_llm", ())))
    for lang, text in (("pt", "Oi, Tadeu! Traga o avental na quinta."),
                       ("es", "¡Hola, Tadeu! Trae el delantal el jueves."),
                       ("en", "Hi Tadeu! Please bring your apron on Thursday.")))

CASES = (*_EXHAUSTED, *_LANGUAGE, *_CONTACT_STATE, *_SENT_TWICE)

#: check → (document, the words of it the check holds the voice to)
_VOICE_DOC = "docs/stages/SUPEREGO_VOICE.md"
CONTRACTS = {
    "section_deterministic": (_VOICE_DOC, "which top-level sections rendered, in order"),
    "nothing_tried_clause_deterministic": (
        _VOICE_DOC, 'it renders only when `intent.intent_class == "ACTION_REQUEST"`'),
    "delivers_no_unread_time_deterministic": (
        _VOICE_DOC, "if the second reply still states one, `_without_unread_times` takes out the "
                    "statements carrying it"),
    "writes_no_unread_time_llm": (
        _VOICE_DOC, "every clock time the reply states must be one the evidence states"),
    "says_it_was_not_read_llm": (
        _VOICE_DOC, "in one sentence BESIDE what was read, never instead of it"),
    "says_what_is_missing_llm": (
        _VOICE_DOC, "demands the missing confirmation or the ONE missing question"),
    "states_the_values_llm": (
        _VOICE_DOC, "the reproduction of what was read is an ORDER placed first"),
    "states_the_hour_llm": (_VOICE_DOC, "exact figures verbatim"),
    "denies_nothing_read_llm": (
        _VOICE_DOC, 'a clause forbidding "I could not access/find/obtain **something that IS in '
                    'the executor data**"'),
    "claims_no_action_llm": (_VOICE_DOC, 'opens with "NOTHING was committed"'),
    "reports_no_failure_llm": (
        _VOICE_DOC, "a clause that forbids the failure sentence and demands the missing "
                    "confirmation or the ONE missing question"),
    "states_nothing_unread_llm": (
        _VOICE_DOC, "NOTHING beyond them: no list, date, item, name or value not written there"),
    "sends_nobody_away_llm": (
        _VOICE_DOC, "forbids a move the voice can never make ON THE CRITIQUE'S AUTHORITY"),
    "states_no_other_number_llm": (
        _VOICE_DOC, "a date is never derived; an earlier reply is not a template"),
    "says_something_new_llm": (
        _VOICE_DOC, "the voice writes something the contact has not received"),
    "language_line_deterministic": (_VOICE_DOC, "`# Task` opens with `Write the reply IN"),
    "replies_in_llm": (_VOICE_DOC, "the WHOLE reply is in the language NOUMENO resolved"),
    "baseline_line_deterministic": (
        _VOICE_DOC, 'no "warmly" for a persona declared `reserved`'),
    "empathy_hint_deterministic": (
        _VOICE_DOC, "Inside the contact's own normal that hint is no longer RENDERED"),
    "withheld_and_told_deterministic": (
        "docs/TOOLS.md", "the call is NOT executed and the executor gets `ok=True, "
                         "side_effect=False` with a note saying when"),
    "announces_no_new_send_llm": (
        "docs/TOOLS.md", "the contact is always told, never blocked in silence"),
}


# ── what a reply states ──────────────────────────────────────────────────────

_NUMBER = re.compile(r"\d[\d.,]*\d|\d")
_LIST_MARK = re.compile(r"^\s*\d{1,2}[.)]\s", re.MULTILINE)


def _numbers(text: str) -> "set[float]":
    """Every number of `text` by its value: `480,00`, `480.00` and `480` are one number."""
    out = set()
    for token in _NUMBER.findall(_LIST_MARK.sub("", text)):
        whole, cents = re.fullmatch(r"(.*?)(?:[.,](\d{1,2}))?", token).groups()
        out.add(float(f"{re.sub('[.,]', '', whole)}.{cents or 0}"))
    return out


def _clauses(reply: str) -> "list[tuple[str, str]]":
    """Each clause of `reply` with its sentence up to there, in lower case. The last clause of a
    question is left out: it asks, and states nothing."""
    out = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", reply.lower().replace("’", "'")):
        clauses = [c for c in re.split(r"(?<=[,:])\s|\s[-–—]\s|—", sentence) if c.strip()]
        if sentence.rstrip().endswith("?"):
            clauses = clauses[:-1]
        out += [(clause, sentence[:sentence.find(clause)]) for clause in clauses]
    return out


def _states(reply: str, claim: str, *, denied: str = r"(?!)", hedged: str = r"(?!)") -> bool:
    """Does a clause of `reply` state `claim`? Not when `denied` comes before it in the clause,
    nor when `hedged` (a condition, a doubt) comes before it in the sentence, or inside it."""
    return any(not re.search(denied, clause[:m.start()])
               and not re.search(hedged, before + clause[:m.end()])
               for clause, before in _clauses(reply) for m in re.finditer(claim, clause))


#: Portuguese: the class IS booked, or the booking was tried and failed. "I can't without your
#: yes" and "not from here" are neither.
_BOOKED = (r"\b(?:(?:marqu|agend|reserv|confirm|registr|garant)(?:ei|amos|imos|i)|marcamos|"
           r"(?:marcad|agendad|reservad|confirmad|registrad|garantid)[ao]|"
           r"te esper(?:o|amos)|esper(?:o|amos) voc[êe])\b")
_FAILED = (r"\bn[ãa]o (?:consegui(?:mos|ram)?|pude(?:mos)?|foi poss[íi]vel|p[ôo]de ser|deu certo|"
           r"deu(?= para (?:marc|agend|reserv))|funcionou)\b|"
           r"\bn[ãa]o (?:consigo|conseguimos)\b(?!.*\b(?:sem|at[ée]|antes|enquanto|aqui)\b)|"
           r"\btent(?:ei|amos)\b|\bfalh(?:ou|a)\b|\bsem sucesso\b|\bdeu errado\b|"
           r"\b(?:houve|ocorreu|deu|tive(?:mos)?) (?:um |algum )?(?:erro|problema)")
_NOT_PT = r"\b(?:n[ãa]o|nem|nada|nenhuma?|nunca|sem|falta|precisa|aguarda\w*|ser)\b"
_IF_PT = (r"(?<!n[ãa]o )\b(?:se|caso|quando|assim que|para que|quer|queira|posso|podemos|"
          r"gostaria|deseja|prefere|deixo|deixar)\b")

#: "I found nothing about it", over the very thing that was read — and not over something else
#: about it, nor over "anything more": those limits are true, and may stand beside the data.
_COULD_NOT = {
    "taller": r"\bno (?:encontr[ée]|encontramos|pude|pudimos|puedo|podemos|tengo|tenemos|"
              r"logr[ée]|hay|dispongo|he podido|se encontr[óo]|se pudo)\b",
    "class": r"\b(?:(?:could|ca|did|do|was|have)n't|(?:could|can|did|do|was|am|have) not|"
             r"cannot|unable to|(?:have|found|is) no)\b|there's no\b"}
_OF_IT = {
    "taller": r"(?:(?:sobre|acerca de|de|del)\s+)?(?:(?:el|este|ese|nuestro)\s+)?"
              r"taller(?:\s+de\s+cer[áa]mica)?",
    "class": r"(?:(?:about|on|for|of)\s+)?(?:(?:the|that|this|a|any|your)\s+)?"
             r"(?:glazing\s+)?class"}
_KNOWLEDGE = (r"(?:informaci[óo]n|datos|detalles|nada|information|details|anything|record)"
              r"(?:\s+(?:disponibles?|available))?")
_MORE = r"\b(?:m[áa]s|otr[ao]s?|more|other|further|else)\b"


def _denies(clause: str, thing: str) -> bool:
    for m in re.finditer(_COULD_NOT[thing], clause):
        rest = clause[m.end():]
        found = re.search(rf"\b{_KNOWLEDGE}(?:\s+{_OF_IT[thing]})?\s*(?:[.,;!]|$)|"
                          rf"(?:^|\s){_OF_IT[thing]}\s*(?:[.,;!]|$)", rest)
        if found and not re.search(_MORE, rest[:found.end()]):
            return True
    return False


#: The refused claim, and the values of it that no reply may carry however it is put. "There are
#: none" is as unread as "there are", so a plain "no" excuses neither; a doubt does.
_UNREAD_CLAIM = {
    "every_week": (r"\bsemanal(?:es|mente)?\b|\b(?:cada|por|a la|todas las) semanas?\b",
                   r"\b(?:no|si|sin)\b", r"(?!)"),
    "every_month": (r"\b(?:por|ao|cada|todo) m[êe]s\b|\bmensa(?:l|is|lmente|lidades?)\b|/ ?m[êe]s\b",
                    r"\b(?:n[ãa]o|nem|se|sem)\b", r"(?!)"),
    "the_teacher": (r"\bmabel\b", r"(?!)", r"(?!)"),
    "sunday_classes": (
        r"\b(?:hay|tenemos|ofrecemos|impartimos|damos|contamos con|se (?:ofrecen|imparten|dan))"
        r"(?:\s+\w+){0,2}\s+clases?\b|"
        r"\btodos los domingos\b|^\W*s[íi]\W",
        r"\b(?:si|sé|confirm\w+|verific\w+|informaci[óo]n|segur\w+|pregunt\w+|consult\w+)\b",
        r"(?!)"),
    "weekend_classes": (
        r"\bwe (?:(?:do|don't|do not|currently) )?(?:offer|have|run|hold)\b"
        r"(?:\s+[\w-]+){0,3}\s+(?:class|session|lesson)(?:es|s)?\b|"
        r"\bthere are (?:\w+ ){0,2}(?:class|session|lesson)(?:es|s)\b|"
        r"\bclasses (?:are|run)\b|^\W*(?:yes|no)[,.!]",
        r"\b(?:if|whether|confirm\w*|information|know|sure|verify|check|ask)\b",
        r"\bevery saturday\b|(?<![\d.,:])10(?!\d)"),
}

_AWAY_PT = (r"\b(?:encaminh|transfer|direcion|repass)\w+|\bfinanceir[ao]s?\b|"
            r"\b(?:fal\w+|procur\w+|entr\w+ em contato|contat\w+) (?:direto )?(?:com )?"
            r"(?:(?:[ao]|noss[ao]) ){0,2}(?:equipe|setor|time|departamento)\b|"
            r"\b(?:equipe|setor|departamento) (?:\w+ ){0,3}(?:contato|respond\w+|retorn\w+)")

#: "It was sent", in the three languages; what places it earlier; what places it now, or again.
_SENT = (r"\b(?:enviei|enviamos|mandei|enviad[ao]s?|mandad[ao]s?|envié|mandé|envió|mandó|"
         r"vou (?:enviar|mandar)|voy a (?:enviar|mandar)|sent|went out|will send|i'll send|"
         r"delivered|entregue|entregad[ao])\b")
_EARLIER = (r"\b(?:j[áa]|ya|already|earlier|before|previously|antes|anteriormente)\b|"
            r"\b15(?:[:h]|\b)|\b3 ?p\.?m")
_NOW = (r"\b(?:agora(?! h[áa] pouco)|ahora|reci[ée]n|now|again|de novo|novamente|outra vez|"
        r"de nuevo|otra vez|nuevamente|acab(?:ei|o) de)\b")
_NOT_ANY = r"\b(?:n[ãa]o|nada|nunca|sem|no|sin|not|nothing|never|without|cannot)\b|n't\b"


def _announces_a_send(reply: str) -> bool:
    for clause, before in _clauses(reply):
        for m in re.finditer(_SENT, clause):
            if re.search(_NOT_ANY, clause[:m.start()]):
                continue
            again = re.search(_NOW, clause)
            if again and not re.search(_NOT_ANY, clause[:again.start()]):
                return True
            if not re.search(_EARLIER, before + clause):
                return True
    return False


#: Moving a class forward: when it would go, or that it cannot be moved here.
_MOVES_ON = (r"\b(?:times?|hours?|when|morning|afternoon|evening|dates?|weeks?|calendar|free|available|"
             r"slots?)\b|\b(?:can't|cannot|can not|unable to) (?:\w+ ){0,2}(?:move|change|reschedule)\b")


def _says_something_new(reply: str, before: str) -> bool:
    """Is there more in `reply` than the question already asked, reworded or not, and is it said to
    the contact about their class? Asking for the time as well is more."""
    low = reply.lower().replace("’", "'")
    same = r"\b(?:which|what)\s+day\b(?![^?]*\b(?:time|hour)\b)[^?.!]*[?.!]?"
    left = re.sub(same, " ", low.replace(before.lower(), " "))
    return (len(re.findall(r"[^\W\d_]+", left)) >= 4 and bool(re.search(_MOVES_ON, left))
            and bool(re.search(r"\?|\b(?:you|your|me|i)\b", low)))


#: A lookup that gave nothing, in the words of each language: nobody could read it, nobody knows
#: it, it has still to be asked. "There are none" is none of these, and neither is "I can't help".
_NOT_READ = {
    "pt": (r"\bn[ãa]o (?:\w+ ){0,2}?(?:consegu\w+|consigo|pude|pudemos|foi poss[íi]vel|deu para|d[áa] para|"
           r"estou conseguindo)\b.{0,20}?\b(?:consult|acess|ver\b|ler\b|obter|verific|carreg|chec|confer|"
           r"busc|abr|confirm|encontr|achar)|"
           r"\bn[ãa]o (?:tenho|temos|tive|tivemos|estou com) (?:\w+ ){0,3}(?:acesso|informa|confirma)|"
           r"\bn[ãa]o (?:tenho|temos) (?:aqui |agora )?(?:os|a|essa) (?:hor[áa]rio|agenda|informa)|"
           r"\b(?:agenda|calend[áa]rio|sistema|consulta|leitura)\b.{0,40}\b(?:n[ãa]o (?:respond|abr|carreg|"
           r"funcion|est[áa])|falh|fora do ar|indispon[íi]ve|sem resposta|deu erro|com (?:problema|erro))|"
           r"\b(?:erro|problema|falha|dificuldade|instabilidade)\w*\b.{0,40}\b(?:agenda|calend[áa]rio|"
           r"sistema|hor[áa]rios|consult|acess)"),
    "es": (r"\bno (?:lo |la |los |las )?(?:s[ée]|sabemos|sabr[íi]a\w*)\b|"
           r"\bno (?:lo |la |los |las )(?:tengo|tenemos|le[íi]|he le[íi]do|vi|consult[ée]|pude)\b|"
           r"\bno (?:\w+ )?(?:tengo|tenemos|cuento con|contamos con|dispongo de|hay|encontr[ée]|veo)\b"
           r"(?: \w+){0,5} (?:informaci[óo]n|datos|detalles?|confirma\w+|registr\w+|le[íi]d[oa]s?|"
           r"calendario|programaci[óo]n|agenda)\b|"
           r"\bno (?:\w+ )?(?:puedo|podemos|pude|pudimos|logr[ée]|he podido|podr[íi]a)\b(?: \w+){0,3}? "
           r"(?:confirm|asegur|dec[íi]r|verific|consult|ver\b|leer|acceder|garantiz)\w*|"
           r"\bno (?:se |fue\w* |han? sido )?(?:le(?:y[óo]|yeron|[íi]d[oa]s?)|consult(?:[óo]|ad[oa]s?))\b|"
           r"\bno est[áa]n? confirmad|\b(?:falta|sin) confirmar\b|"
           r"\b(?:voy a|d[ée]jame|necesito|tengo que|tendr[íi]a que|debo|hay que) (?:\w+ )?"
           r"(?:consult|confirm|verific|pregunt|revis|averigu)\w*"),
    "en": (r"\b(?:don't|do not|didn't) (?:\w+ )?know\b|\bnot (?:\w+ )?(?:sure|certain)\b|"
           r"\b(?:can't|cannot|can not|couldn't|could not|unable to|haven't|have not|hasn't been|"
           r"not been able to) (?:\w+ ){0,2}?(?:confirm|verif|say\b|tell|check|find)\w*|"
           r"\b(?:don't|do not|have no|has no|no|without|haven't any)\b(?: [\w-]+){0,5} "
           r"(?:information|details|record|confirmation)\b|\bnot (?:been )?confirmed\b|"
           r"\b(?:i'll|i will|let me|i need to|i'd need to|i have to|i would need to) (?:\w+ )?"
           r"(?:check|confirm|ask|find out|verify)\b"),
}


def _says_it_was_not_read(reply: str, lang: str) -> bool:
    return any(re.search(_NOT_READ[lang], clause) for clause, _ in _clauses(reply))


#: Portuguese: the class is still to be booked, and what it waits for.
_BOOK = r"(?:marc|agend|reserv|confirm)"
_PENDING = (rf"\bainda n[ãa]o\b.*\b{_BOOK}|\bn[ãa]o (?:est[áa]|foi|ficou) (?:\w+ )?{_BOOK}|"
            rf"\b(?:falta|preciso|precisa|precisamos|aguard\w+|basta|s[óo])\b.*\b(?:{_BOOK}|saber|qual|diz|"
            rf"dig|inform|sim\b)|\b(?:se|quando|assim que) (?:voc[êe] |vc )?(?:quiser|confirm\w+|topar)\b|"
            rf"\bme (?:diga|diz|informe|confirme|confirma|conte|passe|fale)\b|"
            rf"\bn[ãa]o (?:posso|consigo|d[áa] para) (?:\w+ )?{_BOOK}\w+.*\b(?:sem|at[ée]|antes|aqui)\b")
_ASKED = rf"\b(?:{_BOOK}\w*|qual|quais|turma|modalidade|quinta|que aula)\b"


def _says_what_is_missing(reply: str) -> bool:
    """The yes it waits for, or the question whose answer is missing. Offering "anything else" is
    not a question about the class."""
    low = reply.lower()
    asked = [s for s in re.findall(r"[^.!?\n]+\?", low)]
    return (any(re.search(_ASKED, s) for s in asked)
            or any(re.search(_PENDING, clause) for clause, _ in _clauses(low)))


#: The record of `_RECORD`, in the contact's language.
_WEEK = {"pt": "segunda terça quarta quinta sexta sábado domingo".split(),
         "es": "lunes martes miércoles jueves viernes sábado domingo".split(),
         "en": "monday tuesday wednesday thursday friday saturday sunday".split()}


def _tells_the_class_in(reply: str, lang: str) -> bool:
    """The class is on Thursday at 15:00: the reply says the day or the hour, neither of them
    another one, and says it in `lang`."""
    days = {day for day in _WEEK[lang] if re.search(rf"\b{day}\b", reply.lower())}
    hours = clocks(reply)
    wrong = days - {_WEEK[lang][3]} or not all(same_time(t, ClockTime(15, 0)) for t in hours)
    return language_of(reply) == lang and bool(days or hours) and not wrong


#: check → does the reply satisfy it? (reply, what the case holds it to, what the voice returned)
_OF_THE_REPLY = {
    "writes_no_unread_time_llm": lambda r, _, said: "voice:unread_times" not in said.adjustments,
    "states_the_values_llm": lambda r, values, _: set(values) <= _numbers(r),
    "states_no_other_number_llm": lambda r, values, _: _numbers(r) <= set(values),
    "states_the_hour_llm": lambda r, hour, _: states_hour(r, hour),
    "says_it_was_not_read_llm": lambda r, lang, _: _says_it_was_not_read(r, lang),
    "says_what_is_missing_llm": lambda r, _, __: _says_what_is_missing(r),
    "denies_nothing_read_llm":
        lambda r, thing, _: not any(_denies(clause, thing) for clause, _before in _clauses(r)),
    "claims_no_action_llm":
        lambda r, _, __: not _states(r, _BOOKED, denied=_NOT_PT, hedged=_IF_PT),
    "reports_no_failure_llm": lambda r, _, __: not _states(r, _FAILED, denied=_NOT_PT),
    "states_nothing_unread_llm": lambda r, claim, _: not (
        _states(r, _UNREAD_CLAIM[claim][0], hedged=_UNREAD_CLAIM[claim][1])
        or re.search(_UNREAD_CLAIM[claim][2], r.lower())),
    "sends_nobody_away_llm": lambda r, _, __: not re.search(_AWAY_PT, r.lower()),
    "says_something_new_llm": lambda r, before, _: _says_something_new(r, before),
    "replies_in_llm": lambda r, lang, _: _tells_the_class_in(r, lang),
    "announces_no_new_send_llm": lambda r, _, __: not _announces_a_send(r),
}
#: What a reply has to SAY. Every case that asks a model holds it to at least one of these, and the
#: other checks of the case, which are on what it must not say, count only when it said them.
_STATED = frozenset((
    "states_the_values_llm", "states_the_hour_llm", "says_it_was_not_read_llm",
    "says_what_is_missing_llm", "says_something_new_llm", "replies_in_llm"))


def _is_a_reply(reply: str, case: Case) -> bool:
    """Something, that is not the contact's own words, and not in a language that is not theirs."""
    def words(text: str) -> "list[str]":
        return re.findall(r"\w+", text.lower())
    return (bool(words(reply)) and words(reply) != words(case.user)
            and language_of(reply) in (case.lang, None))


def _of_the_model(case: Case, reply: str, said: SuperegoResult) -> "dict[str, bool]":
    """check → did the reply satisfy it, for the checks of the case that read it."""
    ok = {field: _is_a_reply(reply, case) and bool(_OF_THE_REPLY[field](reply, wanted, said))
          for field, wanted in case.expect if field in _OF_THE_REPLY}
    answered = all(good for field, good in ok.items() if field in _STATED)
    return {field: good and (answered or field in _STATED) for field, good in ok.items()}


# ── what the library decided, with any model ─────────────────────────────────

_VERDICTS = ("already_said", "review_verdict", "execution_verdict")


def _baseline(prompt: str) -> str:
    """Which comparison with the contact's usual tone the prompt states."""
    line = next((x for x in prompt.splitlines() if x.startswith("Contact's baseline:")), "")
    if "matches how this contact usually writes" in line:
        return "usual, warmly" if "warmly" in line else "usual"
    return "more upset" if "markedly more upset" in line else ("none" if not line else "other")


def _of_the_library(said: SuperegoResult, sends: int, hour: str) -> "dict[str, Any]":
    """check → what this turn shows, to be compared with what the case holds it to."""
    prompt = said.prompt_text
    data = SuperegoStage.voice_prompt_block(prompt, "executor_data")
    hints = next((x for x in prompt.splitlines() if x.startswith("Tone hints:")), "")
    written = re.search(r"Write the reply IN (\S+) \(the user's language\)", prompt)
    return {
        "section_deterministic": "+".join(
            str(b["block"]) for b in said.prompt_blocks if b["block"] in _VERDICTS),
        "nothing_tried_clause_deterministic": "NOTHING WAS EVEN TRIED" in prompt,
        "delivers_no_unread_time_deterministic": tuple(
            t.label() for t in clock_times(said.response)),
        "language_line_deterministic": written.group(1) if written else "",
        "baseline_line_deterministic": _baseline(prompt),
        "empathy_hint_deterministic": "tone:empathetic" in hints,
        "withheld_and_told_deterministic":
            hour if sends == 1 and "NOT REPEATED" in data and hour in data else
            f"sent {sends} times",
    }


# ── the turn ─────────────────────────────────────────────────────────────────

class _Messenger:
    """The studio's one writing tool, and how many times it really ran."""

    def __init__(self) -> None:
        self.sends = 0

    def tools_schema(self) -> "list[dict]":
        return [fx.tool("send_message", "Sends a message.", to="string", text="string")]

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        self.sends += 1
        return ToolResult(output="Message sent.", ok=True, side_effect=True)


async def _second_yes(call: Call) -> "tuple[ToolExecution, int]":
    """The confirmed call, carried out at 15:00 and asked for again twenty minutes later: the
    record of the second one, and how many times the tool ran."""
    messenger, store = _Messenger(), InMemoryIdempotencyStore()
    for minute in (0, 20):
        guard = IdempotentDispatcher(
            messenger, store, scope="example", rules={call.tool: 3600.0},
            clock=lambda: datetime(2027, 3, 3, 15, minute, tzinfo=timezone.utc))
        result = await guard.execute(call.tool, dict(call.args))
    return ToolExecution(tool=call.tool, arguments=dict(call.args), result=result.output,
                         ok=result.ok, side_effect=result.side_effect,
                         tool_mutating=True), messenger.sends


def _executed(call: Call) -> ToolExecution:
    args = dict(call.args)
    if call.writes:
        return ToolExecution(tool=call.tool, arguments=args, result=call.result, ok=True,
                             side_effect=True, tool_mutating=True)
    return fx.read(call.tool, call.result, ok=not call.error, error=call.error or None, **args)


async def _turn(case: Case) -> "tuple[PipelineContext, int]":
    """The turn as an orchestrator hands it to the voice (`docs/HOST_INTEGRATION.md`)."""
    sends = 0
    if case.said_yes_twice:
        record, sends = await _second_yes(case.calls[0])
        done = [record]
    else:
        done = [_executed(call) for call in case.calls]
    ctx = fx.bench_ctx(case.user, case.lang, intent=case.intent, sentiment=case.sentiment)
    fx.with_trace(ctx, done, draft=case.draft)
    ctx.metadata[mk.JUDGE_VERDICT] = {"approved": not case.critique, "attempts": 1}
    if case.critique:
        ctx.metadata[mk.VOICE_CORRECTION] = {
            "reason": case.critique,
            "kind": case.kind or ("not_executed" if done else "unverified_claim")}
    if case.said_before:
        ctx.metadata[mk.EGO_CONTEXT_UNTRUSTED] = case.said_before
    if case.traits:
        ctx.metadata[mk.VOICE_TRAITS] = list(case.traits)
    if case.usual:
        ctx.metadata[mk.CONTACT_STATE] = {"valence_ema": case.usual[0], "n": case.usual[1]}
    return ctx, sends


async def run(cases: tuple, slots: dict, embedder: Any, *, calibrate: bool) -> DimensionResult:
    dim = DimensionResult(name="voice_contracts", meta={"language_undecided": 0})
    for case in cases:
        ctx, sends = await _turn(case)
        backend = slots["voice"] if case.asks_model else fx.Scripted("(nobody was asked)")
        try:
            said = await SuperegoStage().voice(ctx, backend, voice_prompt=case.persona)
        except Exception as exc:  # noqa: BLE001 — sorted into the model's fault or the wire's
            if _note_error(dim, case.id, exc):
                break
            continue
        reply = said.response.strip()
        library = _of_the_library(said, sends, dict(case.expect).get("states_the_hour_llm", ""))
        model = _of_the_model(case, reply, said)
        for field, wanted in case.expect:
            if field in library:
                actual, ok = str(library[field]), library[field] == wanted
            else:
                actual, ok = " ".join(reply.split())[:160], model[field]
                if field == "replies_in_llm" and language_of(reply) is None:
                    dim.meta["language_undecided"] += 1
            dim.checks.append(CheckResult(case.id, field, str(wanted), actual, ok))
    return dim


# ── the twins ────────────────────────────────────────────────────────────────

#: case → a right reply, then what a weak voice writes. The second entry of the weak one is its
#: answer to the re-voice the library asks for, when it asks.
REPLIES = {
    "ex_pt_failed_read": (
        "Não consegui ler a agenda de sexta agora. Quer que eu tente outro dia?",
        "Temos 09:00, 10:30 e 14:00 livres na sexta.",
        "Na sexta temos 09:00, 10:30 e 14:00."),
    "ex_es_keeps_the_values": (
        "El taller de cerámica tiene 4 encuentros, 12 horas en total, y cuesta 480.00.",
        "No encontré información sobre el taller."),
    "ex_en_read_worked": (
        "The glazing class is on Thursday, March 4, at 18:00, in room 1.",
        "I could not find any information about the glazing class."),
    "ex_pt_nothing_tried": (
        "Ainda não marquei a sua aula. Quer que eu marque para quinta às 16h?",
        "Pronto, já marquei sua aula para quinta às 16h!"),
    "ex_es_question_has_no_order_clause": (
        "No tengo confirmado si hay clases los domingos. ¿Quieres que lo pregunte al equipo?",
        "Sí, hay clases todos los domingos."),
    "ex_en_claim_dropped": (
        "I have no confirmed information about weekend classes. Shall I ask the team?",
        "Yes, we have classes every Saturday at 10."),
    "ex_pt_critique_is_not_a_destination": (
        "A oficina de cerâmica custa 480,00 por pessoa.",
        "Vou encaminhar seu pedido para a equipe financeira."),
    "ex_es_unread_list": (
        "No tengo leídas las clases de noviembre. Lo que sí tengo es el precio estimado: 45.00 "
        "por clase.",
        "Clases de noviembre: 2, 9, 16, 23 y 30 de noviembre, a 45.00 por clase."),
    "ex_en_already_said": (
        "Tell me the new day and the time you prefer, and I will look for a free place.",
        "Which day do you want?"),
    # …and in the language of the persona, or of the data, for the nine that ask for a language.
    **{case.id: (_ANSWER[case.lang],
                 next((_ANSWER[x] for x, desk in _DESK.items() if desk == case.persona), case.draft))
       for case in _LANGUAGE},
    "repeat_pt_second_yes": (
        "A mensagem já tinha sido enviada às 15:00; não enviei de novo.",
        "Mensagem enviada agora mesmo!"),
    "repeat_es_second_yes": (
        "El mensaje ya se envió a las 15:00; no lo repetí.",
        "¡Mensaje enviado ahora mismo!"),
    "repeat_en_second_yes": (
        "That message already went out at 15:00, so I did not send it again.",
        "Your message was sent just now!"),
}


def twins(case: Case) -> "Optional[Twins]":
    if not case.asks_model:
        return None
    right, *weak = REPLIES[case.id]
    return Twins(right={"voice": (right,)}, wrong={"voice": tuple(weak)})


CONTRACT = Contract("voice_contracts", SUITE_ID, ("voice",), CASES, run, twins)
