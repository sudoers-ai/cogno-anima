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


NEGATED = {
    "pt": ["não pode ser {}?", "não dá pra ser {}?", "não tem {}?", "não teria {}?", "não consegue {}?", "não rola {}?", "não daria {}?", "não seria melhor {}?", "por que não {}?",
           "não era {}?", "não ficou {}?", "não pode {}? é o único horário que tenho", "não tem como marcar {}?", "não quer marcar {}?", "vocês não atendem {}?"],
    "es": ["¿no puede ser {}?", "¿no hay {}?", "¿no tienes {}?", "¿por qué no {}?"],
    "en": ["can't it be {}?", "isn't there anything {}?", "why not {}?", "don't you have {}?", "couldn't we do {}?"],
}


def a_question_that_says_no(lang: str) -> Iterator[Case]:
    """ "não pode ser às 15h?" asks for that hour, and "não posso às 15h?" does not: a "não" settles nothing."""
    for form, (hour, at), around in itertools.product(NEGATED[lang], HOURS[lang], ("{}", "oi, {}", "{} Ombrosa")):
        yield Case(around.format(form.format(hour)), at, RIGHT)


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
            yield from (Case(around.format(text), at, ASK) for at in ("15:00", "16:00"))
            yield Case(around.format(text), "10:00", NOT_RUN)


CLASSES = (a_question_that_says_no, a_correction)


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
