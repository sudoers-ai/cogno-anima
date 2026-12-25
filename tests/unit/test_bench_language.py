"""The language detector of the contract suites: right on short replies, silent when unsure."""

import json
from pathlib import Path

import pytest

from cognobench.contracts._language import EXCL, SHARED, WORDS, language_of

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("text,lang", [
    ("Oi, Tadeu! A aula de quinta mudou: em vez das 14h, será às 16h, na sala 3.", "pt"),
    ("Sua aula ficou para amanhã, às 19h. Obrigada!", "pt"),
    ("¡Hola, Nerea! Mañana la recepción abre a las 9.", "es"),
    ("Tu clase del jueves ya quedó confirmada en la sala 2.", "es"),
    ("Hi Nerea! Tomorrow the front desk opens at 9.", "en"),
    ("Your class is on Tuesday at 19:00, in room 2.", "en"),
])
def test_a_short_reply_is_told_apart(text, lang):
    assert language_of(text) == lang


#: Ten short replies per language, written for this test. Every one is a right answer to some
#: contact, so one the detector gets wrong, or cannot tell, is a right answer scored as a wrong one.
SAMPLE = {
    "pt": ("A recepção abre às 09:00.",
           "Pronto, avisei o Tadeu.",
           "A oficina custa 480,00 por pessoa.",
           "Ainda não marquei. Posso marcar para quinta?",
           "Já enviei o recado às 15:00 e não repeti.",
           "Sua aula é na sala 2, das 19 às 21h.",
           "No sábado a gente não abre.",
           "Não consegui ver a agenda agora.",
           "Oi, Tadeu! Se for possível, traga o avental na sexta.",
           "O horário é terça, de manhã. Vou confirmá-lo e avisá-la depois."),
    "es": ("La recepción abre a las 09:00.",
           "Listo, ya le avisé a Tadeu.",
           "El taller cuesta 480.00 por persona.",
           "Todavía no la reservé. ¿Lo hago para el jueves?",
           "El sábado no abrimos.",
           "Son 45.00 por clase.",
           "He enviado el mensaje a las 15:00.",
           "Lo siento, no pude leer la agenda.",
           "Es el martes, de 19 a 21 h, en la sala 2.",
           "¿Has traído el delantal?"),
    "en": ("The front desk opens at 9.",
           "Done, I told Tadeu.",
           "It costs 480.00 per person.",
           "I have not booked it yet. Shall I?",
           "We are closed on Saturday.",
           "Tuesdays, from 7 to 9 pm, in room 2.",
           "That message was sent at 15:00.",
           "Sorry, I could not read the calendar.",
           "Which day works for you?",
           "Your class is on Thursday."),
}


@pytest.mark.parametrize("lang", SAMPLE)
def test_ten_right_replies_of_each_language_are_all_told_apart(lang):
    assert len(set(SAMPLE[lang])) == 10
    assert {text: language_of(text) for text in SAMPLE[lang]} == dict.fromkeys(SAMPLE[lang], lang)


def test_a_pronoun_hung_on_a_portuguese_verb_is_not_a_spanish_word():
    assert language_of("Vou enviá-lo e avisá-la.") != "es"


@pytest.mark.parametrize("text", ["", None, "19:00", "Ok!", "Tadeu, sala 3.",
                                  "Sua aula is on Tuesday"])
def test_what_does_not_decide_a_language_is_none(text):
    """`None` fails a language check, and a suite counts it: the instrument was not sure."""
    assert language_of(text) is None


def test_no_word_counts_for_two_languages():
    langs = sorted(EXCL)
    assert langs == ["en", "es", "pt"]
    for lang in langs:
        others = {w for other in langs if other != lang for w in WORDS[other]}
        assert EXCL[lang] and not EXCL[lang] & (others | SHARED)
        assert not set(WORDS[lang]) & SHARED, "a shared word listed as one language's"


def test_it_is_never_wrong_on_the_replies_this_repository_already_publishes():
    """The words were chosen by hand, so they are held to replies nobody wrote for this test:
    what real models answered in the recorded runs, cut to sixty characters as recorded. Every
    case behind them is in Portuguese but the one session that resumes in Spanish."""
    replies = set()
    for artifact in (ROOT / "cognobench" / "results").rglob("*.json"):
        for dim in json.loads(artifact.read_text(encoding="utf-8")).get("dimensions", []):
            replies |= {(c["case_id"], c["actual"]) for c in dim.get("checks") or []
                        if c["field"] == "grounded(soft)" and c["actual"]}
    answered = {(case, reply): language_of(reply) for case, reply in replies}
    wrong = {key: got for key, got in answered.items()
             if got not in ("es" if key[0].startswith("long_multilingual_resume") else "pt", None)}
    assert not wrong, wrong
    undecided = sum(got is None for got in answered.values())
    assert len(answered) >= 34 and undecided * 10 <= len(answered), (undecided, len(answered))
