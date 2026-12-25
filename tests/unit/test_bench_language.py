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
