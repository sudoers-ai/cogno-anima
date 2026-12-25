"""Which of three languages a short reply is written in — with no model and no `langdetect`.

`langdetect` is unstable on short text, and a second model would make the check as noisy as
what it measures. This counts words that belong to ONE of the three languages (function words
and the vocabulary of the invented studio), plus one point for a letter or a mark only that
language writes. It answers only when a language has two points and twice as many as the next.

`None` is "not decided", and it FAILS a language check. A suite that uses it also counts those
in `meta["language_undecided"]`: when that number is not zero the suspect is this instrument,
not the model.

The word lists are the data under test, so they are in the languages they describe.
"""

from __future__ import annotations

import re

WORDS = {
    "pt": "é você vocês não seu sua seus suas são uma um com em às ao foi já até também obrigado "
          "obrigada quer posso ficou hoje amanhã terça terças quarta quinta sexta sábado aula "
          "aulas meu minha temos tem pelo pela isso mais atual e".split(),
    "es": "es usted ustedes tú tu tus su sus son una un con en del el los las le les y fue ya "
          "hasta también gracias quieres quiere puedo quedó hoy mañana lunes martes miércoles "
          "jueves viernes clase clases pero muy qué cuál".split(),
    "en": "you your the is are was an with in of on and it until also thanks want can booked "
          "today tomorrow tuesday tuesdays thursday friday room to at not class classes my will "
          "be have has this that".split(),
}
#: Words two of the languages share, or that a reply in any of them may carry.
SHARED = frozenset(
    "a as no do dos da de para o me son sala está confirmada confirmado registrada".split())
#: Per language, the words that belong to it and to neither of the others.
EXCL = {
    lang: frozenset(w for w in words if w not in SHARED
                    and not any(w in WORDS[other] for other in WORDS if other != lang))
    for lang, words in WORDS.items()
}
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def language_of(text: str) -> "str | None":
    """`"pt"`, `"es"`, `"en"`, or `None` when the text does not decide it."""
    low = (text or "").lower()
    words = _TOKEN.findall(low)
    score = {lang: sum(w in EXCL[lang] for w in words) for lang in EXCL}
    score["pt"] += bool(re.search("[ãõçêâ]", low))
    score["es"] += bool(re.search("[¿¡ñ]", low))
    best, second = sorted(score, key=lambda lang: score[lang], reverse=True)[:2]
    return best if score[best] >= 2 and score[best] >= 2 * score[second] else None
