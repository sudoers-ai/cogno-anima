"""Which of three languages a short reply is written in — with no model and no `langdetect`.

`langdetect` is unstable on short text, and a second model would make the check as noisy as
what it measures. This counts words that belong to ONE of the three languages (function words
and the vocabulary of the invented studio), plus one point for a letter, a mark or an ending only
that language writes. It answers only when a language has a point, and twice as many as the next.

`None` is "not decided", and it FAILS a language check. A suite that uses it also counts those
in `meta["language_undecided"]`: when that number is not zero the suspect is this instrument,
not the model.

The word lists are the data under test, so they are in the languages they describe.
"""

from __future__ import annotations

import re

WORDS = {
    "pt": "é são foi será seria ficou fica tem têm temos tinha você vocês ele ela eles elas eu nós "
          "meu minha meus minhas seu sua seus suas nosso nossa nossos nossas esse essa esses essas "
          "isso isto aquilo não sim já ainda agora aqui hoje amanhã ontem também até mais muito "
          "muita bem bom boa só sem um uma uns umas das na nas nos num numa ao aos às à pelo pela "
          "pelos pelas com em e ou quando onde qual quais quem depois obrigado obrigada oi olá quer "
          "posso consigo conseguimos consegui enviei marquei terça terças quarta quinta sexta aula "
          "aulas turma turmas horário horários dia mensagem recepção oficina estúdio nenhum nenhuma "
          "mensagens pessoa custa desculpe avisei gente vou marcar "
          "neste nesta deste desta".split(),
    "es": "es fue será sería quedó queda hay tiene tienen tienes tenemos tenía usted ustedes él "
          "ella ellos ellas yo nosotros tú tu tus mi mis su sus nuestro nuestra nuestros nuestras "
          "ese esa esos esas eso esto sí ya todavía aún ahora aquí hoy mañana ayer también hasta "
          "más pero muy bien bueno buena sólo un una unos unas el la los las lo le les del al con "
          "en y cuando cuándo donde dónde cuál cuáles qué quién después gracias hola quieres quiere "
          "puedo puedes pude envié lunes martes miércoles jueves viernes clase clases horarios día "
          "días mensaje recepción taller estudio ningún ninguna sin mensajes persona cuesta siento "
          "listo avisé leer voy".split(),
    "en": "is are was were be been will would have had does did not yes you your we our they their "
          "she it its i my this that these those there here the an of on in at to from by with "
          "without and or but if until after before when where which what who how also only just "
          "very today tomorrow yesterday now thanks thank hi hello please want can could cannot may "
          "send sent booked opens open starts monday tuesday tuesdays wednesday thursday friday "
          "saturday sunday class classes room desk studio workshop message any one messages per "
          "costs cost sorry done told read calendar shall works know".split(),
}
#: Words two of the languages share, or that a reply in any of them may carry: they decide nothing,
#: so none of the lists above has one.
SHARED = frozenset(
    "a as no do dos da de para o os por me te se que son sala está confirmada confirmado "
    "registrada mas fui for so has he segunda sábado domingo recado grupo horario".split())
#: Per language, the words that belong to it and to neither of the others.
EXCL = {
    lang: frozenset(w for w in words
                    if not any(w in WORDS[other] for other in WORDS if other != lang))
    for lang, words in WORDS.items()
}
#: A word, and not the pronoun Portuguese hangs on a verb: the "lo" of "avisá-lo" is not Spanish.
_TOKEN = re.compile(r"(?<![^\W\d_]-)\b[^\W\d_]+", re.UNICODE)


def language_of(text: str) -> "str | None":
    """`"pt"`, `"es"`, `"en"`, or `None` when the text does not decide it."""
    low = (text or "").lower()
    words = _TOKEN.findall(low)
    score = {lang: sum(w in EXCL[lang] for w in words) for lang in EXCL}
    score["pt"] += bool(re.search("[ãõçêâà]", low))
    score["es"] += bool(re.search(r"[¿¡ñ]|ción\b", low))
    best, second = sorted(score, key=lambda lang: score[lang], reverse=True)[:2]
    return best if score[best] and score[best] >= 2 * score[second] else None
