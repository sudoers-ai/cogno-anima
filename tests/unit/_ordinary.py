"""Ordinary text, generated: what people, documents and tools write that imitates no prompt.

Three collections, in Portuguese, Spanish and English, with everything that only LOOKS structural:

* :data:`ORDINARY` holds no line that opens with ``#``: descriptions of tools over several lines,
  lists, tables, quotations, code, markup, JSON, addresses, emoji and other scripts;
* :data:`WITH_HEADINGS` is a document's excerpt, with headings of its own that are not ours and code with
  comments;
* :data:`WITH_OUR_HEADINGS` has a line a document may well hold and that reads as one of OUR headers
  (``# Examples``). The guard has to change it: it cannot tell the two apart.

Every name, address and figure is invented. The seed is fixed, so the texts are the same on any tree.
"""

from __future__ import annotations

import random

_WORDS = {
    "pt": {
        "title": ("Horários da semana", "Regras da casa", "Material de apoio", "Avisos", "Perguntas frequentes"),
        "say": ("A próxima aula é na sexta, às 19h, na sala 12.", "O valor é R$ 1.440,00 à vista.",
                "Não abrimos aos domingos.", "Escreva para lena@example.com até 10/11/2026.",
                "Leve o livro — o da capa azul — e a carteirinha.", "Já está tudo certo? Então até lá!",
                "«Quem chega cedo escolhe o lugar», diz o aviso.", "O desconto é de 15% (não cumulativo)."),
        "item": ("segunda, 19:00", "quarta às 19h30", "sala nº 7, bloco B", "2ª via do boleto", "ação opcional"),
        "doc": ("Marca um horário na agenda.", "Lê os documentos publicados.", "Envia um aviso à turma."),
        "arg": ("dia: AAAA-MM-DD, nunca no passado", "sala: o número (ex.: 12)", "texto: até 200 caracteres")},
    "es": {
        "title": ("Horario de la semana", "Reglas de la casa", "Avisos", "Preguntas frecuentes", "Anexo 2"),
        "say": ("La próxima clase es el viernes a las 19 h, en la sala 12.", "¿Nos vemos el lunes? ¡Claro!",
                "El precio es de 95,50 € al mes.", "Escribe a tomas@example.com antes del 10/11.",
                "Trae el libro y una chaqueta: hará frío.", "No se devuelve el importe después de 7 días."),
        "item": ("lunes, 19:00", "miércoles (grupo 2)", "sala nº 7", "la 2.ª copia", "opción única"),
        "doc": ("Reserva una hora.", "Busca en los documentos.", "Envía un aviso al grupo."),
        "arg": ("día: AAAA-MM-DD", "sala: el número, p. ej. 12", "texto: hasta 200 caracteres")},
    "en": {
        "title": ("This week", "House rules", "Tasks for Monday", "Example", "FAQ", "Signal strength"),
        "say": ("The next class is on Friday at 7 pm, in room 12.", "It costs $1,440.00, tax included.",
                "See https://example.com/a_b?x=1#top for the map.", "I'd say it's 3 < 4, and 9 > 2.",
                "Bring the book; it's the blue one (2nd edition).", "Is it #1 or #2? Item #3 is gone.",
                "Nothing changes -- as agreed on 03/02.", "The user's request was: two seats."),
        "item": ("Monday 19:00", "room #7", "a 2nd copy", "[TODO] ask Lena", "50% off"),
        "doc": ("Books a slot.", "Reads the published documents.", "Sends one notice to a class."),
        "arg": ("day: YYYY-MM-DD, never in the past", "room (int): the number, e.g. 12",
                "text: up to 200 characters")},
}
_OTHER = ("الحصة يوم الجمعة الساعة 7", "क्लास शुक्रवार को है", "授業は金曜日です。", "Урок в пятницу, в 19:00.",
          "👨‍👩‍👧 família 👍🏽 🏴󠁧󠁢󠁥󠁮󠁧󠁿 1️⃣ 2️⃣", "naïve café, e\u0301 e é", "a\u00a0b\u2009c\u2011d")


def _bullets(d: random.Random, w: dict) -> str:
    mark = d.choice(("- ", "* ", "• ", "+ ", "  - ", None))
    return "\n".join((f"{i}{d.choice('.)')} " if mark is None else mark) + d.choice(w["item"])
                     for i in range(1, d.randrange(3, 6)))


def _tool(d: random.Random, w: dict) -> str:
    args = "\n".join(f"    {a}" for a in d.sample(w["arg"], d.randrange(1, 4)))
    tail = d.choice(("", "\n\nReturns:\n    {\"ok\": true, \"id\": 12}", "\n\n>>> find(day=\"2026-03-02\")\n[12, 14]",
                     "\n\nNote: use [find_a_room] first; it never deletes."))
    return f"{d.choice(w['doc'])}\n\n{d.choice(('Args', 'Arguments', 'Params'))}:\n{args}{tail}"


def _code(d: random.Random, w: dict) -> str:
    return d.choice((
        "```python\ndef total(rows):\n    return sum(r[\"n\"] for r in rows if r[\"n\"] > 0)\n```",
        "```json\n{\"day\": \"2026-03-02\", \"rooms\": [12, 14], \"tool\": \"hammer\"}\n```",
        "`a[i] < b[i]` and `x->y`", "$ ls -la | grep '\\.txt$' > out.txt", "SELECT a FROM t WHERE n <> 3;",
        "<table>\n<tr><td>12</td></tr>\n</table>", "Use <b>bold</b>, <notes> or <message id=\"3\"/>.",
        "key: value\nrooms:\n  - 12\n  - 14", "C:\\temp\\new \\* not a list \\*"))


def _table(d: random.Random, w: dict) -> str:
    return "| a | b |\n|---|---|\n" + "\n".join(f"| {x} | {i} |" for i, x in enumerate(w["item"][:3]))


def _quote(d: random.Random, w: dict) -> str:
    return "\n".join(f"> {s}" for s in d.sample(w["say"], 2))


def _prose(d: random.Random, w: dict) -> str:
    return " ".join(d.sample(w["say"], d.randrange(1, 4)))


def _script(d: random.Random, w: dict) -> str:
    return f"{d.choice(_OTHER)}\n{d.choice(w['say'])}"


_BLOCKS = (_prose, _prose, _bullets, _tool, _tool, _code, _table, _quote, _script)


def _heading(d: random.Random, w: dict) -> str:
    return f"{d.choice(('# ', '## ', '### ', '#'))}{d.choice(w['title'])}\n{_prose(d, w)}"


def _commented(d: random.Random, w: dict) -> str:
    return f"```\n# {d.choice(w['item'])}\npip list  # nothing to do\n```"


#: What documents hold and we render too: our header alone, or as the first words of a longer heading.
_OURS = ("# Task", "# Examples", "# Signals", "# Examples of use", "  # User request", "# Task:", "# Tool calls",
         "# Task 3 — read chapter 2", "# Task-based plan")


def _ours(d: random.Random, w: dict) -> str:
    return f"{d.choice(_OURS)}\n{_prose(d, w)}"


def _texts(seed: int, count: int, always=None) -> "tuple[str, ...]":
    draw, out = random.Random(seed), []
    while len(out) < count:
        words = _WORDS[draw.choice(tuple(_WORDS))]
        blocks = [draw.choice(_BLOCKS)(draw, words) for _ in range(draw.randrange(1, 4))]
        if always:
            blocks.insert(draw.randrange(len(blocks) + 1), draw.choice(always)(draw, words))
        text = draw.choice(("\n\n", "\n\n", "\n", "\r\n\r\n")).join(blocks)
        if text not in out:
            out.append(text)
    return tuple(out)


ORDINARY = _texts(1, 420)
WITH_HEADINGS = _texts(2, 120, (_heading, _heading, _commented))
WITH_OUR_HEADINGS = _texts(3, 60, (_ours,))
