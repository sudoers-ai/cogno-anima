"""What a person SEES of a text: the same text without the characters no screen shows.

A person reads what is rendered; a program compares, matches and stores what was sent. The two are
the same text only when no character of it renders as nothing. A zero-width character inside a word
is invisible to the reader and still makes the word a different string, so a check that looks for
the word misses it, and a person who approves the text approves something they were not shown.
:func:`visible_text` reduces a text to its visible half. Apply it where the text ENTERS, before it
is checked, shown or stored, so every later reader has the same one.

What goes: the format characters (``Cf``: zero widths, the marks that turn the reading order, the
soft hyphen, the tags), the private use area, the control characters that are not white space, the
fillers and selectors Unicode asks every renderer to ignore. What stays, byte for byte: letters and
their accents (composed or not), punctuation, every space and line break, and emoji. No space is
turned into another: a no-break space is still a no-break space.

THE EMOJI RULE. Two invisible characters are part of a visible emoji, and stay only there:

* one variation selector (U+FE0E, U+FE0F) right after an emoji, or in a keycap (digit, U+FE0F,
  U+20E3);
* one joiner (U+200D) between two emoji, which is what makes a family or a profession ONE picture.

Anywhere else they go, and of several in a row one stays. The flags spelled with tag characters
(England, Scotland, Wales) become the black flag: a tag spells any text at all.

An unassigned code point is NOT dropped: the interpreter's Unicode table may be older than the
device that renders the text, and a new emoji is unassigned there.

This is not a guard against look-alikes: a letter of another alphabet is visible, so it stays.
"""

from __future__ import annotations

import unicodedata
from typing import Any

_JOINER, _KEYCAP = "\u200d", "\u20e3"
_SELECTORS = frozenset("\ufe0e\ufe0f")
#: Emoji outside the ranges of :func:`_is_emoji` (©, ®, ‼, ⁉, ™, ℹ, 〰).
_LONE_EMOJI = frozenset("\u00a9\u00ae\u203c\u2049\u2122\u2139\u3030")
#: What renders as nothing, or as a blank, and is not of a category dropped whole.
_IGNORED = frozenset(map(chr, (
    0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B, 0x180C, 0x180D, 0x180F, 0x2065, 0x2800, 0x3164,
    0xFFA0, *range(0xFE00, 0xFE10), *range(0xFFF0, 0xFFF9), *range(0xE0000, 0xE1000))))


def _is_emoji(ch: str) -> bool:
    return ("\U0001f000" <= ch <= "\U0001fbff" or ch in _LONE_EMOJI
            or ("\u2190" <= ch <= "\u32ff" and ch not in _IGNORED
                and unicodedata.category(ch) in ("So", "Sm")))


def visible_text(text: str) -> str:
    """``text`` without the characters no screen shows, by the module's rule.

    Idempotent, but not the identity on every honest text: a script that shapes its letters with
    joiners loses them (the Persian U+200C, the Hindi U+200D), and so do the Arabic signs Unicode
    files as format characters (U+0600 to U+0605, U+06DD).
    """
    if text.isascii() and text.isprintable():
        return text
    out: "list[str]" = []
    for i, ch in enumerate(text):
        last, after = out[-1] if out else "", text[i + 1:i + 2]
        if ch in _SELECTORS:
            keep = bool(last) and (_is_emoji(last) or (last in "0123456789#*" and after == _KEYCAP))
        elif ch == _JOINER:
            keep = bool(last and after) and (_is_emoji(last) or last in _SELECTORS) and _is_emoji(after)
        else:
            category = unicodedata.category(ch)
            keep = not (ch in _IGNORED or category in ("Cf", "Co")
                        or (category == "Cc" and not ch.isspace()))
        if keep:
            out.append(ch)
    return "".join(out)


def visible(value: Any) -> Any:
    """:func:`visible_text` over every text of a JSON value, the keys of its objects included.

    Returns a new value: a tuple comes back as a list, as JSON would write it, and anything that
    is neither text nor a container (a number, a boolean, ``None``) comes back as it is.
    """
    if isinstance(value, str):
        return visible_text(value)
    if isinstance(value, dict):
        return {visible(k): visible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [visible(v) for v in value]
    return value


__all__ = ["visible", "visible_text"]
