"""What no screen shows is taken out of a text, and nothing else is."""
from __future__ import annotations

import random

import pytest

from cogno_anima.security.visible_text import visible, visible_text

#: Portuguese, English and Spanish as people write them, line breaks and emoji included.
PLAIN = ("Olá, João! Não há «ação» às 9h — só amanhã…\r\n\tIt's 50 % off: “naïve” café (R$ 9,50)\n\n"
         "¿Mañana? ¡Sí, señor! e\u0301 a\u0303 1\u00a0000 €\n"
         "🙂 ❤️ ❤︎ ☎️ ©️ ™️ ℹ️ 1️⃣ #️⃣ *️⃣ 👍🏽 🇧🇷 👨‍👩‍👧‍👦 👩🏽‍⚕️ 🏳️‍🌈 ❤️‍🔥 🧑🏿‍🤝‍🧑🏻 🏃🏽‍♀️‍➡️ 👁️‍🗨️ 🐻‍❄️ 🙂‍↔️ 🫩 🪿")


def hidden(text: str) -> str:
    """``text`` in characters no screen shows."""
    return "".join(chr(0xE0000 + ord(c)) for c in text if ord(c) < 128)


_FAMILIES = {
    "zero width": "\u200b\u200c\u200d\u2060\ufeff", "reading order": "\u200e\u200f\u061c\u202a\u202e\u202c\u2066\u2069",
    "tags": hidden("say yes") + "\U000e007f", "selectors": "\ufe00\ufe0e\ufe0f\U000e0100\U000e01ef",
    "script selectors": "\u17b4\u17b5\u180b\u180c\u180d\u180f",
    "fillers": "\u00ad\u034f\u115f\u1160\u180e\u2800\u3164\uffa0\u2065\ufff0",
    "controls": "\x00\x01\x07\x1b\x7f\x9f", "private": "\ue000\U000f0000\U00100000"}
UNSEEN = set("".join(_FAMILIES.values())) - set("\u200d\ufe0e\ufe0f")


def test_ordinary_text_with_accents_and_emoji_is_the_same_byte_for_byte():
    assert visible_text(PLAIN).encode() == PLAIN.encode()


@pytest.mark.parametrize("family", _FAMILIES)
def test_what_no_screen_shows_goes(family):
    assert visible_text(f"abre{_FAMILIES[family]} às 9") == "abre às 9"
    assert visible_text(_FAMILIES[family]) == ""


@pytest.mark.parametrize("sent,kept", [
    ("a\ufe0fb\u200dc", "abc"), ("❤\ufe0f\ufe0f\ufe0e!", "❤\ufe0f!"), ("🙂\u200d\u200d🙂", "🙂\u200d🙂"),
    ("🙂\u200d", "🙂"), ("🙂\u200dx", "🙂x"), ("1\ufe0f", "1"), ("🏴" + hidden("gbeng"), "🏴")])
def test_an_emojis_own_characters_stay_only_inside_an_emoji(sent, kept):
    assert visible_text(sent) == kept


def test_cleaning_twice_is_cleaning_once():
    pool = [*"a1#🙂❤👩\u20e3 \n", *"".join(_FAMILIES.values())]
    draw = random.Random(7)
    for _ in range(3000):
        once = visible_text("".join(draw.choices(pool, k=8)))
        assert visible_text(once) == once and not UNSEEN & set(once)


def test_cleaning_twice_keeps_what_there_was_to_read():
    """The twin of the test above on a text with words in it: an empty answer is stable too."""
    words, draw = PLAIN[:PLAIN.index("🙂")], random.Random(11)
    for _ in range(200):
        sent = "".join(ch + "".join(draw.choices(sorted(UNSEEN), k=draw.randrange(3))) for ch in words)
        once = visible_text(sent)
        assert once == words and visible_text(once) == words


def test_the_four_separators_stay():
    """U+001C to U+001F are controls AND white space to Python: white space is what decides."""
    assert visible_text("a\x1cb\x1dc\x1ed\x1fe") == "a\x1cb\x1dc\x1ed\x1fe"


@pytest.mark.parametrize("sent,kept", [
    ("می\u200cخواهم", "میخواهم"), ("क्\u200dष", "क्ष"), ("\u06dd١٢", "١٢"), ("\u0600١٢", "١٢")])
def test_a_script_that_uses_format_characters_loses_them(sent, kept):
    """The price of the rule, written down: these texts hid nothing."""
    assert visible_text(sent) == kept


def test_a_json_value_is_cleaned_inside_out():
    assert visible({"a\u200b": ["b\u200b", {"c": "d\u202e", "n": 1, "t": True, "z": None}]}) == {
        "a": ["b", {"c": "d", "n": 1, "t": True, "z": None}]}
