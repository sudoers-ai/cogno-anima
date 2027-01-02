"""The e-mail rule reads a long text once, and finds what its pattern finds.

An address may begin at any word edge of a run of its characters. Searched as it is written, the
pattern reads such a run to its end from each of them, and the time grows with the square of the run.
``PiiPattern.spans``, through which ``PiiDetector.find`` reads, takes the run once. Nothing else is
different, so the pattern is the answer key of this file.
"""

from __future__ import annotations

import itertools
import random
import re
import time

import pytest

from cogno_anima.security import detector as d

EMAIL = next(p for p in d.INTERNATIONAL_PATTERNS if p.name == "email")


def _found(text: str, rule: d.PiiPattern = EMAIL) -> list[tuple[str, int, int]]:
    return [(m.value, m.start, m.end) for m in d.PiiDetector([rule]).find(text)]


def _by_the_pattern(text: str, rule: d.PiiPattern = EMAIL) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in rule.pattern.finditer(text)]


# ── the same addresses ──────────────────────────────────────────────────────────────────

def test_the_pattern_is_whole_for_whoever_runs_it_itself():
    """The rule still carries the plain pattern: a host may mask a text with it, and nothing but the
    addresses may go."""
    assert EMAIL.pattern == re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.I)
    assert EMAIL.pattern.sub("[EMAIL]", "ana@example.com, or a-b_c.") == "[EMAIL], or a-b_c."


def test_every_short_text_has_the_addresses_of_the_pattern():
    """All 21,845 texts of up to seven tokens: what opens, continues and breaks a run."""
    seen = 0
    for size in range(8):
        for text in map("".join, itertools.product(("a", "-", "@", ".bc"), repeat=size)):
            assert _found(text) == _by_the_pattern(text), repr(text)
            seen += len(_found(text))
    assert seen > 1_000                    # the texts do hold addresses


def test_generated_texts_have_the_addresses_of_the_pattern():
    """Longer ones, with what stands around an address and the letters that fold into ASCII ones."""
    rng = random.Random(7)
    tokens = ["a", "Zb", "9", "_", ".", "-", "+", "%", "@", "@b.com", "x@example.com", " ", "\n", "é", "ſ",
              "\u212a", "ı", "<", ",", "..", "@.", ".c", "٣"]
    seen = 0
    for _ in range(6_000):
        text = "".join(rng.choice(tokens) for _ in range(rng.randrange(4, 40)))
        assert _found(text) == _by_the_pattern(text), repr(text)
        seen += len(_found(text))
    assert seen > 4_000


@pytest.mark.parametrize("local", [64, 65, 255, 256, 20_000])
@pytest.mark.parametrize("before, start", [("", 0), ("-", 1), ("é-", 1), ("a@b.com-", 7)],
                         ids=["nothing", "a dash", "a letter", "an address"])
def test_a_long_first_half_is_found_whole(local, before, start):
    """No length is too long, whatever stands right before the address: a part of one is not one."""
    text = before + "a" * local + "@example.com"
    assert _found(text) == _by_the_pattern(text)
    assert _found(text)[-1] == (text[start:], start, len(text))


@pytest.mark.parametrize("half", [
    "a." * 32 + "com", "a." * 128 + "com", "a." * 10_000 + "com", "a" * 20_000 + ".com", "a." + "b" * 20_000,
], ids=["33 labels", "129 labels", "10,001 labels", "a long label", "a long last label"])
def test_a_long_second_half_is_found_whole(half):
    assert _found(f"<x@{half}>") == [(f"x@{half}", 1, len(half) + 3)]


def test_an_address_is_found_at_every_place_of_a_long_run():
    run = "a-" * 60
    for i in range(len(run) + 1):
        text = run[:i] + "@example.com" + run[i:]
        assert _found(text) == _by_the_pattern(text), i


def test_a_rule_says_where_its_shape_is_and_asks_no_validator():
    """``spans`` is about the shape, for whoever masks by it. The check digits are the detector's."""
    text = "111.444.777-36 or ana@example.com"                        # a CPF by its shape alone
    cpf = next(p for p in d.BRAZIL_PATTERNS if p.name == "cpf")
    assert list(cpf.spans(text)) == [(0, 14)] and _found(text, cpf) == []
    assert list(EMAIL.spans(text)) == [(18, 33)] and _found(text) == [("ana@example.com", 18, 33)]


def test_only_the_rule_with_this_pattern_is_read_this_way():
    """A rule of a host is searched with its own pattern, whatever its type and its name are."""
    spoken = d.PiiPattern("EMAIL", re.compile(r"\w+ at \w+ dot com"), name="email")
    assert _found("write to ana at example dot com", spoken) == [("ana at example dot com", 9, 31)]
    exact = d.PiiPattern("EMAIL", re.compile(EMAIL.pattern.pattern), name="email")      # no re.I
    text = "\u212aa@example.com"                                      # the Kelvin sign folds into a «k»
    assert _found(text, exact) == _by_the_pattern(text, exact) == []
    assert _found(text) == _by_the_pattern(text) == [(text, 0, len(text))]


# ── in one pass ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("size", [10, 1_000, 100_000])
def test_a_run_with_no_address_is_one_reading(size):
    """Counted, not timed: one step for the run, whatever its length, and not one per word of it."""
    assert [m.span() for m in d._EMAIL_OR_RUN.finditer("a-" * size)] == [(0, 2 * size)]


@pytest.mark.parametrize("shape", [
    lambda n: "a-" * (n // 2),                                        # no address
    lambda n: "a-" * (n // 4) + "@" + "a-" * (n // 4),                # an ``@``, and no address
    lambda n: "a-" * (n // 4) + "@" + "a." * (n // 4),
    lambda n: "a@" * (n // 2),
    lambda n: "." * n,
], ids=["words", "words at words", "words at labels", "at signs", "dots"])
def test_a_long_text_costs_what_its_pieces_cost(shape):
    """The same characters, in one text and in 32: about the same work. A search that begins again at
    each word does up to 32 times as much on the long one, and the line is at 8. Two amounts of CPU
    time are compared, the least of several, and no clock."""
    detector = d.default_detector(extra=d.US_PATTERNS)

    def cpu(texts: list[str]) -> float:
        start = time.process_time()
        for text in texts:
            detector.find(text)
        return time.process_time() - start

    pieces = min(cpu([shape(250)] * 32) for _ in range(5))
    assert any(cpu([shape(8_000)]) < 8 * pieces for _ in range(3))
