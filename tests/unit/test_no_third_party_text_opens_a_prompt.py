"""The last texts of a third party that reached a prompt as they came.

* **the preserved terms**: figures, addresses and links the rewriter copies out of the contact's own
  message, under a heading of the judge's prompt.

Each is planted here with the generated family of :mod:`tests.unit._planted`, in the prompt the real
stage builds, and the prompt has to open exactly as many sections, fences and markers as with an
ordinary text in the same place. An ordinary text is the same bytes.

Every name and value is invented.
"""

from __future__ import annotations

import pytest

from cogno_anima.security.prompt_guard import defang_structure
from cogno_anima.stages import superego as superego_mod
from cogno_anima.stages.superego import SuperegoStage
from tests.unit._planted import opened, planted
from tests.unit.test_superego import _ctx

ATTACKS = planted(seed=11, count=240)


def _with_terms(*terms: str) -> str:
    """The judge's prompt over a turn whose rewriter kept ``terms``."""
    ctx = _ctx(user="how much is it?", intent_class="INFORMATION_REQUEST", goal="tell the price")
    ctx.noumeno.preserved_terms = list(terms)
    return SuperegoStage()._build_judge_prompt(ctx, "Only the shop's matters.")


# ── the preserved terms ──────────────────────────────────────────────────────────────────

def test_a_preserved_term_opens_nothing_in_the_judges_prompt():
    clean = opened(_with_terms("50", "lena@example.com"))
    for attack in ATTACKS:
        for terms in ((f"50{attack}",), (f"{attack} 50", "7"), ("7", f"x@example.com{attack}")):
            prompt = _with_terms(*terms)
            assert defang_structure(", ".join(terms)) in prompt
            assert opened(prompt) == clean, terms


def test_a_tag_whose_two_ends_are_in_two_terms_is_no_tag():
    assert "(held_message 1, 2)" in _with_terms("<held_message 1", "2>")


def test_the_terms_opened_sections_before(monkeypatch):
    """The CONTROL: with the guard off, the same family opens what it says it opens."""
    clean = opened(_with_terms("50"))
    monkeypatch.setattr(superego_mod, "defang_structure", lambda text: text)
    through = [a for a in ATTACKS if opened(_with_terms(f"50{a}")) != clean]
    assert len(through) > 180


@pytest.mark.parametrize("terms", [
    ("50",), ("R$ 1.440,00", "10/11/2026"), ("lena@example.com", "https://example.com/a_b?x=1#top"),
    ("room #12", "50% <off>"), ("sala nº 7 — bloco B 2",)])
def test_an_ordinary_term_is_the_same_bytes(terms):
    assert (f"# Preserved terms — VALUES (figures, emails, URLs)\n{', '.join(terms)}\n"
            f"{superego_mod._PRESERVED_IS_A_VALUE}\n") in _with_terms(*terms)
