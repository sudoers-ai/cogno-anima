"""The spoken-reply section moves the voice prompt by EXACTLY the section, and nothing else.

A voice reply is written for the ear, not the eye. When the host resolves that this turn's
answer will be read aloud (`mk.REPLY_MODALITY = "voice"`), the voice prompt gains a
`# Spoken reply` section instructing the model to write for speech. The section is keyed on the
metadata alone: a written turn carries no key and must get a BYTE-IDENTICAL prompt to before.

This pins the digest contract the repo asks of any prompt change:

* (i) WITHOUT the key the rendered prompt is the base tree's, byte for byte — `_BASE_SHA` is
  taken on the base tree (a4740a2, before the section existed), and the siblings that already
  pin the first voice prompt (`test_voice_lists_no_time_nobody_read.py`) pass with NO change.
* (ii) WITH the key the digest moves — and it moves ONLY by the section: lifting the
  `# Spoken reply` block back out reproduces the base prompt exactly.
* (iii) THE CONTROL: render the section to `""` again and the base digest returns — the control
  that "renders the old bytes".
"""

from __future__ import annotations

import hashlib

from cogno_anima import metakeys as mk
from cogno_anima.stages.superego import SuperegoStage
from tests.unit.test_superego import _ctx

# Digest of the first voice prompt WITHOUT the modality key, taken on the base tree (a4740a2,
# which has no `_spoken_section`): no key → base bytes, so this is the base render's digest. It
# does NOT move when the spoken section's text changes — the written path is byte-identical.
_BASE_SHA = "ea062168775b9c1f"
# The WITH-the-key digest. Regenerated when the `# Spoken reply` section's text changes ON
# PURPOSE; the base and the control (the section reverted to "") never move with it.
# Last regenerated for 0.1.27: the list threshold became "three or more items", and a single
# fact is said once in the sentence instead of being repeated as a one-line list.
_SPOKEN_SHA = "5e449b07aad1a42e"
# The PREVIOUS spoken section, verbatim, and the digest it produced. Rendering these old bytes
# again (`test_control_the_old_bytes_reproduce_the_old_digest`) is the control that proves the
# move from `_OLD_SPOKEN_SHA` to `_SPOKEN_SHA` is a deliberate change of this prompt and nothing
# else: the only text that differs between the two is this section.
_OLD_SPOKEN_SHA = "d6fc7795d5657b9c"
_OLD_SPOKEN_SECTION = (
    "# Spoken reply (this answer will be read aloud — obey)\n"
    "The contact sent a voice message and will HEAR this reply, not read it. Write it "
    "to be spoken, not to be read:\n"
    "- Short, natural sentences, the way a person speaks. No markdown, no emojis, no "
    "headings.\n"
    "- Say numbers, money and times the way they are spoken aloud (\"R$ 60,00\" as sixty "
    "reais, \"15h\" as three in the afternoon, a date as its day and month).\n"
    "- Keep it short and lead with the essential. Any list (two or more items, options "
    "or times), an address, a link — goes LAST, one item per line, each line starting "
    "with \"- \" (the only mark allowed). That part, and only that part, is sent in "
    "writing; everything else is spoken, so every fact the contact needs is either said "
    "or in that list.\n"
    "- Do NOT add, drop or change any fact, figure, date or limit — this changes only "
    "HOW you say it.\n\n"
)
_PAYLOAD = "check_availability: 09:00, 10:00"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _render(*, voice: bool) -> str:
    ctx = _ctx()
    if voice:
        ctx.metadata[mk.REPLY_MODALITY] = "voice"
    return SuperegoStage()._build_voice_prompt(ctx, payload=_PAYLOAD, adjustments=[], traits=())


def test_without_the_key_the_prompt_is_the_base_trees_bytes():
    """(i) An absent (or non-"voice") key renders no section — the prompt does not move."""
    assert "# Spoken reply" not in _render(voice=False)
    assert _sha(_render(voice=False)) == _BASE_SHA


def test_a_value_other_than_voice_is_also_the_base():
    ctx = _ctx()
    ctx.metadata[mk.REPLY_MODALITY] = "written"
    prompt = SuperegoStage()._build_voice_prompt(ctx, payload=_PAYLOAD, adjustments=[], traits=())
    assert _sha(prompt) == _BASE_SHA


def test_with_the_key_the_digest_moves_and_the_section_is_there():
    """(ii) The key adds the `# Spoken reply` section and the digest changes to the pinned one."""
    spoken = _render(voice=True)
    assert "# Spoken reply" in spoken
    assert _sha(spoken) != _BASE_SHA
    assert _sha(spoken) == _SPOKEN_SHA


def test_the_digest_moves_ONLY_by_the_section():
    """(ii) Lift the section back out and the base prompt returns byte for byte — so the whole
    of the change to this prompt is the section and nothing adjacent to it."""
    base = _render(voice=False)
    spoken = _render(voice=True)
    block = SuperegoStage.voice_prompt_block(spoken, "spoken")
    assert block and block.startswith("# Spoken reply")
    assert spoken.replace(block, "") == base
    assert _sha(spoken.replace(block, "")) == _BASE_SHA


def test_the_inventory_reports_the_spoken_block_in_order():
    """The section renders after the traits block and before the draft (the inventory is the
    rendered order), so a post-mortem sees whether the turn got it."""
    slugs = [b["block"] for b in SuperegoStage.voice_prompt_inventory(_render(voice=True))]
    assert "spoken" in slugs
    assert slugs.index("spoken") < slugs.index("task")
    assert "spoken" not in [b["block"]
                            for b in SuperegoStage.voice_prompt_inventory(_render(voice=False))]


def test_control_the_reverted_section_returns_the_base_bytes(monkeypatch):
    """(iii) Render the section to `""` again — the control that reproduces the base bytes. With
    the key still set but the section empty, the digest returns to the base, so the whole of the
    key's effect is the section — and the written (no-key) path is byte-identical to before."""
    monkeypatch.setattr(SuperegoStage, "_spoken_section", staticmethod(lambda ctx: ""))
    reverted = _render(voice=True)
    assert "# Spoken reply" not in reverted
    assert _sha(reverted) == _BASE_SHA


def test_control_the_old_bytes_reproduce_the_old_digest(monkeypatch):
    """(iii, the OLD-bytes control) Rendering the PREVIOUS section text again reproduces the
    old voice-prompt digest exactly. The change is deliberate: the only text that moved between
    `_OLD_SPOKEN_SHA` and `_SPOKEN_SHA` is this section, and it moved to the new wording on
    purpose (a single fact repeated as a one-line list became a fact said once in the sentence,
    and the list threshold rose from two items to three)."""
    monkeypatch.setattr(
        SuperegoStage, "_spoken_section", staticmethod(lambda ctx: _OLD_SPOKEN_SECTION)
    )
    old = _render(voice=True)
    assert _sha(old) == _OLD_SPOKEN_SHA
    assert _OLD_SPOKEN_SHA != _SPOKEN_SHA  # the change moved the digest on purpose


def test_a_voice_turn_says_a_single_fact_once_and_lists_only_three_or_more():
    """0.1.27: a voice reply says a single fact — one price, one time, one item's details — in
    the sentence and never repeats it as a list line, and only a list of THREE or more items,
    an address or a link goes LAST, one item per line starting with `- `. A fact said in prose
    and again as a one-line list is heard twice; the old threshold ("two or more items") let the
    model write a two-item list for a fact it had just spoken."""
    spoken = _render(voice=True)
    assert (
        'Say a single fact — one price, one time, one item\'s details — in the sentence, '
        'and never repeat it as a list line.'
    ) in spoken
    assert (
        'A list of three or more items (options, services or times), an address, a link — '
        'goes LAST, one item per line, each line starting with "- " (the only mark allowed).'
    ) in spoken
    # The threshold moved from two to three: a single fact is no longer duplicated as a list.
    assert "two or more items" not in spoken
    # The old self-contradiction stays gone: a `- ` mark can no longer be forbidden.
    assert "no bullet marks" not in spoken
    assert "as a plain list" not in spoken


def test_the_written_turn_carries_no_list_mark_instruction():
    """The control for the fix: a non-voice (written) turn is unchanged — it carries neither the
    new list-mark guidance nor any `# Spoken reply` section, and its digest is the base bytes."""
    written = _render(voice=False)
    assert "# Spoken reply" not in written
    assert "the only mark allowed" not in written
    assert _sha(written) == _BASE_SHA
