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
# which has no `_spoken_section`): no key → base bytes, so this is the base render's digest.
_BASE_SHA = "ea062168775b9c1f"
# The WITH-the-key digest. Regenerated when the `# Spoken reply` section's text changes ON
# PURPOSE; the base and the control (the section reverted to "") never move with it.
_SPOKEN_SHA = "c9ee3d214c85542d"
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
    """(iii) Render the section to `""` again — the control that reproduces the old bytes. With
    the key still set but the section empty, the digest returns to the base."""
    monkeypatch.setattr(SuperegoStage, "_spoken_section", staticmethod(lambda ctx: ""))
    reverted = _render(voice=True)
    assert "# Spoken reply" not in reverted
    assert _sha(reverted) == _BASE_SHA
