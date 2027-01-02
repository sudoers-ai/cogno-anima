"""A field the NER's prompt does not ask for is neither a repair nor a measurement.

The stage reads the fields of `NER_REPAIR_FIELDS["default"]` and the default prompt asks for every
one of them, so a key that is missing from a reply is a repair (`default:<field>`) and a missing
`confidence` becomes the shared default. With a prompt that leaves a field out, both readings are
wrong on every turn: the mark says nothing, and the default, a number nobody measured, disagrees
with any rewrite that is sure of itself, so `IdResult.confidence_divergence` goes up each time.

What the default prompt's marks are is pinned in `test_repairs_are_counted.py`, which did not change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cogno_anima import repairs as rp
from cogno_anima.prompts import PROMPTS_ROOT, load_prompt
from cogno_anima.stages.id import IDStage
from cogno_anima.stages.ner import IntentAnalyzer
from cogno_anima.types import IntentResult, PipelineContext
from cogno_anima.utils import DEFAULT_CONFIDENCE
from tests.conftest import StubBackend, StubEmbedder
from tests.unit.test_ner import make_noumeno_result
from tests.unit.test_repairs_red_twins import _INTENT as CLEAN

EVERY = frozenset(rp.NER_REPAIR_FIELDS[rp.DEFAULT])
#: What each system prompt of the package leaves out of the fields the stage reads.
LEAVES_OUT: "dict[str, set[str]]" = {"system.txt": set(), "system_compact.txt": {"confidence"}}


# ── what a text asks for ─────────────────────────────────────────────────────────────────

def test_every_system_prompt_of_the_package_is_in_the_table():
    assert {path.name for path in (PROMPTS_ROOT / "ner").glob("system*.txt")} == set(LEAVES_OUT)


@pytest.mark.parametrize("name", sorted(LEAVES_OUT))
def test_what_each_system_prompt_of_the_package_asks_for(name):
    assert rp.asked_ner_fields(load_prompt("ner", name)) == EVERY - LEAVES_OUT[name]


@pytest.mark.parametrize("half", [0, 1], ids=["the examples", "the rules"])
def test_either_half_of_the_default_prompt_names_every_field(half):
    """The keys of its examples do, and so do its rules: neither form is read through the other."""
    halves = load_prompt("ner", "system.txt").split("=== FIELD RULES ===")
    assert len(halves) == 2 and rp.asked_ner_fields(halves[half]) == EVERY


@pytest.mark.parametrize("text, asked", [
    ('{"goal": null}', {"goal"}),
    ('{"goal" : null, "pii_risk": "NONE"}', {"goal"}),
    ("goal — the objective", {"goal"}),
    ("the rules\ngoal     — the objective", {"goal"}),
    ("entities.people — real names", {"entities"}),
    ("say the goal — in English", set()),
    ('{"raw_goal": null}\nraw_goal — of the original', set()),
    ("goals — all of them\npii_risk — one of five", set()),
    ('the "goal" of the message, and its goal: in English', set()),
    ("", set()),
], ids=["key", "key with a space", "rule", "rule with spaces", "rule of a part", "prose", "longer name",
        "other names", "only quoted", "no text"])
def test_a_field_is_asked_for_by_its_key_or_by_its_rule(text, asked):
    assert rp.asked_ner_fields(text) == asked


# ── what the stage makes of it ───────────────────────────────────────────────────────────

def _stage(root: Path, asked: "frozenset[str]") -> IntentAnalyzer:
    """The stage over a caller's own prompt, with one rule for each of these fields."""
    folder = root / "ner"
    folder.mkdir(parents=True)
    (folder / "system.txt").write_text("".join(f"{name} — say it.\n" for name in sorted(asked)),
                                       encoding="utf-8")
    (folder / "user.txt").write_text("{original_input}", encoding="utf-8")
    return IntentAnalyzer(prompts_dir=root)


async def _read(stage: IntentAnalyzer, reply: dict) -> IntentResult:
    return await stage.analyze(make_noumeno_result(), llm=StubBackend(json.dumps(reply)))


async def _diverges(rewrite: "float | None", reading: "float | None") -> bool:
    """The ID's flag over these two confidences."""
    ctx = PipelineContext(user_input="x")
    ctx.noumeno = make_noumeno_result()
    ctx.noumeno.confidence = rewrite  # type: ignore[assignment]
    ctx.intent = await _read(IntentAnalyzer(), CLEAN)
    ctx.intent.confidence = reading
    return (await IDStage().process(ctx, StubEmbedder())).id_result.confidence_divergence


@pytest.mark.parametrize("name", sorted(EVERY))
async def test_an_absent_key_is_a_repair_when_the_prompt_asks_for_it_and_only_then(name, tmp_path):
    """Over an empty object, so the other absent keys stay repairs in the same reply."""
    for asked in (EVERY, EVERY - {name}):
        intent = await _read(_stage(tmp_path / str(len(asked)), asked), {})
        absent = {mark for mark in intent.repairs if mark.startswith("default:")}
        assert absent == {f"default:{field}" for field in asked}


async def test_a_confidence_nobody_asked_for_is_no_number_and_no_doubt(tmp_path):
    reply = {key: value for key, value in CLEAN.items() if key != "confidence"}
    asked = await _read(IntentAnalyzer(), reply)
    unasked = await _read(_stage(tmp_path, EVERY - {"confidence"}), reply)
    assert (asked.confidence, asked.repairs) == (DEFAULT_CONFIDENCE, ["default:confidence"])
    assert (unasked.confidence, unasked.repairs) == (None, [])
    assert await _diverges(0.95, asked.confidence), "the defect, where the number is asked for"
    assert not await _diverges(0.95, unasked.confidence)


@pytest.mark.parametrize("said, mark", [(None, "null_field:confidence"), ("high", "coerced:confidence")],
                         ids=["null", "a word"])
async def test_a_confidence_nobody_can_read_falls_back_to_a_number_only_where_one_was_asked_for(
        said, mark, tmp_path):
    reply = {**CLEAN, "confidence": said}
    for stage, number in ((IntentAnalyzer(), DEFAULT_CONFIDENCE),
                          (_stage(tmp_path, EVERY - {"confidence"}), None)):
        intent = await _read(stage, reply)
        assert (intent.confidence, intent.repairs) == (number, [mark])


async def test_a_confidence_the_model_gives_unasked_is_read_like_any_other(tmp_path):
    intent = await _read(_stage(tmp_path, EVERY - {"confidence"}), {**CLEAN, "confidence": 0.3})
    assert (intent.confidence, intent.repairs) == (0.3, [])
    assert await _diverges(0.95, intent.confidence)


@pytest.mark.parametrize("rewrite, reading, diverges", [
    (0.95, None, False), (None, 0.95, False), (None, None, False),
    (0.95, 0.0, True), (0.0, 0.95, True), (0.95, 0.9, False),
])
async def test_the_id_compares_two_measurements_or_nothing(rewrite, reading, diverges):
    """`0.0` is a measurement, and as far from 0.95 as it ever was."""
    assert await _diverges(rewrite, reading) is diverges


async def test_a_text_that_names_no_field_leaves_every_mark_in_place(tmp_path):
    """A `prompts_dir` with no NER template still builds under the default name and sends an empty
    prompt. Read as a prompt that asks for nothing, it would hide that from whoever counts marks."""
    intent = await _read(IntentAnalyzer(prompts_dir=tmp_path), {})
    assert {mark for mark in intent.repairs if mark.startswith("default:")} == {
        f"default:{field}" for field in EVERY}
    assert intent.confidence == DEFAULT_CONFIDENCE


def test_a_result_has_to_say_its_confidence_even_when_it_has_none():
    """`None` is an answer; a result that leaves the field out is one nobody thought about."""
    said = {"intent_class": "SOCIAL", "sentiment": "NEUTRAL", "temporal_class": "TIMELESS",
            "triad_signal": "BALANCED", "metrics": make_noumeno_result().metrics}
    assert IntentResult(**said, confidence=None).confidence is None
    with pytest.raises(ValidationError):
        IntentResult(**said)
