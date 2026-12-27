"""The NER's system prompt, chosen by name (`IntentAnalyzer(system_prompt_name=...)`).

Two texts ship: `system.txt`, the default, and `system_compact.txt`, the same rules in fewer words.
What has to be true of each NER prompt is in `test_pipeline.py`, over both files. This file holds
the choice between them and what the two have in common.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogno_anima.prompts import PROMPTS_ROOT, load_prompt, prompt_digest
from cogno_anima.stages.ner import IntentAnalyzer
from tests.conftest import StubBackend
from tests.unit.test_ner import make_noumeno_result
from tests.unit.test_pipeline import NER_JSON


class _Recorder(StubBackend):
    """Answers one fixed reply and keeps what it was sent."""

    def __init__(self, reply: str = NER_JSON) -> None:
        super().__init__(response=reply)
        self.sent: list[tuple[str, str]] = []

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        self.sent.append((system, prompt))
        return await super().generate(system, prompt)


def _templates(root: Path, **files: str) -> Path:
    """A caller's own `prompts_dir`, holding exactly these NER files (`name="text"`)."""
    folder = root / "ner"
    folder.mkdir()
    for name, text in files.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return root


# ── a name that is not there refuses ─────────────────────────────────────────────────────

def test_a_name_with_no_file_is_refused():
    """`load_prompt` answers `""` for it, and the stage used to send that on every turn."""
    with pytest.raises(ValueError, match=r"^ner: .*'typo\.txt'"):
        IntentAnalyzer(system_prompt_name="typo.txt")


@pytest.mark.parametrize("blank", ["", " \n\t\n", "TODO(docs) write it\n", "---\nowner: qa\n---\n \n"],
                         ids=["empty", "spaces", "only a to-do", "only front matter"])
def test_a_file_with_nothing_in_it_is_refused(tmp_path, blank):
    """What counts is what the stage would SEND: the loader drops front matter and `TODO(docs)`."""
    folder = _templates(tmp_path, short=blank, user="{original_input}")
    with pytest.raises(ValueError, match=r"^ner: .*'short\.txt'"):
        IntentAnalyzer(prompts_dir=folder, system_prompt_name="short.txt")


def test_the_refusal_says_the_stage_and_the_file_and_nothing_else(tmp_path):
    """Neither the folder of the machine it ran on nor a word of the file reaches the message."""
    blank = tmp_path / "somewhere" / "short.txt"
    blank.parent.mkdir()
    blank.write_text("---\nowner: marker\n---\n", encoding="utf-8")
    for name in (str(blank), str(blank.with_name("absent.txt")), "../somewhere/short.txt"):
        with pytest.raises(ValueError) as refused:
            IntentAnalyzer(prompts_dir=tmp_path, system_prompt_name=name)
        said = str(refused.value)
        assert Path(name).name in said
        assert "/" not in said and "somewhere" not in said and "marker" not in said


@pytest.mark.parametrize("named", [{}, {"system_prompt_name": "system.txt"}], ids=["unsaid", "said"])
async def test_the_default_name_builds_over_a_folder_with_no_ner_prompt(tmp_path, named):
    """The default keeps what it always did, an empty text included: a host may point
    `prompts_dir` at a folder that has templates for other stages only."""
    backend = _Recorder()
    analyzer = IntentAnalyzer(prompts_dir=tmp_path, **named)
    await analyzer.analyze(make_noumeno_result(), llm=backend)
    assert backend.sent == [("", "")]


async def test_a_folder_that_ships_its_own_file_builds_and_that_text_is_sent(tmp_path):
    folder = _templates(tmp_path, system_compact="OWN SHORT RULES", user="{original_input}")
    backend = _Recorder()
    analyzer = IntentAnalyzer(prompts_dir=folder, system_prompt_name="system_compact.txt")
    await analyzer.analyze(make_noumeno_result(original="oi"), llm=backend)
    assert backend.sent == [("OWN SHORT RULES", "oi")]


# ── two texts, one contract ──────────────────────────────────────────────────────────────

DEFAULT, COMPACT = "system.txt", "system_compact.txt"


def test_the_default_prompt_did_not_move():
    """The digest `system.txt` had before the compact text existed. A change to what the default
    says is deliberate, and it changes this line."""
    assert prompt_digest(load_prompt("ner", DEFAULT)) == "56715d4c566c"


def _examples(name: str) -> bytes:
    """From `=== EXAMPLES ===` to the next `===` heading, as the file has it."""
    raw = (PROMPTS_ROOT / "ner" / name).read_bytes()
    start = raw.index(b"=== EXAMPLES ===")
    return raw[start:raw.index(b"\n=== ", start)]


def test_the_worked_examples_are_the_same_bytes_in_both():
    """Measured: an example less, or an example without the fields nobody reads, costs accuracy
    (`cognobench/NER_BENCH_RESULTS.md`). So the compact text saves on the rules and never here."""
    assert _examples(DEFAULT).count(b"\n--- Example ") == 3
    assert _examples(COMPACT) == _examples(DEFAULT)


def test_the_compact_prompt_stays_a_fifth_shorter():
    """A budget, so that it does not grow back into the text it was cut from."""
    assert len(load_prompt("ner", COMPACT)) <= 0.8 * len(load_prompt("ner", DEFAULT))


async def test_each_name_sends_its_own_text_under_its_own_label():
    """The label is what tells the two apart in a host's records, so it must not be shared. The
    rest of the call, and what the stage reads in one same reply, does not depend on the name."""
    read = {}
    for name in (DEFAULT, COMPACT):
        backend = _Recorder()
        intent = await IntentAnalyzer(system_prompt_name=name).analyze(make_noumeno_result(), llm=backend)
        (system, user), = backend.sent
        assert system == load_prompt("ner", name) != ""
        assert intent.metrics.prompt_sha == prompt_digest(system, load_prompt("ner", "user.txt"))
        read[name] = (intent.metrics.prompt_sha, user, intent.model_dump(exclude={"metrics"}))
    (sha, user, intent), (compact_sha, compact_user, compact_intent) = read[DEFAULT], read[COMPACT]
    assert compact_sha != sha
    assert (compact_user, compact_intent) == (user, intent)


async def test_what_the_examples_show_and_nobody_reads_changes_nothing():
    """The examples carry fields that no rule of the compact text explains, because the stage takes
    none of them from the model: it decides the risk, inherits the language and drops the others."""
    reply = {**json.loads(NER_JSON), "pii": ["EMAIL"]}
    unread = {"pii_risk": "CRITICAL", "langue": "xx", "abstract_tags": ["A_TAG"], "comparatives": ["more"],
              "raw_intent_class": "SOCIAL", "raw_domains": ["LAW"], "raw_goal": "another goal"}
    bare = {key: value for key, value in reply.items() if key not in unread}
    full = {**bare, **unread,
            "entities": {**bare["entities"], "pronouns": ["you"], "possessives": ["my"]}}
    read = []
    for said in (bare, full):
        intent = await IntentAnalyzer().analyze(make_noumeno_result(), llm=_Recorder(json.dumps(said)))
        read.append(intent.model_dump(exclude={"metrics", "raw_response"}))
    assert read[0] == read[1]
    assert (read[0]["pii_risk"], read[0]["langue"]) == ("MEDIUM", "pt")
