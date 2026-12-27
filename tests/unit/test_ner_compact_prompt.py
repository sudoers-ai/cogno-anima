"""The NER's system prompt, chosen by name (`IntentAnalyzer(system_prompt_name=...)`).

`load_prompt` answers `""` for a file that is not there, so a misspelled name used to build a
stage that sent an EMPTY system prompt on every turn and said nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
