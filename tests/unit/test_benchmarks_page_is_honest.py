"""Every table of results in `BENCHMARKS.md` says how it was measured, in its own section.

A reader lands on a table from a search, not from the top of the page. So the section that
holds a table of scores also holds how many runs made it (or that it was one), a date, and
the suite or the size of it. The three are looked for in the section's own text; whether they
are TRUE is for whoever writes the page.

A table of results is one at the page's margin with a score in it (`45/64`, `92.1%`). The
tables inside a bullet are that bullet's evidence and are not read here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cognobench import suites

PAGE = Path(__file__).resolve().parents[2] / "BENCHMARKS.md"

_SCORE = re.compile(r"\d+/\d+|\d+(?:\.\d+)?%")
OWES = {
    "how many runs": re.compile(r"\bn\s?=\s?\d|\bsingle runs?\b|\bone run\b", re.I),
    "a date": re.compile(r"\b20\d\d-\d\d-\d\d\b"),
    "the suite or its size": re.compile(r"\b[a-z][a-z-]*-v\d+\b|\bsuite v\d+\b|\b\d+ checks\b"),
}


def sections(page: str) -> "list[tuple[str, str]]":
    """`(heading, text)` for every heading of the page, the text running to the next one."""
    parts = re.split(r"(?m)^(#{1,6} .*)$", page)
    return [(head, head + body) for head, body in zip(parts[1::2], parts[2::2])]


def tables(text: str) -> "list[list[str]]":
    """The tables at the margin, each as its lines."""
    found: "list[list[str]]" = [[]]
    for line in text.splitlines():
        if line.startswith("|"):
            found[-1].append(line)
        elif found[-1]:
            found.append([])
    return [t for t in found if t]


def silent(page: str) -> "list[str]":
    """Each result table whose section does not say how it was measured, and what it omits."""
    out = []
    for head, text in sections(page):
        missing = [name for name, pattern in OWES.items() if not pattern.search(text)]
        out += [f"{head}: {', '.join(missing)}" for t in tables(text)
                if missing and _SCORE.search("\n".join(t))]
    return out


def suites_called_todays(page: str) -> "set[str]":
    """The suite versions a column headed "suite today" names."""
    named: "set[str]" = set()
    for table in tables(page):
        header = [cell.strip().lower() for cell in table[0].strip("|").split("|")]
        if "suite today" in header:
            column = header.index("suite today")
            for row in table[2:]:
                named |= set(re.findall(r"\b[a-z][a-z-]*-v\d+\b",
                                        row.strip("|").split("|")[column]))
    return named


def test_every_result_table_says_how_it_was_measured():
    page = PAGE.read_text(encoding="utf-8")
    assert silent(page) == []


def test_there_are_result_tables_to_read():
    """The control: a page whose tables stopped being recognised would pass in silence."""
    page = PAGE.read_text(encoding="utf-8")
    scored = [t for _head, text in sections(page) for t in tables(text)
              if _SCORE.search("\n".join(t))]
    assert len(scored) >= 7


def test_a_suite_called_todays_is_the_one_pinned_today():
    named = suites_called_todays(PAGE.read_text(encoding="utf-8"))
    pinned = {info["suite_id"] for info in suites.recorded().values()}
    assert named, "no column is headed `suite today`"
    assert named <= pinned, f"not the pinned version any more: {sorted(named - pinned)}"


@pytest.mark.parametrize("said,omits", [
    ("n=3, 2026-01-02, ner-v2", []),
    ("One run, 2026-01-02, 125 checks", []),
    ("2026-01-02, ner-v2", ["how many runs"]),
    ("n=3, ner-v2", ["a date"]),
    ("n=3, 2026-01-02", ["the suite or its size"]),
    ("", ["how many runs", "a date", "the suite or its size"]),
])
def test_what_a_section_omits_is_named(said, omits):
    page = f"# Page\n\nn=3, 2026-01-02, ner-v2\n\n## Results\n\n{said}\n\n| m | s |\n|---|---|\n| a | 9/10 |\n"
    assert silent(page) == ([f"## Results: {', '.join(omits)}"] if omits else [])


def test_a_table_with_no_score_owes_nothing():
    assert silent("## Slots\n\n| dimension | slot |\n|---|---|\n| ner | `ner_model` |\n") == []
