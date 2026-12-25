"""A number does not come out of the bench without its n and its dispersion."""

from __future__ import annotations

import json

import pytest

from cognobench.cite import Uncitable, cite, single_draw
from cognobench import runner
from cognobench.report import render_aggregate, render_markdown
from cognobench.runner import main
from cognobench.tree import TreeId
from cognobench.types import BenchReport, CheckResult, DimensionResult, aggregate_runs

LABELS = dict(model="m", suite="ner-v2", date="2026-01-02")
CLEAN = TreeId(sha="a" * 40, subject="s", ruler="r" * 40)


def test_a_citation_carries_median_interval_n_suite_and_date():
    assert cite([(115, 125), (113, 125), (116, 125)], unstable=4, **LABELS) \
        == "115/125 [113–116], n=3, 4 unstable, ner-v2, 2026-01-02"


@pytest.mark.parametrize("scores,labels,says", [
    ([(9, 10)], {}, "n=1"),
    ([(9, 10), (8, 10)], {}, "n=2"),
    ([(9, 10), (9, 10)], {}, "n=2"),                      # hosted: agreement promises nothing
    ([], {}, "n=0"),
    ([(9, 10), (9, 10), (9, 12)], {}, "different denominators"),
    ([(0, 0)] * 3, {}, "no check"),
    ([(9, 10)] * 3, {"suite": ""}, "no suite"),
    ([(9, 10)] * 3, {"date": ""}, "no date"),
    ([(9, 10)] * 3, {"model": ""}, "no model"),
])
def test_what_is_missing_refuses_the_citation(scores, labels, says):
    with pytest.raises(Uncitable, match=says):
        cite(scores, unstable=0, **{**LABELS, **labels})


def test_two_identical_local_runs_are_the_one_exception():
    assert cite([(9, 10), (9, 10)], unstable=0, local=True, **LABELS).startswith("9/10 [9–9], n=2")
    for scores, unstable in (([(9, 10), (8, 10)], 0), ([(9, 10), (9, 10)], 1), ([(9, 10)], 0)):
        with pytest.raises(Uncitable):
            cite(scores, unstable=unstable, local=True, **LABELS)


def test_one_run_can_only_be_written_as_one_run():
    assert single_draw(9, 10, **LABELS) \
        == "9/10, single run, n=1, not citable, ner-v2, 2026-01-02"
    with pytest.raises(Uncitable):
        single_draw(9, 10, model="m", suite="", date="2026-01-02")


# ── the table ────────────────────────────────────────────────────────────────────────────

def _report(correct: int, *, model: str = "m", suite: str = "ner-v2", tree=CLEAN.as_dict(),
            **config) -> BenchReport:
    dim = DimensionResult(name="ner", checks=[
        CheckResult("c", f"f{i}", "X", "X", i < correct) for i in range(10)])
    return BenchReport(dimensions=[dim], model=model, timestamp="2026-01-02T03:04:05+00:00",
                       config={"tree": tree, **config}, suites={"ner": {"suite_id": suite, "suite_hash": suite}})


def test_the_table_is_made_of_citations():
    table = render_markdown(aggregate_runs([_report(9), _report(7), _report(8)]))
    assert "| ner | m | 8/10 [7–9], n=3, 2 unstable, ner-v2, 2026-01-02 |" in table.splitlines()


@pytest.mark.parametrize("reports,says", [
    ([_report(9)], "n=1"),
    ([_report(9), _report(9)], "n=2"),
    ([_report(9), _report(9), _report(9, stub=True)], "--stub"),
    ([_report(9), _report(9), _report(9, limit=3)], "--limit"),
    ([_report(9), _report(9), _report(9, suite="ner-v1")], "no suite"),
    ([_report(9), _report(9), _report(9, model="other")], "no model"),
])
def test_a_table_with_one_uncitable_number_is_no_table(reports, says):
    with pytest.raises(Uncitable, match=says):
        render_markdown(aggregate_runs(reports))


@pytest.mark.parametrize("last,says", [
    ({**CLEAN.as_dict(), "sha": "b" * 40}, r"different trees \(aaaaaaa, bbbbbbb\)"),
    ({**CLEAN.as_dict(), "dirty": True}, "dirty tree"),
    ({"sha": "a" * 40}, "dirty tree"),                    # nothing says it was clean
    (TreeId().as_dict(), "which tree"), (None, "which tree"),
], ids=["another_tree", "dirty", "unsaid", "no_sha", "no_stamp"])
def test_a_number_is_cited_from_one_clean_tree(last, says):
    """The median of runs of two programs is the result of neither, and the sha of a dirty tree
    does not say which program ran."""
    aggregate = aggregate_runs([_report(9), _report(9), _report(9, tree=last)])
    with pytest.raises(Uncitable, match=f"ner: .*{says}"):
        render_markdown(aggregate)
    assert "NOT CITABLE" in render_aggregate(aggregate)


def test_three_runs_of_the_same_dirty_tree_are_still_not_citable():
    dirty = {**CLEAN.as_dict(), "dirty": True}
    with pytest.raises(Uncitable, match="dirty tree"):
        render_markdown(aggregate_runs([_report(9, tree=dirty)] * 3))


def test_an_aggregate_that_names_no_tree_is_refused():
    """The `--json` of a version that did not record it."""
    aggregate = aggregate_runs([_report(9)] * 3)
    assert "NOT CITABLE" not in render_aggregate(aggregate)
    for key in ("tree", "tree_problem"):
        del aggregate["ner"]["source"][key]
    with pytest.raises(Uncitable, match="which tree"):
        render_markdown(aggregate)


def test_a_record_written_inside_the_tree_does_not_dirty_the_next_repeat(tmp_path, monkeypatch):
    """`--repeat 3 --out cognobench/results` is how a reference is made, and the first record is
    a new file in the tree. The code that runs is the one that was there before it."""
    def identify():
        dirty = any(tmp_path.glob("*.json"))
        return TreeId(sha="a" * 40, dirty=dirty, ruler=None if dirty else "r" * 40)

    monkeypatch.setattr(runner.bench_tree, "identify", identify)
    assert main(["--stub", "--only", "drift", "--limit", "1", "--repeat", "3", "--no-failures",
                 "--out", str(tmp_path)]) == 0
    trees = [json.loads(p.read_text())["config"]["tree"] for p in tmp_path.glob("*.json")]
    assert [(t["dirty"], t["ruler"]) for t in trees] == [(False, "r" * 40)] * 3


def test_an_invalid_run_does_not_count_towards_the_n():
    dead = _report(9)
    dead.dimensions[0].invalid_reason = "transport: down"
    with pytest.raises(Uncitable, match="n=2"):
        render_markdown(aggregate_runs([_report(9), _report(9), dead]))


def test_two_identical_local_runs_make_a_table_and_two_hosted_ones_do_not():
    assert "n=2" in render_markdown(aggregate_runs([_report(9, local=True)] * 2))
    with pytest.raises(Uncitable):
        render_markdown(aggregate_runs([_report(9, local=False)] * 2))


# ── the machine-readable outputs ─────────────────────────────────────────────────────────

def test_the_json_of_one_run_says_it_is_not_citable(capsys):
    assert main(["--stub", "--only", "drift", "--limit", "1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["citable"], out["why"]) == (False, "n=1")


def test_a_repeated_run_survives_json_and_a_stub_is_still_refused(capsys, monkeypatch):
    """The aggregate read back from `--json` feeds the table, and the scores of a stub are
    not a measurement however often they are repeated."""
    monkeypatch.setattr(runner.bench_tree, "identify", lambda: CLEAN)
    assert main(["--stub", "--only", "drift", "--repeat", "3", "--json"]) == 0
    aggregate = json.loads(capsys.readouterr().out)["aggregate"]
    with pytest.raises(Uncitable, match="--stub"):
        render_markdown(aggregate)
    aggregate["drift"]["source"]["partial"] = []
    assert "n=3, 0 unstable, drift-v" in render_markdown(aggregate)


@pytest.mark.parametrize("argv,local", [
    ([], True),
    (["--model", "openai:gpt-4o-mini"], False),
    (["--embed-model", "openai:text-embedding-3-small"], False),
    (["--judge-model", "openai:gpt-4o-mini"], False),
    (["--judge-model", "qwen3:4b"], True),
    (["--stub"], False),
])
def test_local_means_every_backend_of_the_run(argv, local, monkeypatch):
    """`local` earns the n=2 exception, so one hosted backend anywhere loses it."""
    stamped = {}

    async def fake(**_kw):
        return BenchReport(model="m")

    monkeypatch.setattr(runner, "run_bench", fake)
    monkeypatch.setattr(runner, "render", lambda r, **_kw: stamped.update(r.config) or "")
    assert main(argv) == 0
    assert stamped["local"] is local
