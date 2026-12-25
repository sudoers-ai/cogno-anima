"""What `compare.py` refuses to join, and what it says a dimension can decide."""

from __future__ import annotations

import json

import pytest

from cognobench import compare


CLEAN = {"sha": "a" * 40, "dirty": False}


def _write(tmp_path, name, model, votes, *, dim="ner", wiring=None, tree=CLEAN):
    """One stamped run: `votes` is one bool per check of `dim`."""
    config = {"tree": tree}
    if wiring:
        config["wiring"] = wiring
    (tmp_path / name).write_text(json.dumps({
        "model": model, "config": config,
        "suites": {dim: {"suite_id": f"{dim}-v1", "suite_hash": "h"}},
        "dimensions": [{"dimension": dim, "valid": True, "checks": [
            {"case_id": f"c{i}", "field": "f", "correct": ok} for i, ok in enumerate(votes)]}],
    }))


# ── the wiring of the reference pipeline ─────────────────────────────────────────────────

@pytest.mark.parametrize("dim", ["conversations", "sessions"])
def test_two_wirings_do_not_pool_under_one_model(tmp_path, capsys, dim):
    """The second run is a different measurement of the same cases: nothing but the stamp
    can tell, because the suite hash covers the cases and not the pipeline."""
    _write(tmp_path, "a.json", "m", [True], dim=dim)                     # no stamp = the first
    _write(tmp_path, "b.json", "m", [False], dim=dim, wiring="ref-2")
    votes = compare._index(compare.load_runs([tmp_path]))["m"]["dims"][dim][("c0", "f")]
    assert votes == [True]
    assert "mixed pipeline wirings" in capsys.readouterr().err


def test_two_wirings_are_not_compared_across_models(tmp_path, capsys):
    _write(tmp_path, "a.json", "a", [True] * 9, dim="conversations")
    _write(tmp_path, "b.json", "b", [False] * 9, dim="conversations", wiring="ref-2")
    assert compare.main([str(tmp_path), "--pair", "a", "b"]) == 0
    assert "not comparable" in capsys.readouterr().out
    assert compare.main([str(tmp_path), "--gate", "conversations"]) == 2


def test_the_wiring_is_nobodys_business_outside_the_pipeline(tmp_path):
    """The twin: a dimension that runs one stage does not read the pipeline."""
    _write(tmp_path, "a.json", "m", [True])
    _write(tmp_path, "b.json", "m", [False], wiring="ref-2")
    votes = compare._index(compare.load_runs([tmp_path]))["m"]["dims"]["ner"][("c0", "f")]
    assert sorted(votes) == [False, True]


# ── the same clean tree on both sides ───────────────────────────────────────────────────

@pytest.mark.parametrize("tree,options,why", [
    ({"sha": "b" * 40, "dirty": False}, (), "different trees (aaaaaaa, bbbbbbb)"),
    ({"sha": "a" * 40, "dirty": True}, (), "dirty tree"),
    ({"sha": "a" * 40}, (), "dirty tree"),
    ({}, ("--allow-unstamped",), "which tree"),
], ids=["another_tree", "dirty", "unsaid", "no_stamp"])
def test_two_models_are_compared_on_one_clean_tree(tmp_path, capsys, tree, options, why):
    """Each model was held to one tree, and nothing asked whether it was the SAME one: a change
    in the code between the two came out as "a WINS", with nothing beside it."""
    _write(tmp_path, "a.json", "a", [True] * 30)
    _write(tmp_path, "b.json", "b", [False] * 10 + [True] * 20, tree=tree)
    assert compare.main([str(tmp_path), "--pair", "a", "b", *options]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  ner"))
    assert "a WINS" in row and "NOT CITABLE" in row and why in row
    assert compare.main([str(tmp_path), "--discriminate", *options]) == 0
    assert "NOT CITABLE" in capsys.readouterr().out
    assert compare.main([str(tmp_path), "--gate", "ner", *options]) == 2
    assert why in capsys.readouterr().err


def test_pooling_two_trees_on_purpose_does_not_pass_a_gate(tmp_path, capsys):
    """`--allow-tree-drift` is for looking at the drift: what it pools is not one measurement."""
    _write(tmp_path, "a1.json", "a", [True] * 30)
    _write(tmp_path, "a2.json", "a", [True] * 30, tree={"sha": "b" * 40, "dirty": False})
    _write(tmp_path, "b.json", "b", [False] * 10 + [True] * 20)
    assert compare.main([str(tmp_path), "--gate", "ner"]) == 0     # the second tree is dropped
    assert compare.main([str(tmp_path), "--gate", "ner", "--allow-tree-drift"]) == 2


def test_the_same_clean_tree_is_not_marked(tmp_path, capsys):
    _write(tmp_path, "a.json", "a", [True] * 30)
    _write(tmp_path, "b.json", "b", [False] * 10 + [True] * 20)
    # What another dimension was measured on is not the business of this one.
    _write(tmp_path, "c.json", "c", [True] * 9, dim="ego", tree={"sha": "b" * 40, "dirty": True})
    assert compare.main([str(tmp_path), "--pair", "a", "b", "--gate", "ner"]) == 0
    assert "NOT CITABLE" not in "".join(
        line for line in capsys.readouterr().out.splitlines() if line.lstrip().startswith("ner"))


# ── how many checks it takes ─────────────────────────────────────────────────────────────

def test_the_thresholds_are_the_ones_of_the_verdict_itself():
    one_sided, three_to_one = compare._thresholds()
    assert compare._significant(one_sided, 0) and not compare._significant(one_sided - 1, 0)
    assert compare._significant(3 * three_to_one // 4, three_to_one // 4)
    assert (one_sided, three_to_one) == (6, 20)


@pytest.mark.parametrize("discriminators,floor,says", [
    (0, 2, "floor only"), (5, 2, "floor only"), (6, 2, "can separate"),
    (6, 6, "floor only"),                       # enough checks, all of them inside the noise
    (19, 2, "can separate"), (20, 2, "sees 3:1"),
    (20, 10, "can separate"),                   # a 15-to-5 split is 10 apart: not above 10
])
def test_a_verdict_needs_the_checks_and_has_to_clear_the_noise(discriminators, floor, says):
    assert compare.power(discriminators, floor) == says


@pytest.mark.parametrize("apart,code,says", [(5, 1, "floor only"), (6, 0, "can separate")])
def test_the_gate_is_the_exit_code(tmp_path, capsys, apart, code, says):
    _write(tmp_path, "a.json", "a", [True] * 30)
    _write(tmp_path, "b.json", "b", [False] * apart + [True] * (30 - apart))
    assert compare.main([str(tmp_path), "--gate", "ner"]) == code
    out = capsys.readouterr()
    assert says in out.out and f"gate ner: {says}" in out.out + out.err


@pytest.mark.parametrize("gate,says", [("ego", "measured by 0 models"),
                                       ("ner", "measured by 1 model,")])
def test_a_gate_with_nothing_to_compare_is_not_a_verdict(tmp_path, capsys, gate, says):
    _write(tmp_path, "a.json", "a", [True] * 9)
    assert compare.main([str(tmp_path), "--gate", gate]) == 2
    assert says in capsys.readouterr().err


def _separable(folder):
    """Two models that `ner` separates: the gate passes over these alone."""
    folder.mkdir(exist_ok=True)
    _write(folder, "a.json", "a", [True] * 30)
    _write(folder, "b.json", "b", [False] * 6 + [True] * 24)
    return str(folder)


@pytest.mark.parametrize("name,text", [
    ("gone.json", None), ("gone", None), ("cut.json", '{"model": "c", "dim'),
    ("list.json", "[]"), ("bytes.json", b"\xff\xfe\x00"),
], ids=["no_file", "no_folder", "cut_short", "not_a_run", "not_text"])
def test_a_gate_that_could_not_read_a_path_does_not_pass(tmp_path, capsys, name, text):
    """The gate answered for the runs it found, and said yes about the one that was missing."""
    runs = _separable(tmp_path / "runs")
    assert compare.main([runs, "--gate", "ner"]) == 0
    broken = tmp_path / name
    if text is not None:
        broken.write_bytes(text if isinstance(text, bytes) else text.encode())
    assert compare.main([runs, str(broken), "--gate", "ner"]) == 2
    assert f"could not read {broken}" in capsys.readouterr().err
    # Without a gate the tool only informs: it says so and goes on with what it has.
    assert compare.main([runs, str(broken), "--discriminate"]) == 0


def test_a_folder_with_no_run_in_it_does_not_pass_the_gate(tmp_path):
    (tmp_path / "empty").mkdir()
    assert compare.main([_separable(tmp_path / "runs"), str(tmp_path / "empty"),
                         "--gate", "ner"]) == 2


@pytest.mark.parametrize("gate,code", [("ner", 0), ("ego", 2)])
def test_the_gate_is_evaluated_also_when_a_pair_is_asked_for(tmp_path, capsys, gate, code):
    """`--pair` only informs and answered first, so the gate beside it was never evaluated."""
    runs = _separable(tmp_path / "runs")
    assert compare.main([runs, "--pair", "a", "b", "--gate", gate]) == code
    out = capsys.readouterr()
    assert f"gate {gate}:" in out.out + out.err and "PAIRED  a  vs  b" in out.out


def test_a_gate_that_says_no_is_still_no_beside_a_pair(tmp_path):
    _write(tmp_path, "a.json", "a", [True] * 30)
    _write(tmp_path, "b.json", "b", [False] * 5 + [True] * 25)
    assert compare.main([str(tmp_path), "--pair", "a", "b", "--gate", "ner"]) == 1
    # ...and a pair that names a model nobody measured is an error beside a gate that passes.
    assert compare.main([_separable(tmp_path / "runs"), "--pair", "a", "z", "--gate", "ner"]) == 2
