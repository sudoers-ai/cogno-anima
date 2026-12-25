"""What `compare.py` refuses to join, and what it says a dimension can decide."""

from __future__ import annotations

import json

import pytest

from cognobench import compare


def _write(tmp_path, name, model, votes, *, dim="ner", wiring=None):
    """One stamped run: `votes` is one bool per check of `dim`."""
    config = {"tree": {"sha": "a" * 40}}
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
    assert compare.main([str(tmp_path), "--gate", "conversations"]) == 1


def test_the_wiring_is_nobodys_business_outside_the_pipeline(tmp_path):
    """The twin: a dimension that runs one stage does not read the pipeline."""
    _write(tmp_path, "a.json", "m", [True])
    _write(tmp_path, "b.json", "m", [False], wiring="ref-2")
    votes = compare._index(compare.load_runs([tmp_path]))["m"]["dims"]["ner"][("c0", "f")]
    assert sorted(votes) == [False, True]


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


def test_a_dimension_nobody_measured_does_not_pass_the_gate(tmp_path, capsys):
    _write(tmp_path, "a.json", "a", [True] * 9)
    assert compare.main([str(tmp_path), "--gate", "ego"]) == 1
    assert "not measured" in capsys.readouterr().err
