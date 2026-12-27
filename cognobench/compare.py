"""compare.py — reads persisted run JSONs (--out) and answers the two questions
a single run cannot (plan 0.2 / 0.7):

* **Is model A really better than B?** Paired per-check comparison: with n=3
  and sd≈1.5 checks, aggregate gaps under ~4/125 are indistinguishable — but the
  noise concentrates in a small flaky fringe, so pairing per check recovers the
  power. A > B only when the continuity-corrected McNemar statistic clears
  p≈0.05 AND b−c clears both models' noise floors.
* **Which checks discriminate?** Per (dimension, case_id, field) across models:
  *discriminator* = ≥1 model stable-fails AND ≥1 stable-passes (what selection
  ranks on); *guard* = everyone stable-passes (regression net — an EGO-style
  100%-everywhere dimension is saturated and cannot pick a model); *suspect* =
  everyone stable-fails (instrument defect until proven otherwise → quarantine).

Join hygiene (each rule earned by a measured incident):
* --calibrate and --mutate runs are excluded — forced-green soft checks and
  sabotage artifacts are not model measurements.
* The join label folds slot overrides and --limit in, so a slot-swept or capped
  run never pools with a pure full run of the same base model.
* A run where a case raised a model-fault error (``case_error``) counts as a
  FAIL vote for every check key that case produced in the model's other runs —
  parse-flakiness is exactly what the noise floor exists to capture, and
  dropping the missing keys silently un-paired the cases where models differ
  most.
* Stable = STRICT majority (ties are fail-conservative), the same rule
  aggregate_runs uses — two tools disagreeing on "stable" from the same files
  was a review finding.
* Different suite versions never join: per model within a dimension, and across
  models in --discriminate.
* Different CODE TREES never join either (``--allow-tree-drift`` to override).
  The suite pin answers "same cases?"; the tree sha answers "same bench and same
  library?", and until it was recorded the second question had no answer at all:
  two runs from two trees pooled under one model label and the difference between
  the TREES was read as run-to-run noise.
* A run with NO stamp is refused too. It says nothing about the code that made it, so
  no comparison may claim anything about it. Every artifact older than the stamp has
  none; ``--allow-unstamped`` reads them, and the report names how many there were.
* Two MODELS are compared on one clean tree (``tree.one_clean_tree``). When they are not, the
  table is still printed, each dimension it touches is marked NOT CITABLE, and ``--gate`` exits
  2: the overrides above are for looking, and they never open a gate.
* The dimensions that run the whole reference pipeline (``reference.WIRED_DIMENSIONS``)
  also carry how it was wired (``config["wiring"]``). Two wirings hand the models different
  prompts over the same cases, so they never join — the suite hash cannot see it.

Usage:
    python -m cognobench.compare results/ --pair modelA modelB
    python -m cognobench.compare results/ --discriminate
    python -m cognobench.compare results/ --gate ner        # exit 1: it cannot rank models
                                                            # exit 2: nobody could tell
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

from cognobench.reference import WIRED_DIMENSIONS, wiring_of
from cognobench.tree import one_clean_tree
from cognobench.types import suite_key


def _read_runs(paths: list[Path]) -> tuple[list[dict], list[Path]]:
    """The runs of these paths, and what gave none: a file that is missing, cut short or not a
    run, and a folder with no JSON in it."""
    runs, unread = [], []
    for p in paths:
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        if not files:
            print(f"  ! no run in {p}", file=sys.stderr)
            unread.append(p)
        for f in files:
            try:
                run = json.loads(f.read_text(encoding="utf-8"))
                if not isinstance(run, dict):
                    raise ValueError("not a run")
                runs.append(run)
            except (ValueError, OSError) as exc:       # a bad JSON and bad UTF-8 are ValueErrors
                print(f"  ! skipping {f}: {exc}", file=sys.stderr)
                unread.append(f)
    return runs, unread


def load_runs(paths: list[Path]) -> list[dict]:
    return _read_runs(paths)[0]


def _stable(results: list[bool]) -> bool | None:
    """STRICT-majority verdict across repeats; ties are FAIL (conservative —
    and order-independent, unlike a Counter tie-break); None for no votes."""
    if not results:
        return None
    return sum(results) * 2 > len(results)


def _label(run: dict) -> str:
    """Join label: model + embedder + limit + chosen cases. Two runs join only if all four match.

    The embedder joined the label when it stopped being fixed (`--embed-model` accepts a
    `provider:model` spec now). Before that it was always local Ollama, so leaving it out was
    safe; after it, the same LLM under two embedders pooled into ONE label and `_stable()`
    majority-voted across them. Drift and goal-similarity read the embedder directly, so a
    deliberate configuration change was laundered into "unstable" — a real difference reported
    as noise, which is the one thing a comparison tool must never do."""
    label = run.get("model", "?")
    embed = run.get("config", {}).get("embed_model") or run.get("embed_model")
    if embed:
        label += f" +{embed}"
    limit = run.get("config", {}).get("limit")
    if limit:
        label += f" (limit={limit})"
    if cases := run.get("config", {}).get("cases"):
        label += f" (cases={','.join(sorted(cases))})"
    return label


def _tree_key(run: dict) -> str | None:
    """The code tree a run came out of, or None when it carries no stamp."""
    tree = (run.get("config") or {}).get("tree") or {}
    sha = tree.get("sha")
    if not sha:
        return None
    return f"{sha}+dirty" if tree.get("dirty") else sha


def _refuse_unstamped(label: str, runs: list[dict], allow: bool) -> list[dict]:
    """Drop the runs that do not say which code made them, or keep and NAME them when the
    caller asked for the old artifacts."""
    unstamped = sum(1 for r in runs if _tree_key(r) is None)
    if not unstamped:
        return runs
    if allow:
        print(f"  ! {label}: {unstamped}/{len(runs)} run(s) carry NO tree stamp — "
              f"pooled, but this comparison does not claim they ran the same code",
              file=sys.stderr)
        return runs
    print(f"  ! {label}: refusing {unstamped}/{len(runs)} run(s) with NO tree stamp — "
          f"nothing says which code made them. --allow-unstamped reads artifacts older "
          f"than the stamp.", file=sys.stderr)
    return [r for r in runs if _tree_key(r) is not None]


def _filter_tree_drift(label: str, runs: list[dict], allow: bool) -> list[dict]:
    """Keep only the runs from the FIRST stamped tree seen — the same shape the suite
    guard uses, for the same reason: pooling two trees turns a code difference into
    noise. An unstamped run that got this far was let in on purpose, and is KEPT:
    absence of a stamp is not evidence of drift."""
    keys = {k for k in (_tree_key(r) for r in runs) if k}
    dirty = sorted(k for k in keys if k.endswith("+dirty"))
    if dirty:
        print(f"  ! {label}: measured on a DIRTY tree ({', '.join(k[:7] for k in dirty)})"
              f" — the sha does not describe what ran", file=sys.stderr)
    if len(keys) <= 1:
        return runs
    if allow:
        print(f"  ! {label}: pooling {len(keys)} code trees "
              f"({', '.join(sorted(k[:7] for k in keys))}) — --allow-tree-drift",
              file=sys.stderr)
        return runs
    keep = next(k for k in (_tree_key(r) for r in runs) if k)
    dropped = sorted(k[:7] for k in keys if k != keep)
    print(f"  ! {label}: mixed code trees — keeping {keep[:7]}, dropping "
          f"{', '.join(dropped)}. Two trees are not two runs; re-measure both sides on "
          f"one tree, or pass --allow-tree-drift if the drift IS the question.",
          file=sys.stderr)
    return [r for r in runs if _tree_key(r) in (keep, None)]


def _pin(run: dict, dimension: str) -> tuple | None:
    """What two runs of a dimension must share to be joined: the suite, and for a dimension
    that runs the whole pipeline, the wiring. None when the run recorded neither."""
    suite = (run.get("suites") or {}).get(suite_key(dimension)) or {}
    pin = (suite["suite_id"], suite["suite_hash"]) if suite else ()
    if dimension in WIRED_DIMENSIONS:
        pin += (f"wiring={wiring_of(run)}",)
    return pin or None


def _index(runs: list[dict], allow_tree_drift: bool = False,
           allow_unstamped: bool = False) -> dict[str, dict]:
    """label → {suites: {dim: pin}, trees: {dim: [stamps]}, dims: {dim: {key: [votes]}}}.

    Collected per run first so a case_error can be expanded into FAIL votes for
    every key that case produced in the model's OTHER runs."""
    per_label: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        cfg = run.get("config", {})
        if cfg.get("mutate") or cfg.get("calibrate") or cfg.get("stub"):
            continue
        per_label[_label(run)].append(run)

    out: dict[str, dict] = {}
    for label, label_runs in per_label.items():
        label_runs = _refuse_unstamped(label, label_runs, allow_unstamped)
        label_runs = _filter_tree_drift(label, label_runs, allow_tree_drift)
        if not label_runs:
            continue
        slot = {"suites": {}, "trees": defaultdict(list),
                "dims": defaultdict(lambda: defaultdict(list))}
        parsed: list[tuple[dict, dict, dict]] = []   # (dim→{key: bool}, dim→errored ids, run)
        for run in label_runs:
            checks_by_dim: dict[str, dict] = defaultdict(dict)
            errors_by_dim: dict[str, set] = defaultdict(set)
            for dim in run.get("dimensions", []):
                if not dim.get("valid", True) or "checks" not in dim:
                    continue
                name = dim["dimension"]
                pin = _pin(run, name)
                if pin:
                    prev = slot["suites"].setdefault(name, pin)
                    if prev != pin:
                        what = ("pipeline wirings"
                                if name in WIRED_DIMENSIONS and prev[:-1] == pin[:-1]
                                else "suite versions")
                        print(f"  ! {label}/{name}: mixed {what} {prev} vs "
                              f"{pin} — refusing to join (re-baseline instead)",
                              file=sys.stderr)
                        continue
                slot["trees"][name].append((run.get("config") or {}).get("tree"))
                for c in dim["checks"]:
                    if c["field"] == "case_error":
                        errors_by_dim[name].add(c["case_id"])
                    else:
                        checks_by_dim[name][(c["case_id"], c["field"])] = bool(c["correct"])
            parsed.append((checks_by_dim, errors_by_dim, run))

        # Universe per dimension = union of keys across this label's runs.
        universe: dict[str, set] = defaultdict(set)
        for checks_by_dim, _errs, _run in parsed:
            for name, checks in checks_by_dim.items():
                universe[name].update(checks)

        for checks_by_dim, errors_by_dim, _run in parsed:
            for name, keys in universe.items():
                run_checks = checks_by_dim.get(name, {})
                errored = errors_by_dim.get(name, set())
                for key in keys:
                    if key in run_checks:
                        slot["dims"][name][key].append(run_checks[key])
                    elif key[0] in errored:
                        # The case garbled this run: every check it would have
                        # emitted counts as failed — never silently unpaired.
                        slot["dims"][name][key].append(False)
                    # else: dimension not run / different selection — no vote.
        out[label] = slot
    return out


def _floors(model_slot: dict) -> dict[str, int]:
    floors = {}
    for dim, checks in model_slot["dims"].items():
        unstable = sum(1 for v in checks.values() if len(set(v)) > 1)
        floors[dim] = max(unstable, 2)
    return floors


def _not_citable(slots: "list[dict]", dim: str) -> str:
    """Why `dim` over these models is not a comparison of the MODELS; "" when it is one."""
    return one_clean_tree(tree for slot in slots
                          for tree in (slot.get("trees") or {}).get(dim, ()))[1]


def _marked(why: str) -> str:
    return f"  ⚠ NOT CITABLE: {why}" if why else ""


def _significant(b: int, c: int) -> bool:
    """Continuity-corrected McNemar: (|b−c|−1)²/(b+c) > 3.84 (χ², p≈0.05).
    The uncorrected 2·√(b+c) rule is anti-conservative exactly at this bench's
    typical discordant counts (b=7,c=1 → exact p≈0.07 yet "wins")."""
    if b + c == 0:
        return False
    return (abs(b - c) - 1) ** 2 / (b + c) > 3.84


def _thresholds() -> tuple[int, int]:
    """(fewest discordant checks any verdict needs, fewest that show a 3-to-1 split).

    Read off `_significant`, never written down: below the first number every comparison
    is a tie by construction, however good the better model is."""
    one_sided = next(n for n in itertools.count(1) if _significant(n, 0))
    three_to_one = next(4 * k for k in itertools.count(1) if _significant(3 * k, k))
    return one_sided, three_to_one


FLOOR_ONLY, CAN_SEPARATE, SEES_3_TO_1 = "floor only", "can separate", "sees 3:1"


def power(discriminators: int, floor: int) -> str:
    """What a dimension can say about two models, from the checks that tell models apart and
    the largest noise floor among the models measured. A verdict has to clear BOTH
    (`pair`), so a dimension that cannot is a qualification floor: it can reject a model
    and it cannot rank two that pass."""
    one_sided, three_to_one = _thresholds()
    if discriminators < one_sided or discriminators <= floor:
        return FLOOR_ONLY
    if discriminators >= three_to_one and discriminators // 2 > floor:
        return SEES_3_TO_1
    return CAN_SEPARATE


def pair(by_model: dict, a: str, b: str) -> int:
    """Paired comparison per dimension. Exit 0 always (informational)."""
    sa, sb = by_model.get(a), by_model.get(b)
    if not sa or not sb:
        print(f"models found: {sorted(by_model)}", file=sys.stderr)
        return 2
    fa, fb = _floors(sa), _floors(sb)
    print(f"\n  PAIRED  {a}  vs  {b}")
    print(f"  {'dimension':<16} {'A>B':>4} {'B>A':>4} {'floorA':>7} {'floorB':>7}  verdict")
    for dim in sorted(set(sa["dims"]) & set(sb["dims"])):
        if sa["suites"].get(dim) and sb["suites"].get(dim) \
                and sa["suites"][dim] != sb["suites"][dim]:
            print(f"  {dim:<16} suite versions or pipeline wirings differ — not comparable")
            continue
        ca, cb = sa["dims"][dim], sb["dims"][dim]
        common = set(ca) & set(cb)
        bwins = cwins = 0
        for key in common:
            va, vb = _stable(ca[key]), _stable(cb[key])
            if va is True and vb is False:
                bwins += 1          # b in McNemar's notation: A passes, B fails
            elif va is False and vb is True:
                cwins += 1
        diff = bwins - cwins
        floor = max(fa.get(dim, 2), fb.get(dim, 2))
        if _significant(bwins, cwins) and abs(diff) > floor:
            verdict = f"{a if diff > 0 else b} WINS"
        else:
            verdict = "TIE (decide by cost / error direction, or escalate BOTH to n=10)"
        print(f"  {dim:<16} {bwins:>4} {cwins:>4} {fa.get(dim, 2):>7} {fb.get(dim, 2):>7}  {verdict}"
              + _marked(_not_citable([sa, sb], dim)))
    return 0


def _no_gate(gate: str, why: str) -> int:
    """The gate fails CLOSED, and not with the exit code of a dimension that was looked at."""
    print(f"\n  gate {gate}: cannot be evaluated — {why}", file=sys.stderr)
    return 2


def discriminate(by_model: dict, gate: str | None = None) -> int:
    """Tag every check across the model matrix, and say per dimension what its
    discriminators can decide (`power`). With `gate`, the exit code is 0 when THAT dimension
    can separate two models, 1 when it cannot, and 2 when there is nothing to answer from:
    fewer than two models measured it, or not on the same cases, or not on one clean tree.

    Cross-model suite guard: a dimension only joins when EVERY model measured it
    on the same suite pin — A on ner-v1 vs B on ner-v2 would tag suite drift as
    a model difference."""
    pins: dict[str, set] = defaultdict(set)
    for slot in by_model.values():
        for dim, pin in slot["suites"].items():
            pins[dim].add(pin)
    skipped = {dim for dim, ps in pins.items() if len(ps) > 1}
    for dim in sorted(skipped):
        print(f"  ! {dim}: models measured on different suite versions or pipeline "
              f"wirings {sorted(pins[dim])} — excluded from tagging", file=sys.stderr)

    checks: dict[tuple[str, str, str], dict[str, bool]] = defaultdict(dict)
    for model, slot in by_model.items():
        for dim, dchecks in slot["dims"].items():
            if dim in skipped:
                continue
            for key, results in dchecks.items():
                v = _stable(results)
                if v is not None:
                    checks[(dim, *key)][model] = v

    tags: dict[str, list] = {"discriminator": [], "guard": [], "suspect": []}
    for key, verdicts in checks.items():
        vals = set(verdicts.values())
        if vals == {True}:
            tags["guard"].append(key)
        elif vals == {False}:
            tags["suspect"].append(key)
        else:
            tags["discriminator"].append(key)

    n_models = len(by_model)
    print(f"\n  DISCRIMINATION over {n_models} models "
          f"({', '.join(sorted(by_model))})")
    for tag, items in tags.items():
        print(f"\n  ▼ {tag} ({len(items)})")
        for dim, case_id, fld in sorted(items)[:40]:
            print(f"    {dim:<16} {case_id:<30} {fld}")
        if len(items) > 40:
            print(f"    … +{len(items) - 40} more")

    # Saturation alarm (the EGO-100%-across-9-models case): a dimension with
    # zero discriminators cannot rank models — it is a qualification floor.
    by_dim: dict[str, dict[str, int]] = defaultdict(lambda: {"d": 0, "g": 0, "s": 0})
    for (dim, _, _f) in tags["discriminator"]:
        by_dim[dim]["d"] += 1
    for (dim, _, _f) in tags["guard"]:
        by_dim[dim]["g"] += 1
    for (dim, _, _f) in tags["suspect"]:
        by_dim[dim]["s"] += 1
    floors: dict[str, int] = defaultdict(int)
    for slot in by_model.values():
        for dim, floor in _floors(slot).items():
            floors[dim] = max(floors[dim], floor)
    one_sided, three_to_one = _thresholds()
    print(f"\n  ▼ per-dimension summary (saturated = 0 discriminators; under {one_sided} "
          f"every pair is a TIE by construction, {three_to_one} show a 3-to-1 split)")
    verdicts_by_dim: dict[str, str] = {}
    for dim, c in sorted(by_dim.items()):
        verdicts_by_dim[dim] = power(c["d"], floors[dim])
        note = "  ⚠ SATURATED — cannot rank models" if c["d"] == 0 else ""
        note += "  ⚠ has suspects (quarantine: everyone stable-fails)" if c["s"] else ""
        note += _marked(_not_citable(list(by_model.values()), dim))
        print(f"    {dim:<16} disc={c['d']:<4} guard={c['g']:<4} suspect={c['s']:<3} "
              f"floor={floors[dim]:<3} {verdicts_by_dim[dim]}{note}")
    if gate:
        measured = sum(1 for slot in by_model.values() if slot["dims"].get(gate))
        if gate in skipped:
            return _no_gate(gate, "its models do not share a suite version and a wiring")
        if measured < 2:
            return _no_gate(gate, f"measured by {measured} model{'s' * (measured != 1)}, "
                                  f"and it takes two")
        why = _not_citable(list(by_model.values()), gate)
        if why:
            return _no_gate(gate, why)
        found = verdicts_by_dim[gate]
        if found in (CAN_SEPARATE, SEES_3_TO_1):
            print(f"\n  gate {gate}: {found}")
            return 0
        print(f"\n  gate {gate}: {found} — it cannot rank two models", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cognobench.compare")
    ap.add_argument("paths", nargs="+", type=Path,
                    help="results dirs or run JSONs (from --out)")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"),
                    help="paired per-check comparison between two model labels")
    ap.add_argument("--discriminate", action="store_true",
                    help="tag guard/discriminator/suspect across all models found")
    ap.add_argument("--gate", metavar="DIMENSION",
                    help="--discriminate, with exit 1 when DIMENSION cannot separate two "
                         "models and 2 when that could not be evaluated (a path that was not "
                         "read, fewer than two models, not one clean tree); evaluated before "
                         "--pair")
    ap.add_argument("--include-stub", action="store_true",
                    help="index stub runs too (self-tests of the tool only)")
    ap.add_argument("--allow-tree-drift", action="store_true",
                    help="pool runs measured on DIFFERENT code trees (refused by "
                         "default — a tree difference is not run-to-run noise)")
    ap.add_argument("--allow-unstamped", action="store_true",
                    help="read runs that carry NO tree stamp (refused by default: nothing "
                         "says which code made them) — for artifacts older than the stamp")
    args = ap.parse_args(argv)

    runs, unread = _read_runs(args.paths)
    if args.include_stub:
        for r in runs:
            r.setdefault("config", {})["stub"] = False
    by_model = _index(runs, allow_tree_drift=args.allow_tree_drift,
                      allow_unstamped=args.allow_unstamped)
    if not by_model:
        print("no valid runs found (calibrate/mutate/stub runs are excluded, and so are "
              "runs with no tree stamp)", file=sys.stderr)
        return 2
    code = 0
    if args.gate and unread:
        code = _no_gate(args.gate, f"could not read {', '.join(map(str, unread))}")
    elif args.discriminate or args.gate:
        code = discriminate(by_model, gate=args.gate)
    if args.pair:
        paired = pair(by_model, *args.pair)
        return code or paired
    if not (args.discriminate or args.gate):
        ap.print_help()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
