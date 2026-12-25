"""Contract suites — one module and one pin per suite, found by being here.

The eight original dimensions each have a case file, a runner in `dimensions.py`, a row in
`suites.py` and a branch in `runner.py`. A contract suite has ONE file,
`cognobench/contracts/<dimension>.py`, that exposes `CONTRACT`, and one pin,
`cognobench/contracts/pins/<dimension>.json`. Adding a suite edits no shared table: `discover`
finds it, and the runner, the registry of versions and the tests read `discover`.

What a suite promises, and `tests/unit/test_bench_contracts.py` holds every one of them to:

* **The name of a check says who decides it.** `*_llm` reads the model's answer: those are the
  score of a run, they are left out of a stub's, and `--calibrate` never turns one green.
  `*_deterministic` is read over the model's run and holds with ANY model, so it has to pass under
  `--stub`; a run reports it beside its score. `*_unit` reads nothing a model wrote: it is a unit
  test of the library that needs the suite's turns, run under `--stub` and by the tests, and left
  out of a run with a model.
* **Every case brings its red twin.** `twins(case)` gives scripted replies that satisfy every
  check, and scripted replies that must turn at least one `*_llm` check red while the
  others stay green — on both of the executor's paths. A case whose wrong answer
  scores green measures nothing. A case that calls no model answers `None`, and then a call to
  any slot is an error.

Modules whose name opens with `_` are shared helpers and are not suites.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cognobench.types import SLOTS


@dataclass(frozen=True)
class Twins:
    """Scripted replies per slot, in the order the slot is called (see `_fixtures.Scripted`)."""

    right: dict[str, tuple]     # slot → scripted replies that satisfy every check
    wrong: dict[str, tuple]     # slot → replies that must turn at least one *_llm check red


@dataclass(frozen=True)
class Contract:
    """One suite: its version, the slots it asks, its cases, and how to run and script them."""

    dimension: str              # the --only name, e.g. "judge_contracts"
    suite_id: str               # e.g. "judge-contracts-v1"
    slots: tuple[str, ...]      # among noumeno, ner, scope, ego, judge, voice
    cases: tuple                # frozen dataclasses with .id and .lang
    run: Callable               # async run(cases, slots, embedder, *, calibrate) -> DimensionResult
    twins: Callable             # twins(case) -> Twins, or None when the case calls no model


def discover() -> dict[str, Contract]:
    """Every suite of this package, by dimension, in name order.

    A module that breaks one of the rules the rest of the bench relies on raises here, with the
    module's name: a suite that is skipped in silence is a suite nobody runs."""
    found: dict[str, Contract] = {}
    for name in sorted(info.name for info in pkgutil.iter_modules(__path__)):
        if name.startswith("_"):
            continue
        contract = getattr(importlib.import_module(f"{__name__}.{name}"), "CONTRACT", None)
        if contract is None:
            continue
        if contract.dimension != name:
            raise ValueError(f"contracts/{name}.py declares dimension {contract.dimension!r}: "
                             f"the module's name is what finds its pin")
        unknown = [slot for slot in contract.slots if slot not in SLOTS]
        if unknown:
            raise ValueError(f"contracts/{name}.py declares unknown slots {unknown}")
        ids = [case.id for case in contract.cases]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"contracts/{name}.py needs cases with distinct ids")
        found[name] = contract
    return found


def pin_file(dimension: str) -> Path:
    """Where the version of a suite is pinned: `pins/<dimension>.json` beside its module."""
    for folder in __path__:
        if (Path(folder) / f"{dimension}.py").exists():
            return Path(folder) / "pins" / f"{dimension}.json"
    return Path(__file__).resolve().parent / "pins" / f"{dimension}.json"
