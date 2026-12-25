"""Where a recorded run came from, and whether that is enough to cite it.

A run JSON under `cognobench/results/` is a REFERENCE: somebody will compare against it, or
copy a number out of it, long after the machine that made it is gone. `problems` lists what
is missing for that, one sentence per fact; an empty list is a run whose origin is on record.
`stale` answers a different question, and is a label rather than a fault: which of its
dimensions were measured on a suite that is no longer today's.

Pure functions over the JSON. Nothing here opens a file, reads the clock or asks git.
"""

from __future__ import annotations

import re

from cognobench.types import PARTIAL_OPTIONS, suite_key

# The dimensions that run the whole reference pipeline: their score depends on how
# `cognobench/pipeline.py` wires the stages, which no suite hash covers.
WIRED_DIMENSIONS = ("conversations", "sessions")

#: What `config["wiring"]` means when it is absent: the first wiring, never stamped.
FIRST_WIRING = "ref-1"

# An absolute path of somebody's machine: a POSIX home/root/temporary directory, or a drive.
_LOCAL_PATH = re.compile(r"(?<![\w.:/])(?:/(?:home|Users|root|tmp|var|mnt|srv|opt)/|[A-Za-z]:\\)")


def wiring_of(run: dict) -> str:
    """The pipeline wiring a run was made with."""
    return (run.get("config") or {}).get("wiring") or FIRST_WIRING


def partial_options(config: dict) -> "list[str]":
    """The options of `PARTIAL_OPTIONS` this configuration has switched on."""
    return [name for name in PARTIAL_OPTIONS if (config or {}).get(name)]


def _strings(value: object, where: str = ""):
    """Every string of a JSON value with the key path that leads to it."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _strings(inner, f"{where}.{key}" if where else str(key))
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from _strings(inner, where)
    elif isinstance(value, str):
        yield where, value


def problems(run: dict) -> "list[str]":
    """What this run does not say about its own origin. Empty = it can be a reference."""
    found: "list[str]" = []
    config = run.get("config") or {}

    tree = config.get("tree") or {}
    if not tree.get("sha"):
        found.append("no tree sha: nothing says which code produced it")
    else:
        if tree.get("dirty"):
            found.append("dirty tree: the sha does not describe the code that ran")
        if not tree.get("ruler"):
            found.append("no ruler: the version of cognobench/ itself is not pinned")

    # What the run says about ITSELF. The checks quote the cases and the model's replies,
    # which are the measurement and not a statement about this machine.
    about_itself = {**run, "dimensions": [
        {k: v for k, v in d.items() if k != "checks"} for d in run.get("dimensions") or []]}
    paths = [where for where, text in _strings(about_itself)
             if where == "config.tree.path" or _LOCAL_PATH.search(text)]
    found.extend(f"local path recorded in {where}" for where in dict.fromkeys(paths))

    for option in partial_options(config):
        found.append(f"partial run: --{option}")

    suites = run.get("suites") or {}
    ran = [d.get("dimension", "?") for d in run.get("dimensions") or []]
    if not ran:
        found.append("no dimension in it")
    for key in dict.fromkeys(suite_key(name) for name in ran):
        if not (suites.get(key) or {}).get("suite_hash"):
            found.append(f"no suite hash for {key}")

    wired = [name for name in ran if name in WIRED_DIMENSIONS]
    if wired and not config.get("wiring"):
        found.append(f"no wiring stamp for {', '.join(wired)}")
    return found


def stale(run: dict, pins: "dict[str, dict]") -> "list[str]":
    """The dimensions of `run` measured on a suite that is not the one pinned today.

    A LABEL: an old number is history, it is not an error. A dimension with no hash on
    record, or one that no longer exists, cannot be shown to be today's and is listed."""
    suites = run.get("suites") or {}
    ran = dict.fromkeys(suite_key(d.get("dimension", "?")) for d in run.get("dimensions") or [])
    return [key for key in ran
            if not (suites.get(key) or {}).get("suite_hash")
            or suites[key]["suite_hash"] != (pins.get(key) or {}).get("suite_hash")]
