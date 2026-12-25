"""The one way a score becomes a table cell.

Three things travel together or the number is not citable: the median, the interval and the
n (`BENCHMARKS.md`, "Reading a number from this bench"). `cite` writes the cell with all of
them, plus the suite and the date, and RAISES when one is missing; `single_draw` is what one
run may be written as. A table built from anything else can lose its n without anybody
noticing, so `report.render_markdown` calls these and nothing else.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

#: How many runs a citable number needs.
MIN_RUNS = 3
#: ...and how many when they came from a local backend, agree exactly and no check moved.
MIN_RUNS_REPRODUCED = 2


class Uncitable(ValueError):
    """This score may not be written as a result, and the message says what it lacks."""


def _labelled(model: str, suite: str, date: str) -> None:
    for name, value in (("model", model), ("suite", suite), ("date", date)):
        if not str(value or "").strip():
            raise Uncitable(f"no {name}: the number would not say what it measured")


def cite(scores: "Sequence[tuple[int, int]]", *, model: str, suite: str, date: str,
         unstable: int, local: bool = False) -> str:
    """`median/total [min–max], n=…, … unstable, suite, date` for repeated runs of ONE model.

    `scores` is one `(correct, total)` per run. The exception to n=3 is the one this bench
    already practises: a LOCAL backend whose two runs are identical with no unstable check. A
    hosted provider gets no such exception, because its agreement does not promise the next
    draw."""
    _labelled(model, suite, date)
    runs = [(int(correct), int(total)) for correct, total in scores]
    n = len(runs)
    totals = {total for _correct, total in runs}
    if len(totals) > 1:
        raise Uncitable(f"{model}: different denominators {sorted(totals)} are not repeats "
                        f"of one measurement")
    correct = [c for c, _total in runs]
    reproduced = (local and n >= MIN_RUNS_REPRODUCED and len(set(correct)) == 1
                  and unstable == 0)
    if n < MIN_RUNS and not reproduced:
        raise Uncitable(f"{model}: n={n}, and a citable number needs n={MIN_RUNS} (or "
                        f"n={MIN_RUNS_REPRODUCED} identical runs of a local backend)")
    if totals == {0}:
        raise Uncitable(f"{model}: no check was scored")
    # The rounding of `types.aggregate_runs`: one median, in the table and in the report.
    return (f"{int(statistics.median(correct))}/{totals.pop()} "
            f"[{min(correct)}–{max(correct)}], n={n}, {unstable} unstable, {suite}, {date}")


def single_draw(correct: int, total: int, *, model: str, suite: str, date: str) -> str:
    """One run, written as what it is."""
    _labelled(model, suite, date)
    return f"{correct}/{total}, single run, n=1, not citable, {suite}, {date}"
