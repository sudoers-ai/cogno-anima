"""Whether what a function costs grows with its text or with the square of it, measured in the test.

A bound in seconds is about the machine: wide enough for a slow one, it also passes a scan that has
gone quadratic on a fast one. Here the text is its own yardstick. The same shape is measured at four
sizes, eight times apart, in the processor time of this process: a linear cost is multiplied by 8 at
each step and a square one by 64, whatever the machine.
"""

from __future__ import annotations

import time
from typing import Callable

STEP = 8
#: Three times the linear step, and less than half of the square one.
CEILING = 3 * STEP


def _least(run: "Callable[[str], object]", text: str, tries: int, enough: float = 0.0) -> float:
    """The least ``run`` took on ``text``: another try is not wanted once one took ``enough``."""
    least = float("inf")
    while tries and least > enough:
        started = time.process_time()
        run(text)
        least, tries = min(least, time.process_time() - started), tries - 1
    return least


def assert_linear(run: "Callable[[str], object]", make: "Callable[[int], str]", count: int) -> None:
    """``run`` on ``make(count)`` costs what a linear scan does, against the smaller sizes.

    The least of a few runs counts, so that a pause of the machine is not a cost. From the smallest
    size up: a square cost fails where it is still cheap to find."""
    before = _least(run, make(count // STEP ** 3), 5)
    for size in (count // STEP ** 2, count // STEP, count):
        text, most = make(size), CEILING * before
        took = _least(run, text, 3, most if size == count else 0.0)
        assert took <= most, (f"{len(text)} characters take {took:.3f} s, {took / before:.0f} times "
                              "what an eighth of them does")
        before = took
