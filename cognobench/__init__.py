"""
cognobench — cognitive benchmark for cogno-anima.

Self-contained and not shipped in the wheel: it drives the stages directly, with any
`LLMBackend` and `Embedder`, and has no business or infrastructure coupling.

Eight original dimensions (`runner.CORE_DIMENSIONS`): noumeno, ner, id, safety, ego, superego
(scored as scope, judge and voice), drift, and conversations, which runs whole sessions through
the reference pipeline. The contract suites are found in `cognobench/contracts/`, one module
each. `cognobench/CLAUDE.md` is the design; `BENCHMARKS.md` says how to read a number.
"""

from cognobench.types import CheckResult, DimensionResult, BenchReport

__all__ = ["CheckResult", "DimensionResult", "BenchReport"]
