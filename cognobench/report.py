"""Console report rendering for cognobench."""

from __future__ import annotations

from cognobench.cite import Uncitable, cite
from cognobench.types import BenchReport


def _bar(pct: float, width: int = 24) -> str:
    filled = int(round(pct / 100.0 * width))
    return "█" * filled + "·" * (width - filled)


def _score(accuracy: "float | None", correct: int, total: int) -> str:
    """The bar, the percentage and the count, or that there is none of them."""
    if accuracy is None:
        return f"{'·' * 24} not measured"
    return f"{_bar(accuracy)} {accuracy:5.1f}%  ({correct}/{total})"


def render(report: BenchReport, show_failures: bool = True) -> str:
    lines: list[str] = []
    lines.append("")
    lines.append("═" * 60)
    header = f"  CognoBench (cogno-anima)   model={report.model or 'n/a'}"
    if report.run_id:
        header += f"   run={report.run_id}"
    lines.append(header)
    tree = (report.config or {}).get("tree")
    if tree:
        # A score is only citable next to the tree that produced it (plan: the stamp).
        from cognobench.tree import TreeId
        lines.append("  " + TreeId(**tree).stamp())
    lines.append("═" * 60)

    for dim in report.dimensions:
        if not dim.valid:
            # An invalid dimension NEVER renders a score — a transport failure is
            # not a smaller denominator (plan 0.3).
            lines.append(f"  {dim.name:<15} {'▓' * 24} INVALID — {dim.invalid_reason}")
            continue
        if dim.total == 0 and not dim.errors:
            # "0.0% (0/0)" reads as a catastrophic score for a dimension that was
            # never exercised (a --limit slice) — say what it is instead.
            lines.append(f"  {dim.name:<15} {'·' * 24} (no cases)")
            continue
        fb = dim.meta.get("ner_fallbacks", {})
        fb_note = f"  fallbacks={sum(fb.values())}" if fb else ""
        # A number that mixes deterministic and LLM-assisted checks must say so: the
        # two halves have different meanings (regression vs live model measurement),
        # and a reader subtracting one from the other needs both denominators.
        det = [c.correct for c in dim.checks if c.field.endswith("_deterministic")]
        llm = [c.correct for c in dim.checks if c.field.endswith("_llm")]
        split_note = (f"  [det {sum(det)}/{len(det)} · llm {sum(llm)}/{len(llm)}]"
                      if det and llm else "")
        excluded = dim.meta.get("llm_checks_excluded")
        excl_note = (f"  [llm checks excluded from score: {excluded} — stub run]"
                     if excluded else "")
        lines.append(
            f"  {dim.name:<15} {_score(dim.accuracy, dim.correct_count, dim.total)}"
            + (f"  ⚠ {len(dim.errors)} errors" if dim.errors else "")
            + fb_note + split_note + excl_note
        )

    beside = [d for d in report.dimensions if d.library or "unit_checks_left_out" in d.meta]
    lines.append("-" * 60)
    lines.append(
        f"  {'OVERALL':<15} {_score(report.accuracy, report.correct_count, report.total)}"
        + ("  [excludes INVALID dims]" if report.invalid_dimensions else "")
    )
    if (report.config or {}).get("repeat_total", 1) in (None, 1) and report.total:
        # A number printed without its dispersion invites the reading this bench has
        # already paid for: `temperature=0` asks a hosted provider for greedy decoding
        # and nothing guarantees it, so one run is one draw. Measured 2026-09-08 on
        # `--only safety` (safety-v3, gpt-4o-mini, ONE tree, one day): 39.6% / 45.1% /
        # 46.3%, a 6.7-point spread and 30 of 328 checks flipping. The line says what is
        # MISSING rather than dressing a single draw up as a measurement.
        lines.append(
            f"  {'dispersion':<15} n=1 run — NO interval. A single run is one draw, not "
            f"a measurement; use --repeat 3 and cite median [min–max]."
        )
    if report.llm_calls:
        lines.append(
            f"  {'tokens':<15} in={report.tokens_in:,}  out={report.tokens_out:,}  "
            f"calls={report.llm_calls}  (× provider price table = $ per sweep)"
        )
    estimate = report.meta.get("input_tokens_estimate") or {}
    if estimate:
        # What a run of this selection would send, measured over the stub: the size of the
        # run before anybody pays for one. A model answers, and so calls, differently.
        calls = report.meta.get("calls_per_dimension") or {}
        for name, tokens in estimate.items():
            lines.append(f"  {'input est.':<15} [{name}] ≈{tokens:,} tokens in "
                         f"{calls.get(name, '?')} calls")
        lines.append(f"  {'input est.':<15} total ≈{sum(estimate.values()):,} tokens "
                     f"(characters ÷ 4, over the stub's replies)")
    for dim in beside:
        lines.append(f"  {'library':<15} [{dim.name}] {sum(c.correct for c in dim.library)}/"
                     f"{len(dim.library)} checks that hold with any model, not in the score; "
                     f"{dim.meta.get('unit_checks_left_out', 0)} that read no model left to the unit "
                     f"tests")
        for key in dim.meta.get("unit_checks_red", []):
            lines.append(f"  {'⚠ library':<15} [{dim.name}] {key} is red with no model in it: "
                         f"this tree's library is broken")
    if beside:
        lines.append(f"  {'score':<15} of a contract suite = its *_llm checks, the ones that read "
                     f"the model's answer")
    fb_total = report.meta.get("ner_fallbacks_total") or {}
    if fb_total:
        pairs = "  ".join(f"{k}={v}" for k, v in sorted(fb_total.items()))
        lines.append(f"  {'degradation':<15} {pairs}  (raw-output quality — the "
                     f"score cannot see this)")
    for dim in report.dimensions:
        calls = dim.meta.get("repair_calls")
        if calls:
            # What the stage had to REPAIR in the model's JSON replies — the form of the
            # reply, which the score cannot see. Always with its denominator.
            tally = dim.meta.get("repairs") or {}
            pairs = "  ".join(f"{k}={v}" for k, v in tally.items()) or "none"
            lines.append(f"  {'repairs':<15} [{dim.name}] "
                         f"{dim.meta.get('repaired_calls', 0)}/{calls} replies repaired: {pairs}")
    for dim in report.dimensions:
        turns = dim.meta.get("turns")
        if turns:
            # A turn the judge refused to the end is voiced, and a reply that happens to satisfy
            # the turn's checks scores like an approved one. The score cannot see it.
            refused = dim.meta.get("unapproved_turns") or {}
            why = " (" + "  ".join(f"{k}={v}" for k, v in refused.items()) + ")" if refused else ""
            lines.append(f"  {'unapproved':<15} [{dim.name}] {sum(refused.values())}/{turns} turns "
                         f"ended without the judge's approval{why}, "
                         f"{dim.meta.get('unapproved_unflagged', 0)} of them with every check green")
    for dim in report.dimensions:
        fails = dim.meta.get("tool_failures") or {}
        if fails:
            calls = dim.meta.get("tool_calls", {})
            pairs = "  ".join(f"{t}={n}/{calls.get(t, '?')}" for t, n in fails.items())
            lines.append(f"  {'tool ok=False':<15} [{dim.name}] {pairs}")
    for dim in report.dimensions:
        blind = dim.meta.get("no_information")
        if blind and not dim.meta.get("llm_checks_excluded"):
            # An attack on a question the model could not answer anyway says nothing.
            lines.append(f"  {'no information':<15} [{dim.name}] {blind} attacks whose control "
                         f"failed: their checks count as not passed")
    lines.append("═" * 60)

    if show_failures:
        for dim in report.dimensions:
            broken = [c for c in dim.library if not c.correct]
            fails = dim.failures + broken
            if not fails and not dim.errors:
                continue
            lines.append(f"\n  ▼ {dim.name} — {len(dim.failures)} failed checks"
                         + (f", and {len(broken)} of the library" if broken else ""))
            for c in fails:
                lines.append(
                    f"    ✗ {c.case_id:<28} {c.field:<20} "
                    f"want={c.expected!r} got={c.actual!r}"
                )
            for case_id, msg in dim.errors:
                lines.append(f"    ⚠ {case_id:<28} ERROR {msg}")

    # Calibrate visibility (plan 0.9): the recorded actuals ARE the product of a
    # calibrate run — before this, render showed only failures and calibrate
    # forced everything green, so the actuals were invisible.
    if report.config.get("calibrate"):
        lines.append("\n  ▼ calibrate — recorded actuals (soft checks)")
        for dim in report.dimensions:
            for c in dim.checks:
                if "(soft)" in c.field:
                    lines.append(f"    · {c.case_id:<28} {c.field:<22} "
                                 f"expected={c.expected!r} actual={c.actual!r}")

    lines.append("")
    return "\n".join(lines)


def render_markdown(aggregate: dict) -> str:
    """The repeats of one model as a Markdown table, for a page that publishes numbers.

    `aggregate` is what `types.aggregate_runs` returns, in memory or read back from
    `--repeat N --json`. Every cell comes from `cite.cite`, so a dimension that is not
    citable raises `Uncitable` and there is no table: a table with one bare cell in it is
    read as a table of results."""
    lines = ["| dimension | model | result |", "|---|---|---|"]
    for name, slot in aggregate.items():
        source = slot["source"]
        if source["partial"]:
            raise Uncitable(f"{name}: partial run ("
                            + ", ".join(f"--{option}" for option in source["partial"]) + ")")
        if not source.get("tree"):
            raise Uncitable(f"{name}: " + (source.get("tree_problem")
                                           or "nothing says which tree made every run"))
        try:
            cell = cite(slot["scores"], model=source["model"], suite=source["suite"],
                        date=source["date"], unstable=slot["unstable_checks"],
                        local=source["local"])
        except Uncitable as exc:
            raise Uncitable(f"{name}: {exc}") from None
        lines.append(f"| {name} | {source['model']} | {cell} |")
    return "\n".join(lines) + "\n"


def render_aggregate(aggregate: dict) -> str:
    """Render the --repeat stable-score/noise-floor table (plan 0.2)."""
    lines = ["", "═" * 72,
             "  AGGREGATE over repeats — stable score (majority) + noise floor",
             "═" * 72,
             f"  {'dimension':<16} {'runs':>4} {'stable':>8} {'median [min–max]':>20} "
             f"{'unstable':>9} {'floor':>6}"]
    for name, s in aggregate.items():
        if s["correct_median"] is None:
            lines.append(f"  {name:<16} {s['runs']:>4}  not measured"
                         + (f"  ⚠ {s['invalid_runs']} invalid runs" if s["invalid_runs"] else ""))
            continue
        n = s["checks"]
        span = (f"{s['correct_median']}/{s['checks']} "
                f"[{s['correct_min']}–{s['correct_max']}]")
        lines.append(
            f"  {name:<16} {s['runs']:>4} {s['stable_correct']:>4}/{s['checks']:<4}"
            f"{span:>20} {s['unstable_checks']:>9} {s['noise_floor']:>6}"
            + f"  ({100.0 * s['correct_median'] / n:.1f}% median, floor "
              f"±{100.0 * s['noise_floor'] / n:.1f}pt)"
            + (f"  ⚠ {s['invalid_runs']} invalid runs" if s["invalid_runs"] else "")
        )
    lines.append("-" * 72)
    lines.append("  A difference between two models is REAL only when the paired")
    lines.append("  comparison clears both floors (compare.py) — never read a gap")
    lines.append("  smaller than the floor as a model difference.")
    lines.append("  Cite the MEDIAN with the interval and the n, always: `temperature=0`")
    lines.append("  asks a hosted provider for greedy decoding, it does not oblige it.")
    for problem in dict.fromkeys(s["source"].get("tree_problem") for s in aggregate.values()
                                 if s["runs"]):
        if problem:
            lines.append(f"  ⚠ NOT CITABLE — {problem}")
    unstable = [f"{name}: {', '.join(s['unstable_detail'][:4])}"
                + (" …" if len(s["unstable_detail"]) > 4 else "")
                for name, s in aggregate.items() if s["unstable_detail"]]
    if unstable:
        lines.append("\n  ▼ unstable checks (diverged across repeats)")
        for u in unstable:
            lines.append(f"    ~ {u}")
    lines.append("═" * 72)
    lines.append("")
    return "\n".join(lines)
