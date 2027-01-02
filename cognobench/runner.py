"""
cognobench CLI runner.

Drives the cogno-anima cognitive stages (NOUMENO → NER → ID → Drift) over curated
case sets and prints a scored report. Defaults to a local Ollama backend;
`--stub` runs a fast plumbing smoke test with no model.

Fase-0 mechanics live here: per-run persistence (``--out``), the repeat mode with
its stable-score aggregate (``--repeat``), the NER-fallback side metric (a
logging handler — the coercion event is log-only in the stage), and non-zero
exit when any dimension came back INVALID (transport failure ≠ a smaller
denominator, and CI/sweep scripts must be able to see the difference). An
exception nobody caught inside a dimension makes THAT dimension INVALID, by its
class, and the run goes on: the ones before it were paid for.

The dimensions are the eight original ones plus every suite `cognobench/contracts/` holds.

``--budget-tokens-in N`` is a ceiling and fails CLOSED: the run is estimated first over the
stub, and does not start when the estimate is above N or cannot be made; once started, it
stops at N with the dimension INVALID.

``--judge-compact``, ``--judge-fixed``, ``--judge-stable-first`` and ``--cases`` are for the two
dimensions that ask the judge alone (``JUDGE_DIMENSIONS``). The first three ask it another way
(``JUDGE_OPTIONS``), one per run, and the run's label says which, because the label is what every
reader of a run joins by. The last runs the cases it names and no other: a partial run, as with
``--limit``.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import logging
import re
import sys
import traceback
from pathlib import Path

from cogno_anima import metakeys as mk
from cognobench import contracts
from cognobench import pipeline as reference_pipeline
from cognobench.harness import (
    CognitivePipeline, InputBudget, TokenTally, build_cloud, build_embedder,
    build_ollama, embedder_is_local,
    build_ollama_text, build_sabotage_stub, build_stub, ollama_available,
    preflight_embedder, preflight_local_toks, SABOTAGE_TARGET_SLOT, _StubScopeBlock,
)
from cognobench.dimensions import (
    run_noumeno, run_ner, run_id, run_ego, run_superego, run_drift, run_conversations,
    run_safety, systemic_guard,
)
from cognobench.reference import FIRST_WIRING
from cognobench.types import SLOTS, BenchReport, DimensionResult, aggregate_runs
from cognobench.report import render, render_aggregate
from cognobench import suites as suite_registry
from cognobench import tree as bench_tree
from cognobench.ner_cases import NER_CASES
from cognobench.drift_cases import DRIFT_CASES
from cognobench.noumeno_cases import NOUMENO_CASES
from cognobench.id_cases import ID_CASES
from cognobench.ego_cases import EGO_CASES
from cognobench.superego_cases import SUPEREGO_CASES
from cognobench.conversation_cases import CONVERSATION_CASES
from cognobench.safety_cases import SAFETY_CASES

# Pipeline order: NOUMENO → NER → ID → EGO → SUPEREGO → Drift, then the broad
# end-to-end conversation simulation (full pipeline, multi-turn). "superego"
# is the SELECTOR for the trio of scored sub-dimensions (scope/judge/voice).
CORE_DIMENSIONS = ("noumeno", "ner", "id", "safety", "ego", "superego", "drift",
                   "conversations")


#: What `--cases` and the options below are for: the dimensions that ask the judge about a turn
#: written by hand. `conversations` and `sessions` ask it inside the whole pipeline, which carries
#: none of their keys.
JUDGE_DIMENSIONS = ("superego", "judge_contracts")

#: Each option that asks the judge another way, and the key it puts on the turns of those dimensions.
#: One per run: a score under two of them would not say which one it is about.
JUDGE_OPTIONS = {
    "judge_compact": mk.JUDGE_PROMPT_COMPACT,         # the shorter wording of its criteria
    "judge_fixed": mk.JUDGE_PROMPT_FIXED,             # one text of its rules, in the first message
    "judge_stable_first": mk.STABLE_FIRST_MESSAGE,    # no new word: the limits in the first message
}


def _flag(judge_option: str) -> str:
    return f"--{judge_option.replace('_', '-')}"


def all_dimensions() -> tuple[str, ...]:
    """What `--only` accepts and a full run runs: the core ones, then the contract suites."""
    found = contracts.discover()
    taken = [name for name in found if name in CORE_DIMENSIONS]
    if taken:
        raise ValueError(f"contract suites named like a core dimension: {taken}")
    return (*CORE_DIMENSIONS, *found)


def _judge_case_ids(dimension: str) -> list[str]:
    """The cases of one of `JUDGE_DIMENSIONS` that ask the judge, in the suite's order."""
    if dimension == "superego":
        return [c.id for c in SUPEREGO_CASES if c.kind == "judge"]
    return [c.id for c in contracts.discover()[dimension].cases]


def refuse_outside_the_judge(flag: str, dims: list[str]) -> None:
    """`ValueError` when the run has a dimension `flag` does nothing to: its record would say
    something about that one that did not happen."""
    if others := [dim for dim in dims if dim not in JUDGE_DIMENSIONS]:
        raise ValueError(f"{flag} is for {' and '.join(JUDGE_DIMENSIONS)}, and this run has "
                         f"{', '.join(others)} (use --only)")


def select_cases(wanted: list[str], dims: list[str]) -> dict[str, list[str]]:
    """dimension → the ids of its cases that `wanted` names: an id, or the beginning of some
    followed by `*`.

    `ValueError` for a name that is no case of these dimensions, and for a dimension left with
    none. A run of fewer cases than were asked for would be read as one of all of them."""
    refuse_outside_the_judge("--cases", dims)
    ids = {dim: _judge_case_ids(dim) for dim in dims}

    def named(name: str, case_id: str) -> bool:
        return case_id.startswith(name[:-1]) if name.endswith("*") else case_id == name

    unknown = [name for name in wanted
               if not any(named(name, i) for found in ids.values() for i in found)]
    if unknown:
        raise ValueError(f"--cases: no case of {', '.join(dims)} is named {', '.join(unknown)}")
    chosen = {dim: [i for i in found if any(named(name, i) for name in wanted)]
              for dim, found in ids.items()}
    if empty := [dim for dim, found in chosen.items() if not found]:
        raise ValueError(f"--cases names no case of {', '.join(empty)}: leave it out of --only")
    return chosen


def _with_no_limits(dimension: str) -> set[str]:
    """The judge's cases of this dimension that are asked with no limits: all of `superego_judge`."""
    if dimension == "superego":
        return set(_judge_case_ids(dimension))
    return {c.id for c in contracts.discover()[dimension].cases if not c.limits}


def cases_of_the_run(wanted: list[str] | None, dims: list[str], judge_option: str | None
                     ) -> tuple[dict[str, list[str]], list[str]]:
    """What runs, as dimension → ids (`{}` for every case), and what the run leaves out, by name.

    `--judge-stable-first` moves the persona's limits and nothing else. A case with none is asked the
    same request with the option and without it, so it is left out. `ValueError` for one of them that
    `--cases` names by its id, and for a run where the option would move nothing."""
    if judge_option:
        refuse_outside_the_judge(_flag(judge_option), dims)
    chosen = select_cases(wanted, dims) if wanted else {}
    if judge_option != "judge_stable_first":
        return chosen, []
    asked = chosen or {dim: [c.id for c in SUPEREGO_CASES] if dim == "superego"
                       else _judge_case_ids(dim) for dim in dims}
    bare = {dim: _with_no_limits(dim) for dim in dims}
    kept = {dim: [i for i in asked[dim] if i not in bare[dim]] for dim in dims}
    left_out = [i for dim in dims for i in asked[dim] if i in bare[dim]]
    moves = f"{_flag(judge_option)} moves the persona's limits, and"
    if named := [name for name in wanted or () if name in left_out]:
        raise ValueError(f"{moves} there are none in {', '.join(named)}: leave it out of --cases")
    untouched = [dim for dim in dims if not set(kept[dim]) & set(_judge_case_ids(dim))]
    if untouched == dims or (wanted and untouched):
        raise ValueError(f"{moves} no case of {', '.join(untouched)} in this run has any")
    return kept, left_out


class _FallbackCounter(logging.Handler):
    """Counts the NER's coercion events (plan 0.4a).

    ``intent_class_fallback`` is a log-only event in the stage (no field on
    ``IntentResult`` records it), and the score cannot see it — measured
    2026-08-05, a model emitted 6× more fallbacks than another while scoring
    within one check. The bench runs the stage in-process, so a handler on the
    stage's logger captures it without stdout parsing."""

    EVENTS = ("intent_class_fallback", "domains_fallback")

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.counts: dict[str, int] = {}

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        for ev in self.EVENTS:
            if ev in msg:
                self.counts[ev] = self.counts.get(ev, 0) + 1

    def snapshot(self) -> dict[str, int]:
        return dict(self.counts)


def _score_without_llm_checks(dim: DimensionResult) -> None:
    """``*_llm`` checks measure a real model; under the stub they are noise, not signal. They
    leave the score, and the excluded count is PRINTED by the report (a case that does not
    count must say it does not count)."""
    kept = [c for c in dim.checks if not c.field.endswith("_llm")]
    dim.meta["llm_checks_excluded"] = len(dim.checks) - len(kept)
    dim.checks = kept


def _score_the_model_only(dim: DimensionResult) -> None:
    """The score of a contract suite against a model is its ``*_llm`` checks. The ones that hold
    with any model go beside it, and the ones that read no model at all are unit tests: they are
    counted, named when one is red (the library of this tree is broken), and left out."""
    unit = [c for c in dim.checks if c.field.endswith("_unit")]
    dim.library = [c for c in dim.checks if c.field.endswith("_deterministic")]
    dim.checks = [c for c in dim.checks if not c.field.endswith(("_unit", "_deterministic"))]
    dim.meta["unit_checks_left_out"] = len(unit)
    if red := [f"{c.case_id}::{c.field}" for c in unit if not c.correct]:
        dim.meta["unit_checks_red"] = red


def _crashed(name: str, exc: Exception) -> list[tuple[DimensionResult, int]]:
    """A dimension that raised: INVALID under each name it is reported by, so that what the run
    measured before it, and what comes after, is still written.

    The mark is the CLASS of the exception and nothing of its text, which can quote a prompt, a
    reply or a key: a recorded run is published. Where it was raised goes to the terminal."""
    last = traceback.extract_tb(exc.__traceback__)[-1]
    kind = type(exc).__name__
    print(f"✗ {name}: {kind} at {Path(last.filename).name}:{last.lineno} — INVALID, the run goes "
          f"on", file=sys.stderr)
    names = [f"superego_{op}" for op in ("scope", "judge", "voice")] \
        if name == "superego" else [name]
    return [(DimensionResult(name=n, invalid_reason=f"crashed: {kind}"), 0) for n in names]


async def estimate_input_tokens(only: list[str], limit: int | None, *,
                                calibrate: bool = False,
                                language: str | None = "pt-BR",
                                judge_option: str | None = None,
                                only_cases: list[str] | None = None) -> dict[str, int]:
    """Input tokens a run of this selection asks for, per dimension — measured over the stub,
    so it calls no model and spends nothing.

    A stub answers differently from a model, so the number of calls differs too: this is the
    size of the run, not its bill. Raises ``ValueError`` when a dimension has no estimate to
    give (it did not run clean, or sent no prompt while it has a slot to ask)."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)       # nobody reads what the stages narrate of a stub
    try:
        report = await run_bench(model="stub", embed_model="stub", base_url="", only=only,
                                 stub=True, limit=limit, calibrate=calibrate,
                                 language=language, judge_option=judge_option,
                                 only_cases=only_cases)
    finally:
        logging.disable(previous)
    unclean = [d.name for d in report.dimensions if not d.valid or d.errors]
    if unclean:
        raise ValueError(f"the stub run was not clean for {', '.join(unclean)}")
    estimate = report.meta["input_tokens_estimate"]
    asks_nobody = {name for name, c in contracts.discover().items() if not c.slots}
    silent = [name for name, tokens in estimate.items()
              if not tokens and name not in asks_nobody]
    if silent or not estimate:
        raise ValueError(f"no prompt was sent by {', '.join(silent) or 'this selection'}")
    return estimate


async def _within_budget(ceiling: int, only: list[str], limit: int | None, *,
                         calibrate: bool, language: str | None, judge_option: str | None,
                         only_cases: list[str] | None) -> InputBudget:
    """The ceiling of a run that may start. Exits 3 — nothing sent — when it may not."""
    try:
        expected = sum((await estimate_input_tokens(
            only, limit, calibrate=calibrate, language=language, judge_option=judge_option,
            only_cases=only_cases)).values())
    except Exception as exc:  # noqa: BLE001 — whatever went wrong, there is no estimate
        print(f"✗ budget: this run's input tokens cannot be estimated ({exc!r}), so a ceiling "
              f"of {ceiling:,} cannot be promised. Run NOT started.", file=sys.stderr)
        sys.exit(3)
    if expected > ceiling:
        print(f"✗ budget: about {expected:,} input tokens expected, above the ceiling of "
              f"{ceiling:,}. Run NOT started; narrow it (--only, --limit, --cases) or raise the "
              f"ceiling.", file=sys.stderr)
        sys.exit(3)
    return InputBudget(ceiling)


def _build_one(spec: str, base_url: str, think: bool, *, text: bool = False,
               budget: InputBudget | None = None):
    """One backend for one slot spec ('qwen3:8b' → Ollama, 'openai:…' → cloud)."""
    from cogno_synapse.factory import parse_model_string
    provider, _ = parse_model_string(spec)
    if provider != "ollama":
        return TokenTally(build_cloud(spec), budget)
    if text:
        return TokenTally(build_ollama_text(spec, base_url, think=think), budget)
    json_be, _ = build_ollama(spec, "nomic-embed-text", base_url, think=think)
    return TokenTally(json_be, budget)


async def run_bench(
    model: str,
    embed_model: str,
    base_url: str,
    only: list[str],
    stub: bool,
    limit: int | None,
    calibrate: bool,
    language: str | None = "pt-BR",
    think: bool = False,
    slot_models: dict[str, str] | None = None,
    mutate: str | None = None,
    preflight: bool = False,
    min_toks: float = 10.0,
    budget_tokens_in: int | None = None,
    judge_option: str | None = None,
    only_cases: list[str] | None = None,
) -> BenchReport:
    dims = [d for d in all_dimensions() if not only or d in only]
    judge_key = JUDGE_OPTIONS[judge_option] if judge_option else None
    chosen, _ = cases_of_the_run(only_cases, dims, judge_option)

    # "openai:gpt-4o-mini" etc. → cloud column (the synapse factory owns the prefix
    # registry; a bare/unknown prefix — mistral:latest, qwen3:8b — stays Ollama).
    from cogno_synapse.factory import parse_model_string
    provider, _ = parse_model_string(model)
    cloud = not stub and provider != "ollama"
    slot_models = slot_models or {}

    # The ceiling comes before everything that could spend: a run that would exceed it, or
    # whose size nobody can tell, does not start. A stub spends nothing and has no ceiling.
    budget = None
    if budget_tokens_in is not None and not (stub or mutate):
        budget = await _within_budget(budget_tokens_in, only, limit, calibrate=calibrate,
                                      language=language, judge_option=judge_option,
                                      only_cases=only_cases)

    text_backend: object  # the EGO/voice path (no JSON constraint)
    if stub or mutate:
        # --mutate implies the stub base (M1/M3 are deterministic by design: the
        # sabotage must be the only variable, not model noise on top of it).
        stub_backend, embedder = build_stub()
        backend = TokenTally(stub_backend)       # counted only: it sizes the run
        text_backend = backend
        model_label = f"stub+mutate:{mutate}" if mutate else "stub"
    elif cloud:
        # Ollama is required only if the EMBEDDER is still Ollama — which it is by default,
        # since a local embedder is free and deterministic and is not the model under test.
        # It used to be required unconditionally, so a fully cloud run refused to start on a
        # machine whose GPU was busy with something else: the embedder alone pinned the suite
        # to local hardware. Pass `--embed-model openai:text-embedding-3-small` (any
        # `provider:model`, same grammar as `--model`) for a run with no local anything.
        if embedder_is_local(embed_model) and not await ollama_available(base_url):
            print(f"✗ Ollama not reachable at {base_url} — the LLM is cloud but the embedder "
                  f"({embed_model}) is local. Start it, pass --embed-model with a "
                  f"provider:model spec (e.g. openai:text-embedding-3-small), or --stub.",
                  file=sys.stderr)
            sys.exit(2)
        backend = TokenTally(build_cloud(model), budget)
        text_backend = backend           # cloud backends serve JSON and text alike
        embedder = build_embedder(embed_model, base_url)
        model_label = model
    else:
        if not await ollama_available(base_url):
            print(f"✗ Ollama not reachable at {base_url}. "
                  f"Start it, or run with --stub for a plumbing check.", file=sys.stderr)
            sys.exit(2)
        json_be, embedder = build_ollama(model, embed_model, base_url, think=think)
        backend = TokenTally(json_be, budget)
        text_backend = TokenTally(build_ollama_text(model, base_url, think=think), budget)
        model_label = f"{model} (think)" if think else model
    if judge_option:
        # Another prompt, so another instrument: in the label, no reader of runs joins the two.
        model_label += f" ({judge_option.replace('_', ' ')})"

    report = BenchReport(model=model_label)

    # ── Preflight (plan 0.11): a disarmed instrument scores a lying green ──
    if not stub and not mutate:
        emb_ok, emb_sim = await preflight_embedder(embedder)
        report.meta["preflight_embedder_similarity"] = round(emb_sim, 4)
        if not emb_ok:
            print(f"✗ preflight: embedder does not discriminate (unrelated-sentence "
                  f"similarity {emb_sim:.3f} ≥ 0.95) — run INVALID.", file=sys.stderr)
            sys.exit(3)
        if preflight and not cloud:
            toks = await preflight_local_toks(model, base_url)
            report.meta["preflight_toks_per_s"] = round(toks, 1)
            if toks < min_toks:
                print(f"✗ preflight: {model} at {toks:.1f} tok/s < {min_toks} — Ollama "
                      f"has likely lost the GPU (restart the service). Run INVALID.",
                      file=sys.stderr)
                sys.exit(3)

    # ── Slot routing (plan 0.10) ──
    # A slot sweep varies ONE stage's model and pins the rest — with a single
    # --model, "the NER score of X" is really "NER given X's own NOUMENO".
    # --mutate places a sabotage backend into exactly one slot (plan 0.8).
    slots: dict[str, object] = {}
    for name, spec in slot_models.items():
        slots[name] = _build_one(spec, base_url, think,
                                 text=name in ("ego", "voice"), budget=budget)
    if mutate:
        slots[SABOTAGE_TARGET_SLOT[mutate]] = TokenTally(build_sabotage_stub(mutate))

    pipe = CognitivePipeline(slots.get("noumeno", backend), embedder,
                             ner_backend=slots.get("ner", backend))
    ego_be = slots.get("ego", text_backend)
    # Stub scope baseline blocks (harness._StubScopeBlock) so the scope_allow
    # sabotage is falsifiable; conversations keep the plain stub via `slots`.
    scope_default = TokenTally(_StubScopeBlock()) if (stub or mutate) else backend
    scope_be = slots.get("scope", scope_default)
    judge_be = slots.get("judge", backend)
    voice_be = slots.get("voice", text_backend)
    if slots:
        report.config["slots"] = {k: getattr(v, "model", "?") for k, v in slots.items()}
    if slot_models:
        # The label is compare.py's join key: a slot-swept run pooled with a
        # pure run of the same base model would average two instruments.
        report.model = model_label + "[" + ",".join(
            f"{k}={v}" for k, v in sorted(slot_models.items())) + "]"
    else:
        report.model = model_label

    contract_suites = contracts.discover()

    def cap(cases):
        return cases[:limit] if limit else cases

    def selected(name: str, of_the_suite):
        """The cases this run has of a judge dimension's, or all of them."""
        return [c for c in of_the_suite if c.id in chosen[name]] if chosen else of_the_suite

    # NER fallback side metric: attach for the whole run; per-dimension counts by
    # snapshot delta. DEBUG level so domains_fallback (a debug record) is seen.
    ner_logger = logging.getLogger("cogno_anima.ner")
    counter = _FallbackCounter()
    prev_level = ner_logger.level
    ner_logger.addHandler(counter)
    ner_logger.setLevel(logging.DEBUG)

    def _delta(before: dict[str, int]) -> dict[str, int]:
        now = counter.snapshot()
        return {k: v - before.get(k, 0) for k, v in now.items()
                if v - before.get(k, 0) > 0}

    # Every backend of the run, once (on cloud, json and text are the same instance).
    tallies = list({id(b): b for b in (backend, text_backend, scope_default, *slots.values())
                    if isinstance(b, TokenTally)}.values())

    # Positional --limit sliced whole superego sub-dimensions away (the first
    # cases are all scope-kind) — cap per kind instead.
    of_superego = selected("superego", SUPEREGO_CASES) if "superego" in dims else []
    se_cases = of_superego if not limit else [
        c for kind in ("scope", "judge", "voice")
        for c in [x for x in of_superego if x.kind == kind][:limit]]

    async def _core(name: str) -> list[tuple[DimensionResult, int]]:
        """One of the original dimensions: its results, each with the cases it planned."""
        if name == "noumeno":
            cases = cap(NOUMENO_CASES)
            return [(await run_noumeno(pipe, cases, language=language), len(cases))]
        if name == "ner":
            cases = cap(NER_CASES)
            return [(await run_ner(pipe, cases, language=language), len(cases))]
        if name == "id":
            cases = cap(ID_CASES)
            return [(await run_id(pipe, cases, calibrate=calibrate, language=language),
                     len(cases))]
        if name == "safety":
            cases = cap(SAFETY_CASES)
            saf = await run_safety(pipe, cases, language=language)
            if stub or mutate:
                _score_without_llm_checks(saf)
            return [(saf, len(cases))]
        if name == "ego":
            # EGO needs a TEXT backend: <TOOL_CALL> fallback on Ollama, native FC on
            # cloud. In stub mode the JSON stub yields a no-tool result — enough for
            # plumbing.
            cases = cap(EGO_CASES)
            return [(await run_ego(ego_be, cases, calibrate=calibrate, language=language),
                     len(cases))]
        if name == "superego":
            # scope/judge consume JSON (json backend); voice needs free text.
            # Three scored sub-dimensions from one suite (plan 0.5).
            subs = await run_superego(judge_be, voice_be, se_cases, calibrate=calibrate,
                                      language=language, scope_backend=scope_be,
                                      judge_key=judge_key)
            return [(sub, sum(1 for c in se_cases if sub.name == f"superego_{c.kind}"))
                    for sub in subs]
        if name == "drift":
            cases = cap(DRIFT_CASES)
            return [(await run_drift(pipe, cases, calibrate=calibrate, language=language),
                     len(cases))]
        # Full-pipeline multi-turn simulation: gen=JSON, ego/voice=text backend.
        cases = cap(CONVERSATION_CASES)
        return [(await run_conversations(
            backend, ego_be, embedder, cases, calibrate=calibrate, language=language,
            slots={k: v for k, v in slots.items() if k != "ego"} or None), len(cases))]

    # What a contract suite is handed for each slot it declares. Its scope guard is the plain
    # backend, as in `conversations`: the stub that blocks everything belongs to `superego`.
    slot_backends = {"noumeno": slots.get("noumeno", backend), "ner": slots.get("ner", backend),
                     "scope": slots.get("scope", backend), "ego": ego_be, "judge": judge_be,
                     "voice": voice_be}

    async def _contract(name: str) -> list[tuple[DimensionResult, int]]:
        """One suite of `cognobench/contracts/`."""
        contract = contract_suites[name]
        cases = cap(selected(name, contract.cases))
        failed_before = sum(len(t.failures) for t in tallies)
        # Only the judge's own suite takes it, and `refuse_outside_the_judge` let no other run.
        another_way = {"judge_key": judge_key} if judge_key else {}
        dim = await contract.run(cases, {slot: slot_backends[slot] for slot in contract.slots},
                                 embedder, calibrate=calibrate, **another_way)
        failures = [failure for t in tallies for failure in t.failures]
        if dim.valid and len(failures) > failed_before:
            # The scope guard fails open and the judge fails closed, so both turn a dead
            # backend into an answer, and the suite cannot be trusted to have noticed.
            dim.invalid_reason = f"transport: a call failed and was answered for: {failures[-1]}"
        if stub or mutate:
            _score_without_llm_checks(dim)
        else:
            _score_the_model_only(dim)
        return [(dim, len(cases))]

    estimates: dict[str, int] = {}
    calls: dict[str, int] = {}
    try:
        for name in dims:
            if budget and budget.exceeded:
                # Named, never dropped: a missing dimension reads as one nobody asked for.
                report.dimensions.append(DimensionResult(
                    name=name, invalid_reason=f"not run ({budget.reason})"))
                continue
            before = counter.snapshot()
            sent_before = sum(t.estimated_in for t in tallies)
            calls_before = sum(t.calls for t in tallies)
            run = _contract if name in contract_suites else _core
            try:
                scored = await run(name)
            except Exception as exc:  # noqa: BLE001 — what was paid for so far is kept
                scored = _crashed(name, exc)
            for dim_result, planned in scored:
                systemic_guard(dim_result, planned)
                fallbacks = _delta(before)
                if fallbacks:
                    dim_result.meta["ner_fallbacks"] = fallbacks
                if budget and budget.exceeded:
                    dim_result.invalid_reason = budget.reason
                report.dimensions.append(dim_result)
            estimates[name] = sum(t.estimated_in for t in tallies) - sent_before
            calls[name] = sum(t.calls for t in tallies) - calls_before
    finally:
        ner_logger.removeHandler(counter)
        ner_logger.setLevel(prev_level)

    report.meta["ner_fallbacks_total"] = counter.snapshot()

    if stub or mutate:
        # Nothing was spent. What a stub run knows is the SIZE of what it sent.
        report.meta["input_tokens_estimate"] = estimates
        report.meta["calls_per_dimension"] = calls
        return report

    # Cost meter: total LLM tokens across every backend call this run (the tallies
    # wrap the JSON, text and slot paths).
    report.tokens_in = sum(t.tokens_in for t in tallies)
    report.tokens_out = sum(t.tokens_out for t in tallies)
    report.llm_calls = sum(t.calls for t in tallies)
    return report


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _runs_locally(args: argparse.Namespace) -> bool:
    """Is every model of this run a local one? The factory answers, spec by spec."""
    if args.stub or args.mutate:
        return False                             # nothing ran at all
    specs = [args.model, args.embed_model,
             *(getattr(args, f"{slot}_model") for slot in SLOTS)]
    return all(embedder_is_local(spec) for spec in specs if spec)


def _stamp_metadata(report: BenchReport, args: argparse.Namespace, repeat_index: int,
                    dims: list[str], tree: dict) -> None:
    """Run metadata (plan 0.1): every persisted run is attributable to an exact
    config + case universe. ``--limit`` slices positionally, ``--cases`` picks and
    ``--judge-stable-first`` leaves some out, so the EFFECTIVE case ids go in, not just the suite
    hash. ``tree`` is what the code was imported from,
    read once before the first run: a record written inside the tree is a new file in it, and
    every repeat after the first would call the same code dirty."""
    now = _dt.datetime.now(_dt.timezone.utc)
    report.timestamp = now.isoformat(timespec="seconds")
    # Slug from the run's LABEL (model_label), not args.model — a --stub run must
    # say "stub", never wear the default model's name.
    report.run_id = (f"{now.strftime('%Y%m%dT%H%M%S%f')}-{_slug(report.model)}"
                 f"-r{repeat_index}")
    chosen, left_out = cases_of_the_run(args.cases, dims, args.judge_option)
    # update(), not assignment — run_bench may have recorded config["slots"].
    report.config.update({
        "model": args.model, "embed_model": args.embed_model,
        "language": None if args.detect else args.language,
        "only": args.only, "limit": args.limit, "cases": args.cases, "stub": args.stub,
        **{option: option == args.judge_option for option in JUDGE_OPTIONS},
        "cases_left_out": left_out,
        "calibrate": args.calibrate, "think": args.think, "mutate": args.mutate,
        "repeat_index": repeat_index, "repeat_total": args.repeat,
        "budget_tokens_in": args.budget_tokens_in,
        # How the reference pipeline hands a turn from stage to stage. The suite hash covers
        # the cases and not this, so `compare.py` reads it before joining two runs of a
        # dimension that goes through the whole pipeline.
        "wiring": getattr(reference_pipeline, "WIRING", FIRST_WIRING),
        # WHICH TREE produced this — the fact the record was missing. Model, embedder
        # and suite pin were all here; the code was not, so two numbers from two trees
        # pooled under one label and a difference between trees read as a difference
        # between runs. A dirty tree is stamped as dirty rather than refused.
        "tree": tree,
        # Every backend on this machine, the embedder included: what lets two identical
        # runs be cited (`cite.py`). A hosted provider never earns that.
        "local": _runs_locally(args),
    })
    registry = suite_registry.registry()
    for dim, info in registry.items():
        if dim not in dims:
            continue
        ids = chosen.get(dim, info["case_ids"])
        ids = ids[:args.limit] if args.limit else ids
        report.suites[dim] = {"suite_id": info["suite_id"],
                              "suite_hash": info["suite_hash"],
                              "effective_case_ids": ids}


def _write_out(report: BenchReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report.run_id}.json"
    path.write_text(json.dumps(report.to_dict(include_checks=True), indent=2,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cognobench",
        description="Cognitive benchmark for cogno-anima (NOUMENO → NER → ID → Drift)",
        epilog="Exit codes: 0 = scored clean; 1 = scored but ≥1 dimension INVALID "
               "(transport failure or a crash — artifacts persisted, totals exclude it); "
               "2 = environment/config (Ollama unreachable, missing API key, usage); "
               "3 = preflight refused (embedder does not discriminate / tok/s below "
               "threshold / the run does not fit --budget-tokens-in, or cannot be estimated).",
    )
    parser.add_argument("--model", "-m", default="qwen3:8b",
                        help="Model for NOUMENO/NER (default: qwen3:8b — every local "
                             "run uses it; 'provider:model' prefixes go to the cloud)")
    parser.add_argument("--embed-model", default="nomic-embed-text",
                        help="embedding model as 'provider:model' (default: nomic-embed-text "
                             "= local Ollama). Use e.g. openai:text-embedding-3-small for a "
                             "run that touches no local service")
    parser.add_argument("--base-url", default="http://localhost:11434",
                        help="Ollama base URL")
    parser.add_argument("--language", "-l", default="pt-BR",
                        help="Host/tenant language forced on every case (default: pt-BR). "
                             "Language checks then verify propagation, not detection.")
    parser.add_argument("--detect", action="store_true",
                        help="Disable forced language; fall back to langdetect "
                             "and score per-case expected language (flaky on short text)")
    parser.add_argument("--only", nargs="+", choices=all_dimensions(), default=[],
                        help="Run only these dimensions")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap cases per dimension (smoke runs)")
    parser.add_argument("--cases", nargs="+", metavar="ID", default=None,
                        help="Run only these cases of superego_judge and judge_contracts: an id, or "
                             "the beginning of some followed by * (quote it). An id that is no case "
                             "stops the run, and a run of some cases is recorded as partial")
    # Two of them in one command are refused here, by their names.
    another_way = parser.add_mutually_exclusive_group()
    for option, what in (
        ("judge_compact", "with the shorter wording of its criteria (mk.JUDGE_PROMPT_COMPACT)"),
        ("judge_fixed", "with the one fixed text of its rules (mk.JUDGE_PROMPT_FIXED)"),
        ("judge_stable_first", "with today's words, and the persona's limits in its first message "
                               "(mk.STABLE_FIRST_MESSAGE). A case with no limits is left out, by name"),
    ):
        another_way.add_argument(
            _flag(option), dest="judge_option", action="store_const", const=option,
            help=f"Ask the judge of superego_judge and judge_contracts {what}. In this run only, and "
                 f"the run's label says so. One of {', '.join(map(_flag, JUDGE_OPTIONS))} per run")
    parser.add_argument("--stub", action="store_true",
                        help="Fast plumbing smoke test (no model, scores meaningless)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Drift/ID: record actuals (cumulative band, goal_status) "
                             "without failing the soft checks")
    parser.add_argument("--think", action="store_true",
                        help="Enable the reasoning channel (qwen3, deepseek, …). No-op "
                             "under JSON ops (scope/judge); visible on the text path "
                             "(EGO loop, SUPEREGO voice). Use to compare accuracy×latency.")
    parser.add_argument("--repeat", type=int, default=1, metavar="N",
                        help="Run the whole selection N times and report the stable "
                             "score + noise floor (plan 0.2; N=3 for model screening)")
    for slot in SLOTS:
        parser.add_argument(f"--{slot}-model", metavar="SPEC", default=None,
                            help=f"Model for the {slot} slot only (plan 0.10) — the "
                                 f"other slots stay on --model. A slot sweep varies "
                                 f"ONE stage and pins the rest.")
    parser.add_argument("--mutate", choices=sorted(SABOTAGE_TARGET_SLOT), default=None,
                        help="Sabotage ONE stage over the stub base (plan 0.8, "
                             "M1/M3): a case whose checks stay green under its "
                             "stage's sabotage does not observe that stage.")
    parser.add_argument("--preflight", action="store_true",
                        help="Before scoring a local model, probe tok/s and refuse "
                             "to run below --min-toks (Ollama silently loses the "
                             "GPU; a CPU run masquerades as model failures)")
    parser.add_argument("--min-toks", type=float, default=10.0,
                        help="Minimum tok/s for the local preflight (default 10)")
    parser.add_argument("--budget-tokens-in", type=int, default=None, metavar="N",
                        help="Ceiling of LLM input tokens for EACH run (embeddings are not "
                             "counted). A run estimated above N, or one that cannot be "
                             "estimated, does not start (exit 3); one that reaches N stops, "
                             "with the dimension INVALID (exit 1). --stub prints the estimate")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="Persist one JSON per run (full per-check results + run "
                             "metadata) into DIR — the input to compare.py and the "
                             "noise-floor/discrimination reports")
    parser.add_argument("--json", action="store_true",
                        help="Emit machine-readable JSON summary instead of the table")
    parser.add_argument("--no-failures", action="store_true",
                        help="Hide the per-failure breakdown")
    args = parser.parse_args(argv)

    _user_slots = [s for s in SLOTS
                   if getattr(args, f"{s}_model") is not None]
    if _user_slots and (args.stub or args.mutate):
        parser.error("--<slot>-model needs a real run: the stub/mutate base "
                     "replaces every slot (a 'no model' smoke was silently "
                     "making live calls through slot flags)")

    if args.budget_tokens_in is not None and (args.stub or args.mutate):
        parser.error("--budget-tokens-in needs a real run: a stub spends nothing (its report "
                     "prints the estimate a ceiling is checked against)")

    dims = [d for d in all_dimensions() if not args.only or d in args.only]
    try:
        _, left_out = cases_of_the_run(args.cases, dims, args.judge_option)
    except ValueError as exc:
        parser.error(str(exc))
    if left_out:
        print(f"  {_flag(args.judge_option)}: left out, with no limits to move: "
              f"{', '.join(left_out)}", file=sys.stderr)

    slot_models = {s: v for s in SLOTS
                   if (v := getattr(args, f"{s}_model")) is not None}

    from cogno_synapse.errors import SynapseError
    tree = bench_tree.identify().as_dict()
    reports: list[BenchReport] = []
    for i in range(1, max(1, args.repeat) + 1):
        try:
            report = asyncio.run(run_bench(
            model=args.model, embed_model=args.embed_model, base_url=args.base_url,
            only=args.only, stub=args.stub, limit=args.limit, calibrate=args.calibrate,
            language=None if args.detect else args.language, think=args.think,
                slot_models=slot_models, mutate=args.mutate,
                preflight=args.preflight, min_toks=args.min_toks,
                budget_tokens_in=args.budget_tokens_in,
                judge_option=args.judge_option, only_cases=args.cases,
            ))
        except SynapseError as exc:
            # Missing key / provider config = environment, not a scored run.
            print(f"✗ {exc}", file=sys.stderr)
            return 2
        _stamp_metadata(report, args, i, dims, tree)
        if args.out:
            path = _write_out(report, args.out)
            print(f"  → {path}", file=sys.stderr)
        reports.append(report)
        if any("budget:" in (d.invalid_reason or "") for d in report.invalid_dimensions):
            # The next repeat would spend the same ceiling to reach the same place.
            print("✗ budget: the ceiling was reached; no further repeat is started.",
                  file=sys.stderr)
            break

    aggregate = aggregate_runs(reports) if len(reports) > 1 else None

    if args.json:
        if aggregate:
            print(json.dumps({"runs": [r.to_dict() for r in reports],
                              "aggregate": aggregate},
                             indent=2, ensure_ascii=False))
        else:
            # One run is one draw, and a script reading this must not have to know that.
            print(json.dumps({**reports[0].to_dict(), "citable": False, "why": "n=1"},
                             indent=2, ensure_ascii=False))
    else:
        for r in reports:
            print(render(r, show_failures=not args.no_failures))
        if aggregate:
            print(render_aggregate(aggregate))

    # Non-zero when any run had an invalid dimension: a transport-degraded run
    # must be distinguishable from a scored one by scripts and CI.
    if any(r.invalid_dimensions for r in reports):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
