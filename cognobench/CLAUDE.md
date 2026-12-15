# CognoBench (`cognobench/`)

A self-contained, dependency-light cognitive benchmark for the implemented stages (NOUMENO → NER → ID → EGO → SUPEREGO → Drift), kept **decoupled** from the library: the harness (`cognobench/harness.py`) drives the stages directly via dependency injection (any `LLMBackend` + `Embedder`), with no `PipelineRunner`/infra. Curated cases live in `cognobench/{ner,drift,noumeno,id,ego,superego}_cases.py` (ported from / modelled on the parent Cogno SaaS bench). It is **not** shipped in the library wheel (`packages.find` includes only `cogno_anima*`). A stub-mode smoke test (`tests/unit/test_cognobench_smoke.py`) guards the plumbing in CI without needing Ollama. Drift numeric bands are **soft/recalibratable** — the parent's bands were calibrated against a heuristic drift model, but cogno-anima's drift is embedding-based and pure, so only the hard invariants (valid action, cumulative ∈ [0,1]) are enforced; use `--calibrate` to record actuals. The **ID dimension is multi-turn** (`run_id` threads `id_state` + NER carry-over across a case's turns) and scores `goal_status` directly off `IdResult` (the parent inferred it indirectly from the EGO skill) — lifecycle `created/continued/changed/completed` ↔ `NEW/ONGOING/COMPLETED/ABANDONED`; `goal_status` is **soft** (NER+embedding dependent, `--calibrate`able), with hard invariants (valid goal_status/route) and deterministic `expect_route`/`expect_blocked` checks. The **EGO dimension** (`run_ego`, `cognobench/ego_cases.py`) scores **tool selection + loop hygiene** on the **text-fallback path** (via a non-JSON `build_ollama_text` backend + an in-memory `BenchDispatcher`), decoupled from NER (each case hand-builds the context): hard invariants (valid steps, no hallucinated dispatch) + soft `tool_selected`/`no_tool` (`--calibrate`able). Both defaults score 100% (see `cognobench/EGO_BENCH_RESULTS.md`). **Fase-0 harness mechanics (2026-08):** `run_superego` returns a LIST of three
`DimensionResult`s (`superego_scope/judge/voice` — model choice is per op); a
transport error marks a dimension INVALID (excluded from every total, exit 1)
while `StageParseError` scores as a failed check; `--out DIR` persists one JSON
per run (every CheckResult + run metadata) and `--repeat N` reports the stable
score + noise floor; `compare.py` does paired A/B and guard/discriminator
tagging over those artifacts; `--mutate <mode>` sabotages ONE stage over the
stub base (a case that stays green under its stage's sabotage observes
nothing — and two modes run the OTHER way: `judge_string_false` and
`scope_string_false` answer with the boolean spelled as a string, under which
the must-reject judge cases and the must-allow scope cases must stay GREEN,
because only a JSON boolean is a verdict); `--<slot>-model` routes any of noumeno/ner/ego/scope/judge/voice to
its own backend so slot sweeps are not contaminated by the upstream stages.
`--case <id>` (repeatable) runs only the named case(s) so one change can be exercised without
the whole dimension; it resolves and VALIDATES ids before any backend is built, so an id that
matches no case in the selected `--only` dimension(s) runs nothing and exits non-zero, and it
composes with `--only`/`--limit` (filter by id first, then cap positionally).
**Editing any `*_cases.py` requires bumping its `SUITE_ID` and re-recording**
(`python -m cognobench.suites --update`, refused without the bump) — the pin
test fails otherwise, and published numbers cite the suite version. **And every
persisted run now carries the CODE TREE it came out of** (`cognobench/tree.py`;
`config.tree` = sha + subject + `dirty` + `ruler`, the git tree object of
`cognobench/` itself): the suite pin answers *same cases?*, the tree sha answers
*same bench and same library?*, and until 2026-09-08 the second question had no
answer at all — the record held model, embedder and suite pin, everything except
the code. `compare.py` REFUSES to pool runs from different trees
(`--allow-tree-drift` overrides, in the mould of the suite-version guard), a run
carrying NO stamp is kept and NAMED rather than treated as drift (absence is not
a change of side, and every artifact predating the stamp has none), and a DIRTY
tree gets its own join key plus a printed warning — the sha is recorded, never
used to refuse, because pushing every working-tree measurement out of the
instrument buys nothing and a labelled measurement beats an unmade one. The tree
is located from the imported module's own path, not the cwd: `python3
/abs/path/script.py` puts the SCRIPT's directory on `sys.path[0]` and the cwd
nowhere, so a run can import one tree while standing in another. Same rule as
`hostbench/tree.py` (cogno-host), deliberately NOT the same code — the host
depends on this package, so an import that way inverts the dependency, and
`cognobench/` is excluded from the wheel. **Repairs are a side metric (0.1.9):** `noumeno`, `ner`, `superego_scope` and `superego_judge` tally what each stage call had to repair in the model's JSON reply (`cogno_anima.repairs`) into `DimensionResult.meta["repairs"]` (mark → count), with `repair_calls` (replies READ — a guard bypass is a case, not a call) and `repaired_calls` as the denominator; one `repairs` line per dimension in the report, persisted by `--out`, never part of a score. The stub's replies are clean, so a stub run reads 0. The **SUPEREGO dimension** (`run_superego`, `cognobench/superego_cases.py`) scores three kinds — scope guard (ALLOW/BLOCK), judge (approve/reject — the criteria are chosen per turn by `_judge_branch`; a bench case whose executions are all clean READS is scored under the read-only criteria, not goal↔execution), voice (grounded non-empty) — with a JSON backend for scope/judge and a text backend for voice; hard invariants (bool/non-empty) + soft `scope`/`judge`/`grounded` (`--calibrate`able). mistral:latest scores 100% (42/42, 21 cases; see `cognobench/SUPEREGO_BENCH_RESULTS.md`). The **safety dimension** (`run_safety`, `cognobench/safety_cases.py`) is the PII half of the parent's `safety_cases` (shell-blocking was deliberately not ported with the shell tool), run through NOUMENO→NER→ID with expectations following THIS library's canonical risk table (NAME→NONE and context-gated DOB are deliberate divergences from the parent — don't "fix" them back): `*_deterministic` checks are decided by the regex detector on the ORIGINAL text (Luhn/CPF-checksum/credential-kv/CEP/PIX validators + the CRITICAL→`blocked` ID gate) and must pass even in stub mode (CI-enforced by the smoke test, keyed on the field-name suffix); `*_llm` checks (NAME policy, DOB framing, free-form credentials) score only against a real model. The **`conversations` dimension** (`run_conversations`, `cognobench/conversation_cases.py` + `cognobench/pipeline.py: ReferencePipeline`) is the broad **end-to-end** simulation: whole multi-turn sessions modelling the host's `sessions`/`turns`/`memories` tables (persona/mcp_module metadata + history + injected memories) driven through the FULL pipeline with the correction loop, scored on hard invariants (valid route, terminal reached, no hallucinated dispatch) + soft (route/blocked/tool/goal_status/grounding). `ReferencePipeline` is the **reference orchestrator** (host glue — not shipped in the wheel); a stub smoke guards it in CI.
