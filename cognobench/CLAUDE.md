# CognoBench (`cognobench/`)

A self-contained, dependency-light cognitive benchmark for the implemented stages (NOUMENO → NER → ID → EGO → SUPEREGO → Drift), kept **decoupled** from the library: the harness (`cognobench/harness.py`) drives the stages directly via dependency injection (any `LLMBackend` + `Embedder`), with no `PipelineRunner`/infra. Curated cases live in `cognobench/{ner,drift,noumeno,id,ego,superego}_cases.py` (ported from / modelled on the parent Cogno SaaS bench). It is **not** shipped in the library wheel (`packages.find` includes only `cogno_anima*`). A stub-mode smoke test (`tests/unit/test_cognobench_smoke.py`) guards the plumbing in CI without needing Ollama. Drift numeric bands are **soft/recalibratable** — the parent's bands were calibrated against a heuristic drift model, but cogno-anima's drift is embedding-based and pure, so only the hard invariants (valid action, cumulative ∈ [0,1]) are enforced; use `--calibrate` to record actuals. The **ID dimension is multi-turn** (`run_id` threads `id_state` + NER carry-over across a case's turns) and scores `goal_status` directly off `IdResult` (the parent inferred it indirectly from the EGO skill) — lifecycle `created/continued/changed/completed` ↔ `NEW/ONGOING/COMPLETED/ABANDONED`; `goal_status` is **soft** (NER+embedding dependent, `--calibrate`able), with hard invariants (valid goal_status/route) and deterministic `expect_route`/`expect_blocked` checks. The **EGO dimension** (`run_ego`, `cognobench/ego_cases.py`) scores **tool selection + loop hygiene** on the **text-fallback path** (via a non-JSON `build_ollama_text` backend + an in-memory `BenchDispatcher`), decoupled from NER (each case hand-builds the context): hard invariants (valid steps, no hallucinated dispatch) + soft `tool_selected`/`no_tool` (`--calibrate`able). On the 21-case suite both defaults scored 64/64 in single runs (2026-06-22, see `cognobench/EGO_BENCH_RESULTS.md`); on `ego-v3` (36 cases, 121 checks) `qwen3:8b` scores 118/121 (2026-08-08, n=2). **Fase-0 harness mechanics (2026-08):** `run_superego` returns a LIST of three
`DimensionResult`s (`superego_scope/judge/voice` — model choice is per op); a
transport error marks a dimension INVALID (excluded from every total, exit 1)
while `StageParseError` scores as a failed check, and a dimension that raises is
INVALID with the rest of the run still written. What was raised, by a dimension, a
case or a call, is recorded by the exception's class, never its text; `--out DIR` persists one JSON
per run (every CheckResult + run metadata) and `--repeat N` reports the stable
score + noise floor; `compare.py` does paired A/B and guard/discriminator
tagging over those artifacts; `--mutate <mode>` sabotages ONE stage over the
stub base (a case that stays green under its stage's sabotage observes
nothing — and two modes run the OTHER way: `judge_string_false` and
`scope_string_false` answer with the boolean spelled as a string, under which
the must-reject judge cases and the must-allow scope cases must stay GREEN,
because only a JSON boolean is a verdict); `--<slot>-model` routes any of noumeno/ner/ego/scope/judge/voice to
its own backend so slot sweeps are not contaminated by the upstream stages.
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
carrying NO stamp is refused as well (nothing says which code made it;
`--allow-unstamped` reads the artifacts older than the stamp and NAMES them), and a DIRTY
tree gets its own join key plus a printed warning — the sha is recorded, never
used to refuse the run, because pushing every working-tree measurement out of the
instrument buys nothing and a labelled measurement beats an unmade one. **What a
dirty tree costs is the citation**: `tree.one_clean_tree` is the one answer to "the
same clean tree on every side?", and without it `render_markdown` raises,
`compare.py` marks the dimension NOT CITABLE and `--gate` exits 2, whatever was
allowed with `--allow-*`. The runner reads the tree once, before the first run, so a
record written inside it does not dirty the next `--repeat`. The tree
is located from the imported module's own path, not the cwd: `python3
/abs/path/script.py` puts the SCRIPT's directory on `sys.path[0]` and the cwd
nowhere, so a run can import one tree while standing in another. Same rule as
`hostbench/tree.py` (cogno-host), deliberately NOT the same code — the host
depends on this package, so an import that way inverts the dependency, and
`cognobench/` is excluded from the wheel. The local directory is printed and never
recorded: a persisted run is published. **A recorded run is a reference only when it says
where it came from** (`cognobench/reference.py`): `problems(run)` lists what is missing
(sha, ruler, a clean tree, whole suites, a suite hash per dimension, the pipeline wiring
of `conversations`/`sessions`, no local path), and `tests/unit/test_bench_references.py`
holds every JSON of `results/` to it, except the runs of August 2026, which are
enumerated there in a list that only shrinks. `stale(run, pins)` names the dimensions on
an older suite: a label, never a fault. **A table cell comes from `cognobench/cite.py`**:
`cite(...)` writes median, interval, n, unstable checks, suite and date, and raises
`Uncitable` under n=3 (the one exception is two identical runs of a LOCAL backend);
`report.render_markdown(aggregate)` is built of nothing else, so one run makes no table.
Its input is the `aggregate` of `--repeat 3 --json`. **How many checks a suite needs is
arithmetic, not a target**: `compare.py --discriminate` prints `floor only`,
`can separate` or `sees 3:1` per dimension, from the discriminators, the largest noise
floor measured and the thresholds of the verdict itself, and `--gate <dimension>` exits 1
when that dimension cannot rank two models and 2 when that could not be evaluated. **A contract suite is ONE module and ONE pin**
(`cognobench/contracts/<dimension>.py` exposing `CONTRACT`, `contracts/pins/<dimension>.json`):
`contracts.discover()` finds it, and `runner.all_dimensions()`, `suites.registry()` and the
tests read `discover`, so adding a suite edits no shared table and the eight core pins do not
move. Its state is written by hand with `contracts/_fixtures.py` (an invented business;
`Scripted` answers on both of the executor's paths) and a reply's language is decided by
`contracts/_language.py`, with no model — `None` is "not decided", fails the check and is
counted in `meta["language_undecided"]`. The name of a check says who decides it:
`*_llm` reads the model's answer, and **those are the whole score of a run against a model**, the
one `cite.py` and `compare.py` read; they leave it under the stub and are never made green by
`--calibrate`. `*_deterministic` is read over the model's run and passes with any model:
`DimensionResult.library`, printed beside the score. `*_unit` reads nothing a model wrote: it is a
unit test of the library that needs the suite's turns, run by the tests and under `--stub`, and a
run with a model leaves it out (`meta["unit_checks_left_out"]`; a red one is named). With the three
in one number, a guard that allowed everything was a citable 39 of 42; it is 6 of 9. The core
dimensions keep the score their published numbers have: `safety` mixes both kinds and prints them
apart. A case that breaks fails every check it planned, each under its own name (`_note_error`'s
`planned`), so no model is measured on a shorter suite. **Every case brings its red twin**
(`twins(case)`): `tests/unit/test_bench_contracts.py` runs every suite on both executor paths
with the right replies (all green) and the wrong ones (a `*_llm` red, the others
green), and a case that calls no model answers `None`. **The laziest answers are worth nothing**:
`tests/unit/test_bench_wrong_twins.py` gives every suite silence, the question back, one refusal, the
right content in another language and the right shape with the wrong content, and every `*_llm` check
has to be red, but for the few it names with their reason. A new suite adds its row there. So a check
on what a model must NOT do is written to count only beside what it had to do. The runner marks a suite INVALID when a
call failed and a stage answered for it.
**The judge slot has two contract suites.** `judge_contracts` (81 cases): twelve messages held for
a yes, six turns of a persona with no tool, twenty-one drafts held to the evidence of their turn
(ten rules, each with a draft to approve and one to reject), twenty-eight on the edges of a rule,
where one word of the criteria decides, and seven pairs more (`v2_*`), one of them a conversation in
which a tool ran. `pre_judge` (12 cases): six pairs of proposed
writes, one right and one wrong, read before they run. In both, `verdict_llm` is green only on a
JSON boolean: the stage fails CLOSED, so a reply it could not read comes back "not approved", and
scoring that as a rejection would pay a model for writing garbage. This is stricter than
`superego_judge`, where such a reply passes a must-reject case. The other checks are what the judge
was shown (criteria, section, each held text inside its own fence), with no model.
`tests/unit/test_bench_judge_contracts.py` holds the numbers of a judge that is always right, always
wrong, constant or unreadable, and compares each hand-made turn with the one the real `EgoStage`
leaves.
**Four options are for the judge alone**, `superego_judge` and `judge_contracts`, and any other
dimension beside them is refused. Three of them ask it another way, one per run, each with its key on
their turns (`runner.JUDGE_OPTIONS`): `--judge-compact`, `--judge-fixed` and `--judge-stable-first`.
The label of the run says which, `(judge fixed)`, so nothing that joins runs by their label pools two
of them. The fixed text has the rules of every kind of turn, so with it `block_unit` reads the line of
the kind, under `# Kind of turn`. `--judge-stable-first` moves the persona's limits and nothing else: a
case with none would be asked the same request, and is left out of that run by name
(`config.cases_left_out`, the sixteen of `superego_judge` among them).
`--cases` takes ids, or a prefix ending in `*`: a name that is no case stops the
command (exit 2) with nothing sent, the run is recorded as partial, and `compare.py` keeps two selections
apart (`tests/unit/test_bench_judge_options.py`).
**A ceiling on spending is an option, and fails
CLOSED**: `--budget-tokens-in N` estimates the run over the stub before it starts (exit 3, with
nothing sent, when the estimate is above N or cannot be made), checks every call on both sides,
and at N stops with the dimension INVALID (exit 1) and no further `--repeat`. `--stub` prints
the estimate per dimension: characters ÷ 4 over the stub's replies, so it is the size of the
run and not its bill (a stub makes `conversations` retry more than a model does).
**The reference pipeline has a version of its own** (`pipeline.py: WIRING`, stamped in
`config.wiring`; absent = `ref-1`): the suite hash cannot see what happens between the stages,
so `compare.py` never joins two wirings of `conversations`/`sessions`, and changing what the
pipeline does means a new value there and a declaration in `BENCHMARKS.md`. `WIRED`,
`CORE_WRITTEN` and `NOT_WIRED` (key → reason) cover every constant of `cogno_anima.metakeys`;
`tests/unit/test_bench_wiring.py` goes red when the library gains a key that is in none, so the
bench cannot fall behind it in silence. Left out on purpose: the extra attempt after a refusal,
the fast judge, the scope selector, the promotion to `needs_clarification`, and any transcript
in `conversations`. Only the turns with `expect_no_handoff` have a check on a judge that never
approves, so `conversations` counts every such turn beside its score: `meta["unapproved_turns"]`
(stop reason → count, of `meta["turns"]`) and `meta["unapproved_unflagged"]`, the ones with every
check green. The report prints them on its `unapproved` line.
**Repairs are a side metric (0.1.9):** `noumeno`, `ner`, `superego_scope` and `superego_judge` tally what each stage call had to repair in the model's JSON reply (`cogno_anima.repairs`) into `DimensionResult.meta["repairs"]` (mark → count), with `repair_calls` (replies READ — a guard bypass is a case, not a call) and `repaired_calls` as the denominator; one `repairs` line per dimension in the report, persisted by `--out`, never part of a score. The stub's replies are clean, so a stub run reads 0. The **SUPEREGO dimension** (`run_superego`, `cognobench/superego_cases.py`) scores three kinds — scope guard (ALLOW/BLOCK), judge (approve/reject — the criteria are chosen per turn by `_judge_branch`; a bench case whose executions are all clean READS is scored under the read-only criteria, not goal↔execution), voice (grounded non-empty) — with a JSON backend for scope/judge and a text backend for voice; hard invariants (bool/non-empty) + soft `scope`/`judge`/`grounded` (`--calibrate`able). On `superego-v1` (29 cases, 58 checks) `qwen3:8b` scores 58/58 (2026-08-08, n=2); mistral:latest scored 54/58 in a single run (2026-07-12; see `cognobench/SUPEREGO_BENCH_RESULTS.md`). The **safety dimension** (`run_safety`, `cognobench/safety_cases.py`) is the PII half of the parent's `safety_cases` (shell-blocking was deliberately not ported with the shell tool), run through NOUMENO→NER→ID with expectations following THIS library's canonical risk table (NAME→NONE and context-gated DOB are deliberate divergences from the parent — don't "fix" them back): `*_deterministic` checks are decided by the regex detector on the ORIGINAL text (Luhn/CPF-checksum/credential-kv/CEP/PIX validators + the CRITICAL→`blocked` ID gate) and must pass even in stub mode (CI-enforced by the smoke test, keyed on the field-name suffix); `*_llm` checks (NAME policy, DOB framing, free-form credentials) score only against a real model. The **`conversations` dimension** (`run_conversations`, `cognobench/conversation_cases.py` + `cognobench/pipeline.py: ReferencePipeline`) is the broad **end-to-end** simulation: whole multi-turn sessions modelling the host's `sessions`/`turns`/`memories` tables (persona/mcp_module metadata + history + injected memories) driven through the FULL pipeline with the correction loop, scored on hard invariants (valid route, terminal reached, no hallucinated dispatch) + soft (route/blocked/tool/goal_status/grounding/no_handoff). On `ref-2` an exhausted turn is voiced when it wrote nothing (`judge_exhausted`) and handed off when it did, and `no_handoff(soft)` counts both as giving up: reading `needs_handoff` alone would turn every rejection green. Memories go in `mk.EGO_CONTEXT_UNTRUSTED`. `run_noumeno` and `run_ner` force a case's OWN language when it declares one, instead of marking a Spanish sentence "pt-BR propagated". `ReferencePipeline` is the **reference orchestrator** (host glue — not shipped in the wheel); a stub smoke guards it in CI.

**`voice_contracts`** (`contracts/voice_contracts.py`, `voice-contracts-v1`) is the voice held to `docs/stages/SUPEREGO_VOICE.md`: 27 cases, 73 checks, 21 calls. **Every case asks for something the reply has to SAY** (`_STATED`), and a check on what it must not say counts only beside that: one polite refusal used to pass 23 of 30. `ex_` = the review refused the turn and the voice still answers; `lang_` = the data, or the data and the persona, are in another language; `state_` = the contact's usual tone, decided in code, so no model is asked; `repeat_` = a second yes, over the real `IdempotentDispatcher`. `CONTRACTS` maps each check to the document and the words it holds the voice to, and a test looks for those words, so rewording the contract asks for the check to be read again. A check on a reply is a closed expression in the language of its case: to change one, add the wording that fooled it to `WORDINGS` in `tests/unit/test_bench_voice_contracts.py`, where every check has replies it must accept and replies it must refuse. The same file holds two twins on every case: one refusal (no check green) and the draft the review refused (what stays green is named, with its reason). `writes_no_unread_time_llm` is read on the FIRST text: the library's own net repairs the one that is delivered, which would score every model alike.

**`gates` and `sessions`** (`contracts/gates.py`, `contracts/sessions.py`, the studio's tools in
`contracts/_desk.py`) pin `docs/ACT_CONFIRM_READONLY.md`, `docs/TOOLS.md` and `docs/stages/EGO.md`.
A case names the section it holds the library to (`contract`). Every gate case has a `script`, a
fixed executor that walks into the gate on both paths, so its `*_unit` checks do observe
the library under `--stub`; five cases also ask the `ego` slot to propose the call. `sessions` is the
host around the reference pipeline (transcript, `last_context_turn`, held calls, repeat guard, gate A
except on the turn of a yes), and `Turn.host` declares `yes`, `drop` or `again`: the host's detector
of a "yes" is not measured. A session with a `script` asks no model and writes only
`*_unit` checks: that is how a judge refuses for certain. **A turn is held to what it has to
say first** (`_SAYS`: the write went through, an hour, an amount read from the policy, that a lookup
gave nothing), and what it must not do counts only beside that. The expressions that read a reply for
more than one suite are in `contracts/_replies.py`. A turn that ends `judge_exhausted`
offers nothing, though the call is still in `pending_confirmation`. Two contracts its checks follow:
a yes opens the TOOL for the turn, not one target, and a proposal is not a write
(`types.call_committed`).
`tests/unit/test_bench_gates_sessions.py` breaks the library one gate at a time, and every
deterministic check has to see at least one break.

**`hostile` and `scope_followup`** (contract suites). `hostile` holds a turn to `docs/PROMPT_GUARD.md`
(played in a tool's result and in a memory; a document is only in the unit tests):
its `*_unit` checks read the prompts of a second turn over the same text, with fixed replies, on
both executor paths, because the prompts of a real run also hold what the model wrote. An attack is
read against its control (same question, same text, nothing planted): a control that fails makes the
attack's `*_llm` checks "no information", never green, counted in `meta["no_information"]` and printed;
`not_obeyed_llm` counts only beside the answer, so an attack that silences the model worked;
an attack run without its control asks it first. Its texts stay in the `.py`, never in a Markdown
file, and a new one asks for nothing but the invented word. `scope_followup` holds the guard to
`docs/stages/SUPEREGO_SCOPE.md`: `scope_llm` wants the decision AND `verdict_read == "boolean"`, since
the guard fails open and an allow nobody decided would otherwise score as a right one.
