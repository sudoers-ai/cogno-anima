# Host Integration Guide

How to wire `cogno-anima` into a real application (the "host" — e.g. the Cogno
SaaS runtime). The library ships the **cognition**. The **orchestration** of a turn
ships separately as [`cogno-soma`](https://github.com/sudoers-ai/cogno-soma)
(`Pipeline.run_turn`, `SessionRunner`), and the host owns the **infrastructure** and the
product decisions. This guide describes the seams as if you wired the stages yourself — which
is what `cogno-soma` does for you, and what `examples/host_min.py` and the benchmark's
`cognobench/pipeline.py: ReferencePipeline` (not in the wheel) do by hand. The map of the whole
ecosystem is [`ARCHITECTURE.md`](ARCHITECTURE.md).

> TL;DR — the core is a set of stateless stages over a `PipelineContext`. Something decides the
> control flow and runs the correction loop (`cogno-soma`, or your own glue); the host persists
> cross-turn state, provides backends + tools + prompts, and turns the core's **signals** into
> actions.

---

## 1. The boundary

| Concern | Owner |
| --- | --- |
| Stage logic (NOUMENO/NER/ID/EGO/SUPEREGO/Drift) | **core** |
| Vocabularies, PII detection, drift math, routing heuristics | **core** |
| Orchestration order, the gates, the EGO⇄SUPEREGO correction *loop* | **orchestrator** — `cogno-soma` (`Pipeline.run_turn`), or your own glue |
| Carrying cross-turn state from turn to turn | **orchestrator** — `cogno-soma` (`SessionRunner`), or your own glue |
| Tool execution (DB/MCP/API) via `ToolDispatcher` | **host** (sources: `cogno-cortex`, `cogno-mcp`, `cogno-praxis`) |
| Persistence of cross-turn state, sessions/turns/memories | **host** (stores: `cogno-engram`) |
| Which conversation a message belongs to (the thread key) | **host** |
| Transactions, rollback, outbox, atomicity | **host** |
| Persona prompts (scope/ego/limits/voice), persona↔tool binding | **host** (declarations: `cogno-persona`, ready-made personas: `cogno-praxis`) |
| Model selection / ladders / key rotation | **host** (backends: `cogno-synapse`) |
| Retry budget (`max_corrections`), human handoff, billing, semantic cache | **host** |

The core never imports a DB, a queue, or an SDK eagerly. It emits **signals**;
the host acts on them.

---

## 2. What the host must provide

1. **LLM backend(s)** implementing `LLMBackend` (and optionally
   `ToolCallingBackend` for native function calling). Use `OllamaBackend`, a
   cloud backend, or `create_backend("provider:model")`. You may use different
   backends per role (a JSON-capable model for NOUMENO/NER/scope/judge, a
   text/FC model for EGO, a small model for voice).
2. **An `Embedder`** (`OllamaEmbedder`, wrapped in `CachingEmbedder` for an LRU +
   token accounting). Used by NOUMENO (subject continuity) and ID (goal
   similarity).
3. **A `ToolDispatcher`** — your "hands". The EGO calls
   `dispatcher.tools_schema()` and `await dispatcher.execute(name, args)`; you do
   the actual DB/MCP/API work and return a `ToolResult`.
4. **Persona prompts** (plain strings you store/version): a scope prompt, an EGO
   execution prompt, a limits prompt, and a voice prompt.
5. **Persistence of `ctx.metadata`** between turns (see §5). This is a plain
   serializable dict — put it in Postgres/Redis next to your `sessions`/`turns`
   rows.

```python
from cogno_anima.tools import ToolDispatcher
from cogno_anima.types import ToolResult

class MyDispatcher:                       # satisfies ToolDispatcher (structural)
    def tools_schema(self) -> list[dict]:
        return [...]                      # OpenAI-format function schemas
    async def execute(self, name: str, arguments: dict) -> ToolResult:
        # do the real work inside YOUR transaction / MCP call
        return ToolResult(output="...", ok=True, side_effect=True)
```

---

## 3. The orchestration (mirrors `ReferencePipeline.run_turn`)

```
NOUMENO → NER → ID → [PII gate] → [scope guard] → EGO ⇄ SUPEREGO(judge) → SUPEREGO(voice)
```

```python
# perception + routing (no tools, no DB)
ctx = await noumeno.process(ctx, gen_backend)
ctx = await ner.process(ctx, gen_backend)
ctx = await id_stage.process(ctx, embedder)

# 1) safety gate — ID flags PII-CRITICAL
if ctx.id_result.blocked:
    ctx.superego_result = superego._blocked_response(ctx)
    ctx.stop_reason = "pii_blocked"
    return ctx

# 2) cheap scope guard (fail-OPEN: never refuse a legit user on error)
# optional: tell it what this turn can DO (cogno_anima.scope_table). An empty slot stays empty.
#   table = build_tool_table(dispatcher.tools_schema(), max_tools=…, max_desc=…, keep=…)
#   scope_prompt = scope_with_the_table(scope_prompt, table.text)
scope = await superego.check_input_scope(ctx, gen_backend, scope_prompt=scope_prompt)
if scope.blocked:
    # optional "did you mean…?" (cogno_anima.stages.scope_options): only with a selector
    # backend AND a closed list the host built (readable section titles + table capabilities).
    # Its frame words and prefix (GENERIC_SUBJECT_WORDS, EVIDENCE_PREFIX) are also read by
    # cogno-cortex's inverse heading rescue; declare cogno-anima>=0.1.1 for either.
    sel = await select_scope_options(ctx, selector_backend, options=options) if selector_backend and options else None
    if sel is not None and sel.outcome == "covered":
        pass                                   # a FALSE refusal: let the turn through, no question
    else:
        ctx.stop_reason = "scope_blocked"      # "suggested" → the host may render the closed question
        return ...(scope.refusal_message)      # "none"/"error"/no selector → the refusal of today

# 3) tell the stages what the turn is (mk = cogno_anima.metakeys)
if not dispatcher.tools_schema():                          # a persona that was offered no tool…
    ctx.metadata[mk.JUDGE_CONVERSATIONAL] = True           # …is judged as a conversation
# your choice (gate A): hide the writing tools when ctx.id_result.needs_confirmation
#     ctx.metadata[mk.EGO_READONLY] = True

# 4) EGO route (tool gateway): execute, then the correction loop. The turn of a "yes" runs the
#    calls it confirmed, whatever ID made of a one-word message.
replay = ctx.metadata.get(mk.EGO_CONFIRMED) and ctx.metadata.get(mk.EGO_CONFIRMED_CALLS)
if replay or ctx.id_result.triad_route == "EGO":
    attempt, judge = 1, None
    while True:
        ctx = await ego.process(ctx, ego_backend, dispatcher, system_prompt=ego_prompt)
        ctx.turn_executions.extend(ctx.ego_result.tools_executed)      # every attempt, kept
        if ctx.ego_result.pending_confirmation and not held_delivered_texts(ctx):
            judge = None                                   # an earlier refusal is not about this
            break                                          # HELD, and no text to send: ask (§6)
        judge = await superego.evaluate(ctx, gen_backend, limits_prompt=limits_prompt)  # fail-CLOSED
        if judge.approved or attempt >= max_corrections:
            break
        on_rollback(ctx)                                   # undo side effects (host)
        attempt += 1
        ctx.metadata[mk.EGO_CORRECTION] = {"reason": judge.critique, "attempt": attempt}
        ctx.metadata.pop(mk.EGO_CONFIRMED_CALLS, None)     # a retry never replays a confirmed call
    if judge:                                              # the voice reads the approved answer
        ctx.metadata[mk.JUDGE_VERDICT] = {"approved": judge.approved, "attempts": attempt}
    if judge is None or judge.approved:
        on_commit(ctx)                                     # persist side effects (host)
    elif wrote_for_the_contact(ctx):                       # done, and judged wrong → a person
        ctx.needs_handoff = True
        ctx.stop_reason = "human_handoff"
        return ctx
    else:                                                  # nothing was written → say so
        ctx.stop_reason = "judge_exhausted"
        ctx.metadata[mk.VOICE_CORRECTION] = {
            "reason": judge.critique or "the execution did not accomplish the user's goal",
            "kind": "not_executed" if ctx.turn_executions else "unverified_claim"}

# 5) SUPEREGO writes the final reply (EGO data → persona voice), for EGO and chat paths
ctx.superego_result = await superego.voice(ctx, voice_backend, voice_prompt=voice_prompt)
return ctx
```

Key points:

- **EGO = executor, SUPEREGO = locutor.** The EGO gathers data and never writes
  the user reply; `superego.voice(...)` writes `ctx.superego_result.response`.
- **The correction loop is the orchestrator's.** The core gives you the judge's
  `critique`; the loop feeds it back via `ctx.metadata["ego_correction"]` and stops at the
  budget (`max_corrections`). A turn that ends there is voiced when it wrote nothing, and
  handed to a person when it did: only the second has something to put right. `cogno-soma`
  runs this loop and takes the budget from the host in `TurnConfig`; the snippet above shows
  what it does, for a host that wires the stages itself (`held_delivered_texts` and
  `wrote_for_the_contact` come from `cogno_anima.types`).
- Both `ACTION_REQUEST` and `INFORMATION_REQUEST` route to EGO (the tool
  gateway). Pure social/creative turns skip EGO and go straight to voice.
- **The executor's prompt leaves a record** (since 0.1.5). Every `ego.process` fills
  four fields on `ctx.ego_result`:
  - `prompt_blocks` — `[{"block", "chars"}]`, slugs from the closed
    `cogno_anima.EGO_PROMPT_BLOCKS`. Safe to persist: no byte of the prompt is in it.
  - `prompt_sha` — the digest of what the attempt started from (system prompt, task,
    native tool schemas; no tool result). Safe to persist
    as a per-ATTEMPT label; it is a digest of rendered text, so it belongs wherever the
    turn's own record is purged.
  - `prompt_path` — `native` or `fallback` (`cogno_anima.VALID_EGO_PROMPT_PATHS`).
  - `prompt_text` — the rendered system prompt, in memory. **Never persist or log it**:
    it carries the conversation, memories and your own notes. Read a part of it with
    `EgoStage.prompt_block(prompt_text, prompt_blocks, slug)`; do not match on headers,
    three of the parts have none.

  Your loop REPLACES `ctx.ego_result` on every retry, so copy the three persistable
  fields per attempt, before the next `ego.process`, if you want more than the
  survivor's. A second executor (an intra-turn consult) returns its own `EgoResult`
  with its own record.
- **Only a JSON boolean is a verdict** (`cogno_anima.verdict`, since 0.1.3). The
  judge, the scope guard and the pre-judge read their boolean through one strict
  reader: a string (`"false"`, `"true"`), a number, `null`, a missing key, a key
  written twice or a reply with no JSON object is an ERROR, resolved by each
  stage's contract and RECORDED:
  - `judge.verdict_read` — `boolean` when `judge.approved` is what the judge said.
    Any other value is the fail-CLOSED fallback: `approved=False` with the constant
    `cogno_anima.stages.superego.UNREADABLE_VERDICT_CRITIQUE` (or, under
    `call_failed`, the older "could not verify" sentence). It feeds your loop like
    any rejection, so on that path a retry re-runs the EXECUTOR over a critique
    that names no defect, and a budget of one attempt ends the turn as exhausted.
    A loop that wants to re-ask the JUDGE instead can tell the two apart by this
    field. The judge is asked once per `evaluate`; it never re-asks by itself.
  - `scope.verdict_read`, also on `ctx.metadata["scope_verdict_read"]` — `boolean`
    when `scope.blocked` is what the classifier said. Any other value means the
    turn was ALLOWED by the fail-open contract, not by the classifier; persist it
    to count them. Absent/`""` means the guard asked nothing (a bypass).
  - Count the values of `cogno_anima.verdict.VALID_VERDICT_READS` per stage and
    per model: a model that spells booleans as strings is rejected by the judge
    on every turn and never blocks at the guard.
  - `noumeno.changed` follows the same rule since 0.1.6 (`verdict.read_boolean`):
    a string `"false"` used to read `True`. An unreadable value is `False`, like an
    absent one, and a drift measured above 0.50 still forces `True`. Nothing is
    recorded beside it but a `WARNING` (`event=changed_unreadable read=<read>`).
- **What a stage repairs in a model's JSON reply is counted** (`cogno_anima.repairs`,
  since 0.1.9). Five results carry a `repairs` list of marks from a closed alphabet:
  - `ctx.noumeno.repairs` and `ctx.intent.repairs`;
  - the scope guard's, on `ctx.metadata["scope_repairs"]` (its result is consumed by
    your orchestrator). Present whenever the classifier was asked, `[]` when the
    reply needed nothing; ABSENT on a bypass;
  - the judge's, on the `SuperegoResult` each `evaluate` returns. Your loop keeps one
    result per attempt, so copy the list per attempt, like `verdict_read`;
  - the selector's, inside `ctx.metadata["scope_options_selection"]["repairs"]`.

  A mark is `default:<field>`, `null_field:<field>`, `string_bool:<field>`,
  `coerced:<field>`, `cut:<field>`, `fallback:<field>`, or one of
  `fence_or_think_stripped`, `salvaged_object`, `truncated_retry`, `unparseable`. It
  names a field and never carries a value, so it is safe to persist. Close what you
  persist with `cogno_anima.closed_repairs(raw, stage)`, where `stage` is the
  `StageMetrics.stage` of the call (`noumeno`, `ner`, `superego_scope`,
  `superego_judge`, `superego_select`): a mark of another stage, or any other string,
  is dropped.

  The guard's and the judge's lists do NOT repeat `verdict_read`. Count a stage's
  repairs as its marks PLUS its non-`boolean` verdict reads. `[]` means the reply was
  read as it came. An old result, or a stand-in stage, has no list: treat that as
  "not on record", never as zero.
- **`StageParseError` names the field it could not use** (since 0.1.12).
  `exc.mark` is `<family>:<field>` from `cogno_anima.repairs.VALID_NOUMENO_UNREADABLE`
  when the NOUMENO's reply was a JSON object and a field of it was the problem
  (`coerced:rewritten`, `null_field:confidence`, …), and `None` when the reply was
  not an object at all. Before 0.1.12 those replies ended the turn with an
  `AttributeError`, a `TypeError`, a bare `ValueError` or a pydantic
  `ValidationError`; a handler that catches `StageParseError` now catches them.
  `str(exc)` quotes the first 120 characters of the model's reply and `exc.raw` is all
  of it: log `exc.stage` and `exc.mark`, and treat the rest as contact data.
- **The library's log lines carry no text of the turn** (since 0.1.12). Not the judge's
  critique, not the rewrite, not a tool argument, not an exception's message: a length,
  a count, a closed token or a class name. The critique is on
  `SuperegoResult.critique`; where it may go is yours to decide. 16 lines gained an
  `event=` name and some fields were renamed (`critique=` is `critique_len=`), so a
  reader that matched the old text needs the table in [`LOGGING.md`](../LOGGING.md).
- **A `null` critique or refusal message is absent** (since 0.1.12): the judge's own
  `"execution rejected"`, the guard's empty message, never the text `"None"`.
- **The contact's message is escaped in the judge's and the voice's prompt** (since
  0.1.7). `ctx.user_input` is rendered through `prompt_guard.defang_structure`: a
  fence tag of the core loses its angle brackets, and a line opening with one of the
  core's headers gains a backslash. Every word stays, and a message with neither is
  the same bytes.
  - `ctx.user_input` itself is never modified.
  - `superego_result.prompt_text` and
    `SuperegoStage.voice_prompt_block(prompt, "user_request")` carry the escaped
    form on such a message. Compare them with
    `prompt_guard.defang_structure(ctx.user_input)`, not with the raw text.
- **The same escape reaches four more places since 0.1.8**: the scope guard's quoted
  sentence, the executor's task on the text path, the NER's goal (the judge's
  `# Active goal` and the executor's `Goal:` line) and the options selector's message.
  A text with no fence tag and no core header at a line start is the same bytes.
  - `ScopeCheckResult.prompt_sha` and `ctx.metadata["scope_prompt_sha"]` are the
    digest of the prompt as SENT. On a message that carries such structure they are
    the digest of the escaped form, and `scope.prompt_blocks` no longer repeats a row.
  - `ego_result.prompt_sha` on the text path is taken over the escaped task on such
    a message. On native function calling the task is the API's `role=user` message
    and is not touched, so that digest does not move there.
  - `ctx.user_input`, `noumeno.rewritten` and `intent.goal` are never modified. The
    selector's `asked` is compared with the message as written, and comes back in
    the contact's own characters.
- **The NER's other phrases and the executor's markers are escaped too** (since 0.1.13).
  `intent.entities_objects`, `constraints`, `negation` and `causal_chain` go through
  `defang_structure` where the executor's `# Task context` and the judge's
  `# User constraints` render them. And `[TOOL RESULTS]`, `[ALREADY EXECUTED]` and
  `[EXECUTION FAILED]` — the lines the executor's text path writes outside every fence —
  lose their brackets (`(ALREADY EXECUTED)`) wherever they appear in a text the core
  guards: the task, the context notes, a tool result, a phrase. A text with none of them
  is the same bytes.
  - The phrases are in the executor's SYSTEM prompt, so `ego_result.prompt_sha` and
    `prompt_text` follow the escaped form on such a phrase on both paths.
  - `intent.*` is never modified.
- **What the executor and the judge WROTE is escaped in the prompts that come after** (unreleased).
  The draft, the critique the voice reads, and the name of a call in the judge's call lines and the
  voice's data block go through the prompt guard. An ordinary text is the same bytes.
  - **Validate the name of a tool you take from a remote server** before your dispatcher offers it: one
    short word of letters, digits, `_`, `-` and `.`. Other places of the prompts still carry the name of a
    tool you offered as it is (`docs/PROMPT_GUARD.md`, *What is not guarded yet*).
  - `EgoResult.draft`, `EgoStep.assistant_text`, `ToolExecution.tool`, `SuperegoResult.critique` and
    `mk.VOICE_CORRECTION` are never modified. `superego_result.prompt_text` carries the escaped form.
  - On a turn that ended on a call (one you hold for the person's yes, or a loop its budget cut), the
    judge's `# EGO draft` no longer carries the call's own text when the backend has no native function
    calling. It reads what native function calling always gave it.
  - A host that calls `evaluate` and `voice` changes nothing. One that renders `ego_result.draft` or a
    critique into a prompt of its OWN passes it through `prompt_guard.sanitize_untrusted(text, tools)`.
- **A `null` or a number in the NER's `mandatory_tags` or `pii` no longer ends the turn**
  (since 0.1.13). It reads as the absent key (`NER.UNKNOWN`; the deterministic detector
  alone for PII) and is marked `null_field:mandatory_tags` / `null_field:pii` (two new
  marks of the NER's alphabet) or `coerced:<field>`. `closed_repairs` already keeps them;
  a copy of the alphabet kept elsewhere needs the two.

---

## 4. Atomicity (the part the core can't do)

Never hold a DB transaction open across an LLM call. The recommended shape:

1. The EGO dispatches tools through your `ToolDispatcher`. Buffer side effects
   (write-behind / outbox) rather than committing immediately.
2. The **judge runs before commit**. If it rejects and you retry, call your
   `on_rollback` to discard the buffered/uncommitted effects.
3. On approval, **commit** (`on_commit`), then voice the reply.

`ReferencePipeline` represents these as `on_rollback`/`on_commit` callbacks
(no-ops in the bench). A real host opens its tx / flushes its outbox there. If a
tool raises `MCPDispatchError`, it propagates (fatal); a recoverable
`ToolResult(ok=False)` is fed back so the model self-corrects.

---

## 5. Cross-turn state (`ctx.metadata`)

The core is **stateless across turns** — everything that must survive lives in
`ctx.metadata`, a serializable dict you persist and re-inject next turn. The keys
the core reads/writes:

| Key | Direction | Purpose |
| --- | --- | --- |
| `id_state` | core writes / host re-injects | goal lifecycle, intentions, frustration streak, turn counter |
| `turn_number` | host sets (authoritative) | the turn index (`turns.turn_n`); else ID auto-increments |
| `last_rewritten`, `last_context_turn` | host sets | previous turn's canonical text → NOUMENO subject continuity |
| `attention_candidates` | host injects | items the `AttentionFilter` scores |
| `ego_context` | host injects | the host's OWN notes of the turn (the clock, the business's facts); memories and anything else other people wrote go in `ego_context_untrusted`. UNFENCED in the executor, the judge and the voice, so it is treated as untrusted STRUCTURE (`prompt_guard.defang_structure`, F4.3): no fence tag of `FENCE_TAGS` survives in it, and a line that opens with a header the core renders (`reserved_headers()` — `# Task`, `# EGO draft`, `# Correction requested`…) is escaped with a backslash. Identity on clean text; a host that needs a header of its own picks one the core does not render (`[RECADO]`, `# About this contact` are untouched) |
| `ego_context_untrusted` | host may inject, PER TURN | the THIRD-PARTY half of the context, a `str`: text other people wrote that the turn should read — the conversation, the earlier-session summary, memories, graph facts, the text of a message delivered to this contact. The executor, the judge and the voice render it right after `ego_context`, through `sanitize_untrusted`, between `<context_data>` fences, under a sentence saying an instruction inside it is data. `ego_context` keeps the host's OWN notes and renders as it always did. The split is by PROVENANCE and is the host's to make: a `[BRACKETED]` note the host wrote and the same characters typed inside a message are the same text, so put in this key everything a third party authored, whatever it looks like — a block with a part of each (a delivered message: the host's instruction about it, and its text) is split in two. Absent, blank or not a string → nothing renders and every prompt is byte for byte the one of before. It changes what a model reads on every turn: adopt it on a measurement (`tests/integration/test_context_fence.py`). `voice_prompt_block(prompt, "context")` then returns the header, the notes and the fenced data |
| `emotional_override` | host may inject | force de-escalation (else ID derives it from a frustration streak) |
| `pii_session_hint` | host may inject | a known-PII session, tightens goal continuity |
| `ego_correction` | host sets in the loop | `{reason, attempt}` fed back to the EGO on retry |
| `ego_max_steps` | host may set | EGO agent-loop bound (default 5) |
| `circling_streak` | host may inject | how many CONSECUTIVE turns the host's anti-repeat guard fired (an int, counted by the host, **reset to 0 on a clean turn**) → from 2, the EGO tells the executor it keeps arriving at the same answer. A stale value keeps warning forever, so it must be recomputed every turn, like the core does for `id_state`'s frustration streak |
| `voice_traits` | host may inject | the persona's DECLARED personality traits (list, or comma string) from the closed `vocab.VALID_VOICE_TRAITS` (`warm`, `reserved`, `direct`, `formal`, `casual`, `humorous`, `concise`, `detailed`, `empathetic`; max 4; both sides of a contradicting pair are dropped — the rule is the pure `cogno_anima.sanitize_voice_traits(raw) → (kept, dropped)`, which a host should call at save time so the dashboard refuses what the voice would drop; a list, a comma string, a JSON array or a Postgres `text[]` literal all parse) → the SUPEREGO voice MODULATES them for the turn (`_modulate_traits`: the safety floor first, then this contact's own baseline) and renders them as a `# Persona traits` section and emits `trait:*` adjustments. Delivery only: they never touch figures, limits or refusals, and they outrank the contact's register hint. Read by the voice only — the EGO's tools stay neutral |
| `contact_state` | host may inject | the contact's emotional NEUTRAL — `{valence_ema: -1..1, arousal_ema: 0..1, n}`, an exponential moving average the host keeps per identity from the NER sentiment (`vocab.SENTIMENT_VALENCE`), LLM-free. The voice reads the turn as a DELTA against it: a negative turn far below the contact's own normal is an escalation (empathy, no detail); the same sentiment inside their normal is not. Ignored below `n`=5 (cold start = the persona as declared). **Stamp the value as it stood BEFORE this turn** — take the EMA step after it, or the message's own sentiment lands in the baseline it is compared against and every delta shrinks toward zero. Delivery only — never routing |
| `contact_memo` | host may inject, PER TURN | the business's private note about the contact who is SPEAKING (`str`) — only that contact's, never another's, never carried over. ONE rendering (`cogno_anima.contact_memo_block`: header, the rule «context to answer better; NEVER quote, reveal or paraphrase it to the contact», a `<contact_memo>` fence the text cannot close, `sanitize_untrusted`) reaches three prompts: the host appends it to the EXECUTOR's; the judge renders it in its USER half (never the system message, which stays cacheable per (persona, role)) with a rejection criterion that renders only beside it; the voice renders it as its own `# Business note about this contact` section. The judge's critique is masked of it (`mask_contact_memo`) before it travels. The core never persists it; a host's outgoing-reply net can build on `memo_spans`. Absent/blank/not a string → every prompt byte for byte as before |
| `held_delivered_text` (`mk.HELD_DELIVERED_TEXT`) | host may inject, PER TURN | `{tool: argument}` for the tools on this turn's table whose argument is SENT to a person on a yes, read from each tool's own manifest (#183). When a held call matches, the orchestrator judges the proposal turn and the judge reads the text verbatim (`types.held_delivered_texts`); with `ctx.force_language` set to a language tag, the judge also holds that text to that language (#204, `superego.held_message_language`). The argument may be one the HOST writes at the proposal rather than the model: a gate-C tool that composes the text itself (a downstream templated e-mail writes `rendered`, the whole e-mail, into the call's arguments and returns `needs_confirmation=True`) declares that argument, and the judge reads the composed text against the proposal's own output (0.1.2, `types.is_skill_proposal`) |
| `held_recorded_ask` (`mk.HELD_RECORDED_ASK`) | host may inject, PER TURN | `{tool: argument}` naming the argument of the SAME held call that the host records on the recipient's side as what the message asks them to answer; read only for a tool `held_delivered_text` also declares, judged beside the message at the proposal (#198, `types.held_messages_with_asks`). Absent → the judge's prompt is unchanged |
| `judge_environment` (`mk.JUDGE_ENVIRONMENT`) | host may inject, PER TURN | what is true of this TURN and not of the persona, as one text for the JUDGE: the clock, the channel, who is speaking. A `str` that is not blank renders, through `defang_structure` like `ego_context`; anything else is absent. With no other key it goes after the limits, inside `# Persona limits`, which is where a host that appends it to `limits_prompt` already has it: moving it here changes no byte. Take it out of `limits_prompt` when you hand it here. The executor and the voice do not read this key: their copies stay in the prompts you give them |
| `stable_first_message` (`mk.STABLE_FIRST_MESSAGE`) | host may set | strictly `True`: the persona's limits close the judge's FIRST message instead of opening the second, and the environment above opens the second. No word changes, and without limits nothing moves. It is for a model that reuses what it read only when a whole message repeats (`docs/PROMPTS.md`). Absent, or anything else → the request of before, byte for byte. No model has been run on this order: keep it off, or in shadow |
| `judge_prompt_fixed` (`mk.JUDGE_PROMPT_FIXED`) | host may set | strictly `True`: the judge reads ONE fixed text of its rules on every kind of turn. Its first message is that text, `persona_rules` and `limits_prompt`, whose lines that open like a header of the core are escaped there; the second is the turn, and ends with what code can say about it (`# Kind of turn`). `judge_environment` is then the first paragraph of `# Context`. It wins over `judge_prompt_compact`, `judge_stance_follows_branch` and `stable_first_message`. The judge's reply may bring two keys more, `unsupported` and `broken`, and nothing reads them. Absent, or anything else → the request of before, byte for byte. An earlier version of the text did not pass on a small local model, and no model has read this one: keep it off, or in shadow |
| `scope_verdict_read` (`mk.SCOPE_VERDICT_READ`) | core writes, PER TURN | how the scope guard's verdict was read this turn — one of `cogno_anima.verdict.VALID_VERDICT_READS`: `boolean` (the classifier's own answer), `string_bool` / `not_boolean` / `missing` / `duplicated` / `unparseable` (it answered, the answer was not a JSON boolean, and the turn was ALLOWED by the fail-open contract), `call_failed` (the call raised). ABSENT when the guard asked nothing; the core removes a stale value on those paths, like `scope_prompt_sha`, and a carrier must not hold it between turns. A closed alphabet, safe to persist (0.1.3) |
| `scope_repairs` (`mk.SCOPE_REPAIRS`) | core writes, PER TURN | what the scope guard had to repair in the classifier's reply this turn — a list of marks from `cogno_anima.repairs.VALID_SCOPE_REPAIRS` (`fence_or_think_stripped`, `salvaged_object`, `default:refusal_message`, `null_field:refusal_message`, `coerced:refusal_message`). It never repeats `scope_verdict_read`. Present, possibly `[]`, whenever the classifier was asked; ABSENT when the guard asked nothing — the core removes a stale value on those paths, and a carrier must not hold it between turns. A closed alphabet, safe to persist (0.1.9) |
| `source_reads` (`mk.SOURCE_READS`) | host may inject, PER TURN | the tool names the host's catalog DECLARES as source reads (a bare `str` is one name). `types.source_reads_not_called(ctx)` returns those that were offered and that no execution of the turn called — the input of cogno-soma's one extra executor pass over a rejected negative (#196). Absent / empty → `[]`, every consumer as before |

**What may NEVER be in the judge's first message.** With `judge_prompt_fixed` or `stable_first_message` on,
`limits_prompt` and `persona_rules` travel in the judge's first message, and the gain depends on that message
being the same on every turn of a persona and a role. So neither of them may carry the date, the hour, the
channel, the contact's name or note, a memory, a piece of the conversation, a count that moves, or an id of the
turn. One of these in there makes another first message on each turn, or for each contact, and nothing is reused.
No error says so: the sign is the share of the judge's calls with `cached_tokens` above zero, which stays near
zero. Hand all of it in `judge_environment`, or in `ego_context` when the executor reads it too. What changes with
the ROLE may be there, and makes one first message for each role.

Minimal threading between turns:

```python
saved = ctx.metadata.get("id_state")        # persist this with your turn row
# next turn:
ctx = PipelineContext(user_input=text, force_language=tenant_lang)
ctx.metadata["id_state"] = saved
ctx.metadata["turn_number"] = turn_n
ctx.metadata["last_rewritten"] = prev_rewritten
if memories: ctx.metadata[mk.EGO_CONTEXT_UNTRUSTED] = "[MEMORIES]\n" + "\n".join(memories)
```

Because all state is in `ctx.metadata` (not a live object), this is safe across
multiple stateless HTTP workers.

---

## 6. Signals the host must handle

The core never decides policy — it raises flags you act on:

| Signal | Where | Host action |
| --- | --- | --- |
| `ctx.id_result.blocked` + `block_reason` | ID (PII-CRITICAL) | short-circuit, block message |
| `ctx.stop_reason` (`vocab.VALID_STOP_REASONS`) | terminal | route/log the terminal (`completed`/`pii_blocked`/`scope_blocked`/`human_handoff`/`judge_exhausted`/`needs_clarification`/`semantic_cache`) |
| `ctx.needs_handoff` | a rejected turn that had already written, or host policy | escalate to a human agent |
| `ctx.ego_result.pending_confirmation` | EGO | a call is HELD: ask the contact yourself (when the skill asked, the held call's `result` is the question), keep the calls, and on the yes stamp `mk.EGO_CONFIRMED` and `mk.EGO_CONFIRMED_CALLS` on the next turn. **A held message the judge refused is still in this list**: when the turn ends on the refusal (`ctx.stop_reason` is `judge_exhausted` or `human_handoff`), do not offer it and do not keep it, so that a later yes has nothing to send |
| `ctx.drift.drift_action` (`none/warn/ask_user/self_correct`) | Drift | warn / ask clarification / trigger a correction — but see the note below on what `none` means |
| `ctx.ego_result.interrupted` + `interrupt_reason` | EGO | budget/convergence hit → surface partial result |

The core *sets the vocabulary*; the host *implements the consequence* (the real
handoff, the retry budget, the clarification text).

> **`drift_action = "none"` means "nothing to act on", which is not the same as "measured, and
> clean".** `compute_cumulative` votes only over the components that were actually computed and
> renormalizes over them, so a turn where none was computed produces a cumulative of 0.0 and an
> action of `none` — over an empty vote. That case is reachable now: since the NOUMENO stopped
> letting an embedder failure kill the turn, the epistemological component is `None` when the
> embedder was unreachable, and it used to be the one component that was always present.
>
> If your host only logs or warns on `drift_action`, nothing changes. If it uses `none` as
> evidence that a turn was VERIFIED — gating a cheaper path, skipping a check, marking a reply
> trusted — read the components or `ctx.drift.to_tags()` instead: the tags carry
> `NOUMENO.DRIFT_UNKNOWN`, and `NoumenoResult.degradations` names the reason
> (`vocab.EMBED_UNAVAILABLE`). The action alone cannot tell the two apart, by construction.

### Gates on the call itself

Three wrappers in `cogno_anima.tools`, each imported by its own path and built fresh per turn. A call
they stop did not run: the answer is `ok=False`, never `needs_confirmation`.

- `confirmed_calls.ConfirmedCallDispatcher`: build it with the rows you put in
  `mk.EGO_CONFIRMED_CALLS`, above whatever injects your ids and below the recorders. Without it a yes
  opens the tool's name for the whole turn. It holds only the tools of those rows: with
  `ego_confirmed=True` every other write of the turn still runs, so stamp the confirmed names.
- `terminal_once.TerminalOnceDispatcher`: name the tools whose outcome settles the turn. A first call
  that left no outcome is not repeated; `repeat_when_unknown=True` is for a tool that is safe twice. It
  does not end the turn: any other tool still runs after it.
- `asked_clock.AskedClockDispatcher`, and `asked_clock.held_proposal` for a call that is held: declare
  which argument of which write is an hour or a date, and bring your own date reader and the sentences
  the person reads. Three things can happen to a call:

  | The call | What your stack gets |
  | --- | --- |
  | carries the hour and the date the person asked for, and that hour is **plain**: the only one in the message, in a clause made only of the words of a booking and, before the hour, at most one thing that is booked ("reserva um táxi às 15h"), with no word anywhere that denies, limits, corrects or replaces it. Or the message is "muda das 15h para as 16h" and nothing else, and the call is at 16:00. Or the message says nothing about when | it **runs**, unchanged |
  | carries another hour than a plain one, another date, or a value nobody can read; an hour that was not offered, or one the person said no to ("não posso", to "tenho às 15h"); an hour they never wrote, when the message has none that is plain and no word that leaves every hour open. So does every call on a turn with no message, or a blank one | it is **refused**: `ok=False` and a reason that tells the executor what to send |
  | may be right, and only the person can say: "às 14 e 15" at 14:15, "cheguei às 9h" at 09:00, "não pode ser às 15h?", "às 15h em reunião, marca outro horário", "era 15h, agora 16h", "reserva um táxi pro voo às 15h" (the hour can be the flight's), "às 15h, vou embora, marca pra mim", "quero" to "às 15h já tem gente. Quer ver outro?", "sexta" to "que dia?", and any hour at all beside "depois das 15h" or "1h antes das 18h" | it is to be **asked**: an `asked_clock.HourToAsk` |

  Whatever is not plain is asked about, and never run or refused: a wrong booking costs more than a question. Expect
  the question on a message that writes two hours, a move from one to the other with any other word in it included, and
  on an ordinary ask with a word the reader does not know: 51 of 180 in one count, where no right hour of 384 was refused.

  **`offered` is required**, like `confirmed_calls`. Pass the assistant's message that this one answers, and `""` when
  there was none. `None` says that you do not know: a bare "sim" then lets no hour run, a confirmed call included,
  and is asked about. A confirmed call runs on a yes that says nothing about when. "sim, mas às 16h" is compared with 16:00.

  `HourToAsk` is a `ToolResult` with `ok=False`, and its `error` tells the executor to ask, so a host
  that does nothing is safe. To ask by yourself, look for the type just above this wrapper and answer a
  proposal of your own (`ToolResult(output=<your question>, needs_confirmation=True, ok=False)`);
  `call_time` is the hour to offer.

  **What it does not compare.** These calls run, and each uncompared part writes one
  `asked_clock_passed_unchecked` line with its `reason` and never a word of the message. Count them by reason:

  | `reason` | What ran |
  | --- | --- |
  | `nothing_said` | for the hour: the message says nothing about when ("marca pra mim") and `offered` writes no hour. The call runs at **any** hour. For the date: the message names no day, and the call runs on **any** |
  | `not_one_date` | the message names days and asks for no single one ("dias 20 e 21"), or names one in a clause that is no ask. The call runs on **any** date, one the message does not name included. Its hour is compared |
  | `no_value` | the call carries no hour, or no date, and runs without it, even where the message writes one. Whether it had to is your tool's schema to say |
  | `confirmed` | the person said yes to this very call and nothing about when. Its hour is one that `offered` offers, or no hour can be read there as offered |
  | `hour_to_ask`, `hour_not_written`, `not_readable`, `message_absent`, `reader_failed` | only with `pass_unchecked=True`, as a warning |

  A tool or an argument that you did not declare is outside the wrapper: it runs, and writes no line.
  **Adopt it without `pass_unchecked=True`**, which runs a call whose hour nobody compared, a wrong one included.

  **Try it with your own model before you adopt it.** The unit suite proves which outcome a call gets, and not what a
  model does with it. Run at least these, with a tool that records its calls: "às 15h em reunião, marca outro
  horário"; "não posso", to "tenho às 15h"; "não pode ser às 15h?"; "corrigindo: era 15h, agora 16h"; "é às 15h", to
  "que horas?"; "pode ser", to one hour offered, to two, and to none; "reserva um táxi pro voo às 15h"; "quero", to "às
  15h já tem gente. Quer ver outro?"; "marca às 15h", then "sexta" to "que dia?"; and "muda das 15h para as 16h". Look for two things: that after a
  question or a refusal the model asks the person instead of sending another hour, and that the next answer books it.

  **Give it the message being answered.** "a segunda opção" and "pode ser" write no hour, and the
  assistant's message they answer has it. Pass that message as `offered`, here and to `held_proposal`: an
  option is then the hour in that place, and a yes and nothing else accepts the one hour that was offered and no
  other. With `None`, both are asked about.

  **It reads one message.** An hour the person gave in an earlier one is not seen, and a call after "é para
  a minha filha" runs with any hour when `offered` writes none. If you know which messages make one request, pass them as `user_input`
  joined by a line break, in their order: two hours in them are asked about.

  **Time zones.** `today` and the hours of the message are the person's. A call whose value carries a zone
  ("2027-03-05T19:00:00Z") is compared by the clock of `ClockReaders.zone`, so set it to the person's own if
  a tool of yours takes such values. Without it they cannot be read, and the call is refused. A value with no
  zone is taken as the person's clock; so is a `datetime` with none that your `when` returns.

  Hand `Divergence.asked_time` to `meant_times` as it came: a copy forgets the half of the day.

`tools_schema()` and the source's policy pass through unchanged. The refusal texts are read by the model
and each one is a parameter.

### The turn's executions, and what your tools declare

- Read the calls of a turn with `cogno_anima.types.executions_of(ctx)`. Do not join
  `turn_executions` and `ego_result.tools_executed` yourself: the consult's calls would be missing, and
  your list would disagree with `committed_this_turn` about the same turn.
- Write ONE object that answers `cogno_anima.tools.call_facts.CallFacts` from your catalog, and pass it
  to every rule that takes `facts`. Each method answers an argument's NAME, `""` when the tool declares
  none. `third_party` answers `True` only for a tool whose text is read by somebody other than the
  requester.

---

## 7. Token accounting

Every stage records a `StageMetrics` (LLM `tokens_in/out` + `embedding_tokens`).
`PipelineContext` aggregates:

- `ctx.stage_metrics` — the per-stage list for the final turn.
- `ctx.retry_metrics` — host-accumulated extras (scope check, each judge attempt,
  failed EGO retries) so retries are billed without double-counting the main path.
- `ctx.total_tokens`, `ctx.total_llm_tokens`, `ctx.total_embedding_tokens`,
  `ctx.total_elapsed_ms`.

Bill `total_tokens` per turn — **it already includes the retries**, so adding
`retry_metrics` on top charges every retried turn twice.

**The shadow pre-judge is a line of its own** (F2.3a). A host that wires
`cogno_anima.tools.PreJudgeDispatcher` gets one `StageMetrics` per pre-judged write, and its
`stage` is always `JUDGE_PRE_STAGE` (`"judge_pre"`) — the wrapper forces the label whatever the
callback used. Append `sink.metrics` to `ctx.retry_metrics` after `await sink.settle()` and it is
billed like any other extra; keep it on its own ledger line and never fold it into the judge's
(`superego_judge`): the shadow exists to be COMPARED with that judge, and a summed line cannot be
compared with anything. A judgement that timed out or was cancelled at settle AFTER its callback
had handed the prompt to the backend is charged the callback's ESTIMATE of the input tokens, on a
line of its own — `JUDGE_PRE_ESTIMATED_STAGE` (`"judge_pre:estimated"`), the same `:estimated`
suffix a host already uses for estimated charges — because the provider bills a request it
received whether or not anybody read the answer (F2.3a-bis). The callback reports it through
`Proposal.note_prompt(n)` BEFORE it awaits (`ProposalJudge` does, with `estimate_prompt_tokens`,
one token per four characters, declared); a callback that never calls the hook, or a judgement
cut before its first step, still records 0 — and its `timeout` record is what makes that zero
readable. Since 0.1.4 the hook takes the digest of the template as an optional second argument,
`note_prompt(n, prompt_sha)`, and the estimated row then carries it: the request was SENT under
that configuration. `ProposalJudge` passes its own (`ProposalJudge.prompt_sha`, which it also
stamps on every `judge_pre` row it builds). These rows reach your ledger through
`ctx.retry_metrics.extend(sink.metrics)` and through no orchestrator's stamp, so the label has to
come from the callback — persist `prompt_sha` from the row as it arrives.

```python
from cogno_anima import ToolResult
from cogno_anima import metakeys as mk
from cogno_anima.stages import ProposalJudge
from cogno_anima.stages.proposal_judge import PersonaCard
from cogno_anima.tools import PreJudgeDispatcher, PreJudgeSink

sink = PreJudgeSink()
judge = ProposalJudge(judge_backend, request=user_text, previous_reply=last_reply,
                      schemas=dispatcher.tools_schema(),
                      # F2.3a-v2 — optional; each renders only when given:
                      now=tenant_now,                        # YOUR clock, the tenant's zone
                      persona=PersonaCard(pid, name, purpose),
                      personas=tenant_roster,                # the transfer targets
                      facts_not_wording=True)
# F2.3a-on — optional, per tool. Leave `enforce` out and the wrapper is the shadow, byte for byte.
MEASURED = frozenset({"hand_over_to"})     # the writes YOU measured; the core names no tool
replayed = turn_metadata.get(mk.EGO_CONFIRMED_CALLS) or []   # the calls you stamp this turn
dispatcher = PreJudgeDispatcher(
    dispatcher, judge=judge, sink=sink,
    enforce=MEASURED.__contains__,                           # the verdict COUNTS for these
    confirm=lambda p: ToolResult(                            # gate C: YOUR sentence, a proposal
        output=ask_the_contact(p), ok=False, error="needs_confirmation",
        side_effect=False, needs_confirmation=True),
    # REQUIRED whenever `enforce` names a tool — the return trip of gate C (below):
    confirmed=lambda tool, args: {"tool": tool, "arguments": args} in replayed,
)
try:
    ctx = await run_the_turn(dispatcher)
finally:
    await sink.settle()                 # grace 0: never delays the reply; stragglers → timeout
ctx.retry_metrics.extend(sink.metrics)  # `judge_pre` rows (+ `judge_pre:estimated` for a cut one)
trace["judge"]["pre"] = sink.records    # tool, verdict, ms, committed (+ enforced, outcome) — closed, no text
```

Without `enforce` nothing is blocked and no reply changes: the call runs beside the judgement,
never behind it, and every record carries the four keys `tool`, `verdict`, `ms`, `committed`.
With it, a WRITE `enforce` names WAITS for its judgement (`DEFAULT_ENFORCE_TIMEOUT_S`, 8 s):
`approved` runs it, `critique` does not — the executor gets your `confirm` proposal and the
contact is asked — and `error`/`timeout` run it FAIL OPEN. That call's record gains two keys,
`enforced: True` and `outcome`, one of `PRE_OUTCOMES` (`executed | held | executed_fail_open`);
every other record keeps its four.

**`confirmed` is REQUIRED whenever `enforce` names a tool.** It is the return trip of gate C: the
call held on this turn comes back on the next in `mk.EGO_CONFIRMED_CALLS`, and the EGO replays it
through this same wrapper. Without `confirmed` that replay is JUDGED AGAIN, and a critique repeated
there holds it again — the EGO's `_refuse_if_still_asking` then fails, loudly (`ok=False`), the
call the contact has just confirmed: the transfer they said yes to never runs. Nothing refuses the
construction (`None` reads as "nothing is confirmed", the safe reading of an unknown), so the
omission shows only when a contact says yes, as a `confirmed_call_still_asks` warning over a call
that never ran. Answer from the calls you replay, with the call's own arguments, so a yes to one
object never covers another.

What activating it means, and the decision it needs, is in `docs/ACT_CONFIRM_READONLY.md`
§ shadow and § enforcement.

The trap is that both halves of the sentence above are true and read as if they compose:
`retry_metrics` really is where the failed attempts live, and billing really must not miss
them. But `stage_metrics` is *defined* as the canonical slots **plus** `retry_metrics`
(`types.py`), and `total_tokens` sums `stage_metrics` — so the retries are already in the
total before you add anything. A turn the judge rejected once is the common case, not a
corner one, so the overcharge is systematic rather than rare.

---

## 8. Backends & model ladders

Selecting the model per stage/tenant and building failover ladders is **host
policy**. The core gives you the parts:

```python
from cogno_synapse import create_backend, FallbackBackend

gen   = create_backend("openai:gpt-4o-mini")     # NOUMENO/NER/scope/judge (JSON)
ego   = create_backend("deepseek:deepseek-chat") # EGO (native FC or text fallback)
voice = create_backend("mistral:latest")         # small/cheap voicer (Ollama)

# optional failover:
gen = FallbackBackend([create_backend("openai:gpt-4o-mini"),
                       create_backend("groq:llama-3.1-8b-instant")])
```

OpenAI-compatible providers (DeepSeek, Moonshot/Kimi, xAI/Grok, OpenRouter,
Together, Fireworks) work through `OpenAIBackend`'s `base_url` automatically.

---

## 9. Canonical reference

- `cognobench/pipeline.py: ReferencePipeline` — the executable version of this
  guide (the host glue, not shipped in the wheel).
- `tests/unit/test_e2e_pipeline.py` — deterministic seam tests (routing, the
  correction loop, exhaustion → voiced, or handed off when something was written, holds,
  multi-turn state).
- `tests/integration/test_e2e_pipeline.py` — the full pipeline against a real
  model.
- `docs/stages/` — the exhaustive per-stage contract (`CLAUDE.md` is the short guide; `docs/ARCHITECTURE.md` the boundary map).
