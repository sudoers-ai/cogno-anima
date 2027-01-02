# Design note — act_confirm → EGO read-only + confirmation gate (propose/commit)

**Status:** IMPLEMENTED. **Three** confirmation gates in the EGO — A and B host-driven and
checked in CognoBench's EGO dimension as HARD invariants (the stage alone, not a whole turn;
see `cognobench/EGO_BENCH_RESULTS.md`), C raised by the SKILL itself. This note records the
rationale + the decisions taken on the original open points. It was written when there were two
and the third arrived later; §"Fonte A vs Fonte B vs Fonte C" below is the current list, and
`docs/stages/EGO.md` is the shorter statement of the same three.

## Problem

A tentative or question-framed action — "I think I *maybe* spent 30 on coffee?"
(`modality=UNCERTAIN`) or "*Do you think* I should record 50?"
(`speech_act=INTERROGATIVE`) — should not silently fire a side-effecting tool.

The first attempt (Block 3) added an **advisory hint** in the EGO task-context
("confirm before firing a side-effecting tool"). CognoBench showed this fails:
`mistral:latest` on the text-fallback path ignores the hint because the host's
execution prompt ("for ANY data operation you MUST call the tool") and the core's
`force_first` (forces a tool on iteration 1 for `ACTION_REQUEST`) are stronger,
system-level signals. **You cannot ask an executor to "execute, but maybe don't"
— it's a contradictory instruction.** See `cognobench/EGO_BENCH_RESULTS.md`.

## The reframe

It is not *execute vs. don't execute* — it is **execute in a read-only
capacity**. An executor with a restricted toolset is coherent: the EGO still does
its job (gather, propose), but the **mutating tools are masked off**. This turns a
hopeful soft hint into an enforceable **capability gate**: the model cannot call a
tool that is not in its toolset.

```
turn 1 (tentative):  ID detects act_confirm → routes to EGO with ego_readonly
                     → EGO sees ONLY read/query tools → consults + PROPOSES
                     → "Want 13:00 or 15:00?"
turn 2 (confirmed):  normal ACTION_REQUEST → full toolset → mutation executes
```

This is essentially a **dry-run / propose mode**; the actual mutation happens on
the next turn, after the user confirms.

### What if the next turn is about something else?

The two-turn drawing above is the shape of the handshake, **not a promise that the
answer arrives immediately**, and reading it as one cost a real conversation. The
core is stateless: a hold lives in `EgoResult.pending_confirmation` for exactly one
turn, and whether it exists on the NEXT turn is entirely the **host's** doing —
`ego_confirmed` is something a host decides to stamp. Measured in `cogno-host` on
2026-09-05 over a 13-turn replay: a proposal ("Cadastro de Empresa — Padaria Sol
Nascente. Posso seguir?"), one unrelated question from the contact ("Ah, antes disso:
vocês atendem no sábado de manhã?"), then "Sim, pode seguir." — and the host's session
state was rebuilt from scratch each turn, so by the third message nothing was held.
The "sim" ran as an ordinary turn and the model answered *"Vou cadastrar…"* with zero
tool calls. **The contact heard a promise and nothing was written.** Zero writes in
thirteen turns.

So the drawing needs a third line, and it belongs to the host:

```
turn N   (proposal):   EGO holds → host asks "may I go ahead?" and PERSISTS the hold
turn N+k (any other):  the hold is CARRIED, untouched — its clock does not restart
turn N+k (agreement):  stamp `ego_confirmed` → the EGO executes it
```

**Two properties, and they pull in opposite directions — which is why one rule
decides both.** A proposal SURVIVES a turn that is about something else, so the
contact may ask their side question and still say yes afterwards. And a hold ENDS: it
executes, or it is dropped. It never re-asks.

That second half is not a preference, it is a measurement. The first repair in
`cogno-host` carried the hold but required the agreement to be adjacent to the
proposal — any other distance RE-PROPOSED the same question instead of committing.
The property it was defending sounds right (*nothing is executed that was not
re-proposed*) and its implementation has no fixed point: a re-proposal is itself an
interruption, the contact answers it with something else, the distance grows back, and
the next agreement re-asks again. Measured over the same thirteen turns: **zero writes,
the hold still open at the end, and the conversation blocked** — the persona answered
every message with the same proposal. It was reverted and re-landed without the
re-ask. What bounds a carried hold instead are two limits, one per axis: a maximum
number of turns it may ride unanswered, and a wall clock that a passing turn does not
restart.

A hold is also **not** an answer to every affirmative-looking message. Two shapes were
measured wrong in both directions and both are the host's to close: a message naming a
time the held call does not have is a COUNTER-PROPOSAL, not a go-ahead; and a request
for another persona by name ("Perfeito. Agora me transfira de volta para a Pam") is
affirmative to any word lexicon and is not an answer at all — read as one, it hijacked
the turn and the transfer never happened. `cogno-host`'s implementation is
`assembler.decide_hold` (RELEASE / CARRY / DROP) plus `routing.explicit_persona_request`;
its `docs/ANTI_FABRICATION.md` §2-bis carries the measurements.

The same applies to **Fonte C**: the skill answered "I did not commit — ask first"
about a specific call. The rows it read may have changed while the hold was carried,
so a host that carries one across many turns is trading freshness for continuity — the
turn and clock bounds above are where that trade is declared.

## Ownership (respects the existing layer boundaries)

- **ID — detects & signals.** The `_act_confirm_caution` logic moves UP from the
  EGO to the ID (the ID already reads `modality`/`speech_act` off `IntentResult`
  and already emits routing signals: pii→SUPEREGO, `emotional_override`,
  `complexity`). The ID sets a routing flag, e.g. `ctx.metadata["ego_readonly"]`
  (or a field on `IdResult`). The EGO stops second-guessing.
- **EGO — obeys.** When the read-only flag is set, the EGO filters
  `dispatcher.tools_schema()` down to non-mutating tools. If no useful query tool
  exists, it degrades to its natural no-op → a `draft` that proposes/clarifies.
- **Host — classifies the tools.** The core must NOT hardcode which tools mutate
  (that would break infra-agnosticism). Read-vs-write is **host-declared
  metadata**. The core only reads the classification and filters.

## Why this is better for the bench

The current failing checks are **soft** ("did the model restrain itself?"). The
read-only gate makes them **hard invariants**:

- **ID:** `modality=UNCERTAIN` action → emits `ego_readonly`. Deterministic.
- **EGO:** `ego_readonly` set → the set of *mutating* tools dispatched is empty.
  A capability guarantee, asserted directly — not model goodwill.

## Fonte A vs Fonte B vs Fonte C — three sources of "needs confirmation"

These are **three different triggers** that converge on the same propose/commit
outcome. They are ordered here from broadest to most specific:

- **Fonte A — the USER is tentative** (framing): "*Should I* record 50?"
  (`speech_act=INTERROGATIVE`) / "I *maybe* spent 30?" (`modality=UNCERTAIN`).
  Detected by the **ID** (`needs_confirmation`). The host may then set
  `ego_readonly` → the EGO **masks ALL mutating tools** (broad caution).
- **Fonte B — the TOOL is dangerous** (destructiveness): the user is certain and
  commanding ("delete everything"), but the specific tool is irreversible.
  Detected in the **EGO** when the model picks a `requires_confirmation` tool →
  the EGO **holds that one call** (surgical). No `ego_readonly` involved.
- **Fonte C — the SKILL asks**, about THIS call and what it just read: the tool RAN, decided it
  must not commit, and returns `ToolResult(needs_confirmation=True)`. The EGO records it as
  pending and stops, exactly like B, and the proposal text is the **skill's own `output`** —
  grounded in the rows it read, not in the tool's name.

**Why C exists when B is already there.** B decides by tool NAME and BEFORE execution, so it
cannot know that cancelling *this* appointment is two hours away, or that *this* entry is a
hundred times the usual one. The skill knows, because it read. That also makes C the **widest**
of the three in reach even though it is the narrowest in scope: B only fires on a tool the host
declared destructive, while C can be raised by any skill on any call, with no policy declared
anywhere. And it supersedes A's trigger in practice — A guesses from how the user PHRASED the
request and has no reader; C is a fact about what the skill found.

**The rule that EVERY write asks is a host's, and there is a wrapper for it.**
`cogno_anima.tools.WriteConfirmingDispatcher` answers `requires_confirmation` for each write its tables
do not exempt, so B holds it. A tool that raises C is named there with the argument its proposal hands
back: held by B it would never run, and C would never ask. `HesitantWriteDispatcher` is A narrowed to
the writes: a tentative turn makes the exempt ones ask, and masks nothing. Both are in `docs/TOOLS.md`.
**On a tentative turn a tool that raises C is still left to C, through the router as well**
(`CompositeDispatcher.confirms_itself`): it reads and proposes on that turn, and the person's yes runs
the call it proposed, once, and no other. Held by name instead, it would make no proposal, and the yes
would replay a call that lacks what the proposal hands back.

**What C promises.** A `True` is a promise that nothing was committed, and the core enforces it
rather than trusting it: the call is recorded `ok=False`, and `committed_this_turn` requires
`ok` **and** `side_effect`, so a proposal can never be counted as a write however the skill
filled the other fields. A wrapper that reads the result BEFORE the EGO records it (the commit
sink, the pre-judge, the idempotency guard) sees the raw fields, so it asks `types.call_committed`,
which reads the promise itself: `needs_confirmation` true is not a commit whatever the other two
say. On the return trip, a call the host CONFIRMED whose skill still asks
committed nothing and there is nobody left to ask — `_refuse_if_still_asking` fails it loudly
(`ok=False`, named error) rather than shipping "done" over a turn that wrote nothing, on both
routes a confirmed call arrives by.

**The judge sees a C proposal as a PROPOSAL, not a failure (0.1.2, 2026-10-06).** The call is
`ok=False` so that it can never count as a write, and the judge's execution block rendered every
`ok=False` as `→ ERROR` — so a held message composed by that very skill, quoting what the skill
had just read, was judged against a block that said the read had FAILED, under rules that read
figures only off calls marked OK. Measured on a downstream host's templated e-mail (`send_email`,
held by C, its rendered e-mail declared in `mk.HELD_DELIVERED_TEXT`): the figures appeared once,
inside the held message, with no source anywhere on the page — yet the production judge accepted
them 5/5 on main all the same (M2b, downstream). What it did NOT accept was a draft that states the
proposal without saying it is pending: rejected 5/5 on main, approved 5/5 with the call PROPOSED,
because asking is the host's (`_HELD_ASKING_IS_THE_HOSTS`). Now `types.is_skill_proposal` (an
`ok=False`, `error="needs_confirmation"` call whose result is not B's `HELD_BY_NAME_PREFIX`)
renders `→ PROPOSED (held for the user's confirmation; nothing executed)` with its output, and the
held-message rule gains ONE clause, only when such a call holds a message: that call's output
counts as a READ for **that call's own held message** under (a) and (d) — and for nothing else,
not the EGO draft, not another message. A real failure renders as before. A call held by NAME (B,
never executed) rendered `→ ERROR` too, until 0.1.15: it now renders `→ HELD for the user's
confirmation (not executed yet; nothing failed)` (`superego.HELD_STATUS`, see the held-message
list below); `committed_this_turn` and its family do not move; a prompt with no proposal is
byte for byte the one before (`tests/unit/test_judge_reads_the_gate_c_proposal.py`, digests taken
on `02e1850` with a control).

**B and C hold per CALL, not per turn** — they stop the LOOP, not the STEP. A step with two
calls holds the one that asked and executes its sibling, so one turn can truthfully report both
"I am holding this" and "I committed that".

**Two limits a host has to know, both in `docs/TOOLS.md`.** B exists only when the object handed to the
EGO has the whole policy protocol (§ *When a call runs without the question*). And `ego_confirmed` opens
a tool by name, so within that turn a yes to one target lets the same tool run on another; passing
`ego_confirmed_calls` alone does not (§ *A "yes" opens the tool, not the target*).

**What a yes opens, and for how many calls.** `mk.EGO_CONFIRMED` names TOOLS, so gate B stays open
for a confirmed tool during the whole turn, and gate C reads the same key. The replay sends the held
arguments; a call the model writes afterwards sends its own. `ConfirmedCallDispatcher`
(`tools/confirmed_calls.py`) brings the yes back to the CALL: on that turn a confirmed tool runs only
with the arguments of a confirmed row, once per row, and any other call to it is refused with nothing
executed. That is this document's rule, nothing is executed that was not re-proposed to the contact,
applied to the arguments. The rows are the ones `held_calls` returns, read when the wrapper is built.

**What the proposal says when the value is not the one asked for.** A call held by name never runs, so
a wrong hour in it is seen only if the proposal says so. `held_proposal` (`tools/asked_clock.py`)
compares the held call with the message and puts both values before the proposal's own sentence; a
comparison that could not be made has a sentence of its own. The yes that follows confirms the value
that was shown.

**What is checked before a message to another person is proposed.** A yes to the wrong name, or to a text
nobody can take back, is a yes all the same. So a held call that writes to somebody else is checked before
anybody is asked: `align_held_recipients` (`tools/held_recipient.py`) resolves its recipient to exactly one
person, and `held_message_refusal` (`tools/held_message.py`) refuses it with a closed code for the text, for
a time the scheduler does not take, or for a judge that did not approve the attempt that survived. A check
that broke refuses too. A text comes back to be shown only after it was read: one that is too long and
carries a phone is refused for the phone.

One recipient that joins two names is not one person: it goes back to the executor, to call once for each, or
it is a question. At the execution that question stands for the rest of the turn: a call to a part of the name, or
to the full name of somebody it may be, is refused with the same reason, because the person has not said yet who it
is for. Their answer comes on the next turn, which starts with nothing kept. And the name the call will carry is put
to the resolver of the SEND before the yes: held for a name the send refuses, the yes is spent and nothing leaves.

**A yes over the judge.** A host may turn on a second way for a message whose only refusal is the judge's
(`WarnedProposal`): shown whole, with a warning, for the person who asked for it to decide. It opens over closed
facts of the turn and never over the judge's reason, and it is off unless the host brings it. The row of that hold
carries `judge_rejected` beside the digest of the text, so the turn of the yes can say that a person went over the
judge, and is not judged again over a message that already left. It does not wait behind another text: when the
turn tried another message and proposed none, the row is dropped (`stops_waiting`).

**A yes is to one thing, for the checks as well.** The executor may hold a new message on the turn of a yes to
something else. Nobody was shown that one, so `PresendJudge` checks it as on any other turn: what is left out
is the tool the yes was given to, by its name in `mk.EGO_CONFIRMED`, or in the confirmed calls when the gate is
open for every tool.

**What a second yes does.** The rows of a confirmed turn are spent, but a yes on the NEXT turn, to a call the
model proposed again, is a new row. `RepeatGuard` (`tools/repeat_guard.py`) answers it from one record twice:
`delivered` before the call is proposed, and the dispatcher when it runs. Both refuse when the record cannot
be read, and a call that crashed between the run and the mark is said to be unknown, never not sent. No rule
runs a call all the same. The model seldom writes a call twice in the same way, so a blank argument counts as
one that is left out, and a whole date and hour in one spelling.

A scheduled message that was cancelled is no repeat. Its cancellation forgets the calls that schedule, and only
them: what went out at once is remembered until its window passes, because nothing undoes it. The answer to a
repeat says which of the two the earlier one was, and for a scheduled one, when it goes out. That is the only hour
in the library's sentence about one that still waits. Once its hour has passed, the sentence no longer says that it
was not sent.

## Decisions taken (the original open points)

1. **Classification lives in a dispatcher hook** — `ToolPolicyDispatcher`
   (`is_mutating` / `requires_confirmation`), a separate optional Protocol probed
   with `isinstance` (mirrors `ToolCallingBackend`). The schema-field option was
   rejected (the native path sends `tools_schema()` to the provider API; a
   non-standard key risks rejection). **Fail-safe:** read-only mode with no policy
   → mask ALL tools (propose via draft). The confirmation gate is **opt-in** (no
   policy → the core cannot know a tool is destructive → no gate).
2. **`ToolResult.side_effect` kept separate** (observed post-exec) from the
   declared pre-exec classification. No cross-enforcement in the core (host owns
   consistency).
3. **Core renders a minimal `PROPOSE mode` marker** in `_task_context` when
   `ego_readonly` is set (so the model knows why the write tools are gone); the
   rich persona/voice prompt stays host-owned.
4. **Scoped to both sources now.** The boolean `ego_readonly` covers Fonte A; the
   `requires_confirmation` per-tool flag covers Fonte B (the originally-deferred
   "certain but destructive" cousin). DEFERRED: turning Fonte B into a richer
   "confirmation-required policy" object (per-arg thresholds etc.) — the boolean
   tool flag suffices for now. *(Fonte C landed later and is what that deferral turned into:
   rather than teaching the host's per-NAME policy about arguments and thresholds, the decision
   moved to the only party that can read the row — the skill. The deferred richer policy object
   was not built and is not needed.)*

## Plumbing summary

- `IdResult.needs_confirmation` (ID signal) · `ctx.metadata["ego_readonly"]`
  (host → EGO, Fonte A) · `ctx.metadata["ego_confirmed"]` (host → EGO, `True` or a
  set of tool names, opens Fonte B **and** Fonte C) · `ToolResult.needs_confirmation`
  (skill → EGO, Fonte C) · `EgoResult.pending_confirmation` (EGO →
  host, the held calls, from either gate — `_confirmation_stop` and anything else reading it
  deliberately cannot tell which gate produced a hold, and does not need to).
- Block 1 (judge constraints/negation) and Block 2 (parole→voice) shipped
  alongside (SUPEREGO 100%). The earlier advisory act-confirm hint in the EGO was
  removed (superseded by these capability gates).

## A held MESSAGE is judged before it is sent

A hold normally ends the turn without a judge: nothing was executed, so there is nothing to verify. A held call whose argument will be SENT to a person on the contact's yes is the exception, because a wrong message that has gone out cannot be recalled (#183). The host declares which tools those are and which argument carries the text (`mk.HELD_DELIVERED_TEXT`); the orchestrator then judges the proposal turn, and `_format_held_messages` renders each held text with `_HELD_MESSAGE_RULE` (`stages/superego.py`). Since then:

- **The ask the message records for its recipient is judged beside it** (#198): `mk.HELD_RECORDED_ASK` names the argument the host writes on the recipient's side, where it later relaxes their scope guard; `_HELD_ASK_RULE` rejects an ask the message does not make, and never rejects a missing one.
- **Asking for the yes is the host's** (#199): on a proposal turn the executor stops at the hold and the draft is empty, so `_HELD_ASKING_IS_THE_HOSTS` tells the judge an empty draft is not a defect.
- **A held message of a gate-C PROPOSAL is grounded by that proposal's own output** (0.1.2): see «Fonte C» above — the call renders `PROPOSED`, and its output is a read for its own held message only.
  - **The shape it was written for — a templated e-mail (downstream host, E1).** The text a person reads is not the model's: the host composes it from the tenant's template, the records and one read of a schedule. Held by NAME (gate B) the call would never compose, so the tool is gate C: it RUNS at the proposal, writes the whole e-mail into the call's arguments (`rendered`, the declared held text) and returns `needs_confirmation=True` with an output carrying the e-mail and the values it read. The «sim» replays the held call; the host composes again and sends only when the e-mail is still the one shown — a sheet that changed in between sends nothing and re-proposes. That is this document's rule — **nothing is executed that was not re-proposed to the contact** — applied to the CONTENT, not only to the arguments.
- **A hold is the turn's outcome, and (d) reads the judge's own sources** (0.1.15): a call held by NAME (gate B) or a skill's ask with no output renders `HELD`, not `ERROR` — measured downstream, «pode enviar» with no live proposal, the message re-issued and held, and the judge rejected because "the message was not sent" — and `_HELD_IS_THE_OUTCOME` says an affirmative does not make a hold wrong (whether it goes out is the host's confirmation, next turn). Criterion (d) points at the GROUNDING criterion's sources (`_HELD_NOT_GROUNDED`): a value the user gave earlier in the conversation is grounded — measured downstream, a correct held message was rejected twice for that. It says nothing about totals: a sentence relaxing them let the WRONG total pass more often on the production judge model, so a wrong total is a deterministic net's to refuse (a follow-up).
- **The text is held to the declared language** (#204): when `ctx.force_language` is a language tag (`held_message_language`), criterion (e) rejects a held message not written in it, unless the request asks for another language. The rule is about the text: no criterion names the recipient argument. The judge still sees it on the held call's argument line, so a host that aligns the recipient does it BEFORE the judge reads the call (`cogno-host` wraps the EGO stage for that; `cogno_soma` has no hook between the executor and the judge).

With nothing declared, the judge's prompt is the one it had before each of these changes; the pins are `tests/unit/test_judge_reads_the_held_message.py`, `test_judge_reads_the_recorded_ask.py`, `test_judge_held_is_not_a_failure.py` and `test_judge_holds_the_held_message_to_the_language.py`.

## Shadow — the judge reads a write BEFORE it goes out (F2.3a, 2026-09-24)

The three gates above decide whether a write runs **without the contact's say-so**. None of them
asks whether the write is the RIGHT one: the SUPEREGO judge does, and it runs after the executor,
so its critique of a wrong write arrives once the write has already left. The eventual design
moves that judgement in front of the call — a rejected write does not go out, the executor redoes
it once, and a second rejection becomes a question to the contact. That is a behaviour change on
every write, so it is preceded by an instrument that changes nothing:

- `cogno_anima.tools.PreJudgeDispatcher` launches an injected judge over the PROPOSAL (tool +
  arguments) of every call the source classifies as a write, **concurrently with the call** — the
  call is never delayed, never blocked, and returns exactly what it would have returned;
- the verdict (`approved|critique|error|timeout`, no text) lands in a caller-placed sink with the
  call's own `committed`, and its cost on a ledger line of its own (`judge_pre`; a judgement cut
  after its prompt was sent is charged the callback's estimate on `judge_pre:estimated` —
  `tools/pre_judge.py`, `_Entry.finish`);
- `cogno_anima.stages.ProposalJudge` is the callback this package ships — criterion #1 of the
  judge (goal↔execution) asked of the call, never of the tool results. The host may hand it the
  context the first replay showed it lacked (F2.3a-v2: the clock, the running persona, the
  tenant's persona roster, facts-not-wording), each optional and each rendering its own rule only
  when given (`stages/proposal_judge.py`, `tests/unit/test_pre_judge_context.py`). Its verdict is
  read by `cogno_anima.verdict.read_verdict`, the one strict reader the post-execution judge and
  the scope guard also use since 0.1.3: only a JSON boolean `approved` is `approved`/`critique`;
  a string `"false"`, a missing key, a key written TWICE or no JSON at all is `error` (which,
  under enforcement, runs the call fail open and is counted — the table below).

**Where it sits relative to the gates.** A call held by gate B never reaches `execute`, so it is
not pre-judged on the turn that PROPOSES it; it is pre-judged on the turn that REPLAYS it after the
contact's yes — which is why `ProposalJudge` reads the reply that yes answers. A gate-C call DOES
reach `execute` (the skill runs and then asks), so it is pre-judged on the proposal turn too, and
its record says `committed=False` — the skill's promise that nothing was written. Gate A masks
writes out of the surface, so a read-only turn has nothing to pre-judge.

**What the shadow is for.** The activation of (a) is decided on its numbers, not on this design:
the matrix of `pre_verdict` against the post-execution verdict over the same writes, and the count
of writes the pre-judge rejected that went out anyway (`verdict=critique ∧ committed=True` — every
one of them is a write the activated gate would have stopped). Who owns the threshold and the
switch is the host; nothing in the core activates anything.

### Enforcement — opt-in, per tool, measured first (F2.3a-on, 2026-09-25)

A host that has MEASURED the pre-verdict on a tool may make it count there, and only there:
`PreJudgeDispatcher(..., enforce=<(tool) -> bool>, confirm=<(Proposal) -> ToolResult>,
confirmed=<(tool, arguments) -> bool>)` — and `confirmed` is **required** whenever `enforce`
names a tool (below). For a WRITE `enforce` names:

| verdict | the call | the record |
|---|---|---|
| `approved` | runs, once | `enforced: true`, `outcome: executed` |
| `critique` | does **not** run: the executor gets the host's PROPOSAL (`confirm`, gate C — `needs_confirmation=True`, `ok=False`, `side_effect=False`) and the contact is asked | `outcome: held`, `committed: false` |
| `error` / `timeout` | runs, as today — **fail open** | `outcome: executed_fail_open` (counted: a fail-open nobody counts becomes the mechanism) |

- **The contact's yes is the verdict, for THAT call only.** `confirmed(tool, arguments)` is asked
  with the call's own arguments, so a call the contact confirmed runs unjudged and a call on
  another object is judged like any other. This is the property this document states for every
  hold: nothing is executed that was not re-proposed to the contact.
- **`confirmed` is REQUIRED whenever `enforce` names a tool — it is the return trip of gate C.**
  The held call comes back on the next turn in `ego_confirmed_calls` and the EGO replays it
  through this same wrapper. Without `confirmed` the replay is judged AGAIN, a repeated critique
  holds it again, and `_refuse_if_still_asking` (above) fails, `ok=False`, the very call the
  contact confirmed — a transfer they said yes to never runs. Nothing refuses the omission at
  construction (`None` reads as "nothing is confirmed"), so it shows only on the turn a contact
  says yes.
- **A held call is a proposal, never a write.** A `confirm` answer that is not a proposal
  (`needs_confirmation` false, `ok` or `side_effect` true) is replaced by a neutral one, so no
  commit predicate can ever read a held call as a write — the same promise gate C makes.
- **One judgement per call.** An enforced call is judged once, and its record is the shadow's
  record with two more keys; a write `enforce` does not name, and every turn without `enforce`,
  is the shadow byte for byte.
- **The ceiling is shorter** (`DEFAULT_ENFORCE_TIMEOUT_S = 8.0`, against the shadow's 20 s):
  here the call, and the reply, wait for it.

Which tools, and the switch, are the host's; the core names no tool.
