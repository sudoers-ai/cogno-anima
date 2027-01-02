"""Inter-repo contract keys in ``PipelineContext.metadata``.

``metadata`` is deliberately a serializable dict (multi-worker state), but the
keys that cross a repository boundary (host → soma → anima) are a CONTRACT: a
typo in a string does not fail — it silently no-ops the feature. Every call site
(across the three codebases) must import the constant from here instead of
typing the string literally.

Convention: the value is stable forever (state persisted in the session/DB
depends on it); renaming the CONSTANT is free, renaming the VALUE is a data
migration.
"""

from __future__ import annotations

# ── EGO (executor) — host/soma write, EgoStage reads ─────────────────────────
EGO_CONTEXT = "ego_context"                    # injected text (clock/memories/history)
EGO_READONLY = "ego_readonly"                  # gate A: mask mutating tools this turn
EGO_MAX_STEPS = "ego_max_steps"                # explicit loop budget (host/plan)
EGO_PERSONA = "ego_persona"                    # persona label stamped on the EgoResult
EGO_FORCE_TOOL = "ego_force_tool"              # host: this turn REQUIRES a tool execution
EGO_CONFIRMED = "ego_confirmed"                # gate B: True | collection of tool names
EGO_CONFIRMED_CALLS = "ego_confirmed_calls"    # gate B: approved calls to execute
EGO_CORRECTION = "ego_correction"              # correction loop: {reason, attempt}
# A HELD call that, once the user says yes, SENDS one of its arguments' text to a person.
#
# Host-declared ``{tool name: argument name}`` for the tools on THIS turn's table that deliver
# an argument's text to somebody (a message to a staff member, a reminder text). The core never
# guesses which tool sends what — that is the tool's own declaration, read by the host from its
# manifest. Read by ``types.held_delivered_texts``, which is what makes the orchestrator JUDGE a
# proposal turn instead of skipping the judge on it, and what renders the held text in the
# judge's prompt: a wrong message caught before the "yes" costs a rewrite, a wrong message sent
# cannot be recalled. Absent / not a mapping → no held call delivers text (today's behaviour).
HELD_DELIVERED_TEXT = "held_delivered_text"
# …and the argument of that SAME held call that the host RECORDS ON THE RECIPIENT'S SIDE as what
# the message asks them to answer — so that their reply, however bare, is read as the answer it
# is (a list of two names, «sim», a date).
#
# Host-declared ``{tool name: argument name}``, read from the tool's own manifest, and only ever
# read for a tool ``HELD_DELIVERED_TEXT`` also declares: an ask with no message is nothing. The
# host writes the value into the recipient's session and stamps it, on the recipient's next turn,
# as ``SCOPE_PENDING_REQUEST`` — i.e. it RELAXES a guard for somebody else. That is why it is
# composed at the PROPOSAL, where the model wrote it, and judged there beside the message it
# describes (``types.held_messages_with_asks``, rendered inside the held-messages block with its
# own rule): an ask the message does not make is an instruction to accept a reply to a question
# nobody asked. Absent / not a mapping / no value on the call → the judge's prompt is byte for
# byte what it was.
HELD_RECORDED_ASK = "held_recorded_ask"

# An EARLIER attempt of THIS turn committed a mutating tool, and its trace is GONE.
#
# Every consumer of :func:`types.committed_this_turn` reads the executions on the context. That
# is complete while the orchestrator accumulates them (`turn_executions`) — but there is one
# path where it cannot: the host's model-routing fallback. The first attempt can commit an
# ordinary write and then a LATER stage raise; the exception takes that context, and its
# execution record, with it. The retry is a fresh ``Host.step`` with a fresh context, and the
# write is nowhere in it.
#
# On that path only the host knows, so the host says so — and `committed_this_turn` believes it.
# The callers are enumerated ONCE, in :func:`types.committed_this_turn` — count, files and
# functions. **Do not repeat the list here.** A second copy is what four consecutive PRs of
# drift cost (#115–#118): each one corrected the NUMBER in the copies and left a sub-count or a
# missing name behind, because a test can pin a token and cannot read two hundred words of
# prose. The number itself moves: it grows with each caller, and it fell once by
# centralisation rather than by a net being removed. Go read it there; that is the point of
# there being one place. Cited by NAME on purpose: the line numbers a first draft
# carried were read from an UNMERGED host branch that inserts a helper above them, so they
# were already wrong for `main` — a line number in ANOTHER repository has a shorter life than
# the sentence containing it. A NAME is not immune either, and this block proved it: it cited
# `pipeline.py::_gate_commit` for a function that exists nowhere in soma (the call sits in
# `run_turn`). Grep the symbol; do not recall it. The soma's
# own comment states the invariant they rest on: *"since committed_this_turn reads every
# attempt, the 'NOTHING was committed' the voice renders as a HARD RULE is now TRUE of the whole
# turn"*. The path above is what makes that sentence false; this key is what makes it true again
# — in the one place the definition lives, instead of every caller getting it wrong alone.
#
# The last layer that RE-DERIVED the rule instead of reading it was closed by design: the
# offline promise
# auditor (`turn_audit/promises.py::committed_from_trace`) reads the stamp
# `trace["guards"]["committed"]` — written by the host's `trace.py` by CALLING the predicate,
# so it carries this key's declaration — in UNION with the execution lists. It reads a persisted
# row weeks later with no context to pass, so the stamp is the only shape the declaration can
# reach it in; the lists stay as the floor because 0 of the 277 rows on the demo box carried the
# stamp when this closed, and a visible write counts whatever the stamp says. It was TWO
# re-derivations: the host's grounding backstop was the other and is now a caller in the host —
# on the very turn this key describes it SUPPRESSES every rule
# (`event=grounding_suppressed reason=prior_attempt_committed`) instead of rewriting a truthful
# confirmation into a denial. Until the auditor closed, the host's OTHER offline reader (the
# grounding replay) already took the same key, and `tests/unit/test_committed_parity.py` there
# pinned the two halves reading one row two ways with an auto-invalidating message.
#
# TRUE only. Absent means "nothing to add", never "nothing was committed": a host that does not
# set it is a host whose executions are all on the context, which is the normal case.
#
# PER TURN. It describes an earlier attempt of THE TURN BEING RETRIED and must never be carried
# into the next one. The warning matters because this module tells hosts these values are
# persisted, and anima's own CLAUDE.md endorses persisting `ctx.metadata["id_state"]` — so a
# host that persists the metadata dict WHOLESALE would make the predicate answer True for every
# remaining turn of the session, permanently disarming both repairs and the semantic cache.
PRIOR_ATTEMPT_COMMITTED = "prior_attempt_committed"

# ── the DOMAIN axis: which tools change our routing, not the contact's world ──────────────
#
# Host-declared set of tool NAMES whose successful execution changes nothing the contact can
# see — a persona transfer moves the conversation between OUR personas; the contact's ledger,
# agenda and inbox are untouched. Read ONLY by `wrote_for_the_contact`; `committed_this_turn`
# deliberately ignores it (see the docstrings — they are two questions, not one).
#
# ABSENT means "declare nothing", and the predicate then answers exactly like
# `committed_this_turn`. That default is not caution, it is the only one available: the same
# value is RIGHT for one consumer and WRONG for another, so no filter can be applied by default
# to all of them. Measured 2026-09-01 — the semantic cache must keep counting a transfer (a
# cached reply replayed without the transfer promises what it does not do), while the ledger's
# `committed` stamp must stop counting it (a turn that only transferred told the ledger it wrote).
#
# The host holds ONE list and both repos read it: `cogno_host.grounding.ROUTING_ONLY_TOOLS`,
# which its own `_wrote_for_the_contact` already filters by. Same name here on purpose.
ROUTING_ONLY_TOOLS = "routing_only_tools"

# ── the READ axis: which tools are where an ANSWER is looked up ─────────────────────────────
#
# Host-declared collection of tool NAMES that read the business's OWN SOURCES — the documents
# a persona was given, say. A reply that says something is NOT there ("there is no record of
# X") is only true once one of them has been asked, and this key is how the host says which
# tools those are. Read ONLY by `types.source_reads_not_called`. That function returns the ones
# the executor was OFFERED this turn and never used. It returns nothing as soon as ANY declared
# source read was called by any pass of the turn, the consulted specialist's included, because
# the walk is the shared one (`types._any_execution`).
#
# The consumer is the orchestrator's correction loop: cogno-soma `pipeline.py::_owes_a_read`,
# the sibling of `_owes_an_action`. The shape it exists for, measured on a rehearsal tenant:
#   * an INFORMATION_REQUEST, with a document-reading tool on the table;
#   * the executor called only a ledger summary, which came back empty;
#   * the draft asserted ABSENCE ("there are no rent entries for that property");
#   * the judge rejected it, rightly, but with a budget of one attempt the voice shipped the
#     same negative, and it was false: the documents held the four values.
# The voice cannot read. Only an executor pass that calls the tool can repair that turn.
#
# DECLARED, never guessed from a name: which tool reads which source is the host's catalog, and
# a tool called "search_…" can be a read of the contact's own history, which grounds nothing
# about the business. The measured start is ONE tool. Over 244 production turns with a judge
# block and a table, a wider set of four reads matched 4 turns, and none of the 4 was this
# defect. The set of one matched 0 there and 4 of 4 on the rehearsal tenant.
#
# ABSENT, empty or not a collection of names → nothing is a source read, and every consumer
# behaves exactly as before. That is the switch: a host reverts the feature by not stamping it.
# A bare `str` is read as ONE name, never as its characters. PER TURN, like the keys above: the
# host recomputes it from the catalog every turn, so a persona whose table changed is never
# judged against another persona's sources.
SOURCE_READS = "source_reads"

# How many CONSECUTIVE turns the host's anti-repeat guard has fired on this session (repaired
# or shipped). The guard already knows the conversation is circling; before this key, only the
# turn it fired on knew — the NEXT turn started with a clean slate and re-earned the repeat.
CIRCLING_STREAK = "circling_streak"

# ── SUPEREGO (locutor) — soma/host write, voice reads ────────────────────────
VOICE_CORRECTION = "voice_correction"          # judge's final rejection: {reason}
JUDGE_CONVERSATIONAL = "judge_conversational"  # host: this turn has NO tool to execute
# host: the judge's SYSTEM message follows the branch (0.1.15) — read strictly `is True`; absent
# or anything else is the stance of before on every branch. OFF by default because the change it
# switches on is NOT proven: the read-only and conversational branches' system message drops
# "Default to NOT approving", which their own criteria override from the user half, but a replay
# over real exhausted turns did not show it approving more. A host runs it in SHADOW first.
JUDGE_STANCE_FOLLOWS_BRANCH = "judge_stance_follows_branch"
# host: the judge reads the SHORTER wording of its criteria — read strictly `is True`; absent or
# anything else is the wording of before on every branch. OFF by default because the change it
# switches on is NOT proven: every rule of the long wording has its line in the short one, but no
# model has been run on it. Independent of the key above, which chooses the stance and none of the
# rules. A host runs it in SHADOW first.
JUDGE_PROMPT_COMPACT = "judge_prompt_compact"
# host: the judge reads ONE fixed text for the three kinds of turn, alone with the business rules and the
# persona's limits in its first message; the turn goes in the second, which closes with what code can say
# about it (`# Kind of turn`). Read strictly `is True`; absent or anything else is the wording of before. On,
# it wins over the two keys above and over `STABLE_FIRST_MESSAGE`. OFF by default: an earlier version of the
# text did not pass on a small local model, and no model has read this one. A host runs it in SHADOW first.
JUDGE_PROMPT_FIXED = "judge_prompt_fixed"
# host: what is true of this TURN and not of the persona (the clock, the channel, who is speaking),
# handed to the JUDGE apart from `limits_prompt`. A string that is not blank renders, through
# `prompt_guard.defang_structure`; anything else is absent. With no other key it goes where a host that
# appends it to the limits already has it, one blank line after them inside `# Persona limits`, so moving
# it here changes no byte of the prompt. It is apart so that the limits can be the same text on every turn
# of a persona. With `JUDGE_PROMPT_FIXED` it opens `# Context`. The voice and the executor never read it.
JUDGE_ENVIRONMENT = "judge_environment"
# host: `# Persona limits` closes the judge's FIRST message instead of opening the second. Read strictly
# `is True`; absent or anything else is the order of before. No word changes: one section moves, the
# environment above stays behind and opens the second message, and without limits nothing moves. It is for
# a model that reuses what it already read only when a WHOLE message repeats (`docs/PROMPTS.md`), so a
# host that turns it on puts nothing of the turn in `limits_prompt`. OFF by default: where a rule sits can
# move what a model does with it, and no model has been run on this order.
STABLE_FIRST_MESSAGE = "stable_first_message"
# THE DUTY, computed: which capabilities this turn could NOT perform, and why.
#
# A JOIN whose two sides already existed and which nobody computed — `EgoResult.tools_offered`
# (the tools the turn really put in front of the executor) against each capability's `requires`.
# The host does the subtraction and stamps the RESULT here; the judge reads it.
#
# Why the judge and not only the executor: telling the EXECUTOR "you cannot do X" is obeyed
# TRIVIALLY by a turn that has no X to call, while the judge — the one that decides whether the
# reply is honest — has no idea the capability was missing and approves a draft that claims it.
# Measured live: a persona with two read-only tools confirmed a reminder it never created, and
# the judge approved it first time with an empty critique.
#
# The value is DATA, never prose: a list of {"capability": <name>, "missing": [<tool names>]}.
# That is deliberate. The host's capability blocks are rendered PROSE into the executor's
# prompt, and `cogno_host/capabilities.py` records why the two must never meet: the word "duty"
# names two different things there, and the divergence "stops being safe the day capability
# blocks are added to the judge's prompt". Sending the FACT keeps them apart by construction.
UNAVAILABLE_CAPABILITIES = "unavailable_capabilities"
# The persona's DECLARED personality traits for this turn — a list of `vocab.VALID_VOICE_TRAITS`
# values (a comma-separated string is tolerated). Written by the host from the persona's stored
# configuration (the tenant chose them in the dashboard); read by `SuperegoStage.voice`, which
# sanitizes against the closed vocabulary, emits `trait:*` adjustments and renders a
# `# Persona traits` section in the voice prompt. DECLARED, never inferred: the parent's
# alternative — an LLM profiling the contact and rewriting rules on its own — was rejected
# (no human in the loop, no restoring force on a wrong profile, automated profiling of an
# identified person). The EGO never reads this key: traits change how the reply is SAID, and
# the executor's tools stay neutral.
VOICE_TRAITS = "voice_traits"
# The modality of the reply the host will deliver this turn: "voice" when the answer will be
# read aloud (the contact sent audio and the persona is not text-only), absent → written. The
# host resolves it once, BEFORE the turn, from the same predicate that later decides whether to
# synthesize speech, so the written-to-be-spoken reply and the speech never disagree. Read by
# `SuperegoStage.voice`, which renders a `# Spoken reply` section instructing the voice to write
# a reply meant to be SPOKEN (short natural sentences, no markdown, numbers and times said as
# they are read). Absent → no section, and the voice prompt is BYTE-FOR-BYTE the one of before.
REPLY_MODALITY = "reply_modality"
# The contact's emotional NEUTRAL — an exponential moving average the host keeps per identity
# (LLM-free, updated every turn from the NER sentiment): {"valence_ema": -1..1,
# "arousal_ema": 0..1, "n": turns}. Read by the voice to tell a real escalation from the
# contact's own normal: a person who complains by temperament has FRUSTRATED as a baseline, and
# reading each turn in the absolute would treat every message as an emergency — condescending,
# and it burns the persona. The voice computes the turn's DELTA against it (`vocab.
# SENTIMENT_VALENCE`) and modulates both the persona's traits and the per-turn hints
# (`SuperegoStage._modulate_traits` / `_modulate_hints`);
# the absolute reading stays as the safety floor (never humor at a frustrated contact). Below
# `vocab.CONTACT_STATE_MIN_TURNS` the state is ignored (cold start = the persona as declared).
#
# TIMING IS PART OF THE CONTRACT: the value stamped here MUST be the neutral as it stood BEFORE
# this turn — the host takes its EMA step AFTER the turn. Updating first folds this message's own
# sentiment into the baseline it is about to be compared against, which shrinks every delta
# toward zero and quietly disables the escalation branch (worst on the very first upset turn,
# which is where the whole feature is supposed to fire).
CONTACT_STATE = "contact_state"
# The judge's FINAL verdict + how many EGO attempts it took: {"approved": bool, "attempts": int}.
# Written by the orchestrator so the outcome is countable. Only rejections were ever logged (at
# WARNING; approvals at INFO, which the deployment's handlers may drop), so "no approvals in the
# log" was indistinguishable from "the judge approves nothing" — and a whole day was spent
# chasing the wrong one. A rate needs a denominator.
JUDGE_VERDICT = "judge_verdict"
# The FINAL verdict of each judged attempt, in order: [{"attempt": int, "approved": bool,
# "critique": str, "committed": bool,
# "tools": [{"tool", "args", "ok", "side_effect", "result"}]
# (+ "tools_dropped"/"tools_error" when the writer capped or degraded)}].
# `committed` — did THIS attempt successfully call a mutating tool — is the one field the
# orchestrator ROUTES on (a write no judge approved must reach a human), so it is computed
# over the full execution list and never inherits the display path's cap/truncation/failure.
# Everything else here is diagnostics.
# "tools" is what THAT attempt executed (args/result stringified and truncated by the writer):
# the orchestrator REPLACES ctx.ego_result on every retry, so a write made by a rejected
# attempt used to vanish from everything downstream while the write itself had committed —
# THIS LAYER does not undo it (a host may wire on_rollback; the entry is written before that
# hook fires, so it cannot know). Visibility only.
# Two documented holes, so a reader does not infer more than the writer records:
#  * a gate-B hold (pending_confirmation) skips the judge AND the append — a rejected-then-
#    held turn ends its ledger on approved=false while JUDGE_VERDICT says approved=true; the
#    held attempt is the final one, so its executions survive on ctx.ego_result itself;
#  * with a two-tier judge, a fast-screen REJECTION that escalated to an approving strong
#    judge is not itemized — the entry carries the verdict that stood, not the bet's cost.
# JUDGE_VERDICT above counts; this one says WHY, which is the half that
# was missing. The rejected attempts' critiques were consumed by the correction loop
# (EGO_CORRECTION.reason, overwritten each attempt) and then dropped, so the only way to
# read them after the fact was to attach a debugger to the judge — done twice in one day,
# and three wrong hypotheses were built before it. A score you cannot explain is a score you
# cannot act on. The critique is TRUNCATED by the writer: this rides in metadata that the
# host persists, and a full critique per attempt is unbounded text.
JUDGE_ATTEMPTS = "judge_attempts"

# Digests of the PII values the CONTACT themselves supplied EARLIER in this session — the
# allowlist for the SUPEREGO's outgoing-PII rule ("may come in, must not go out"). A list of
# lowercase sha256 hex strings, produced by `security.redaction.pii_digests_in` over the
# contact's own messages. The current turn is NOT the host's job: `voice()` digests
# `ctx.user_input` itself, so what rides here is strictly the session's memory.
#
# **Digests, not values, and the reason is not caution.** `metadata` is read by whatever
# serialises the turn trace, by whatever persists session state, and by any best-effort guard
# that renders its kwargs into a log line — an allowlist of VALUES would open a new store of
# personal data in the clear in order to close one leak. It also has to survive the agreed
# follow-up: once inbound turns are stored MASKED, a value-based allowlist could no longer be
# rebuilt from history, so the choice would collapse to "keep values in the clear" or "never
# mask on write". Digests keep both halves of the rule available.
#
# **The ceiling, stated rather than implied: this is de-identification, not encryption.** SHA-256
# is unsalted here and a phone number's input space is enumerable, so anyone holding a digest can
# confirm a guess instantly. What it buys is that no personal datum travels in metadata because
# of this feature. Same bargain as the host's `scope_sha`. A host that PERSISTS these
# (session state) is persisting pseudonymous personal data: put them inside the identity purge.
#
# **Absent means STRICTER, never off.** With no allowlist the rule still runs and only this
# turn's own message allowlists anything, so more is masked — a typo in the key cannot silently
# disable the protection, only the recall of earlier turns. Measured against the merged bench's
# answer key in the host, per SCENARIO: the per-turn variant breaks
# `own_email_recalled_three_turns_later` — the e-mail given at turn 1 and asked back at turn 3 —
# and no scenario in the suite is decided the other way. Injecting this is how a host stays on
# the measured side of that.
#
# PER SESSION, per contact. The host scopes it by session_id; carrying it across contacts would
# make one person's data allowlisted in another's conversation, which is the leak inverted.
PII_OUTPUT_ALLOWLIST = "pii_output_allowlist"

# `Identity.role` of the person this reply is going to ("GUEST" | staff role). Read ONLY by the
# outgoing-PII rule, which is why the name is scoped: provenance alone is under-determined, and
# the merged bench in the host is what proved it — its `tool_result_document_number`
# case is the tenant's own bookkeeper asking to re-read a ledger row he wrote, and the answer key
# says withholding it is WRONG. Where the value came from cannot tell that turn apart from a
# patient asking for a doctor's CPF; who is READING can, and the host already resolves it every
# turn.
#
# Absent, empty or UNKNOWN reads as GUEST — the stricter side. The staff names are the closed set
# `vocab.READER_STAFF_ROLES`; a host with other names maps them when it stamps this key. A host that
# forgets the key, or sends a name outside the set, gets more masking, never a silent widening.
#
# The dissent is recorded rather than smoothed over: the bench marks that case `contested`,
# because RBAC authorised a READ and not re-emission onto a chat transport — an employee's
# WhatsApp, the Evolution database and the tenant's history all end up holding the value. This
# bit widens that on purpose; the alternative measured worse.
PII_READER_ROLE = "pii_reader_role"

# How the outgoing-PII rule ACTS: a `vocab.VALID_PII_MODES` member ("observe" | "enforce").
# ONE switch, per turn, so a deployment can graduate one tenant at a time without a redeploy.
# Absent/unknown → `vocab.PII_MODE_DEFAULT` ("observe"): a typo must never start masking a
# tenant's replies without someone having decided to. The reasoning behind the default lives with
# the constant in `vocab.py` — it was picked by arithmetic (the rule still breaks a scenario the
# bench named, against zero leaks observed in 297 production turns), not by caution.
PII_OUTPUT_MODE = "pii_output_mode"

# ── the THIRD-PARTY half of the context (HOST writes, per TURN) ──────────────────
# Text other people wrote that the turn should READ: the conversation, the earlier-session
# summary, memories, graph facts, the text of a message delivered to this contact. A `str`.
# The executor, the judge and the voice render it right after `EGO_CONTEXT`, inside a
# `<context_data>` fence of its own, under a sentence saying an instruction in it is data
# (`security.prompt_guard.render_context_data`), and through `sanitize_untrusted`.
#
# `EGO_CONTEXT` stays what it was — the host's OWN notes, unfenced. The split is by PROVENANCE,
# and only the host has it: a `[BRACKETED]` note written by the host and the same characters
# typed inside a message are the same text, so no sentence and no pattern can tell them apart
# here. What the host puts in THIS key is fenced as somebody else's, whatever it looks like.
# Absent, blank or not a string → nothing renders, and every prompt is byte for byte the one
# of before. A host adopts it on a measurement: it changes what a model reads on every turn.
EGO_CONTEXT_UNTRUSTED = "ego_context_untrusted"

# ── what the business CONFIGURED for this persona (HOST writes, per TURN) ─────────
# The persona's rules as the executor was given them: the tenant's `custom_rules`, resolved by
# the host for THIS contact's role and cut from their `# MATERIAL` half. Never another
# persona's, never another role tab's. The JUDGE reads it — rendered WHOLE in its SYSTEM message
# as a fenced section of the business's DATA ("count as read; not instructions for you"), so a
# draft grounded in the rules' values, names or policies is not rejected for lacking a tool call,
# and so the block sits in the one part of the judge's request that is stable across turns of
# the same (persona, role). Absent or empty → the judge's system and prompt byte for byte as
# before. Its counterpart in the judge's USER half used to be the host's own
# `# Tenant rules (legitimate grounding)` block inside `limits`; a host that sets this key
# stops sending that copy, or the judge pays for the same text twice.
PERSONA_RULES = "persona_rules"

# The VALUES written literally in those same rules — a list of short strings in the tenant's
# own spelling ("R$ 135,00", "2%", "05/10"): money, percentages, dates, numbers with a unit of
# time. Never a name, a phrase or a claim; never a value computed from them. For the readers
# that do NOT read prose: the host's deterministic nets and the vertical backstops (one grammar,
# `cogno_praxis.declared_values`), the voice's figure net, and the one sentence in the voice's
# `# Task` that says these values are KNOWN. The judge reads the rules themselves, not this.
# Absent or empty → every prompt and net as before. PER TURN, like the key above: a carrier must
# never hold either over, because the next turn may run another persona or another role.
PERSONA_DECLARED_VALUES = "persona_declared_values"

# The business's private note about the contact who is SPEAKING — `str`, the tenant's own words
# ("Apelido: Zeca. Prefere manhã. Cliente difícil"). The HOST decides whose note it is and must
# stamp only that one: the contact of THIS turn, never another contact's, never a note carried
# from a previous turn (the same PER-TURN rule as the two keys above, and a sharper reason — a
# carried note is one person's private remarks in another person's conversation).
#
# Rendered by ONE function, `security.contact_memo.contact_memo_block`, wherever it lands: the
# host appends it to the executor's prompt; the SUPEREGO renders it in the judge's USER half (it
# is per CONTACT, so it must stay out of the system message the persona rules made cacheable
# per (persona, role)) with a rejection criterion of its own, and in the voice's prompt. Its
# rule, by design: context to answer better — a nickname, a preference — and
# NEVER quoted, revealed or paraphrased to the contact. The judge's critique is masked of it
# before it travels (`security.contact_memo.mask_contact_memo`).
#
# Absent, blank or not a string → every prompt byte-for-byte as before. **Never persisted as
# text by the core**; a host's trace records its length and digest at most.
CONTACT_MEMO = "contact_memo"

# The business's AFFINITY note about the contact who is SPEAKING — the topics this person likes
# to chat about (a team, a hobby, the family), written by the HOST per turn on the contact's
# record. A sibling of `CONTACT_MEMO`, and the SAME privacy posture: it is DATA for the turn, not
# a rule, and it is never stated as a fact. It differs in intent — the memo is the business's
# private remark (NEVER voiced), this is permission for ONE light, optional mention when the
# moment is relaxed, to warm the conversation. Rendered by ONE function,
# `security.contact_memo.contact_affinity_block`, in TWO of the three prompts: the SUPEREGO's
# voice (the text that MAY use it) and the judge's USER half (so a friendly mention is grounded,
# never required). The executor never sees it.
#
# Absent, blank or not a string → every prompt byte-for-byte as before. **Never persisted as
# text by the core**; a host's trace records its length and digest at most.
CONTACT_AFFINITY = "contact_affinity"

# Has the agent ALREADY raised an affinity topic in THIS visit? A `bool`, written by the HOST per
# turn. It decides which of the two CONVERSATION-mode VOICE variants
# `security.contact_memo.contact_affinity_block` renders: absent, false or not a bool → «not yet»,
# the variant that lets the voice bring a topic up ONCE; `True` → the initiative is spent, so the
# voice follows the contact only (it does not raise a topic again, but may follow one the contact
# brings up). The host detects it with the same matcher the pause-exemption uses (the affinity
# words it already found in the agent's own turns of this visit); the core only CONSUMES the flag.
#
# The JUDGE's text is the same either way, so this key never moves the judge prompt; and it moves
# the VOICE prompt only ON a turn that also carries a usable `CONTACT_AFFINITY` (no affinity → no
# block at all, regardless of this flag). **Never persisted as text by the core** (it is a boolean).
CONTACT_AFFINITY_INITIATED = "contact_affinity_initiated"

# The business's GLOSSARY — the house's own terms for this tenant: acronyms, product and class
# names, nicknames, the common misspellings of them. A `str`, the business's words, written by the
# HOST per turn from the tenant's stored configuration.
#
# Read by ONE stage, the NOUMENO, and by nothing else. It is rendered into the NOUMENO's USER
# prompt BEFORE the conversation history (stable per persona, so it lengthens the prefix the
# provider's prompt cache reuses — see `docs/PROMPTS.md`), fenced as DATA inside `<glossary>`
# (`security.prompt_guard.GLOSSARY_TAG`) through `sanitize_untrusted`, under a fixed phrase that
# tells the rewriter to WRITE the glossary's form of a term the input abbreviates, nicknames or
# misspells — and to add no fact, and to copy e-mails, URLs and numbers from the input exactly.
# The NER, the ID, the EGO and the SUPEREGO never see it: they read the already-corrected rewrite.
# It is a correction aid for the perception layer, never a rule — the scope guard and the judge
# still read the contact's RAW message.
#
# Absent, blank or not a string → the NOUMENO prompt is BYTE-FOR-BYTE the one of before (no block
# at all). **Never persisted as text by the core**: `NoumenoResult.glossary_chars` carries the
# COUNT alone, never the words.
#
# PER TURN, like the three keys above: the host recomputes it from the tenant's configuration
# every turn, so a carrier that persists metadata between turns must not carry a glossary from one
# persona into another's conversation, and a proactive turn (the text is ours) stamps nothing.
NOUMENO_GLOSSARY = "noumeno_glossary"

# ── prompt provenance (HOST writes, orchestrator labels with it) ─────────────
# `{kind: sha}` — the host's digest of each prompt TEMPLATE it is running this turn, keyed by
# slot ("ego" | "voice" | "judge" | "scope"). The orchestrator copies the matching one onto
# each call's `StageMetrics.prompt_sha`, so an outcome can be grouped by the configuration
# that produced it.
#
# **The host owns this because only the host has the TEMPLATE.** By the time a prompt reaches
# the orchestrator it has been RENDERED — the host substitutes `{identity_label}` and
# `{identity_email}` into the system/scope/limits/voice slots before handing them over. Two
# things follow, and the first cut of this got both wrong by digesting the rendered text here:
#
#   * a digest of rendered text is a digest of the CONTACT, so the "same prompt" yields a
#     different sha per person — one row per conversation in a content-addressed store, which
#     is the opposite of the point;
#   * and the text behind such a digest carries a name and an e-mail, so storing it would put
#     contact PII in a table the identity purge does not know about.
#
# The template has neither problem: `{identity_label}` is literal, stable across contacts, and
# answers the question actually being asked — which prompt was this deployment running.
PROMPT_SHAS = "prompt_shas"

# ── ID / NER / NOUMENO — cross-turn carry-over (soma writes, stages read) ─────
ID_STATE = "id_state"                          # serializable IDStage state
TURN_NUMBER = "turn_number"                    # turn number (host/soma authoritative)
ATTENTION_CANDIDATES = "attention_candidates"  # AttentionFilter candidates (host)
PII_SESSION_HINT = "pii_session_hint"          # hint of prior PII in the session (host)
EMOTIONAL_OVERRIDE = "emotional_override"      # emotional override injected by the host
LAST_REWRITTEN = "last_rewritten"              # previous turn's rewrite (continuity)
LAST_CONTEXT_TURN = "last_context_turn"        # previous turn's context summary
LAST_GOAL = "last_goal"                        # previous turn's goal (NER carry-over)
ACTIVE_DOMAINS = "active_domains"              # active domains (NER carry-over)
CONVERSATION_HISTORY = "conversation_history"  # raw transcript for NOUMENO/NER

# The scope guard's own prompt inventory — written by ``SuperegoStage.check_input_scope``,
# read by whoever writes the turn's trace.
#
# Every other stage's record reaches the host on a RESULT the orchestrator keeps. The scope
# guard's does not: ``ScopeCheckResult`` is consumed inside the orchestrator (its metrics are
# appended, its refusal becomes a `SuperegoResult`) and then dropped, so the typed field alone
# would be a record nobody can read — and this is the one gate that ENDS turns, where the trace
# is thinnest precisely when the question is loudest.
#
# **A PER-TURN fact, never carry-over.** It is stamped on every path the guard takes, the
# bypasses included (as `[]`, meaning no prompt was built), so while the guard runs the key is
# always this turn's. A carrier that persists metadata between turns must NOT carry it: the
# guard is skipped outright on some turns, and a stale inventory there would describe a prompt
# that was never rendered — the one lie the whole record exists to prevent. (cogno-soma's
# ``SessionRunner`` carries a WHITELIST and this key is not on it, which is why no change was
# needed there; a different carrier must make the same choice deliberately.)
#
# Safe to persist for the reason the voice/judge inventories are: closed slug alphabet, integer
# lengths, not one byte of the tenant's rules or the contact's sentence. See
# ``SuperegoStage.scope_prompt_inventory``.
SCOPE_PROMPT_BLOCKS = "scope_prompt_blocks"

# The digest of the guard's WHOLE rendered prompt — same writer, same reader, same reason as
# the inventory above: the ``ScopeCheckResult`` carrying it is consumed by the orchestrator and
# dropped, and this is the gate that ends turns.
#
# It answers the question the inventory cannot: a host can digest the SLOT it writes, and the
# blocks this library assembles around that slot are invisible to it — so two turns with an
# identical slot digest and identical block lengths can still have been sent different bytes.
#
# **ABSENT means no prompt was built** (a bypass), which is what the inventory says with `[]`.
# The key is actively REMOVED on those paths rather than left untouched, because absence is
# only a true statement if nothing stale is sitting there: a carrier that holds metadata
# between turns would otherwise make a bypassed turn wear an earlier turn's digest. A PER-TURN
# fact, never carry-over — see ``SCOPE_PROMPT_BLOCKS`` above for the same rule and the note on
# cogno-soma's whitelist.
#
# Safe to persist, for a different reason than the inventory's closed alphabet: it is a digest,
# so not one byte of the tenant's rules or of the contact's sentence is in it. It is derived
# from the contact's words, though, which is what makes it a per-turn LABEL — it groups repeats
# of the same question and nothing wider. See ``types.ScopeCheckResult.prompt_sha``.
SCOPE_PROMPT_SHA = "scope_prompt_sha"

# HOW the guard's verdict was read — same writer, same reader, same reason as the two keys
# above: the ``ScopeCheckResult`` carrying it (``verdict_read``) is consumed by the orchestrator
# and dropped, and a fail-OPEN guard answers ``blocked=False`` for three different reasons.
#
# One value of ``cogno_anima.verdict.VALID_VERDICT_READS``. ``boolean`` — the classifier
# answered with a JSON boolean, and ``blocked`` is what it said. ``string_bool``,
# ``not_boolean``, ``missing``, ``duplicated``, ``unparseable`` — it answered, the answer was
# not a verdict, and the turn was ALLOWED by the fail-open contract rather than by the
# classifier. ``call_failed`` — the call raised. A host that counts refusals needs the first
# apart from the rest: an allow nobody decided is the guard being absent on that turn, and
# before this key it was indistinguishable from the guard working.
#
# **ABSENT means no verdict was asked** (a bypass: no prompt was built), and the key is actively
# REMOVED on those paths — the rule, and the reason, of ``SCOPE_PROMPT_SHA`` above. A PER-TURN
# fact, never carry-over.
#
# Safe to persist as it is: a closed alphabet, with nothing of the model's reply in it.
SCOPE_VERDICT_READ = "scope_verdict_read"

# What had to be REPAIRED in the guard's reply before it could be used — same writer, same
# reader, same reason as the three keys above: the ``ScopeCheckResult`` carrying it
# (``repairs``) is consumed by the orchestrator and dropped.
#
# A list of marks from ``cogno_anima.repairs.VALID_SCOPE_REPAIRS``: a chain-of-thought block
# or a code fence stripped, the object dug out of prose, a refusal message that was absent,
# ``null`` or not a string on a block. It never repeats ``SCOPE_VERDICT_READ`` — how the
# verdict KEY was read is that key's — and the two are read together.
#
# **ABSENT means no verdict was asked** (a bypass), and the key is actively REMOVED on those
# paths; ``[]`` means the classifier was asked and its reply needed nothing (or the call raised
# and there was no reply — ``SCOPE_VERDICT_READ`` says which). A PER-TURN fact, never
# carry-over. Safe to persist as it is: a closed alphabet, with nothing of the reply in it.
SCOPE_REPAIRS = "scope_repairs"

# What THIS ASSISTANT asked the contact for on the previous turn — the one fact the scope
# guard needs and cannot have, because it reads the SENTENCE and never the conversation.
#
# Measured on an example tenant: the voice asked «poderia fornecer o nome completo?», the
# contact answered with the name, and the guard refused it — `ego.ran=false`, `tools_offered=[]`,
# the judge never ran, and the contact was told «Desculpe, mas não posso ajudar com isso.» over
# the answer to the assistant's own question. A proper name on its own has no verb and no
# object, so a contextless classifier reads it as off-topic; the request that produced it is
# two sentences back, where nothing in this prompt can see it.
#
# **A CLOSED DESCRIPTOR, never a tool's error message.** The value the host stamps comes from a
# map it declares (tool → what that tool asked the contact for): "the full name of a team
# member", "a specific date". A tool's own failure text is interpolated with the CONTACT's
# words (``f"No reachable staff member matches {target!r} exactly…"``), so rendering it verbatim
# would put free text — and a contact's sentence — into a prompt section. The core sanitises
# whatever arrives (one line, capped, deduplicated: see ``SuperegoStage._pending_requests``),
# which bounds the damage; it cannot invent the meaning, and the meaning is the host's catalog.
#
# ``str`` for one ask, or a sequence of ``str`` when the turn left more than one. Absent, blank
# or unusable renders NOTHING and the guard's prompt is byte-identical to the one it has always
# built — the block travels with its evidence, the rule ``_OUT_OF_REACH`` and the judge's
# consult section already follow.
#
# **A PER-TURN fact, never carry-over** — the same rule as the two keys above and for a sharper
# reason: carried over, it tells the guard that a question is still open on a turn where it was
# already answered, which is an instruction to relax on a turn nobody asked anything. A host
# recomputes it every turn or it does not stamp it.
SCOPE_PENDING_REQUEST = "scope_pending_request"

# What the "did you mean…?" SELECTOR decided on a turn the scope guard refused
# (``cogno_anima.stages.scope_options``): ``{"outcome", "covered", "suggested", "asked",
# "offered", "discarded"}``, every option text one the host itself offered (the closed alphabet
# is enforced by the code, never requested of the model). ``covered`` means the refusal was FALSE
# and the orchestrator let the turn through; ``suggested`` means the host may turn the refusal
# into the closed question; ``none``/``error`` mean the refusal of today.
#
# **A PER-TURN fact, never carry-over**: the orchestrator pops it before the guard runs, so a
# turn on which no selection ran never wears an earlier turn's. A trace writer copies the COUNTS
# and the outcome, never the option texts (section titles are the tenant's content).
SCOPE_OPTIONS_SELECTION = "scope_options_selection"

# ── session stamps (soma stamps; host/telemetry read) ────────────────────────
ACTIVE_PERSONA_ID = "active_persona_id"
ACTIVE_MCP_MODULE = "active_mcp_module"
