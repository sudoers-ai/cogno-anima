from __future__ import annotations

from typing import Callable, Optional, Any
from pydantic import BaseModel, Field

from cogno_anima.vocab import PRESERVED_NOT_IN_INPUT


class StageMetrics(BaseModel):
    """Telemetry captured during execution of one LLM call or stage.

    ``seq``/``attempt``/``prompt_sha`` make ONE CALL the addressable unit. They are stamped by
    the orchestrator (the only layer that sequences the stages) and default to inert, so a
    stage that constructs its own metrics — every stage in this package does — needs no change
    and an orchestrator that stamps nothing behaves exactly as before.

    Why they belong here: ``PipelineContext.stage_metrics`` is composed as "the populated
    canonical slots, then ``retry_metrics``", and each canonical slot holds the value that
    SURVIVED. So the list is NOT call order, and reading it as one attributes a retried turn
    backwards — on a turn the judge rejected once, the ``ego`` among the canonical slots is
    attempt 2 and the ``ego`` further down is attempt 1. Measured on a real run: two ``ego``
    entries at 3874 and 3747 prompt tokens, and reading top-to-bottom blames the wrong call
    for the write. ``seq`` is the fix at the root — sort by it and the sequence is true.
    """
    stage: str
    elapsed_ms: float
    tokens_in: int             # prompt tokens consumed by the LLM generate call
    tokens_out: int            # completion tokens produced by the LLM generate call
    # ── per-call identity (orchestrator-stamped; 0/"" = not stamped) ──────────────────
    seq: int = 0               # 1-based call order within the turn; 0 = unstamped
    attempt: int = 0           # correction-loop attempt this call belongs to; 0 = n/a
    prompt_sha: str = ""       # digest of the HOST-PARAMETRISED text handed to this call —
    #   the persona's execution/voice/limits/scope prompt plus the injected context, i.e. what
    #   a deployment can change without changing code. NOT the fully rendered prompt (the
    #   stage composes that internally from these inputs plus the ctx). That is enough to be
    #   the LABEL an outcome is grouped by; the byte-exact rendered prompt is a refinement to
    #   make only if two calls sharing a sha are ever seen to behave materially differently.
    # Embedding telemetry for stages that call an Embedder (e.g. NOUMENO's
    # subject-continuity + drift similarity). Kept separate from the generate
    # tokens so LLM vs embedding cost stay distinguishable, but folded into
    # `tokens_total` so the stage's true token cost is a single number.
    embedding_tokens: int = 0  # tokens consumed by embedding calls (0 if cached/unreported)
    embedding_calls: int = 0   # number of embed() operations performed
    # The SUBSET of ``tokens_in`` the provider served from its OWN prompt cache — not an extra
    # amount, and deliberately NOT added to ``tokens_total``: it is already inside ``tokens_in``,
    # and adding it would double-count the same tokens in every allowance and every dashboard.
    #
    # It exists because it is worth MONEY and nothing carried it. Measured live 2026-09-03: a
    # second call with the same prefix reported 2432 cached of 2625 prompt tokens (92.6%), and
    # that is the ordinary shape of a turn here — the EGO's correction retries re-send the same
    # system prompt seconds apart, and repeats are 40.2% of the month's tokens. The provider
    # bills those at a much lower per-token rate; a meter that cannot see them prices every
    # retry as a fresh prompt and reports a cost we did not pay.
    #
    # 0 means "unknown or none", which downstream is the FULL input rate — today's behaviour.
    # Only a backend that reports it (see ``cogno_synapse.cached_tokens_of``) makes it non-zero.
    cached_tokens: int = 0
    # ── WHO answered this call (provider-reported; never a count) ────────────────────
    # ``system_fingerprint`` is the provider's identifier for the backend configuration that
    # served the call; ``served_model`` is the model id it ECHOED BACK — for OpenAI the dated
    # snapshot (``gpt-4o-mini-2024-07-18``) that the alias in ``model`` resolved to. Read
    # through ``cogno_synapse.system_fingerprint_of`` / ``served_model_of`` IMMEDIATELY after
    # the await that produced the call. Neither is summable and neither touches
    # ``tokens_total``: they are strings, and the only operation ever performed on them is a
    # COMPARISON between two calls.
    #
    # Why they exist. At ``temperature=0`` a hosted provider only REQUESTS greedy decoding, and
    # the snapshot behind a model alias can move without the name changing. Measured on a
    # downstream host: the same scope-guard input classified ALLOW 4/4 and, forty-five minutes
    # later, BLOCK 7/7 — stable inside each period, across process restarts of the same build,
    # with the host-written prompt slot proven byte-identical by digest and this library at one
    # revision throughout. "Was it the same backend that answered?" was unanswerable from the
    # persisted trace; with these two recorded per call it is a string comparison.
    #
    # ``None`` = the provider did not say / no call ran / the stage did not run. It is never
    # ``""`` and never a stand-in constant, because two blanks comparing EQUAL would assert
    # that two calls were served by the same configuration when neither said anything at all
    # (``cogno_synapse`` normalises a blank echo to ``None`` for that reason).
    #
    # **SEVERAL CALLS, ONE ROW → LAST CALL WINS**, and a single ``Optional[str]`` rather than a
    # list. The call the measured defect lives in — the scope guard — makes exactly ONE LLM
    # call, so its row is unambiguous; the correction loop already gives one row per attempt;
    # and a list (or a joined string) would inflate every row in the trace and hand every
    # reader a parsing problem in exchange for a distinction the multi-call stages can already
    # make by attempt. Last-call-wins includes the honest case: **if the last call reported
    # nothing the row says ``None``**, never the stale value of an earlier call — a stale
    # fingerprint is a false statement about who answered, which is the one failure a field
    # that exists only to be compared must not have.
    system_fingerprint: Optional[str] = None
    served_model: Optional[str] = None
    tokens_total: int = 0
    model: str

    def model_post_init(self, __context: Any) -> None:
        self.tokens_total = self.tokens_in + self.tokens_out + self.embedding_tokens


class NoumenoResult(BaseModel):
    """Result of the NOUMENO layer — perception and normalization of the input."""

    # ── Texts ─────────────────────────────────────────────
    original: str               # Raw user text, untouched
    rewritten: str              # Text rewritten into English
    context_turn: str           # Short context summary ("" if 1st turn or subject changed)

    # ── Language ──────────────────────────────────────────
    language: str               # Language detected in the original (BCP-47: "pt", "en")
    canonical_language: str = "en" # Default internal language (always "en")

    # ── Drift (rewrite distortion) ────────────────────────
    # `None` = NOT MEASURABLE this turn (the embedder was unreachable), which is a
    # THIRD state, distinct from 0.0 ("measured: nothing drifted") and from 1.0
    # ("measured: everything drifted"). Both of those defaults are wrong in opposite
    # directions — 0.0 waves through a turn nobody verified, 1.0 forces the DRIFT tag
    # and can trip a `self_correct` over a turn that was fine — so the absence of a
    # measurement is recorded as an absence. `drift_tag` then reads `UNKNOWN`
    # (`vocab.DRIFT_TAG_UNKNOWN`) and `degradations` says why.
    drift_score: Optional[float]  # 1.0 - cosine(embed(original), embed(rewritten)) → [0,1] | None
    drift_tag: str              # PASS_THROUGH | REWRITTEN | COMPRESSED | EXPANDED | DRIFT | UNKNOWN
    changed: bool               # True if the LLM made active structural/semantic changes
    confidence: float           # LLM confidence in preserving the intent [0.0, 1.0]

    # ── Subject continuity ────────────────────────────────
    # `change_subject` stays a bool because every consumer branches on it; when the
    # similarity could not be taken it degrades to False — "assume continuity" — which
    # is both the first-turn behaviour and the conservative side (dropping context on
    # an unmeasured turn loses the thread; keeping it costs at most a stale hint, and
    # the transcript is injected unconditionally anyway). `subject_similarity` is the
    # measurement, so it says None rather than claiming a 1.0 nobody computed.
    change_subject: bool        # True if the subject changed vs. history
    subject_similarity: Optional[float]  # cosine(input, last_rewritten) → [0,1] | None
    context_used: bool          # True if history was used (= bool(context_turn))

    # ── Preservation ──────────────────────────────────────
    preserved_terms: list[str]  # Terms preserved intact (names, URLs, emails...)
    rewrite_warnings: list[str] # Rewrite warnings (ambiguity, potential loss...)

    # ── Degradation ───────────────────────────────────────
    # What this stage could NOT do this turn, from the closed
    # `vocab.VALID_NOUMENO_DEGRADATIONS` alphabet (today: `embed:unavailable`).
    # Deliberately NOT folded into `rewrite_warnings`: those are the rewriter's own
    # doubts about the rewrite, and the ID reads them as `clarification_suggested`
    # — an embedder outage is not a reason to ask the contact to rephrase, and
    # widening a shared predicate to carry a second meaning always has a victim.
    degradations: list[str] = Field(default_factory=list)
    # How many preserved E-MAIL/URL terms the contact never typed were dropped from
    # `preserved_terms` this turn (`vocab.PRESERVED_NOT_IN_INPUT` says that some were; this
    # says how many). A COUNT and never the values: an address is PII, and a net nobody
    # counts becomes the mechanism. See `cogno_anima.preserved`.
    preserved_dropped: int = 0

    # How many characters of business GLOSSARY the host stamped on this turn
    # (`mk.NOUMENO_GLOSSARY`), after stripping. A COUNT and never the words: the glossary is the
    # tenant's own data and this field rides in a result a host may persist, so it records only
    # whether the turn carried a glossary and how big — the text stays in the prompt alone. `0`
    # when the host stamped none, which is also when the NOUMENO prompt is byte-for-byte the one
    # before the feature. See `cogno_anima.stages.noumeno.glossary_block`.
    glossary_chars: int = 0

    # ── Repairs ───────────────────────────────────────────
    # What this stage had to REPAIR in the model's JSON reply this turn, from the closed
    # `cogno_anima.repairs.VALID_NOUMENO_REPAIRS` (a key left out, a `null`, a boolean spelled
    # as a string, a fence stripped, an object dug out of prose, a truncation retry). `[]` means
    # the reply was read as it came. Marks only — never a byte of what the model wrote.
    #
    # Deliberately NOT folded into `degradations`: those say what the stage could NOT do, they
    # seed `DriftMetrics.noumeno_degradations`, and `[]` there is read as "nothing degraded". A
    # reply that needed a default filled in degraded nothing, and widening that list would move
    # a field every existing reader already gives a meaning to.
    repairs: list[str] = Field(default_factory=list)

    # ── Telemetry ─────────────────────────────────────────
    metrics: StageMetrics


class IntentResult(BaseModel):
    """Structured result of the semantic and intent analysis (NER Stage)."""

    # ── Semantic classification ───────────────────────────
    intent_class: str           # INFORMATION_REQUEST | ACTION_REQUEST | CLARIFICATION | CREATIVE_TASK | SOCIAL | UNKNOWN
    sentiment: str              # POSITIVE | NEGATIVE | NEUTRAL | CURIOUS | FRUSTRATED | URGENT | PLAYFUL
    confidence: Optional[float] # Confidence in the mapping [0.0, 1.0] | None (the prompt does not ask for it)
    temporal_class: str         # RECENT | HISTORICAL | TIMELESS | MIXED
    triad_signal: str           # ID | EGO | SUPEREGO | BALANCED

    # ── Named entities ────────────────────────────────────
    entities_people: list[str] = Field(default_factory=list)
    entities_objects: list[str] = Field(default_factory=list)
    entities_concepts: list[str] = Field(default_factory=list)

    # ── Geolocation ───────────────────────────────────────
    location: Optional[str] = None

    # ── Cognitive tags ────────────────────────────────────
    mandatory_tags: list[str] = Field(default_factory=list) # NER.SYSTEM, NER.MATH...
    aristotelian: dict[str, str] = Field(default_factory=dict)
    domains: list[str] = Field(default_factory=list)

    # ── Causal chain and goals ────────────────────────────
    goal: Optional[str] = None
    causal_chain: list[str] = Field(default_factory=list)

    # ── Language and speech ───────────────────────────────
    parole: Optional[str] = None
    langue: Optional[str] = None

    # ── Pragmatic constraints ─────────────────────────────
    negation: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    modality: Optional[str] = None
    speech_act: Optional[str] = None
    verbs: list[str] = Field(default_factory=list)

    # ── Lexical complexity ────────────────────────────────
    context_dependent: bool = False
    is_composite: bool = False
    is_sequential: bool = False

    # ── Personally identifiable information (PII) ─────────
    pii: list[str] = Field(default_factory=list)
    pii_risk: str = "NONE"


    # ── Repairs ───────────────────────────────────────────
    # What this stage had to REPAIR in the model's JSON reply, from the closed
    # `cogno_anima.repairs.VALID_NER_REPAIRS`: `default:<field>` (the key was absent),
    # `null_field:<field>`, `coerced:<field>` (a value outside the vocabulary or of another
    # type), `string_bool:<field>`, `cut:<field>`, `fallback:<field>` (the two heuristics that
    # fill `intent_class` and `domains` from the mandatory tags), and the three marks about the
    # reply as a whole. `[]` means every field was kept as the model wrote it. Marks only —
    # the field NAME is in a mark, the value never is.
    repairs: list[str] = Field(default_factory=list)

    # ── Telemetry ─────────────────────────────────────────
    metrics: StageMetrics
    raw_response: Optional[str] = None

    def aristo_tag(self, cat: str) -> str:
        """Return the Aristotelian tag."""
        val = self.aristotelian.get(cat, "")
        return val.split(" | ")[0].strip() if " | " in val else val.strip()

    def aristo_desc(self, cat: str) -> str:
        """Return the Aristotelian description."""
        val = self.aristotelian.get(cat, "")
        return val.split(" | ")[1].strip() if " | " in val else ""

    def aristo_parsed(self) -> dict[str, tuple[str, str]]:
        """Return the dict of categories mapped to (tag, description)."""
        result: dict[str, tuple[str, str]] = {}
        for cat, val in self.aristotelian.items():
            if " | " in val:
                tag, desc = val.split(" | ", 1)
                result[cat] = (tag.strip(), desc.strip())
            else:
                result[cat] = (val.strip(), "")
        return result


class DriftMetrics(BaseModel):
    """Semantic/epistemological drift metrics of the pipeline."""
    # Stage 1: Epistemological drift (NOUMENO → NER)
    word_count_original: int
    word_count_noumeno: int
    compression_ratio: float
    aristotelian_coverage: int
    # Stage 1 (NOUMENO). `None` here means the SAME thing it means for stages 2-5
    # below — not computed — and `compute_cumulative` already excluded `None`
    # components generically; this component was simply the one that could never be
    # one. It happens when the embedder is unreachable: see `NoumenoResult.drift_score`.
    drift_score: Optional[float]
    # What the NOUMENO could NOT do this turn (`NoumenoResult.degradations`, seeded by
    # `DriftCalculator.compute`), so `to_tags()` can say it: a reader of tags alone must
    # be able to see that a preserved address was dropped, the way it can see that the
    # drift was never measured.
    noumeno_degradations: list[str] = Field(default_factory=list)

    # Stages 2–5 drift. None = "stage not computed yet" (distinct from 0.0 =
    # "computed, no drift"). compute_cumulative renormalizes over the stages
    # actually populated, so cumulative is on a full [0,1] scale at any point in
    # the pipeline build-out — not deflated by the stages that don't exist yet.
    ontological_drift: Optional[float] = None   # Stage 2 (NER)
    situational_drift: Optional[float] = None    # Stage 3 (ID)
    execution_drift: Optional[float] = None      # Stage 4 (EGO)
    synthesis_drift: Optional[float] = None       # Stage 5 (SUPEREGO)

    # Cumulative
    cumulative_drift: float = 0.0
    drift_action: str = "none"  # none | warn | ask_user | self_correct

    def to_tags(self) -> list[str]:
        """Generate diagnostic tags based on drift."""
        tags: list[str] = []

        if self.drift_score is None:
            # Says the measurement is MISSING. A reader that only sees tags must not
            # infer "no NOUMENO.DRIFT tag" == "verified, no drift".
            tags.append("NOUMENO.DRIFT_UNKNOWN")
        elif self.drift_score >= 0.4:
            tags.append("NOUMENO.DRIFT")

        # A preserved e-mail/URL the contact never typed was dropped (a closed-alphabet
        # degradation; the count is on the NoumenoResult). One tag per fact, so the embedder
        # outage keeps its own tag above and is not repeated here.
        if PRESERVED_NOT_IN_INPUT in self.noumeno_degradations:
            tags.append("NOUMENO.PRESERVED_NOT_IN_INPUT")

        if self.compression_ratio == 1.0:
            tags.append("NOUMENO.PASS_THROUGH")
        elif self.compression_ratio < 0.8:
            tags.append("NOUMENO.COMPRESSED")
        elif self.compression_ratio > 1.3:
            tags.append("NOUMENO.EXPANDED")
        else:
            tags.append("NOUMENO.REWRITTEN")

        # Cumulative drift tags
        if self.drift_action == "ask_user":
            tags.append("DRIFT.ASK_USER")
        elif self.drift_action == "self_correct":
            tags.append("DRIFT.SELF_CORRECT")
        elif self.drift_action == "warn":
            tags.append("DRIFT.WARN")

        return tags


class IdResult(BaseModel):
    """Result of the ID layer (Stage 3) — strategic routing and continuity.

    The ID layer is 100% heuristic (no LLM call): it only uses the Embedder for
    goal similarity (when the GoalManager reaches the semantic stage).
    `metrics.tokens_in`/`tokens_out` are 0; the embedding cost shows up in
    `metrics.embedding_tokens`/`embedding_calls`.
    """

    # ── Routing ───────────────────────────────────────────
    triad_route: str                # ID | EGO | SUPEREGO | BALANCED

    # ── Goal continuity (GoalManager) ─────────────────────
    active_goal: Optional[str] = None
    goal_status: str = "NEW"        # NEW | ONGOING | COMPLETED | ABANDONED
    goal_similarity: float = 1.0    # similarity that fed compute_situational

    # ── Intentions (IntentionTracker / BDI) ───────────────
    active_intentions: list[str] = Field(default_factory=list)

    # ── Attention (AttentionFilter) ───────────────────────
    attention_focus: list[str] = Field(default_factory=list)

    # ── Safety gate ───────────────────────────────────────
    blocked: bool = False           # True when pii_risk=CRITICAL → skip EGO
    block_reason: Optional[str] = None

    # ── Cross-turn signals ────────────────────────────────
    turn_number: int = 1
    # Effective temporal after stickiness. Recorded HERE (does not mutate the
    # IntentResult): the NER is stateless and must not be rewritten by a later stage.
    temporal_class: Optional[str] = None
    emotional_override: Optional[str] = None
    complexity: str = "LOW"         # LOW | MEDIUM | HIGH | EXPERT (advisory)
    # The user framed an action tentatively (interrogative / low certainty) →
    # this is a SIGNAL only. The host decides what to do: ask the user directly,
    # or route to the EGO in read-only mode (ctx.metadata["ego_readonly"]). The
    # ID never forces the EGO — it just flags the doubt.
    needs_confirmation: bool = False
    # NOUMENO×NER confidence disagreement: the rewrite *looked* clean but the
    # intent read came back murky (or vice-versa). Not the absolute LLM confidence
    # (the core distrusts that) — the DISAGREEMENT between two stages is the robust
    # signal. SOFT/advisory — the host may pause or ask the user. (2R-C)
    confidence_divergence: bool = False
    # The NOUMENO rewriter flagged ambiguity / potential loss (rewrite_warnings):
    # the host may consider asking the user to clarify. SIGNAL only. (2R-D)
    clarification_suggested: bool = False

    # ── Telemetria ───────────────────────────────────────
    metrics: StageMetrics


class ToolResult(BaseModel):
    """What the host's ``ToolDispatcher.execute`` returns for one tool call.

    The EGO consumes this and records it into the trace; it never inspects the
    DB/MCP itself (execution is delegated — "EGO = brain, dispatcher = hands").

    - ``ok=False`` is a *recoverable* failure (bad args, business rejection): the
      EGO feeds ``error`` back into the loop so the model can self-correct. The
      host catches arg/validation exceptions and surfaces them this way.
    - A *fatal* failure (infra) is signalled by raising ``MCPDispatchError`` from
      ``execute`` instead, never by this model.
    - ``returns_raw_json``/``compensating_tool`` deliberately do NOT exist: the
      EGO does not voice (the SUPEREGO does), and rollback/compensation is
      host-internal. ``side_effect`` is kept only for the turn's DB record.
    """
    output: str                          # tool result (text or JSON string)
    ok: bool = True                      # False = recoverable failure → fed back
    error: Optional[str] = None
    side_effect: bool = False            # host hint for the turn record (core does not act on it)
    # The skill RAN, decided it must not commit, and is asking first. It is a THIRD
    # confirmation source, and the two it joins answer different questions:
    #
    #   gate A (``mk.EGO_READONLY``)  the USER was tentative      → mask every write
    #   gate B (``requires_confirmation``)  the TOOL is destructive → hold it, never run it
    #   this field                   THIS CALL, on what the skill just read → propose
    #
    # The difference from gate B is what makes it worth having: gate B is per tool NAME and
    # decided BEFORE execution, so it cannot know that cancelling *this* appointment is two
    # hours away, or that *this* entry is a hundred times the usual one. The skill knows,
    # because it read. And because it ran, its ``output`` carries a proposal GROUNDED in real
    # data instead of a generic "are you sure?".
    #
    # A ``True`` here is a promise that NOTHING was committed. The EGO records the call with
    # ``ok=False`` for that reason, and `call_committed` reads the promise off the raw result, so
    # a proposal can never be counted as a write however the skill fills the other fields.
    # The host confirms through the channel it already owns (the skill's own context/metadata
    # — see ``cogno_cortex.ToolContext``); the core never invents an argument name, because
    # what a skill needs in order to commit is the skill's business, not the pipeline's.
    #
    # The hold is per CALL, not per TURN, and that is worth stating because the name suggests
    # otherwise: it stops the LOOP, not the STEP. A step carrying two calls holds the one that
    # asked and still runs its sibling, so a turn can report "holding" and "committed" at once.
    # Inherited from gate B, not introduced here (measured identical on the same scenario) —
    # what changes is REACH: gate B only ever fires on a tool the host declared destructive,
    # while this one can be raised by any skill on any call. Making the hold turn-wide would
    # change gate B's semantics too, so it is deliberately a separate change.
    needs_confirmation: bool = False


class ToolExecution(BaseModel):
    """One tool call + its result, as recorded in the EGO trace.

    ``side_effect`` and ``tool_mutating`` are TWO facts that used to be one field, and the
    difference is WHEN each is known:

      ``tool_mutating``  is this tool the KIND that writes? Declared per NAME, known BEFORE
                         the call, from the host's policy. A property of the tool.
      ``side_effect``    did THIS call write? Known only AFTER it ran. A property of the call.

    One field carried both until 2026-09-01, and every consumer that wanted the second had to
    remember to conjoin ``ok``. Splitting them is what lets a trace be read OFFLINE: the
    per-name fact has no other carrier once the host, the dispatcher and the manifest are gone,
    and a trace that needs a live object to be interpreted is not a trace.
    """
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = ""                     # = ToolResult.output ("" when the call was blocked)
    ok: bool = True
    error: Optional[str] = None
    side_effect: bool = False            # did THIS call write? (needs `ok` to mean "committed")
    # Is this tool DECLARED to write? ``None`` = nobody declared — the same "no claim about the
    # tool" direction the duplicate-in-step guard takes. Deliberately tri-state: coerced to a
    # bool, an offline reader could not tell a silence from a declaration.
    tool_mutating: Optional[bool] = None


def call_committed(call: Any) -> bool:
    """Did THIS call write? It succeeded, it wrote, and it did not merely ask to.

    The per-call half of :func:`committed_this_turn`, and its ONE definition: the predicate, the
    executor's own ``EgoResult.has_side_effects`` and everyone who reads a RAW
    :class:`ToolResult` before the EGO records it (the commit sink, the pre-judge, the
    idempotency guard) call this instead of repeating it.

    ``call`` is a :class:`ToolResult` or an execution record; both are read by name, so a leaner
    carrier answers too, and one that has none of the three fields answers ``False``.

    * ``ok`` and ``side_effect``: a write that failed changed nothing, and a read is not a write.
    * not ``needs_confirmation``: a skill that ran and asked first PROMISES that nothing was
      committed, whatever its dispatcher stamped on the other two. In the turn's record the EGO
      has resolved that already (a held call is stored ``ok=False``, and
      :class:`ToolExecution` has no such field); a raw result has not been through there. It is
      read by truth value, as the EGO reads it, so that both say the same of one call.
    """
    return bool(getattr(call, "ok", False) and getattr(call, "side_effect", False)
                and not getattr(call, "needs_confirmation", False))


#: The ``result`` of a call held by NAME (gate B, ``stages/ego.py``): it was never executed, so it
#: has no output to read — only this marker. One definition, read by :func:`is_skill_proposal`.
HELD_BY_NAME_PREFIX = "[PENDING CONFIRMATION]"


def is_skill_proposal(call: Any) -> bool:
    """Is ``call`` a GATE-C proposal — the skill RAN, committed nothing, and asked about THIS call?

    Its ``result`` is then the skill's own proposal, written from what it READ (``ToolResult(
    needs_confirmation=True)``), which is why the judge renders it as a proposal and may count it
    as a read for the held message of that same call (``stages/superego.py``). ``False`` for a call
    held by NAME (gate B: never executed, ``result`` is :data:`HELD_BY_NAME_PREFIX`), for a held
    call with NO output (nothing was written, so there is nothing to read — and that is also the
    shape every test double of a gate-B hold takes), for a call that failed for any other reason,
    and for anything unreadable. The call stays ``ok=False``
    either way: ``committed_this_turn`` and its family read it exactly as before.
    """
    try:
        result = str(getattr(call, "result", "") or "").strip()
        return (getattr(call, "ok", None) is False
                and getattr(call, "error", None) == "needs_confirmation"
                and bool(result) and not result.startswith(HELD_BY_NAME_PREFIX))
    except Exception:      # noqa: BLE001 — an unreadable record is not a proposal
        return False


class EgoStep(BaseModel):
    """One iteration of the EGO agent loop = the source of truth for EgoResult."""
    index: int
    path: str                            # "native" | "fallback"
    assistant_text: str = ""             # text the model emitted this step
    tool_calls: list[ToolExecution] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


class EgoResult(BaseModel):
    """Output of the EGO stage (Stage 4) — the EXECUTOR contract.

    The EGO executes the task (decides + runs tools, gathers data); it does NOT
    write the user-facing reply — the SUPEREGO does that, voicing in the active
    persona. So there is no ``response``/``response_source`` here: the EGO hands
    forward the ``tools_executed`` data + a ``draft`` (the model's last text) as
    raw material for the SUPEREGO.

    ``steps`` is the single source of truth; ``tools_executed``/``draft``/
    ``has_side_effects`` are derived. Counts (``len(steps)``, ``len(tools_executed)``,
    ``attempt``) are first-class so the host can persist them to its DB.
    """

    steps: list[EgoStep] = Field(default_factory=list)

    # Calls the model proposed but the core REFUSED to execute because the tool is
    # host-classified ``requires_confirmation`` and the host had not confirmed
    # (``ctx.metadata["ego_confirmed"]``). The core holds them (a side effect must
    # not happen pre-confirmation) and signals; the host runs its confirm UX and,
    # on the next turn with ego_confirmed set, the EGO executes them.
    pending_confirmation: list[ToolExecution] = Field(default_factory=list)

    # Signals (not exceptions): the loop stopped early on a budget/convergence bound.
    interrupted: bool = False
    interrupt_reason: Optional[str] = None   # "max_steps" | "duplicate_calls" | "token_ceiling"

    attempt: int = 1                         # echoed from ctx.metadata["ego_correction"]
    persona: Optional[str] = None            # opaque host label (trace/billing)

    # The tool surface this call was OFFERED, after every mask the turn applied (the tenant's
    # allow-list, the identity's RBAC scope, gate A's read-only filter). Names only.
    #
    # It answers a question `tools_executed` cannot: whether the model chose not to act, or
    # was never given the option. Those look identical downstream and have opposite fixes —
    # one is a prompt problem, the other is wiring, and this project has spent whole rounds
    # confusing the two (`[[skill-wiring-structural-defect]]`: a prompt derived from a flag
    # instead of from the real capability).
    #
    # It is also the other half of what a prompt label means for THIS stage. The offered tools
    # travel to the model — as schemas on the native path, as rendered text on the fallback —
    # so "which text ran" is not fully answered by the persona prompt alone.
    #
    # Names, not schemas: the descriptions have exactly one home (the manifest) and belong in
    # the catalog, not copied per turn into a trace.
    tools_offered: list[str] = Field(default_factory=list)

    # Which PARTS the executor's system prompt carried on this call, and how long each was —
    # ``{"block": slug, "chars": n}``, the slug from the closed ``stages.ego.EGO_BLOCKS``, never
    # a byte of the persona, of a memory or of the contact's words, so the record needs no purge
    # path of its own. The voice, the judge and the scope guard have had theirs
    # (``SuperegoResult.prompt_blocks``, ``ScopeCheckResult.prompt_blocks``); the executor was
    # the one stage whose prompt left nothing behind, and it is the stage that ACTS.
    #
    # Measured on a downstream host: a contact asked for a message to go to a second person
    # while a proposal was waiting, and the executor proposed the text of the LAST DELIVERY
    # instead of the waiting one. Which part of its prompt had shown it that text could not be
    # answered from anything persisted.
    #
    # **Per CALL, i.e. per correction attempt.** The prompt is assembled once per ``process``
    # and re-sent on every step of the loop, and a correction retry builds a new one (it gains
    # ``correction``, and ``actions_done`` when the previous attempt wrote). The orchestrator
    # REPLACES ``ctx.ego_result`` on every retry, so only the surviving attempt's inventory is
    # here; a layer that wants each attempt's copies it before the next one runs.
    #
    # The lengths add up: ``sum(chars) + 2 * (rows - 1) == len(prompt_text)``. Empty means this
    # result was NOT produced by ``EgoStage.process`` (a hand-built one, a host's stand-in, a
    # library that predates the field) — a prompt that was built always has at least
    # ``task_context``.
    prompt_blocks: list[dict[str, Any]] = Field(default_factory=list)
    # The executor's rendered SYSTEM prompt, IN MEMORY, for the turn the host is holding right
    # now — the twin of ``SuperegoResult.prompt_text`` and under the same rule: it carries
    # contact data (the conversation, memories, the host's notes) and the core NEVER persists
    # it, logs it or copies it anywhere. Populated on every call, not only on an interesting
    # one: the turn that looks normal is the comparison half. Cut a part out of it with
    # ``EgoStage.prompt_block(prompt_text, prompt_blocks, slug)`` — three of the parts have no
    # header to match on, so a host scanning the text would cut in the wrong place.
    prompt_text: str = ""
    # The digest of what this attempt STARTED from — the system prompt, the task, and on the
    # native path the tool schemas — through ``prompts.prompt_digest`` (the one digest
    # algorithm in the ecosystem). The inventory says WHICH parts rendered and how long each
    # was; this says whether the bytes were the same ones: between two attempts of one turn,
    # or between two runs of one fixed input. Tool results are NOT in it — neither those of a
    # confirmed replay nor the loop's; they are appended after the start and live in ``steps``.
    #
    # **Only the digest leaves the stage, never a byte of the prompt.** And because the
    # contact's words are inside it, it is a **per-ATTEMPT** label and not a deployment one:
    # ``metrics.prompt_sha`` (stamped by the orchestrator from the TEMPLATES) stays the label
    # to group by across contacts, and the two must never be read as the same kind of thing —
    # the distinction ``ScopeCheckResult.prompt_sha`` already draws.
    #
    # ``None`` = not on record: a result ``EgoStage.process`` did not produce, or tool schemas
    # that could not be serialised (a digest of half the input would claim an identity it had
    # not checked).
    prompt_sha: Optional[str] = None
    # How the catalogue reached the model on this call: ``native`` (the provider's
    # function-calling API carried the schemas; the prompt renders no ``available_tools``) or
    # ``fallback`` (rendered into the prompt with the ``<TOOL_CALL>`` mechanics). Closed —
    # ``stages.ego.VALID_EGO_PROMPT_PATHS``. It is what tells "no ``available_tools`` row
    # because the path is native" from "…because the catalogue was empty", which the
    # inventory alone cannot. ``""`` = not on record, the rule of the fields above.
    prompt_path: str = ""

    metrics: StageMetrics

    @property
    def tools_executed(self) -> list[ToolExecution]:
        """Flatten of every tool call across steps (host/SUPEREGO/idempotency)."""
        return [t for s in self.steps for t in s.tool_calls]

    @property
    def draft(self) -> str:
        """The model's final text — the SUPEREGO's raw material, NOT the user reply."""
        return self.steps[-1].assistant_text if self.steps else ""

    @property
    def has_side_effects(self) -> bool:
        """Did any tool call in this result actually change something?

        Asked of each call through `call_committed`, the definition `committed_this_turn` uses: a
        call that FAILED changed nothing, whatever ``side_effect`` says. That is not a
        hypothetical — a dispatcher stamps ``side_effect`` from the tool's NATURE, decided per
        NAME *before* the call, so the field describes the TOOL and this property has to describe
        the RESULT.
        Read alone it answered True for a booking that was rejected because the slot was taken.
        """
        return any(call_committed(t) for t in self.tools_executed)


class ScopeCheckResult(BaseModel):
    """Output of the SUPEREGO Early Input Scope Guard (pre-EGO).

    A cheap relevance pre-filter: BLOCK clearly off-topic input before the
    expensive EGO runs. ``refusal_message`` is generated by the guard's own LLM
    call (contextual, in the persona's language); fail-open (blocked=False) on
    any classifier error — a cost guard must never refuse a legitimate user.
    """
    blocked: bool = False
    refusal_message: str = ""
    # Which sections the rendered GUARD prompt carried and how long each was — slugs from the
    # closed `SuperegoStage._SCOPE_BLOCKS`, never the matched text, so there is no tenant rule
    # and no contact sentence here and the record needs no purge path of its own.
    #
    # This guard is the only stage that can end a turn by itself, and a turn it ends leaves
    # almost nothing behind: no execution, no judge, no voice inventory, and a canned refusal
    # that reads the same whatever the cause. The block that motivated the record is the
    # HOST-rendered tool table (`SCOPE_TOOL_TABLE_HEADER`), whose presence separates "the
    # classifier was told what this turn can do and blocked anyway" from "it was never told" —
    # a prompt defect from a wiring one, with different fixes.
    #
    # **Empty means NO PROMPT WAS BUILT** — the guard never consulted the model (no scope rules,
    # or one of the NER/continuity bypasses). It does NOT mean "a prompt with no sections": a
    # built prompt always carries at least `scope_definition`/`user_input`/`task`/`examples`.
    # The fail-OPEN error path records the blocks like every other, for the reason the judge's
    # fail-CLOSED one does: "the call blew up" and "the classifier read this and allowed" are
    # different facts and only one of them is about the prompt.
    prompt_blocks: list[dict[str, Any]] = Field(default_factory=list)
    # The digest of the WHOLE prompt this guard sent — system part then user part, through
    # ``prompts.prompt_digest`` (the one digest algorithm in the ecosystem). The inventory
    # above says WHICH sections rendered and how long each was; this says whether the bytes
    # were the same ones, which is the question a host cannot answer for itself: it can digest
    # the slot it writes, and the blocks assembled around that slot — decision rule, the
    # contact's sentence, task, examples — are composed here and never leave the function.
    #
    # Measured on a downstream host: the same guard input allowed 4/4 and, forty-five minutes
    # later, blocked 7/7, with the host-written slot proven byte-identical by digest. "Was the
    # WHOLE prompt the same?" had no record at all, so the slot's digest was being read as if
    # it answered it.
    #
    # **Only the digest leaves the function, never a byte of the prompt** — the rendered text
    # carries the contact's own sentence and the tenant's rules (the same reason
    # ``metakeys.PROMPT_SHAS`` digests the TEMPLATE and not the rendering).
    #
    # **It is a PER-TURN label, not a deployment one**, and that is the consequence of
    # including the contact's words: it groups repeats of the SAME question — exactly what an
    # A/B over one fixed sentence needs — and nothing else. ``StageMetrics.prompt_sha`` is the
    # deployment-level label and stays the one to group by across contacts; these two must
    # never be read as the same kind of thing. Being per-turn, it is also not carry-over: on a
    # path that built no prompt it is ``None`` here and the metadata key is ABSENT.
    #
    # ``None`` = NO PROMPT WAS BUILT (a bypass), the same rule as an empty ``prompt_blocks``.
    # The fail-OPEN error path DID build one and records its digest like every other path.
    prompt_sha: Optional[str] = None
    # HOW the classifier's verdict was read — one of ``cogno_anima.verdict.VALID_VERDICT_READS``
    # — because three different turns all come back ``blocked=False`` from a fail-OPEN guard:
    #
    #   ``boolean``      the classifier answered with a JSON boolean and that is the decision
    #                    (the ONLY value under which ``blocked`` is something the model said);
    #   ``string_bool`` / ``not_boolean`` / ``missing`` / ``duplicated`` / ``unparseable``
    #                    it answered and the answer was not a verdict — ALLOWED by the
    #                    fail-open contract, not by the classifier;
    #   ``call_failed``  the call raised and there was no answer to read.
    #
    # Until this field the last two groups were byte for byte the record of the first (same
    # ``blocked``, same blocks, same digest), and ``bool("false")`` made a fourth: a string
    # "false" read as a BLOCK. Only a JSON boolean counts now.
    #
    # ``""`` = NO VERDICT WAS ASKED (a bypass) — the rule an empty ``prompt_blocks`` and a
    # ``None`` ``prompt_sha`` already carry; the metadata key is then ABSENT
    # (``metakeys.SCOPE_VERDICT_READ``). Closed alphabet, so it is safe to persist as it is.
    verdict_read: str = ""
    # What had to be REPAIRED in the classifier's reply before it could be used, from the closed
    # ``cogno_anima.repairs.VALID_SCOPE_REPAIRS``: a chain-of-thought block or a fence stripped,
    # the object dug out of prose, a refusal message that was absent, ``null`` or not a string
    # on a block. It never repeats ``verdict_read`` — HOW the verdict key was read is that
    # field's, and the two are read together. ``[]`` on a path that asked a verdict means the
    # reply needed nothing; on a bypass it is ``[]`` too, and ``verdict_read == ""`` is what
    # says nothing was asked. Also on ``ctx.metadata[mk.SCOPE_REPAIRS]``.
    repairs: list[str] = Field(default_factory=list)
    metrics: StageMetrics


class PiiFinding(BaseModel):
    """One personal datum found in the OUTGOING text, and what the provenance rule did with it.

    **It carries no value, and that is the point.** This lands on ``SuperegoResult`` and the host
    persists that into ``turn_traces``; a field holding the CPF would move the leak from the
    reply into a table the identity purge does not walk. Type + provenance + verdict answer every
    question the record exists for ("what is the net masking, and is it getting in the way")
    without any of them being answerable about a PERSON.

    ``mask`` is the replacement that was — or, under the shipped observation mode, WOULD have
    been — spliced in (``"[EMAIL REDACTED]"``); never the value it replaced. Under `enforce` it
    locates the span in the shipped text; under `observe` nothing was spliced and the reply is
    byte-identical, so read ``redacted`` for what actually happened.
    """
    pii_type: str          # `security.pii.VALID_PII_TYPES`
    provenance: str        # `vocab.VALID_PII_PROVENANCE`
    redacted: bool         # True → the span was masked before the reply left
    mask: str = ""         # what replaced it; "" when the value was allowed out


class SuperegoResult(BaseModel):
    """Output of the SUPEREGO stage (Stage 5) — judge + voicer.

    EGO=executor, SUPEREGO=locutor: the SUPEREGO **writes** the user-facing
    response from the EGO's gathered data (it does not review a pre-written one).
    Two operations (A2): ``evaluate`` (the JUDGE — approve/critique, gates the
    correction loop; criterion #1 is goal↔execution: "asked X, did X not Y") and
    ``voice`` (writes ``response`` in the persona's voice + limits). Both return
    this type; the host wires the final ``voice`` into ``ctx.superego_result``
    and the scope/judge calls into ``ctx.retry_metrics``.
    """
    response: str = ""              # final voiced response (voice) OR protection/refusal (blocked)
    approved: bool = True           # JUDGE verdict; False → host retries the EGO with `critique`
    critique: Optional[str] = None  # why execution failed → fed back as ego_correction.reason
    blocked: bool = False           # PII-CRITICAL / scope block → response is a protection message
    # The voice's audit trail: every per-turn tone hint DETECTED (`tone:*`/`style:*`/`register:*`/
    # `pii:*`/`override:*`, or the `general:review` sentinel) — including one the turn chose not to
    # RENDER —, then the traits the turn actually rendered (`trait:*`, appended after the prompt).
    # Those are the EFFECTIVE traits: the persona's declared ones after the turn's modulation, so
    # a `trait:concise` here can come from an urgent message rather than from the tenant's
    # configuration. The declared→effective mapping is logged by `SuperegoStage._modulate_traits`
    # (INFO, `event=traits_modulated`) — the list itself records what was said, not what was
    # configured. Finally any output backstop flag (`pii:flagged_in_output`,
    # `preserved:mutated_in_output`, `voice:json_unwrapped`) — the last one counts how often the
    # voicer answered in a JSON envelope, so a prompt problem cannot hide behind its own net.
    adjustments: list[str] = Field(default_factory=list)
    # Which sections the rendered prompt carried and how long each was — slugs from a
    # closed list, never the matched text, so there is no contact data here and no purge path
    # is needed. It answers the first question anyone asks about a bad reply ("did this turn
    # get the memories block? the rejection block?"), which was unanswerable after the fact
    # because the rendered prompt is deliberately not persisted.
    #
    # Filled by `voice` (from `_VOICE_BLOCKS`) and by `evaluate` (from `_JUDGE_BLOCKS`) — two
    # closed tables, one field, because the caller always knows which op it invoked and a
    # second field would only let the two drift. Empty on `check_input_scope`, which returns a
    # `ScopeCheckResult` and carries its own inventory there (`_SCOPE_BLOCKS`) — a third table
    # on a third type, and NOT a third meaning for this field: a reader of a `SuperegoResult`
    # never has to ask which of three prompts it is holding.
    prompt_blocks: list[dict[str, Any]] = Field(default_factory=list)
    # Which CRITERIA the judge was given: `execution` | `conversational` | `readonly`, from
    # `SuperegoStage._judge_branch`. Empty on `voice`/`check_input_scope`.
    #
    # It was a log line and nothing else, and a log line is not a record: measured 2026-09-08,
    # reading a single rejected turn (`turn_traces` id=1440) required reconstructing its prompt
    # offline because nothing persisted said which of the three criteria blocks produced the
    # critique. The branch is chosen per ATTEMPT and can legitimately change between them (an
    # attempt that wrote is no longer read-only), so the verdict alone cannot stand in for it.
    # Closed alphabet — the value comes from `_judge_branch`, never from the turn.
    judge_branch: str = ""
    # HOW the judge's verdict was read — one of ``cogno_anima.verdict.VALID_VERDICT_READS``.
    # Filled by `evaluate`; empty on `voice`, and on the `evaluate` path that asked nothing
    # (no execution to judge).
    #
    # ``boolean`` is the only value under which ``approved`` is what the judge SAID. Every other
    # one is the fail-CLOSED fallback: ``approved=False`` with a fixed critique
    # (``stages.superego.UNREADABLE_VERDICT_CRITIQUE`` when the judge answered and the answer
    # was not a JSON boolean — a string "false", a number, a missing or repeated key, no JSON —
    # and the older "could not verify" sentence under ``call_failed``, when the call raised).
    # A rejection the judge gave and a rejection we fell back to feed the same correction loop
    # and cost the same budget, which is exactly why a reader must be able to tell them apart:
    # the first is about the EXECUTION, the second is about the JUDGE.
    verdict_read: str = ""
    # What had to be REPAIRED in the judge's reply before it could be used, from the closed
    # ``cogno_anima.repairs.VALID_JUDGE_REPAIRS``: a chain-of-thought block or a fence stripped,
    # the object dug out of prose, a critique that was absent, ``null`` or not a string on a
    # rejection. Filled by `evaluate`; ``[]`` on `voice`. It never repeats ``verdict_read``:
    # how the verdict key was read is that field's, and the two are read together.
    repairs: list[str] = Field(default_factory=list)
    # The rendered voice prompt, IN MEMORY, for the turn the host is holding right now.
    #
    # It carries contact data — the user's own words, retrieved memories, the graph block — and
    # the core NEVER persists it. `mk.PROMPT_SHAS` explains why a digest of rendered text is a
    # digest of the CONTACT; the same reasoning says this string must not reach a store by
    # accident. It exists because the host cannot rebuild it (the prompt is assembled here and
    # was discarded), and a defect that only shows in one turn out of 283 cannot be diagnosed
    # from an inventory of block LENGTHS alone.
    #
    # Populated on EVERY `voice` call, not only on an interesting one: the turn that looks
    # normal is the comparison half, and a capture that only fires on the anomaly has nothing
    # to compare it against. Slice it with :meth:`SuperegoStage.voice_prompt_block` — the host
    # must not re-derive the section headers, or the two sides drift.
    prompt_text: str = ""
    # What the outgoing-PII provenance rule found and decided, one entry per detected value.
    # Empty means the detector found nothing — NOT that the rule was off (an inactive rule is
    # not a state this stage has: absence of a host allowlist only makes it stricter). Carries
    # types and verdicts, never values; see :class:`PiiFinding`.
    pii_findings: list[PiiFinding] = Field(default_factory=list)
    cot_stripped: bool = False      # a <think> block was removed
    metrics: StageMetrics


def ordered_stage_metrics(ctx: "PipelineContext") -> "list[StageMetrics]":
    """The turn's calls in the order they RAN — or the raw list when nobody said what that is.

    ``PipelineContext.stage_metrics`` is "the populated canonical slots, then ``retry_metrics``",
    and each canonical slot holds the value that SURVIVED, so its order is not call order.
    ``StageMetrics.seq`` carries the real one, stamped by whichever layer sequences the stages.

    **"Partially stamped" is a real state and this is where it gets a name.** Every canonical
    metric is constructed INSIDE its stage, which knows nothing of the turn; an orchestrator
    stamps them afterwards. So a mixed-version deployment, a host driving the stages itself, or
    a new stage nobody remembered to stamp all produce a list where some entries carry ``seq``
    and some do not. Sorting that mix is worse than not sorting it: every unstamped entry has
    ``seq == 0`` and lands in FRONT, giving an order that is true for neither half while
    looking authoritative. So the rule is all-or-nothing, defined once, here — beside the type
    it reads, for the same reason :func:`committed_this_turn` is: three repos must agree on it,
    and a rule each consumer re-derives is a rule each consumer gets to re-derive wrongly.

    Returns a new list; never mutates ``ctx``. Use :func:`is_fully_sequenced` when the caller
    needs to KNOW whether the order it got is the real one.
    """
    metrics = list(ctx.stage_metrics)
    if not is_fully_sequenced(metrics):
        return metrics
    return sorted(metrics, key=lambda m: m.seq)


def is_fully_sequenced(metrics: "list[StageMetrics]") -> bool:
    """Did every call in this list get a ``seq``? Empty is not sequenced: there is no order to
    claim, and returning True would let a caller present nothing as authoritative."""
    return bool(metrics) and all(getattr(m, "seq", 0) > 0 for m in metrics)


# Mirrors ``metakeys.PRIOR_ATTEMPT_COMMITTED``. Inlined, not imported: this module is the
# bottom of the package and importing sideways for one string is how an import cycle starts.
# ``tests/unit/test_types.py`` pins the two equal, so they cannot drift.
_PRIOR_ATTEMPT_COMMITTED = "prior_attempt_committed"

# Mirrors ``metakeys.ROUTING_ONLY_TOOLS``, inlined for the same reason and pinned by the same
# test. Read ONLY by `wrote_for_the_contact` — `committed_this_turn` ignores it on purpose.
_ROUTING_ONLY_TOOLS = "routing_only_tools"


# Mirrors ``metakeys.HELD_DELIVERED_TEXT``, inlined for the same reason and pinned by the same
# test. Read ONLY by `held_delivered_texts` / `held_messages_with_asks`.
_HELD_DELIVERED_TEXT = "held_delivered_text"

# Mirrors ``metakeys.HELD_RECORDED_ASK``, inlined for the same reason and pinned the same way
# (`tests/unit/test_judge_reads_the_recorded_ask.py`). Read ONLY by `held_messages_with_asks`.
_HELD_RECORDED_ASK = "held_recorded_ask"

#: A recorded ask is ONE line and bounded. Past this it is cut with a visible stump, never
#: dropped: an ask this long is a host rendering something it should not, and the judge must see
#: that rather than have it vanish.
_MAX_RECORDED_ASK_CHARS = 200

# Mirrors ``metakeys.SOURCE_READS``, inlined for the same reason and pinned the same way
# (`tests/unit/test_source_reads_not_called.py`). Read ONLY by `source_reads_not_called`.
_SOURCE_READS = "source_reads"


def held_delivered_texts(ctx: "PipelineContext") -> "list[tuple[str, str]]":
    """``(tool, text)`` for every HELD call whose text will be SENT to a person on a "yes".

    The host declares, per turn, which tools deliver which argument's text to somebody
    (``metakeys.HELD_DELIVERED_TEXT`` — ``{tool: argument}``, read from each tool's own
    manifest; the core never guesses it from a name). This reads the EGO's
    ``pending_confirmation`` against that declaration and returns the exact text each held call
    would send, in hold order. A held call whose declared argument is missing or not a string
    is returned with ``""`` — an EMPTY message is still a message about to be proposed, and the
    caller must see it rather than have it vanish.

    Two consumers, one reading: the orchestrator JUDGES a proposal turn when this is non-empty
    (it skips the judge on every other proposal turn, deliberately), and the judge renders the
    texts so criterion #1 is applied to the message itself, before it can reach anyone.

    Anything unreadable — no trace, no declaration, a declaration that is not a mapping —
    answers ``[]``, which is today's behaviour exactly: nothing here may cost a turn.
    """
    return [(tool, text) for tool, text, _ask in held_messages_with_asks(ctx)]


def held_messages_with_asks(ctx: "PipelineContext") -> "list[tuple[str, str, str]]":
    """``(tool, text, ask)`` — :func:`held_delivered_texts`, plus what each message ASKS.

    The same walk and the same filter, in the same order: a held call appears here exactly when
    it appears there, so the two readings can never disagree about WHICH calls are messages.
    ``ask`` is the value of the argument the host declares under ``metakeys.HELD_RECORDED_ASK``
    for that tool — what the host will record on the RECIPIENT's side as the question their reply
    answers — collapsed to one line and bounded (a visible stump past
    :data:`_MAX_RECORDED_ASK_CHARS`), or ``""`` when nothing is declared, the value is absent,
    blank or not a string. ``""`` is not a finding: a message that asks the recipient nothing
    needs no ask.

    Anything unreadable answers ``[]``, which is today's behaviour exactly.
    """
    try:
        meta = getattr(ctx, "metadata", None) or {}
        declared = meta.get(_HELD_DELIVERED_TEXT)
        if not isinstance(declared, dict) or not declared:
            return []
        asks = meta.get(_HELD_RECORDED_ASK)
        if not isinstance(asks, dict):
            asks = {}
        held = getattr(getattr(ctx, "ego_result", None), "pending_confirmation", None) or []
        out: "list[tuple[str, str, str]]" = []
        for call in held:
            tool = str(getattr(call, "tool", "") or "")
            arg = declared.get(tool)
            if not tool or not isinstance(arg, str) or not arg:
                continue
            args = getattr(call, "arguments", None) or {}
            raw = args.get(arg)
            out.append((tool, raw.strip() if isinstance(raw, str) else "",
                        _one_line_ask(args.get(asks.get(tool)) if isinstance(asks.get(tool), str)
                                      else None)))
        return out
    except Exception:      # noqa: BLE001 — an unreadable carrier must not cost the turn
        return []


def _one_line_ask(raw: object) -> str:
    """A recorded ask as the judge reads it: one line, bounded, ``""`` for anything else."""
    if not isinstance(raw, str):
        return ""
    flat = " ".join(raw.split())
    if len(flat) > _MAX_RECORDED_ASK_CHARS:
        flat = flat[:_MAX_RECORDED_ASK_CHARS - 1].rstrip() + "…"
    return flat


def committed_this_turn(ctx: "PipelineContext") -> bool:
    """Did anything happen that makes REPEATING this turn unsafe? (A mutating tool ran, on any
    attempt — routing included.)

    That first line is the whole point of this paragraph: the NAME says "committed", which reads
    as "wrote", and the predicate means something wider. A summary line is often all a caller
    ever sees — an IDE hover, `help()`, a docs index — so the correction has to live there and
    not below. It counts EVERY mutating tool: a semantic cache that replays a reply whose turn
    transferred the conversation promises the contact a handoff that never happens.

    **The other question lives next door.** *"Did the CONTACT's world change?"* is
    `wrote_for_the_contact`, and the two are not interchangeable — on 2026-09-01 a turn whose
    only side-effecting call was `transfer_persona` told the ledger it had written. The split
    was made by walking the eleven callers and asking which answer each one needs; the two
    lists below are the result, and they are the record that the division exists.

    `ok` is required: a mutation that FAILED (the slot was taken between propose and commit)
    changed nothing. `side_effect` is a host hint set per tool NAME, so a no-op ("already
    confirmed — no change was made") answers True here; that is the fail-CLOSED direction on
    purpose — a needless human check is recoverable, telling a user "nothing happened" over a
    row that changed is not.

    Being per NAME, the hint is decided BEFORE the call, so it describes the TOOL and not the
    RESULT — and until 2026-09-01 both shipped dispatchers copied it onto their failure branch
    too, calling a rejected booking a write. They now stamp ``False`` there. The core does not
    police it: a source that still arrives that way is LOGGED, not corrected (see
    ``EgoStage._warn_if_effect_without_success``), because rewriting a host's declaration in
    silence decides for the host and hides the next source that repeats the defect.

    What makes ONE call a commit is `call_committed`: ``ok``, ``side_effect``, and not a proposal
    that only asked. This predicate asks it of every execution record of the turn;
    ``EgoResult.has_side_effects`` asks it of one attempt; the wrappers that record a commit as it
    happens (`tools/commit_sink.py`, `tools/pre_judge.py`, `tools/idempotency.py`) ask it of the raw
    result. It has one definition because the copies disagreed: the property once read
    ``side_effect`` alone, and two of the wrappers counted a proposal as a write. This repo's
    standing lesson is that a rule each consumer re-derives is a rule each consumer gets wrong
    alone.

    Falls back to `ego_result` for a turn whose orchestrator does not accumulate (a single-shot
    pipeline, or a host that reconstructs a context).

    And it reads the intra-turn CONSULT's own record (``ctx.consult_result``) beside those two,
    because a specialist the hub consulted MID-TURN runs her tools inside this turn: a write she
    lands is a write this turn made, and a predicate that cannot see it answers "repeating is
    safe" about a turn that already committed. It is the same walk, not a fourth reading — the
    whole family (`wrote_for_the_contact`, `write_attempted_this_turn`) gained it in the one
    place they share, `_any_execution`, whose docstring carries the ``unreadable`` reasoning.

    LAST source, and it exists because every list above can be gone. All of them live ON the
    context, so they die with it — and there is a path where the context dies mid-turn: the
    host's model-routing fallback. The first attempt can commit an ordinary write and a LATER
    stage then raise; the exception takes that context and its execution record with it, and
    the retry is a fresh turn with a fresh context in which the write is nowhere. There the
    host is the only layer that knows, so it says so (``mk.PRIOR_ATTEMPT_COMMITTED``) and this
    predicate believes it.

    Fixing it HERE and not in each caller is the whole point. THIRTEEN places CALL this — six
    measured 2026-09-06 rather than recalled, the seventh and the eighth added 2026-09-29, the ninth
    2026-09-30, the tenth 2026-10-06, the eleventh 2026-12-10, the twelfth 2026-12-22, the
    thirteenth 2026-12-25 — and not more, because the enumeration SPLIT: seven callers were asking
    a different question and moved to `wrote_for_the_contact` (its docstring carries that list).
    What stayed are the callers for whom the answer is *"repeating is unsafe"*, which is what this predicate means:

      * the semantic cache (`cache.py::default_cacheable`) — an action must always re-run, and a
        cached reply replayed without its persona transfer promises a handoff that never happens;
      * the answer cache (`dialogue/answer_cache.py::safe_to_store`, soma) — the thirteenth, added
        2026-12-25. It decides whether the reply of a finished turn may be stored and said again
        without running it, and a turn that acted is never stored, for the semantic cache's reason;
      * TWO repair guards (`service.py::_repair_repetition` and `::_repair_grounding`) —
        re-running a turn that already acted commits a SECOND time, and a re-run transfer starts
        a second conversation;
      * the discard guard (`service.py::_finish_repair`) — an attempt that did something
        irreversible must not have its context thrown away;
      * the one-more-pass gate (`pipeline.py::_owes_an_action`, soma) — the sixth, added
        2026-09-06. It grants an EGO re-run to a turn the judge rejected for not ACTING, and
        the whole question it has to answer before granting one is this predicate's own summary
        line. It reads a stronger fact of its own first (no tool the host DECLARES mutating was
        called on any pass), so the two on-context sources here are already covered; it calls
        anyway, for the source they cannot carry — the host's cross-context declaration for an
        attempt whose context died — and for the host whose `side_effect` and `is_mutating`
        disagree on a tool. Same family as the two repair guards above: re-running a turn that
        already acted commits a SECOND time;
      * the honest refusal (`assembler.py::honest_refusal`, host) — the seventh, added
        2026-09-29. On a turn the scope guard refused and nobody could be offered, it replaces the
        refusal with a fixed sentence saying the request's owner is not available to this contact.
        A turn that already acted must not be told that, so a True here keeps the refusal as it
        was. On a refused turn the executor never ran, so that act can only be the host's
        declaration for a fallback retry whose attempt 1 committed — and it asks THIS predicate,
        the broader one, on purpose: any commit keeps the refusal, whoever it was for;
      * the read-owed gate (`pipeline.py::_owes_a_read`, soma #54) — the eighth, added
        2026-09-29, the sibling of `_owes_an_action`. It grants ONE more EGO pass to a rejected
        INFORMATION_REQUEST whose draft asserts absence over a host-declared source read that no
        pass called (`source_reads_not_called`). It calls this predicate for its sibling's
        reason: re-running a turn that already acted commits a SECOND time, and the intent class
        is a prediction made before the executor ran, so an INFORMATION_REQUEST can still have
        committed;
      * the "did you mean" question (`assembler.py::did_you_mean`, host, VQD) — the ninth, added
        2026-09-30, the sibling of `honest_refusal` and wrapped around it. On a turn the scope
        guard refused whose option selector (`stages.scope_options`) found only a NEIGHBOURING
        section, it replaces the refusal with the closed question «I did not find X. Did you mean:
        A / B?». Same reason as its sibling, word for word: the executor never ran on a refused
        turn, so an act can only be the host's declaration for a fallback retry whose attempt 1
        committed, and any commit keeps the refusal as it was;
      * the payment-moment substitution (`assembler.py::_pix_no_key_before_the_judge`, host) — the
        eleventh, added 2026-12-10. It swaps the closure of the payment moment. Any action already
        done or any pending proposal keeps the turn's reply as it was, so a True here preserves it
        rather than overwriting it.
        Same family as the two bullets above: it asks THIS predicate, the broad one, on purpose —
        any commit keeps the reply, whatever the moment was for;
      * the held-message rewrite gate (`pipeline.py::_owes_a_held_rewrite`, soma #60) — the tenth,
        added 2026-10-06, the third sibling of `_owes_an_action`/`_owes_a_read` under the same
        ceiling. It grants ONE more EGO pass, with the judge's critique, to a proposal turn whose
        HELD message the judge rejected, and the recomposition is judged again before it is
        proposed. It calls this predicate for its siblings' reason: re-running a turn that already
        acted commits a SECOND time;
      * the conversational rewrite gate (`pipeline.py::_owes_a_rewrite`, soma) — the twelfth,
        added 2026-12-22, the fourth sibling under the same ceiling and the last in precedence. It
        grants ONE more EGO pass, with the judge's critique, to a turn on the conversational
        branch whose draft the judge rejected, and only when the host opts in. It calls this
        predicate for its siblings' reason: re-running a turn that already acted commits a SECOND
        time, and a conversational turn can still have committed;
      * and `wrote_for_the_contact` itself, which delegates here when the host declares no
        routing set. Named for the same reason as the others: a delegation the enumeration does
        not list is a re-derivation hiding behind a call.

    The COUNT above is a derived fact asserted in two places (here and the host's
    `ANTI_FABRICATION.md`), while the NAMES have a guard of their own. The asymmetry has a price,
    measured on this very change: a migration across three repos costs two prose edits that exist
    only to let a number catch up. Named rather than acted on — the names are the substance.

    A rule each consumer re-derives is a rule each consumer gets wrong alone.

    The last layer that RE-DERIVED the rule instead of reading it was closed by design: the
    offline promise
    auditor (`turn_audit/promises.py::committed_from_trace`) now reads the stamp
    `trace["guards"]["committed"]` — which the host's `trace.py` writes by CALLING this
    predicate, so it carries this declaration — in UNION with the execution lists. It could
    never CALL this: it reads a persisted row weeks later with no context to pass, so the stamp
    is the only shape the declaration can reach it in. The lists stay as the floor on purpose:
    0 of the 277 rows on the demo box carried the stamp when this closed, and a visible write
    must count whatever the stamp says (a degraded readout stamps False; the declaration is
    TRUE-only). What made the auditor a defect rather than a ceiling was the host's OTHER
    offline reader — the grounding replay — already taking the same key, so two halves of one
    offline layer read one row two ways; `tests/unit/test_committed_parity.py` there pinned
    the divergence with an auto-invalidating message until it closed. It was two
    re-derivations: the grounding backstop was the other, and became a caller in the host —
    on the very turn this path describes it now SUPPRESSES every rule instead of rewriting a
    truthful confirmation into a denial.

    The declaration is TRUE-only: absent means "nothing to add", never "nothing was committed".
    It is also PER TURN — it describes an earlier attempt of the turn being retried, and a host
    that persisted it into the next turn would disarm both repairs and the cache for the rest of
    the session.

    Read with `getattr`, deliberately: this is a POLICY predicate on the hot path of hosts that
    pass duck-typed carriers (test doubles, replayed traces, a leaner context of their own). It
    must answer "did anything change?" for those too, and an AttributeError raised here would
    kill a turn whose reply was already produced — the failure mode is the opposite of the
    conservatism it exists to provide. Same reason the metadata read below is defensive: a
    carrier whose `metadata` is missing, or is not a mapping, degrades to the trace instead of
    raising.

    Be precise about the direction of THAT degradation: it answers False, which for every
    caller but two is the RELEASING answer — the two caches (the reply may be stored), the two
    repair guards (the re-step may run), the one-more-pass gates (the extra EGO pass is granted)
    and the substitutions of a reply (the honest refusal, the "did you mean" question, the payment
    moment: the fixed text goes over the reply). The other two do NOT release, and
    each was checked call by call rather than carried over: at `_finish_repair` False makes the
    HONEST pre-repair context win, which releases no action at all; and `wrote_for_the_contact`
    only delegates, so its polarity is its own callers', not this one's. (This sentence
    carried a sub-count of its own, "THREE of the five" and then "SIX of the eight", and callers
    kept arriving without it, which is the unguarded-sentence failure the next paragraph
    describes. It now names the exceptions and counts nothing.)

    Getting that wrong is easy enough that THREE drafts of this very sentence did. The first two
    by putting a consumer in the wrong bucket and by OMISSION — when the count went 8 to 10 this
    half stayed at "six of the EIGHT". The third was 2026-09-01: the split to `wrote_for_the_contact`
    updated the count in the paragraph above and left "seven of the eleven" here, in the same
    docstring, contradicting it. **The cause is stated: only the FIRST number has a test.** The
    host's guard compares it to the callers on disk, and a unit test here compares it to the
    length of the bullet list; every other sentence — this one included — is unguarded, and a name
    in the list that stops being a caller still survives the host's guards (measured with a planted
    ghost). So it is fail-OPEN here, unlike the no-op→True choice
    above, which is conservative on purpose. It stays fail-open deliberately: answering True on
    an unreadable carrier would make every test double and replayed trace read as "committed",
    which is the worse error. On a real `PipelineContext` the handler is unreachable."""
    # UNION, not "first non-empty wins". The earlier shape read `turn_executions` and consulted
    # `ego_result` only when it was EMPTY — which rests on an invariant nobody states and nothing
    # pins: "if `turn_executions` is non-empty, it is COMPLETE". The orchestrator honours it
    # today (it extends right after the EGO stage), but this predicate ships in a public lib and
    # is read by hosts with leaner carriers, replayed traces and test doubles. Measured
    # 2026-08-24: with a write in `ego_result` and only a READ in `turn_executions`, the old
    # shape answered False over a turn that wrote — and False was then the RELEASING answer for
    # six of the EIGHT callers there were at the time (2026-08-24; FIVE today, three of them
    # releasing — see the paragraph above) — in a predicate whose own first paragraph claims a
    # fail-CLOSED bias. The
    # number is left as it was MEASURED because the sentence describes that measurement; a
    # historical count that does not say it is historical reads exactly like a forgotten one,
    # which is why this now says so.
    #
    # The union costs nothing and cannot regress: adding a source can only turn False into True,
    # never the reverse, so it moves strictly toward the conservative side. No de-duplication is
    # needed either — `any()` does not count, so an execution present in both lists is harmless.
    # Derived rather than enumerated, so a source added later joins without a second edit here.
    #
    # Each source is read LAZILY, inside its own `try`. Reading them eagerly is what a first
    # version did, and it introduced a failure mode worse than the bug it fixed:
    # `EgoResult.tools_executed` is a DERIVED property, and derived can raise. The old shape
    # touched it only when `turn_executions` was empty; touching it ALWAYS turned a turn that
    # answered True (from a complete `turn_executions`) into a turn that RAISES — fail-open
    # traded for fail-FATAL, on a turn that COMMITTED, with eight callers at the time, one inside the
    # orchestrator's loop. The docstring below objects to exactly this twice.
    #
    # `continue`, not a blanket `except: return False`: a broken source must degrade to
    # "this source says nothing", never to "nothing was committed" — the second would trade
    # raising for RELEASING, which is the very error this whole change exists to remove. The
    # other source still gets its say.
    return _committed_over(ctx, _EVERY_TOOL)


def _EVERY_TOOL(_name: str) -> bool:
    """The filter `committed_this_turn` uses: it counts every tool, by design."""
    return True


def _any_execution(ctx: "PipelineContext", hit: "Callable[[Any], bool]", *,
                   unreadable: bool = False) -> bool:
    """Does ANY execution record of this turn satisfy ``hit``?

    The SOURCE WALK, in one place. Every predicate in this family reads the same lists — the
    turn's OWN record, `PipelineContext.turn_executions` (the accumulator) in UNION with
    ``ego_result.tools_executed`` (the surviving attempt, kept as a FLOOR for a single-shot
    pipeline), plus the intra-turn CONSULT's own record when a specialist ran one — with the
    same failure discipline, and the comments below are the reason the walk is shaped the way
    it is. A second copy of them is a second copy to get wrong, which is the very failure
    `committed_this_turn` was created to end. That is also why the consult entered HERE and
    not beside one predicate: a source only one member of the family reads is the defect this
    walk exists to prevent, and the family is FIVE predicates deep: `committed_this_turn`,
    `wrote_for_the_contact` through `_committed_over`, `write_attempted_this_turn`,
    `read_succeeded_this_turn` (since 2026-09-18, the first one that asks about READING) and
    `source_reads_not_called` (since 2026-09-29, the first that asks whether a read was MADE at
    all). The count is derived rather than remembered:
    `tests/unit/test_consult_is_the_second_source.py` walks this module's AST for every public
    function whose call graph reaches here and fails on any that is not in its list, which is
    how the fourth one announced itself, and the fifth.

    Each source is read LAZILY, inside its own ``try``: ``EgoResult.tools_executed`` is a
    DERIVED property and derived can raise, so touching both eagerly would turn a turn that
    answers True into a turn that RAISES. And ``continue``, never a blanket
    ``except: return False``: a broken source must degrade to "this source says nothing".

    ``unreadable`` is what to answer when the turn's OWN record could not be read at all — i.e.
    when there is no evidence, as opposed to evidence that says no. The two callers want
    opposite defaults and each is safe in its own direction: a commit predicate must not
    release on a broken carrier (False), while a rule that RESTRICTS what the voice may say
    must not fire on one (True) — a new rule that cannot read its evidence leaves the behaviour
    exactly as it was.

    **The consult is ADDITIVE and deliberately outside that denominator.** ``unreadable`` asks
    *"did we fail to read THIS TURN's record?"*, and a second executor's clean trace cannot
    vouch for the hub's unreadable one: a consult that provably ran nothing says nothing about
    what the hub did. Counting it as a source that "spoke" would let an absent or empty consult
    turn a True into a False — breaking the property `committed_this_turn`'s own comment states
    about this union, that *adding a source can only turn False into True*. So the threshold
    stays the turn's own two lists, and on a turn that consulted nobody every answer here is
    byte-for-byte what it was before the consult existed.
    """
    own = _own_sources(ctx)
    broken = 0
    for read in own + _consult_source(ctx):
        try:
            if any(hit(t) for t in read()):
                return True
        except Exception:      # noqa: BLE001 — a source that breaks must not cost the turn
            broken += 1
    return unreadable if broken >= len(own) else False


def _own_sources(ctx: "PipelineContext") -> "tuple[Callable[[], Any], ...]":
    """The turn's OWN two records, as readers nobody has called yet: the accumulator
    (`PipelineContext.turn_executions`) and the surviving attempt (``ego_result.tools_executed``).

    One definition for the two shapes the family needs: `_any_execution`, which asks a yes/no
    question of the records, and `executions_of`, which hands the records over."""
    return (lambda: getattr(ctx, "turn_executions", None) or [],
            lambda: getattr(getattr(ctx, "ego_result", None),
                            "tools_executed", None) or [])


def _consult_source(ctx: "PipelineContext") -> "tuple[Callable[[], Any], ...]":
    """The intra-turn consult's calls as a source for the walk — or NO source at all.

    ``consult_result is None`` does not mean "she executed nothing", it means NOBODY WAS
    CONSULTED — hence a tuple of zero or one source, so a consult that does not exist is not
    listed as one that reported. Said exactly, because the shape claims no more than it does:
    the two produce the same ANSWER here and always will, since this walk is existential and
    "no source" and "a source with nothing in it" both fail to satisfy ``hit``. The place where
    they are different ANSWERS is the judge (`SuperegoStage._format_consulted`), which must be
    able to tell "there was no second executor" from "the second executor came back with
    nothing" — one of those grounds a draft that says so and the other does not. This is where
    the fact is READ; that is where it is USED.

    The attribute read is inside the ``try`` for the reason `_committed_over` states: ``getattr``
    with a default swallows AttributeError and nothing else, so a duck-typed carrier whose
    ``consult_result`` is a property that RAISES would propagate straight through it.
    """
    try:
        res = getattr(ctx, "consult_result", None)
    except Exception:      # noqa: BLE001 — an unreadable carrier must not cost the turn
        return ()
    if res is None:
        return ()
    return (lambda: getattr(res, "tools_executed", None) or [],)


#: What makes two records the SAME call, for `executions_of`: every field a reader of the list may
#: ask about. The arguments are compared apart, whatever order their keys came in.
_CALL_FACTS = ("tool", "result", "ok", "error", "side_effect", "tool_mutating")

#: A field the record does not have. Not ``None``, which is a value a record may carry.
_ABSENT = object()

#: How much of the result the loose comparison reads (``executions_of(ctx, exact=False)``).
_RESULT_HEAD = 120


def _arguments_text(record: Any) -> str:
    args = getattr(record, "arguments", None)
    return repr(sorted(args.items())) if isinstance(args, dict) else repr(args)


def _call_identity(record: Any, *, exact: bool) -> "tuple[str, ...]":
    """What `executions_of` compares two records by. Never raises: a record that cannot be read
    is identified by the object itself, so it is kept and merged with nothing but itself."""
    itself = ("unreadable", str(id(record)))
    if exact:
        try:
            facts = tuple(repr(getattr(record, name, _ABSENT)) for name in _CALL_FACTS)
            return (_arguments_text(record), *facts)
        except Exception:      # noqa: BLE001 — a key must not cost the turn that asks for it
            return itself
    try:
        arguments = _arguments_text(record)
    except Exception:      # noqa: BLE001
        arguments = ""
    try:
        return (str(getattr(record, "tool", "")), arguments,
                str(getattr(record, "result", ""))[:_RESULT_HEAD])
    except Exception:      # noqa: BLE001
        return itself


def executions_of(ctx: "PipelineContext", *, exact: bool = True) -> "list[Any]":
    """EVERY execution record of this turn, once each — the LIST beside the predicates.

    The predicates above and below answer a question about the turn's records. A host that has
    to READ them (which row was booked, which value a tool returned) needs the records, and a
    host that assembles them on its own walks a union of its own. The two then disagree about
    the same turn as soon as one of them learns a source the other does not have. So the sources
    are the shared ones: the intra-turn consult (`_consult_source`) and the turn's own two
    records (`_own_sources`), with the same discipline, that a source which breaks says nothing.

    **The order is the order of time.** The consult runs before the executor's loop, so its calls
    come first; then the accumulator, then the surviving attempt. A reader for whom the LAST call
    wins depends on it.

    **A missing record is the dangerous error.** A rule that reads this list usually grants an
    exemption from it: the turn DID read, the turn DID write. A record left out takes that
    exemption away, and a true reply is corrected into a false one. So two records are merged
    only when they are the same call with the same outcome: the tool, the arguments, the whole
    result, ``ok``, ``error``, ``side_effect`` and ``tool_mutating``. That is what the copy of a
    call in the accumulator and in the surviving attempt looks like. A record that cannot be
    compared is kept.

    ``exact=False`` merges on the tool, the arguments and the first characters of the result.
    It is for a caller that already depends on that shorter list, and it is the unsafe choice:
    a call that FAILED hides the identical one that then worked when both left the same text, and
    of two reads that differ only near the end the second is lost. Only the literal ``False``
    selects it.

    Never raises. ``[]`` for a turn that executed nothing, and for a carrier nobody can read.
    """
    seen: "set[tuple[str, ...]]" = set()
    out: "list[Any]" = []
    for read in _consult_source(ctx) + _own_sources(ctx):
        try:
            records = list(read())
        except Exception:      # noqa: BLE001 — a source that breaks must not cost the turn
            continue
        for record in records:
            identity = _call_identity(record, exact=exact is not False)
            if identity not in seen:
                seen.add(identity)
                out.append(record)
    return out


def write_attempted_this_turn(ctx: "PipelineContext") -> bool:
    """Did this turn RUN a tool that changes things — whether or not the change stuck?

    The THIRD question in this family, and the one that separates *"nothing happened"* from
    *"we tried and it did not work"*. `committed_this_turn` and `wrote_for_the_contact` both
    conjoin ``ok``, so both answer False over a booking the server rejected AND over a turn
    that never called a writing tool at all. Those two are the same answer to a very different
    world, and one consumer needs them apart: the voice.

    Measured 2026-09-06 on the demo box, over a 1094-row snapshot of the production
    `turn_traces` (the box is live, so the denominator grows; 1049 of those rows are of a
    provable era under the `xmin` rewrite filter): 225 turns carry a judge rejection with
    NOTHING committed and not one call to a writing tool, and 9 of them shipped a reply
    telling the contact that the action they asked for could not be done — over a turn in
    which it was never attempted. An invented failure is a FALSE statement about the world
    said to a person, and they act on it: in the measured scenario the expense was simply
    never recorded, and the contact was told it had failed.

    **The predicate is about what was EXECUTED**, deliberately — not "the persona had writing
    tools on the table", not "the intent was ACTION_REQUEST". It reads the turn's execution
    records through the shared walk (`_any_execution`: the turn's own two lists, plus the
    intra-turn consult's when a specialist ran one) and counts a record when EITHER field says
    "this is a write":

      ``side_effect is True``    this CALL wrote (known after it ran). ``ok`` is NOT conjoined
                                 here: a write that FAILED is exactly the case this predicate
                                 exists to keep sayable.
      ``tool_mutating is True``  the TOOL is declared a writer (known per NAME, before the
                                 call). It carries the answer for a failed write under the
                                 dispatchers shipped since 2026-09-01, which stamp
                                 ``side_effect=False`` on their failure branch — see
                                 ``EgoStage._warn_if_effect_without_success``. ``None`` means
                                 nobody declared, and answers nothing.

    Reading BOTH is what makes it survive either dispatcher convention; reading only
    ``side_effect`` would call a rejected booking "never attempted" and gag the truthful
    report of it.

    **It leans toward "attempted", and that direction is the point.** A held proposal (gate B,
    gate C) is recorded with ``tool_mutating=True`` and therefore reads as attempted, and a
    carrier whose execution lists cannot be read at all answers True as well
    (``unreadable=True``). Both are the SAFE error: a False positive only leaves the voice with
    the wording it already had, while a False negative would forbid a turn from reporting a
    failure that really happened. Never widen it to make a rule fire more often — the whole
    reason this predicate exists is that a rule fired on the wrong turn and lied to a person.
    """
    return _any_execution(
        ctx, lambda t: getattr(t, "side_effect", False) is True
        or getattr(t, "tool_mutating", None) is True, unreadable=True)


def read_succeeded_this_turn(ctx: "PipelineContext") -> bool:
    """Did this turn LOOK SOMETHING UP and get an answer — with nothing failing on the way?

    The FOURTH question in this family, and the first one about reading. Its consumer is the
    voice: a turn whose lookup WORKED must not tell the contact that the lookup failed. That
    is the mirror of `write_attempted_this_turn`'s defect — there, a failure was invented over
    an action never tried; here, over a read that came back.

    **Two conditions, and the second one is what keeps this from becoming a muzzle.**

      1. at least one executed call is a SUCCESSFUL READ — ``ok is True`` and neither writing
         fact set (``side_effect``/``tool_mutating``), so a write is never counted as evidence
         that a lookup worked;
      2. NO executed record of the turn FAILED. One failed call is enough to make "I could not
         get that" a TRUE sentence about *that* call, and a rule that fires next to a true
         sentence is a rule that will delete it.

    Measured 2026-09-18 over 218 production turns carrying a judge block (the ``xmin`` rewrite
    filter applied, the rehearsal tenant excluded). The shape this predicate gates — a turn
    that read successfully, was rejected, and delivered a failure sentence — is **13** turns;
    4 are the canonical exhaustion handoff and 9 are other sentences. Classified one by one
    against their traces, those 9 are **5 honest capability limits** (ids 360, 362, 366, 467,
    661 — e.g. "I have no access to financial information" from a persona whose twenty tools
    include no financial one), **3 honest empty reads** (ids 859, 1039, 1754 — a directory
    lookup that returned three names and not the one asked for; a summary returning
    ``Income R$0,00 (0 entries)``), **1 undecidable** (id 855: the persisted result is
    truncated at 246 chars, so whether the named resource was in it cannot be read off the
    trace — it is left unclassified rather than forced) and **ZERO falsehoods**.

    So eight of those nine are replies a broad prohibition would have DELETED, every one of
    them true. That is why this predicate only ever opens the DOOR: what it gates is a clause
    scoped to *a resource the executor data actually contains*, and the two classes above are
    carved out of that clause in so many words. The predicate is the cheap, deterministic half;
    the containment question ("is the thing they were told about IN the data") is the model's,
    because it is the only reader that can ask it.

    **The unreadable direction is FALSE, and that is the same principle as
    `write_attempted_this_turn`'s ``True``, not its opposite.** Both say: a carrier this rule
    cannot read leaves the prompt exactly as it was. There, the rule is suppressed by answering
    True; here, by answering False. The constant differs because the polarity does; the rule
    does not.

    It is carried TWICE, and that is recorded rather than tidied away: question 1 short-circuits
    an unreadable carrier to ``False`` before question 2 is ever asked, so question 2's
    ``unreadable=False`` is unreachable from this function today. It is written anyway because
    it is the right answer to ITS OWN question — *"is there a successful read here"* over a
    carrier nobody can read is No — and because the alternative is a call whose parameter is
    correct only by virtue of the line above it. The cost is honest and stated in
    ``test_an_unreadable_carrier_leaves_the_behaviour_exactly_as_it_was``: no SINGLE mutation of
    this function turns that test red, because either question alone still answers False.
    """
    if _any_execution(ctx, lambda t: getattr(t, "ok", None) is not True, unreadable=True):
        return False
    return _any_execution(
        ctx, lambda t: getattr(t, "ok", None) is True
        and getattr(t, "side_effect", False) is not True
        and getattr(t, "tool_mutating", None) is not True, unreadable=False)


def _declared_source_reads(ctx: "PipelineContext") -> "list[str]":
    """The host's ``metakeys.SOURCE_READS`` as a sorted list of names, or ``[]``.

    A bare ``str`` is ONE name. Iterating it would turn ``"consult_documents"`` into single
    letters, and none of them would ever match. Anything that is not a string or a
    list/tuple/set of strings reads as "nothing declared". Sorted, so every worker names the
    tools in the same order whatever container the host used.
    """
    declared = (getattr(ctx, "metadata", None) or {}).get(_SOURCE_READS)
    if isinstance(declared, str):
        declared = (declared,)
    if not isinstance(declared, (list, tuple, set, frozenset)):
        return []
    return sorted({n.strip() for n in declared if isinstance(n, str) and n.strip()})


def source_reads_not_called(ctx: "PipelineContext") -> "list[str]":
    """The declared source reads the executor was OFFERED and never used, or ``[]``.

    The FIFTH question in this family, and the second one about reading. The first,
    `read_succeeded_this_turn`, asks whether a lookup WORKED. This one asks whether the lookup
    the answer depends on was ever MADE. A draft that says *"there is no record of X"* is a
    claim about the business's sources, and it is only a claim somebody checked if one of them
    was asked.

    Three inputs, and each one comes from the layer that owns it:

      * WHICH tools are source reads: ``metakeys.SOURCE_READS``, declared by the host from its
        catalog. The core never guesses it from a tool's name.
      * WHAT was on the table: ``ego_result.tools_offered``, the surface the rejected pass saw
        after every mask. A source the persona does not have is never owed.
      * WHAT was called: the shared walk (`_any_execution`), which covers the turn's own two
        lists and the consulted specialist's record. A specialist who read the documents
        mid-turn did the reading, so it is not owed a second time.

    It is ALL OR NOTHING on the called side. If ANY declared source read was called on any
    pass, the answer is ``[]``, even when another declared one was not. The executor looked in
    a source, so what it drafted is a reading of that source, which is not the defect. ``ok`` is
    deliberately absent too. A read that FAILED or came back empty was still made. A re-run
    would only repeat a call the trace already shows, and "nothing relevant" is a true answer.

    **It leans towards "called", and that is the family's rule about new restrictions.** A
    turn whose own record cannot be read answers ``[]`` (``unreadable=True`` on the walk), and so
    does any carrier that raises. The consumer grants an extra executor pass on a non-empty
    answer, so an unreadable turn is left exactly as it was: one pass, as today.

    Returned sorted, so a sentence naming the tools reads the same on every worker.
    """
    try:
        declared = _declared_source_reads(ctx)
        if not declared:
            return []
        wanted = set(declared)
        if _any_execution(ctx, lambda t: getattr(t, "tool", None) in wanted, unreadable=True):
            return []
        offered = getattr(getattr(ctx, "ego_result", None), "tools_offered", None) or []
        on_table = {str(n) for n in offered}
        return [n for n in declared if n in on_table]
    except Exception:      # noqa: BLE001 — an unreadable carrier must not cost the turn
        return []


def _committed_over(ctx: "PipelineContext", keep: "Callable[[str], bool]") -> bool:
    """The commit walk, with a filter on the tool NAME.

    Both commit predicates read the SAME sources with the SAME failure discipline; only the set
    of tools they count differs. The EXECUTION sources are `_any_execution`'s — the turn's own
    two lists plus the intra-turn consult's, so a source added there is a source added to both
    predicates and to `write_attempted_this_turn`, in one edit. The host's DECLARATION is here
    instead because only a commit can be declared after the fact.
    """
    if _any_execution(ctx, lambda t: call_committed(t)
                      and keep(str(getattr(t, "tool", "") or ""))):
        return True
    try:
        # The attribute read is INSIDE the try on purpose: `getattr` with a default swallows
        # AttributeError and nothing else, so a carrier whose `metadata` is a property that
        # RAISES would propagate straight through it — the same hole `_turn_metrics` documents
        # in the host. A predicate this many layers trust must never be the reason a turn is lost.
        return bool(getattr(ctx, "metadata", None).get(_PRIOR_ATTEMPT_COMMITTED))  # type: ignore[union-attr]
    except Exception:      # noqa: BLE001
        return False


def wrote_for_the_contact(ctx: "PipelineContext") -> bool:
    """Did this turn change something the CONTACT can see?

    The OTHER question `committed_this_turn` was answering without saying so. They differ on
    exactly one class of tool — the ones that move the conversation between OUR personas — and
    the difference is not cosmetic: on 2026-09-01 a turn promised to delete a ledger entry,
    deleted nothing, ran `transfer_persona` as its only side-effecting call, and told the
    ledger's `committed` stamp that it had written.

    **Which predicate a caller wants depends on what it does with the answer**, and the two
    populations are real, not hypothetical:

      * *"did the contact's world change?"* — this one. The ledger stamp, the anti-fabrication
        net, the voice cues, the streak caps (whose comment says replacing the reply would hide
        a write from the contact), soma's commit gate.
      * *"did anything happen that makes REPEATING unsafe?"* — `committed_this_turn`. The
        semantic cache and the two repair guards. **A transfer belongs there**: a cached reply
        replayed without it promises the contact a handoff that never happens, which is the
        same defect as the ledger's, pointing the other way.

    **The callers are NOT counted here, on purpose.** They live in `cogno-host` and
    `cogno-soma`, which depend on this repo and not the other way round, so nothing here can
    count them, and no test pins this list (the host pins `committed_this_turn`'s enumeration
    only). A count written by hand in this paragraph went stale as soon as the host added
    callers. The current list is the code: search both repos for `wrote_for_the_contact`. What
    follows is HISTORY, not an inventory: the callers that moved off `committed_this_turn` when
    the enumeration split on 2026-09-01, each of them WRONG before the move:

      * the ledger stamp (`trace.py::guard_outcomes`) — the defect that started this: a turn
        whose only side-effecting call was a transfer told the ledger it had written;
      * the anti-fabrication net (`grounding.py::_turn_committed`);
      * the two streak caps (`service.py::_apply_repeat_streak`, `::_apply_grounding_streak`),
        whose own comment says replacing the reply would hide a write from the contact;
      * the two voice policies (`emotion.py::_wrote_something`,
        `delivery.py::_completed_something_real`) — a lift for something real being done;
      * soma's commit gate (`pipeline.py::run_turn`), which keeps a conversation alive rather
        than dead-ending in a handoff when nothing was actually committed.

    The excluded set is HOST-DECLARED (``mk.ROUTING_ONLY_TOOLS``) because only the host knows
    which of its tools are routing — the same reason, and the same channel, as
    ``mk.PRIOR_ATTEMPT_COMMITTED`` two paragraphs down in that predicate.

    **Absent metadata means this answers exactly like `committed_this_turn`**, and that default
    is not caution: it is the only one available. The same value is RIGHT for one consumer and
    WRONG for another, so there is no filter that could be applied by default to all of them.

    KNOWN GAP, and it is named rather than papered over: the third source
    (``PRIOR_ATTEMPT_COMMITTED``) is a bare bool the host declares, carrying no tool name — so
    it CANNOT be filtered here. It is honoured anyway, because dropping it would lose a REAL
    write whose own record died with its context, and losing a real write is the failure this
    whole family exists to prevent. The fix belongs where that bool is computed.
    """
    try:
        raw = (getattr(ctx, "metadata", None) or {}).get(_ROUTING_ONLY_TOOLS) or ()
        routing = frozenset(str(x) for x in raw)
    except Exception:      # noqa: BLE001 — an unusable declaration must not cost the turn
        routing = frozenset()
    if not routing:
        return committed_this_turn(ctx)
    return _committed_over(ctx, lambda name: name not in routing)


class PipelineContext(BaseModel):
    """Carrier object that flows through the entire pipeline carrying intermediate results."""
    user_input: str
    force_language: Optional[str] = None
    
    # Results populated by stages
    noumeno: Optional[NoumenoResult] = None
    intent: Optional[IntentResult] = None
    id_result: Optional[IdResult] = None
    ego_result: Optional[EgoResult] = None
    # The intra-turn CONSULT: a SECOND persona's `EgoStage` run, inside THIS turn, when the hub
    # asks a specialist and consolidates the answer into its own reply. The tools she ran are
    # this turn's tools — so every predicate in the `committed_this_turn` family reads this
    # carrier as one of the turn's execution sources (`_any_execution`), and the judge is shown
    # what she executed under her own heading (`SuperegoStage._format_consulted`). Without that
    # the hub's turn reports half of itself: a write the specialist landed reads as a turn that
    # never wrote, and the judge weighs a draft against an execution it cannot see.
    #
    # ``Optional[EgoResult]`` and NOT a bare ``list[ToolExecution]``, and the difference is the
    # whole point: ``None`` says NOBODY WAS CONSULTED, while an `EgoResult` whose trace is empty
    # says a specialist WAS consulted and executed nothing. A list collapses those two into
    # ``[]`` — and they are opposite facts for the judge, which must be able to tell "there was
    # no second executor" from "the second executor came back with nothing". `cogno-host`'s
    # trace reader already depends on exactly this (`_consult_section`: ``ran = res is not
    # None``); the same rule, one carrier.
    #
    # It is the CONSULT's own trace, not a merge: provenance travels with the data (a hub that
    # presents a specialist's read as its own action is the fabrication path this repo already
    # has a diagnosis for).
    #
    # **That sentence is true of THIS CARRIER and of the judge prompt built from it, and it is
    # not a system-wide guarantee — the difference is written here because a reader of this repo
    # alone would draw the stronger conclusion.** Downstream, `cogno-host`'s
    # `company_focus.executions_of` merges this trace, `turn_executions` and the surviving
    # attempt into ONE flat list, and `grounding._tool_calls` builds its records from it with no
    # persona field at all — so every anti-fabrication net grants the hub its exemptions off
    # calls the specialist made. Keeping the distinction here is what makes fixing that
    # POSSIBLE; it is not the same as it being fixed. `docs/NETWORK_PERSONA_CHANNEL.md` §1.4. An orchestrator that also appends her calls to `turn_executions` is
    # harmless — the walk is a union and `any()` does not count — but it is not required, and
    # keeping them here is what lets a trace tell her calls from a discarded attempt's.
    #
    # Cost rides on `retry_metrics` (the existing seam for a call that owns no canonical slot,
    # already carrying the scope guard and every judge attempt), NOT on a sixth stage slot: the
    # consult is a second EXECUTOR, not a sixth stage, and `stage_metrics` is an enumeration of
    # stages that every reader of `seq` depends on.
    consult_result: Optional[EgoResult] = None
    superego_result: Optional[SuperegoResult] = None
    drift: Optional[DriftMetrics] = None
    # EVERY tool this turn executed, across every correction attempt — `ego_result` holds only
    # the attempt that SURVIVED (an orchestrator replaces it on each retry), and a write does
    # not un-happen because a later attempt only read. Six consumers were reading the survivor
    # as if it were the turn (measured 2026-08-20): the fail-closed handoff, the response
    # cache, the host's two double-commit guards, the reminder/notification producers and the
    # anti-fabrication backstop — so a write from a judge-rejected attempt could be committed
    # a SECOND time, cached as a read, left without its reminder, and have the truthful reply
    # that mentioned it rewritten into a denial.
    #
    # The orchestrator appends; stages never read this (they see their own `ego_result`). Use
    # `committed_this_turn(ctx)` for the "did anything change?" question — the definition of
    # a commit lives in ONE place because three repos must agree on it.
    turn_executions: list[ToolExecution] = Field(default_factory=list)
    
    # Custom metadata for the host to pass/read business or infra context
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    # Control info — terminal signal for the host (see vocab.VALID_STOP_REASONS).
    stop_reason: str = "completed"
    # Escalation signal: the core sets this (e.g. host on retry exhaustion, or a
    # confidence-floor trigger) and the HOST performs the actual handoff to a
    # human. Pairs with stop_reason="human_handoff".
    needs_handoff: bool = False
    
    # Accumulators
    retry_metrics: list[StageMetrics] = Field(default_factory=list)

    @property
    def noumeno_metrics(self) -> Optional[StageMetrics]:
        return self.noumeno.metrics if self.noumeno else None

    @property
    def ner_metrics(self) -> Optional[StageMetrics]:
        return self.intent.metrics if self.intent else None

    @property
    def id_metrics(self) -> Optional[StageMetrics]:
        return self.id_result.metrics if self.id_result else None

    @property
    def ego_metrics(self) -> Optional[StageMetrics]:
        return self.ego_result.metrics if self.ego_result else None

    @property
    def superego_metrics(self) -> Optional[StageMetrics]:
        return self.superego_result.metrics if self.superego_result else None

    @property
    def stage_metrics(self) -> list[StageMetrics]:
        base = [self.noumeno_metrics, self.ner_metrics, self.id_metrics,
                self.ego_metrics, self.superego_metrics]
        return [m for m in base if m is not None] + self.retry_metrics

    @property
    def total_tokens(self) -> int:
        """Total tokens across all stages, including embedding tokens."""
        return sum(m.tokens_total for m in self.stage_metrics)

    @property
    def total_llm_tokens(self) -> int:
        """LLM generate tokens only (prompt + completion), excluding embeddings."""
        return sum(m.tokens_in + m.tokens_out for m in self.stage_metrics)

    @property
    def total_embedding_tokens(self) -> int:
        """Tokens consumed by embedding calls across all stages."""
        return sum(m.embedding_tokens for m in self.stage_metrics)

    @property
    def total_elapsed_ms(self) -> float:
        return sum(m.elapsed_ms for m in self.stage_metrics)
