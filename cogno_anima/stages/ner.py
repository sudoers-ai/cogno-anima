from __future__ import annotations

import re
import time
import json
import logging
from pathlib import Path
from typing import Any, Optional

from cogno_anima import metakeys as mk
from cogno_anima.types import PipelineContext, NoumenoResult, IntentResult, StageMetrics
from cogno_synapse import LLMBackend
from cogno_anima.prompts import load_prompt, prompt_digest
from cogno_anima.utils import (DEFAULT_CONFIDENCE, generate_json_resilient,
                               parse_json_object)
from cogno_anima.security.pii import (
    VALID_PII_TYPES,
    compute_pii_risk,
    filter_uncontextualized_dob,
    normalize_pii_types,
)
from cogno_anima.repairs import (COERCED, CUT, DEFAULT, FALLBACK, FENCE_OR_THINK_STRIPPED,
                                 NER_REPAIR_FIELDS, NULL_FIELD, SALVAGED_OBJECT, STRING_BOOL,
                                 RepairLog, asked_ner_fields, spelled_boolean)
from cogno_anima.security.detector import PiiDetector, default_detector
from cogno_anima.errors import StageParseError

# Closed vocabularies live in cogno_anima.vocab (single source of truth) and are
# re-exported here for backward compatibility. The prompt enumerates the same
# values; tests/unit/test_pipeline.py enforces prompt↔vocab alignment.
from cogno_anima.vocab import (  # noqa: F401
    VALID_INTENTS, VALID_SENTIMENTS, VALID_TEMPORAL, VALID_TRIAD,
    VALID_MODALITY, VALID_SPEECH_ACTS, VALID_PAROLE, VALID_MANDATORY,
    VALID_ARISTOTELIAN, NER_KNOWLEDGE_DOMAINS, FALLBACK_DOMAIN,
)

logger = logging.getLogger("cogno_anima.ner")

STAGE_NAME = "ner"


def carried_domains(active_domains: Optional[list[str]]) -> list[str]:
    """The prior turn's domains, minus the ones that carry no subject.

    ``FALLBACK_DOMAIN`` ("GENERAL") is what the prompt tells the model to answer when
    nothing fits, so it records that NO domain was identified. Rendering it into the
    next turn's ``ACTIVE DOMAINS`` line states that absence as if it were an
    affirmation, and the model reads that line as an anchor rather than as context.

    Measured 2026-09-02 (`openai:gpt-4o-mini`, temperature 0.0, N=20, the same frozen
    NOUMENO output in every draw — only this line varies):

        "Registra uma compra de R$ 100,00 de supermercado"
            no ACTIVE DOMAINS line        → FINANCE  8/20
            ACTIVE DOMAINS: GENERAL       → FINANCE  0/20
            ACTIVE DOMAINS: FINANCE       → FINANCE 20/20
        "Qual o total das despesas?"
            no ACTIVE DOMAINS line        → FINANCE 20/20
            ACTIVE DOMAINS: GENERAL       → FINANCE  0/20
            ACTIVE DOMAINS: FINANCE       → FINANCE 20/20

    A greeting is classified GENERAL, so every conversation that opens with one seeded
    the carry with an absence and the next turn was born anchored: 388 of the 493 turn
    traces in the reference deployment (78.7%) are ``["GENERAL"]``, 275 of the
    turn-to-turn transitions are ``["GENERAL"] → ["GENERAL"]``.

    The carry itself is NOT the defect and is left intact — it is what keeps "and the
    month's total?" on the previous subject. Only the value that means "no subject"
    stops travelling; a real domain still crosses (20/20, unchanged), and a mixed
    ``["FINANCE", "GENERAL"]`` carry crosses as ``FINANCE`` alone instead of
    re-emitting the GENERAL that kept it alive.

    Rejected alternative, also measured: keeping the line and rendering it as
    non-binding ("previous turn's classification — background context only, NOT a
    constraint on this message", and a second, blunter wording). Both left the anchor
    exactly where it was — 0/20 on BOTH sentences, i.e. no movement at all against the
    0/20 baseline. It is the presence of the token that anchors, not its framing.
    """
    return [d for d in (active_domains or []) if d != FALLBACK_DOMAIN]


# Aliases mapping common LLM deviations onto the canonical closed list above.
# Every target value MUST be a member of NER_KNOWLEDGE_DOMAINS.
_DOMAIN_ALIASES: dict[str, str] = {
    # LAW
    "LEGAL": "LAW", "JURIDICAL": "LAW", "LEGISLATION": "LAW", "POLITICS": "LAW",
    # HEALTH
    "MEDICINE": "HEALTH", "MEDICAL": "HEALTH", "PHARMACY": "HEALTH",
    "PSYCHOLOGY": "HEALTH",
    # SCIENCE (math collapses into SCIENCE — there is no MATH domain)
    "ENGINEERING": "SCIENCE", "BIOLOGY": "SCIENCE", "PHYSICS": "SCIENCE",
    "CHEMISTRY": "SCIENCE", "ASTRONOMY": "SCIENCE", "ENVIRONMENT": "SCIENCE",
    "ECOLOGY": "SCIENCE", "CLIMATE": "SCIENCE",
    "MATH": "SCIENCE", "MATHEMATICS": "SCIENCE", "ARITHMETIC": "SCIENCE",
    "ALGEBRA": "SCIENCE", "GEOMETRY": "SCIENCE",
    # FINANCE (crypto collapses into FINANCE — there is no CRYPTO domain)
    "ECONOMICS": "FINANCE", "INVESTING": "FINANCE", "BANKING": "FINANCE",
    "CRYPTO": "FINANCE", "BLOCKCHAIN": "FINANCE", "DEFI": "FINANCE", "NFT": "FINANCE",
    # TECH
    "PROGRAMMING": "TECH", "SOFTWARE": "TECH", "HARDWARE": "TECH", "GAMING": "TECH",
    # TRAVEL
    "TOURISM": "TRAVEL",
    # CULTURE
    "SPORTS": "CULTURE", "MUSIC": "CULTURE", "ART": "CULTURE", "RELIGION": "CULTURE",
    "FOOD": "CULTURE", "COOKING": "CULTURE", "NUTRITION": "CULTURE", "RECIPES": "CULTURE",
    # EDUCATION
    "LANGUAGE": "EDUCATION",
    # GENERAL fallback
    "OTHER": "GENERAL",
}

# Fallback from a cognitive mandatory tag to a knowledge domain when the LLM
# omits `domains` entirely. Targets MUST be members of NER_KNOWLEDGE_DOMAINS.
_TAG_TO_DOMAIN: dict[str, str] = {
    "NER.MATH": "SCIENCE",
    "NER.SYSTEM": "TECH",
    "NER.ANALYSIS": "SCIENCE",
}


# The caps `_build` cuts to — named because two readers need them: the cut itself and the
# `cut:<field>` mark that says a cut happened (`_reply_repairs`). One number, two uses.
_MAX_MANDATORY_TAGS = 3
_MAX_ARISTO_CHARS = 40
_MAX_GOAL_CHARS = 80
_MAX_CAUSAL_ITEMS, _MAX_CAUSAL_CHARS = 4, 60
_MAX_PHRASE_ITEMS, _MAX_PHRASE_CHARS = 4, 40        # negation, constraints
_MAX_VERBS = 5

# field -> (closed vocabulary, may the prompt's `null` stand for "none"?)
_ENUM_FIELDS: "dict[str, tuple[set[str], bool]]" = {
    "intent_class": (VALID_INTENTS, False),
    "sentiment": (VALID_SENTIMENTS, False),
    "temporal_class": (VALID_TEMPORAL, False),
    "triad_signal": (VALID_TRIAD, False),
    "parole": (VALID_PAROLE, True),
    "modality": (VALID_MODALITY, True),
    "speech_act": (VALID_SPEECH_ACTS, True),
}
# field -> (max items, max chars per item)
_PHRASE_LISTS: "dict[str, tuple[int, int]]" = {
    "causal_chain": (_MAX_CAUSAL_ITEMS, _MAX_CAUSAL_CHARS),
    "negation": (_MAX_PHRASE_ITEMS, _MAX_PHRASE_CHARS),
    "constraints": (_MAX_PHRASE_ITEMS, _MAX_PHRASE_CHARS),
    "verbs": (_MAX_VERBS, _MAX_PHRASE_CHARS),
}
_FLAGS = ("context_dependent", "is_composite", "is_sequential")
# Every field the stage reads, which is every field the default prompt asks for.
_EVERY_FIELD = frozenset(NER_REPAIR_FIELDS[DEFAULT])


def _iterable_or_absent(value: Any) -> Any:
    """``value`` as the stage iterates it — ``[]`` for a JSON value that cannot be iterated.

    JSON has four such values: ``null``, a number, ``true`` and ``false``. In ``mandatory_tags``
    and ``pii`` they ended the turn with a ``TypeError`` (``for t in None``) — not a
    ``StageParseError``, and over a reply whose other fields were usable (14 of 603 replies in
    the 0.1.9 sweep). They now read as the absent key always did. The marks say which:
    ``null_field:<field>`` for a ``null``, ``coerced:<field>`` for the others
    (:func:`_reply_repairs`). A string or an object is returned as it was: what the stage made
    of those before, it still makes."""
    return [] if value is None or isinstance(value, (bool, int, float)) else value


def _usable_phrase(item: object) -> bool:
    return isinstance(item, str) and bool(item.strip())


def _reply_repairs(data: dict, log: RepairLog, asked: "frozenset[str]" = _EVERY_FIELD) -> None:
    """Record what ``IntentAnalyzer._build`` has to repair in the fields of the model's object.

    ``asked`` is what the prompt asks for: a key that is absent is a repair only when it is there.
    A field nobody asked for and the model wrote all the same is held to the same rules as any.

    It DECIDES NOTHING: ``_build`` reads and sanitises every field exactly as it always did,
    and this function only says which of those reads did not keep what the model wrote. The
    rule for ``coerced`` is the strict one — would a closed enumeration have refused this
    value? — so a lower-case or aliased member is a mark even though ``_build`` recovers it.
    Pure; never raises — a count must not cost a turn. See :mod:`cogno_anima.repairs`.
    """
    try:
        for name in NER_REPAIR_FIELDS[DEFAULT]:
            if name not in data and name in asked:
                log.field(DEFAULT, name)
        for name in NER_REPAIR_FIELDS[NULL_FIELD]:
            if name in data and data[name] is None:
                log.field(NULL_FIELD, name)

        for name, (vocabulary, _nullable) in _ENUM_FIELDS.items():
            value = data.get(name)
            if value is not None and not (isinstance(value, str) and value in vocabulary):
                log.field(COERCED, name)

        value = data.get("confidence")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not 0.0 <= value <= 1.0):
            log.field(COERCED, "confidence")

        value = data.get("entities")
        if value is not None:
            if not isinstance(value, dict):
                log.field(COERCED, "entities")
            else:
                for key in ("people", "objects", "concepts"):
                    items = value.get(key, [])
                    if not isinstance(items, list) or not all(_usable_phrase(i) for i in items):
                        log.field(COERCED, "entities")

        value = data.get("location")
        if value is not None and not isinstance(value, str):
            log.field(COERCED, "location")

        value = data.get("mandatory_tags")
        if value is not None:
            if not isinstance(value, list) or not all(
                    isinstance(t, str) and t in VALID_MANDATORY for t in value):
                log.field(COERCED, "mandatory_tags")
            if isinstance(value, list) and sum(
                    1 for t in value if isinstance(t, str)
                    and t.upper().split(".")[-1] in VALID_MANDATORY) > _MAX_MANDATORY_TAGS:
                log.field(CUT, "mandatory_tags")

        value = data.get("aristotelian")
        if value is not None:
            if not isinstance(value, dict) or not all(
                    isinstance(k, str) and k in VALID_ARISTOTELIAN and _usable_phrase(v)
                    for k, v in value.items()):
                log.field(COERCED, "aristotelian")
            if isinstance(value, dict):
                for key, text in value.items():
                    # only an entry `_build` KEEPS can be cut
                    if str(key).upper() not in VALID_ARISTOTELIAN or not _usable_phrase(text):
                        continue
                    text = text.strip()
                    tail = text.split(" | ", 1)[1].strip() if " | " in text else text
                    if len(tail) > _MAX_ARISTO_CHARS:
                        log.field(CUT, "aristotelian")

        value = data.get("domains")
        if value is not None and (not isinstance(value, list) or not all(
                isinstance(d, str) and d in NER_KNOWLEDGE_DOMAINS for d in value)
                or len(set(value)) != len(value)):
            log.field(COERCED, "domains")

        value = data.get("goal")
        if value is not None and not isinstance(value, str):
            log.field(COERCED, "goal")
        if isinstance(value, str) and len(value.strip()) > _MAX_GOAL_CHARS:
            log.field(CUT, "goal")

        for name, (max_items, max_chars) in _PHRASE_LISTS.items():
            value = data.get(name)
            if value is None:
                continue
            if not isinstance(value, list) or not all(_usable_phrase(i) for i in value):
                log.field(COERCED, name)
            if isinstance(value, list):
                kept = [i.strip() for i in value if _usable_phrase(i)]
                if len(kept) > max_items or any(len(i) > max_chars for i in kept[:max_items]):
                    log.field(CUT, name)

        for name in _FLAGS:
            value = data.get(name)
            if value is None or isinstance(value, bool):
                continue
            log.field(STRING_BOOL if spelled_boolean(value) else COERCED, name)

        value = data.get("pii")
        if value is not None and (not isinstance(value, list) or not all(
                isinstance(t, str) and t in VALID_PII_TYPES for t in value)):
            log.field(COERCED, "pii")
    except Exception:  # noqa: BLE001 — a mark is telemetry; the classification is the product
        logger.warning("stage=ner event=repair_marks_failed — the turn continues")


def _canonical_domains(raw: object) -> list[str]:
    """Normalize aliases, filter against the closed list, dedupe preserving order."""
    result: list[str] = []
    if isinstance(raw, list):
        for d in raw:
            if not isinstance(d, str):
                continue
            canonical = _DOMAIN_ALIASES.get(d.upper().strip(), d.upper().strip())
            if canonical in NER_KNOWLEDGE_DOMAINS and canonical not in result:
                result.append(canonical)
    return result


def make_tag(domain: str, name: str) -> str:
    """Gera uma tag namespaced."""
    return f"{domain}.{name}"


# Strong anaphoric back-references — forms that almost always continue a prior
# topic by pointing at entities mentioned earlier ("deles, qual o mais usado?").
# Used as a deterministic fallback for `context_dependent`: small LLMs frequently
# leave it False on these, which starves the ID stage's anaphoric continuity
# fast-path. Conservative on purpose (plural "of them" forms + "the same"), so it
# only ever flips False→True and won't mask a genuine topic change.
_ANAPHORA_RE = re.compile(
    r"\b(deles|delas|desses|dessas|destes|destas|daqueles|daquelas|"
    r"disso|nisso|neles|nelas|os mesmos|as mesmas|o mesmo|a mesma|"
    r"of them|of those|of these|the same|that one)\b",
    re.IGNORECASE,
)


def _has_anaphora(*texts: str) -> bool:
    """True if any text carries a strong anaphoric back-reference marker."""
    return any(bool(t) and _ANAPHORA_RE.search(t) is not None for t in texts)


class IntentAnalyzer:
    """
    IntentAnalyzer — NER Stage (Semantic Analysis).
    """
    name = STAGE_NAME

    def __init__(
        self,
        backend: Optional[LLMBackend] = None,
        prompts_dir: Optional[Path] = None,
        system_prompt_name: str = "system.txt",
        pii_detector: Optional[PiiDetector] = None,
    ):
        self._backend = backend
        # Deterministic PII backstop, unioned with the LLM's pii list. Defaults to
        # Brazil + international; pass a custom PiiDetector to add country packs.
        self._pii_detector = pii_detector or default_detector()

        # Load prompts
        self._system = load_prompt("ner", system_prompt_name, prompts_dir=prompts_dir)
        # A prompt chosen BY NAME has to be there. `load_prompt` answers "" for a missing file,
        # and a stage built on that sends an EMPTY system prompt every turn and says nothing.
        # The default name keeps that tolerance: a host may pass a `prompts_dir` that has no NER
        # template. The message is the stage and the file name, never a folder and never a text.
        if system_prompt_name != "system.txt" and not self._system:
            raise ValueError(f"{STAGE_NAME}: the system prompt {Path(system_prompt_name).name!r} "
                             "is missing or has no text")
        # What this text asks the model for. A text that names no field at all (a `prompts_dir` with
        # no NER template) does not say what it leaves out, so every one is taken as asked: an empty
        # reply to an empty prompt has to go on showing in the marks.
        self._asked = asked_ner_fields(self._system) or _EVERY_FIELD
        self._user_tpl = load_prompt("ner", "user.txt", prompts_dir=prompts_dir)
        # This stage's own prompt identity — see `prompt_digest`. Computed once: the
        # templates are fixed per instance, so a constant is not re-hashed every turn.
        self._prompt_sha = prompt_digest(self._system, self._user_tpl)

    async def process(self, ctx: PipelineContext, llm: LLMBackend) -> PipelineContext:
        """
        Runs the NER stage on the PipelineContext.
        """
        if not ctx.noumeno:
            raise ValueError("NoumenoResult must be populated before running IntentAnalyzer")

        prior_goal = ctx.metadata.get(mk.LAST_GOAL)
        active_domains = ctx.metadata.get(mk.ACTIVE_DOMAINS)
        turn_number = ctx.metadata.get(mk.TURN_NUMBER)

        intent = await self.analyze(
            noumeno=ctx.noumeno,
            prior_goal=prior_goal,
            active_domains=active_domains,
            turn_number=turn_number,
            llm=llm,
        )

        ctx.intent = intent
        logger.info(
            "stage=ner event=done intent=%s sentiment=%s pii_risk=%s domains=%s composite=%s",
            intent.intent_class, intent.sentiment, intent.pii_risk,
            intent.domains, intent.is_composite,
        )
        return ctx

    async def analyze(
        self,
        noumeno: NoumenoResult,
        prior_goal: Optional[str] = None,
        active_domains: Optional[list[str]] = None,
        turn_number: Optional[int] = None,
        llm: Optional[LLMBackend] = None,
    ) -> IntentResult:
        """
        Analyze the NoumenoResult and extract the structured IntentResult.

        The IntentResult's language (`langue`) is ALWAYS inherited from
        `noumeno.language` — the NER never re-detects language nor uses the
        `langue` returned by the LLM.
        """
        backend = llm or self._backend
        if not backend:
            raise ValueError("LLMBackend must be provided either at init or analyze call")

        # 1. Subject Continuity / Shift Context Rules
        #    If the subject changed, all prior context is cleared before
        #    building the prompt.
        if noumeno.change_subject:
            prior_goal_line = ""
            domain_context_line = ""
            turn_context_line = ""
            # The THREAD's continuity — prior goal, active domains, turn number — is rightly
            # dropped on a subject change: those describe what the conversation WAS about.
            # `context_turn` is not about the thread. It describes THIS utterance in light of
            # what the assistant just said, and even a topic-changing message is read against
            # that. Dropping it here was the second of two discards (NOUMENO does the first),
            # and it is what left the NER interpreting a bare sentence with no anchor.
            context_turn = noumeno.context_turn
        else:
            context_turn = noumeno.context_turn
            prior_goal_line = f"PRIOR GOAL: {prior_goal}" if prior_goal else ""
            carried = carried_domains(active_domains)
            domain_context_line = f"ACTIVE DOMAINS: {', '.join(carried)}" if carried else ""
            turn_context_line = f"TURN: {turn_number}" if turn_number is not None else ""

        # 2. Format the user prompt
        prompt = self._user_tpl.format(
            original_input=noumeno.original,
            noumeno_output=noumeno.rewritten,
            context_turn=context_turn,
            prior_goal_line=prior_goal_line,
            domain_context_line=domain_context_line,
            turn_context_line=turn_context_line,
        )

        # 3. Execute the LLM call. A response cut mid-stream buys exactly one more attempt
        #    (see generate_json_resilient); anything else raises on the first, as before.
        t0 = time.perf_counter()
        raw_response = ""
        # What this stage has to REPAIR in the model's reply — counted, never acted on
        # (`cogno_anima.repairs`).
        repairs = RepairLog(STAGE_NAME)

        def _decode_capturing(raw: str) -> dict:
            nonlocal raw_response
            raw_response = raw
            return self._decode(raw, repairs)

        (data, tokens_in, tokens_out, cached_tokens,
         fingerprint, served_model) = await generate_json_resilient(
            backend, self._system, prompt, _decode_capturing, stage=STAGE_NAME,
            repairs=repairs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        metrics = StageMetrics(
            stage=STAGE_NAME,
            elapsed_ms=round(elapsed_ms, 2),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            # A SUBSET of tokens_in, already counted in it — the provider's own prompt cache.
            cached_tokens=cached_tokens,
            # WHO answered — last call wins if the truncation retry ran.
            system_fingerprint=fingerprint,
            served_model=served_model,
            # The layer that AUTHORS a text owns its identity: this stage loads its own
            # templates, so nobody upstream can name them. Same rule that makes the EGO stamp
            # its own `attempt`. Computed once at construction — the templates are fixed per
            # instance — so a per-turn cost is not paid for a constant.
            prompt_sha=self._prompt_sha,
            model=backend.model,
        )

        # 4. Parse the response. Language is inherited from NOUMENO, never the LLM.
        #    PII is detected on the ORIGINAL text (not the rewrite, which may mask it).
        return self._build(data, raw_response, metrics, language=noumeno.language,
                           original=noumeno.original, rewritten=noumeno.rewritten,
                           repairs=repairs)

    def _decode(self, raw: str, repairs: Optional[RepairLog] = None) -> dict:
        """Raw model text → a JSON object, or ``StageParseError``.

        ``repairs`` (optional, write-only) receives what had to come off before the read —
        ``fence_or_think_stripped``, ``salvaged_object`` — and ONLY when an object is
        returned: a reply that raises recorded nothing.

        Split out of ``_parse`` so the retry wrapper has something to call: it needs a step
        that can FAIL on a truncated response before any IntentResult exists (the result
        needs StageMetrics, which needs the token totals the retry is still accumulating).
        Also mirrors NOUMENO, which has had ``_parse_json`` separate from the field logic
        all along.
        """
        marks: list[str] = []
        cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        if cleaned != raw.strip():
            marks.append(FENCE_OR_THINK_STRIPPED)
        if cleaned.startswith("```"):
            marks.append(FENCE_OR_THINK_STRIPPED)
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            marks.append(SALVAGED_OBJECT)
            # Backends without format="json" (cloud) sometimes emit more than one top-level object
            # ("Extra data") — e.g. an empty/partial {} before the real one, or the object trailed
            # by prose. Pick the RICHEST object (not the first — a leading {} must not silently win
            # and coerce every field to a default). No object at all → visible StageParseError.
            try:
                data = parse_json_object(cleaned)
            except ValueError:
                raise StageParseError(STAGE_NAME, raw, exc) from exc
        # Valid JSON that is not an object (e.g. "5", "[]") would crash the field
        # coercion downstream with a raw AttributeError — treat it as a parse failure
        # so the contract stays "valid IntentResult OR StageParseError".
        if not isinstance(data, dict):
            raise StageParseError(STAGE_NAME, raw, TypeError("JSON is not an object"))
        if repairs is not None:
            repairs.extend(marks)
        return data

    def _parse(self, raw: str, metrics: StageMetrics, language: Optional[str] = None,
               original: str = "", rewritten: str = "") -> IntentResult:
        """Raw model text → IntentResult, or StageParseError. The stage's parsing contract.

        Kept as the single entry point (``_decode`` + ``_build``) so the property tests keep
        exercising the whole contract on arbitrary input; ``process`` calls the two halves
        separately only because the retry has to fail on a truncated response before any
        StageMetrics exists.
        """
        repairs = RepairLog(STAGE_NAME)
        return self._build(self._decode(raw, repairs), raw, metrics, language=language,
                           original=original, rewritten=rewritten, repairs=repairs)

    def _build(self, data: dict, raw: str, metrics: StageMetrics,
               language: Optional[str] = None,
               original: str = "", rewritten: str = "",
               repairs: Optional[RepairLog] = None) -> IntentResult:
        """Sanitize the decoded fields into an IntentResult. Decoding is ``_decode``.

        ``repairs`` is the log the decode already wrote to (a fresh one when the caller keeps
        none); what THIS method repairs is added to it and the whole of it lands on
        ``IntentResult.repairs``.
        """
        if repairs is None:
            repairs = RepairLog(STAGE_NAME)
        if self._asked == _EVERY_FIELD:       # the default prompt: the call it always was
            _reply_repairs(data, repairs)
        else:
            _reply_repairs(data, repairs, self._asked)
        # intent_class
        llm_intent_class = str(data.get("intent_class", "UNKNOWN")).upper()
        intent_class = llm_intent_class
        if intent_class not in VALID_INTENTS:
            # The raw_intent_class fallback that used to sit here was a measured no-op: the
            # model classifies the ORIGINAL text twice (18/18 identical across two models,
            # including the prompt's own poisoned Example 3), so when intent_class is UNKNOWN
            # so is raw. Production logs show it firing and coercing UNKNOWN -> UNKNOWN. The
            # mandatory_tags heuristic below is the fallback that actually recovers anything.
            intent_class = "UNKNOWN"

        # Structural safeguard coercion
        if intent_class == "UNKNOWN":
            raw_tags = [str(t).upper().split(".")[-1]
                        for t in _iterable_or_absent(data.get("mandatory_tags"))
                        if isinstance(t, str)]
            if {"MATH", "SYSTEM"} & set(raw_tags):
                intent_class = "ACTION_REQUEST"
            elif {"CREATIVE"} & set(raw_tags):
                intent_class = "CREATIVE_TASK"
            elif {"ANALYSIS"} & set(raw_tags):
                intent_class = "INFORMATION_REQUEST"
            if intent_class != "UNKNOWN":
                # The tags, not the model's own field, produced the class.
                repairs.field(FALLBACK, "intent_class")

        # The LLM gave an invalid/absent intent_class and we coerced it from
        # tags/heuristics — a quality degradation worth surfacing (handled, not fatal).
        if llm_intent_class not in VALID_INTENTS or llm_intent_class == "UNKNOWN":
            # WHAT the model wrote is not logged: outside the vocabulary it is free text of
            # the model's. The line says which of the two cases this was, from two constants.
            logger.warning(
                "stage=ner event=intent_class_fallback llm=%s coerced=%s",
                "UNKNOWN" if llm_intent_class == "UNKNOWN" else "out_of_vocabulary",
                intent_class,
            )

        # sentiment
        sentiment = str(data.get("sentiment", "NEUTRAL")).upper()
        if sentiment not in VALID_SENTIMENTS:
            sentiment = "NEUTRAL"

        # confidence. An absent key, a `null` or a word is no number. The default stands in for one
        # only where the prompt asks for it: anywhere else it would be read downstream (the ID's
        # divergence) as a doubt the model never had.
        said: Any = data.get("confidence")
        try:
            confidence: Optional[float] = max(0.0, min(1.0, float(said)))
        except (TypeError, ValueError):
            confidence = DEFAULT_CONFIDENCE if "confidence" in self._asked else None

        # temporal_class
        temporal_class = str(data.get("temporal_class", "TIMELESS")).upper()
        if temporal_class not in VALID_TEMPORAL:
            temporal_class = "TIMELESS"

        # triad_signal
        triad_signal = str(data.get("triad_signal", "BALANCED")).upper()
        if triad_signal not in VALID_TRIAD:
            triad_signal = "BALANCED"

        # entities
        ent = data.get("entities")
        if not isinstance(ent, dict):
            ent = {}

        def _clean_list(v: object) -> list[str]:
            if not isinstance(v, list):
                return []
            return [str(x).strip() for x in v if x is not None and str(x).strip()]

        _PRONOUN_NORM: dict[str, str] = {
            "eu": "I", "tu": "you", "você": "you", "voce": "you",
            "ele": "he", "ela": "she", "nós": "we", "nos": "we",
            "vocês": "you", "voces": "you",
            "eles": "they", "elas": "they",
            "me": "me", "te": "you", "se": "him",
            "yo": "I", "tú": "you", "él": "he",
            "ella": "she", "nosotros": "we", "ellos": "they",
        }

        entities_people      = _clean_list(ent.get("people",      []))
        entities_objects     = _clean_list(ent.get("objects",     []))
        entities_concepts    = _clean_list(ent.get("concepts",    []))

        # Entity grounding (conservative): drop a proper-name entity only when
        # NONE of its words appear in the ORIGINAL text — this kills hallucinated
        # people/places without false drops from reordering or expansion. Applied
        # ONLY to people/location (proper nouns are language-invariant); objects
        # and concepts are left intact because they may be translated or derived.
        def _grounded(items: list[str], source: str) -> list[str]:
            low = source.lower()
            kept = []
            for item in items:
                tokens = [t for t in re.split(r"\W+", item.lower()) if len(t) >= 3]
                if not tokens or any(t in low for t in tokens):
                    kept.append(item)
            return kept

        if original:
            entities_people = _grounded(entities_people, original)

        # location
        loc_raw = data.get("location")
        location = str(loc_raw).strip() if loc_raw else None
        if original and location and not _grounded([location], original):
            location = None

        # mandatory_tags
        mandatory = []
        for t in _iterable_or_absent(data.get("mandatory_tags")):
            if not isinstance(t, str):
                continue
            short = t.upper().split(".")[-1]
            if short in VALID_MANDATORY:
                mandatory.append(make_tag("NER", short))
        if not mandatory:
            mandatory = [make_tag("NER", "UNKNOWN")]
        mandatory = mandatory[:_MAX_MANDATORY_TAGS]


        # aristotelian
        aristo_raw = data.get("aristotelian") or {}
        aristotelian = {}
        if isinstance(aristo_raw, dict):
            for k, v in aristo_raw.items():
                k_upper = str(k).upper()
                if k_upper in VALID_ARISTOTELIAN and isinstance(v, str) and v.strip():
                    # Format is "TAG | description". The prompt caps the
                    # description at 40 chars — cap it without truncating the tag.
                    val = v.strip()
                    if " | " in val:
                        tag, desc = val.split(" | ", 1)
                        val = f"{tag.strip()} | {desc.strip()[:_MAX_ARISTO_CHARS]}"
                    else:
                        val = val[:_MAX_ARISTO_CHARS]
                    aristotelian[k_upper] = val

        # domains (aliased + filtered against the closed list; see module top)
        domains = _canonical_domains(data.get("domains", []))

        # fallback para domains se estiver vazio
        if not domains and mandatory:
            for tag in mandatory:
                d = _TAG_TO_DOMAIN.get(tag)
                if d and d not in domains:
                    domains.append(d)
            if domains:
                logger.debug("stage=ner event=domains_fallback derived=%s", domains)
                repairs.field(FALLBACK, "domains")

        # goal
        goal_raw = data.get("goal")
        goal = (str(goal_raw).strip()[:_MAX_GOAL_CHARS]
                if goal_raw and isinstance(goal_raw, str) and goal_raw.strip()
                else None)

        # causal_chain
        causal_raw = data.get("causal_chain", [])
        causal_chain: list[str] = []
        if isinstance(causal_raw, list):
            causal_chain = [str(x).strip()[:_MAX_CAUSAL_CHARS] for x in causal_raw
                            if isinstance(x, str) and str(x).strip()][:_MAX_CAUSAL_ITEMS]

        # parole
        parole_raw = data.get("parole")
        parole: Optional[str] = None
        if parole_raw and isinstance(parole_raw, str):
            p = parole_raw.upper().strip()
            parole = p if p in VALID_PAROLE else None

        # langue — ALWAYS inherited from noumeno.language. The LLM's own `langue`
        # field (if any) is deliberately ignored: the NER must not redetect language.
        langue = language

        # negation
        negation_raw = data.get("negation", [])
        negation = []
        if isinstance(negation_raw, list):
            negation = [str(x).strip()[:_MAX_PHRASE_CHARS] for x in negation_raw
                        if isinstance(x, str) and str(x).strip()][:_MAX_PHRASE_ITEMS]

        # constraints
        constraints_raw = data.get("constraints", [])
        constraints = []
        if isinstance(constraints_raw, list):
            constraints = [str(x).strip()[:_MAX_PHRASE_CHARS] for x in constraints_raw
                           if isinstance(x, str) and str(x).strip()][:_MAX_PHRASE_ITEMS]

        # modality
        modality_raw = data.get("modality")
        modality: Optional[str] = None
        if modality_raw and isinstance(modality_raw, str):
            m = modality_raw.upper().strip()
            modality = m if m in VALID_MODALITY else None

        # speech_act
        speech_act_raw = data.get("speech_act")
        speech_act: Optional[str] = None
        if speech_act_raw and isinstance(speech_act_raw, str):
            s = speech_act_raw.upper().strip()
            speech_act = s if s in VALID_SPEECH_ACTS else None

        # verbs
        verbs_raw = data.get("verbs", [])
        verbs: list[str] = []
        if isinstance(verbs_raw, list):
            verbs = [str(x).strip()[:_MAX_PHRASE_CHARS] for x in verbs_raw
                     if isinstance(x, str) and str(x).strip()][:_MAX_VERBS]

        # context_dependent
        ctx_raw = data.get("context_dependent", False)
        if isinstance(ctx_raw, bool):
            context_dependent = ctx_raw
        elif isinstance(ctx_raw, str):
            context_dependent = ctx_raw.strip().lower() in ("true", "1", "yes")
        else:
            context_dependent = False
        # Deterministic fallback: strong anaphoric back-references ("deles, qual o
        # mais usado?") are context-dependent even when the LLM misses it. Only
        # flips False→True (never overrides a positive), so it can't mask a topic
        # change; feeds the ID stage's anaphoric continuity fast-path.
        if not context_dependent and _has_anaphora(original, rewritten):
            context_dependent = True

        # is_composite
        comp_flag_raw = data.get("is_composite", False)
        if isinstance(comp_flag_raw, bool):
            is_composite = comp_flag_raw
        elif isinstance(comp_flag_raw, str):
            is_composite = comp_flag_raw.strip().lower() in ("true", "1", "yes")
        else:
            is_composite = False

        # is_sequential
        seq_flag_raw = data.get("is_sequential", False)
        if isinstance(seq_flag_raw, bool):
            is_sequential = seq_flag_raw
        elif isinstance(seq_flag_raw, str):
            is_sequential = seq_flag_raw.strip().lower() in ("true", "1", "yes")
        else:
            is_sequential = False

        # Reconciliation: sequencing only makes sense for composite (multi-action)
        # requests. A single action cannot be "sequential". Enforce the contract
        # the prompt states but the LLM may violate.
        if not is_composite:
            is_sequential = False


        # pii & pii_risk — union of the LLM's list with the deterministic detector
        # (run on the ORIGINAL text). pii_risk is always recomputed in-core.
        pii_llm = normalize_pii_types(_iterable_or_absent(data.get("pii")))
        pii_regex = self._pii_detector.detect(original) if original else []
        # Checksum veto: a type whose shape appears in the text but fails its checksum
        # (invalid CPF/CNPJ, non-Luhn card) is POSITIVELY not that document — drop the
        # LLM's claim of it, or an order/protocol number inflates pii_risk to HIGH and
        # the ID detours the turn away from the tool gateway. An LLM claim with no
        # shape in the text at all (a spelled-out number) is kept — there the detector
        # has no counter-evidence, only absence.
        vetoed = self._pii_detector.checksum_rejected(original) if original else set()
        pii_llm = [t for t in pii_llm if t not in vetoed]
        pii = list(dict.fromkeys([*pii_llm, *pii_regex]))[:10]
        # Drop a DATE_OF_BIRTH the LLM invented from a bare/appointment date (no birth context
        # in the original) — otherwise a plain date inflates pii_risk to HIGH and the ID detours
        # an actionable request away from the EGO tool gateway (the "agent can't book" failure).
        pii = filter_uncontextualized_dob(pii, original)
        pii_risk = compute_pii_risk(pii)


        return IntentResult(
            intent_class=intent_class,
            sentiment=sentiment,
            confidence=confidence,
            temporal_class=temporal_class,
            triad_signal=triad_signal,
            entities_people=entities_people,
            entities_objects=entities_objects,
            entities_concepts=entities_concepts,
            location=location,
            mandatory_tags=mandatory,
            aristotelian=aristotelian,
            domains=domains,
            goal=goal,
            causal_chain=causal_chain,
            parole=parole,
            langue=langue,
            negation=negation,
            constraints=constraints,
            modality=modality,
            speech_act=speech_act,
            verbs=verbs,
            context_dependent=context_dependent,
            is_composite=is_composite,
            is_sequential=is_sequential,
            pii=pii,
            pii_risk=pii_risk,
            repairs=repairs.marks(),
            metrics=metrics,
            raw_response=raw,
        )
