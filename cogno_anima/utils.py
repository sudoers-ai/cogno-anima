import logging
import re
import math
import string
from typing import Optional, Any, Callable, Iterable

from cogno_homeo.vocabulary.names import A_EN, AND_EN, OF_EN, THE_EN
from cogno_synapse import cached_tokens_of, served_model_of, system_fingerprint_of

from cogno_anima.repairs import TRUNCATED_RETRY

_logger = logging.getLogger("cogno_anima.utils")

# What a stage records when the model OMITS its `confidence` key. Shared on purpose: the ID
# derives `confidence_divergence` from |noumeno.confidence - intent.confidence|, and the two
# stages defaulted to DIFFERENT values (1.0 and 0.5). A model that dropped the key at BOTH
# ends therefore produced |1.0 - 0.5| = 0.50, clearing the 0.4 threshold exactly — so the
# signal fired on ABSENCE OF INFORMATION, the precise inverse of the disagreement it exists
# to detect. Verified live: it fired on a turn whose only anomaly was a missing JSON key.
#
# 0.5 rather than 1.0 because "the model said nothing" is neutral, never certain. The absolute
# value is consumed by nothing (the divergence reads a DIFFERENCE; one trace line displays
# it), so the only property that matters is that both ends agree — which makes a missing key
# mean "no signal" instead of "maximum signal".
DEFAULT_CONFIDENCE = 0.5


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Calculates cosine similarity between two vector lists in pure Python."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_product = sum(a * b for a, b in zip(v1, v2))
    magnitude_v1 = math.sqrt(sum(a * a for a in v1))
    magnitude_v2 = math.sqrt(sum(b * b for b in v2))
    if magnitude_v1 == 0.0 or magnitude_v2 == 0.0:
        return 0.0
    return dot_product / (magnitude_v1 * magnitude_v2)


def expand_slangs(text: str, slangs: dict[str, str]) -> str:
    """
    Normalizes slang/abbreviations based on an explicit key-value dictionary.
    Preserves surrounding punctuation of each word.
    """
    if not text or not slangs:
        return text

    words = text.split()
    normalized_words = []

    for word in words:
        # Separate punctuation to inspect the clean word
        clean_word = word.strip(string.punctuation).lower()
        if clean_word in slangs:
            # Reconstruct word preserving original prefix/suffix punctuation
            idx = word.lower().find(clean_word)
            if idx != -1:
                prefix = word[:idx]
                suffix = word[idx + len(clean_word):]
                normalized_words.append(f"{prefix}{slangs[clean_word]}{suffix}")
            else:
                normalized_words.append(slangs[clean_word])
        else:
            normalized_words.append(word)

    return " ".join(normalized_words)

STOPWORDS: set[str] = {
    *THE_EN, *A_EN, *AND_EN, *OF_EN, "or", "to", "in", "on", "for",
    "with", "without", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "this", "that", "these", "those",
    "what", "how", "why", "when", "where", "which", "who", "whom",
    "me", "my", "mine", "you", "your", "yours", "i", "we", "our",
    "it", "its", "as", "by", "from", "at", "about", "into", "than",
    "then", "so", "if", "not", "can", "could", "should", "would",
    "please",
}


def clamp01(value: float) -> float:
    """Clamps a numeric value to [0.0, 1.0]."""
    return max(0.0, min(1.0, value))


def safe_float(value: object, default: float = 0.0) -> float:
    """Converts a value to float safely, falling back to default on error."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def as_count(value: object) -> "Optional[int]":
    """A host-supplied counter as a non-negative int, or ``None`` when the value is not one.

    Every stage that reads a number the HOST counted needs the same policy, and the repo had
    three of them (the EGO's circling streak, the ID's frustration streak, the SUPEREGO's
    contact-state turn count). ``None`` is "absent"; a ``bool`` is refused rather than counted
    as 1 — a host whose guard returns a flag is filling a COUNT slot with it, and reading that
    as 1 leaves the feature dead-but-green. A float/str is accepted and truncated. Never
    raises: ``int(object)`` and ``int(float("inf"))`` would, and a counter must not abort a
    turn. The CALLER decides what to log and what to fall back to.
    """
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return None


class WarnOnce:
    """A bounded "say it once" gate for a condition that comes from STORED configuration.

    A misconfigured persona or identity repeats on every turn of every contact, so logging it
    per turn buries the log in proportion to TRAFFIC rather than to the problem. Two rules,
    both learned the hard way:

    * **the key describes the SHAPE of the problem, never the value.** A key carrying the
      offending value has unbounded cardinality — one per contact, per turn — and a bounded
      gate that evicts on it has stopped being a gate.
    * **each feature owns its own instance.** One shared set meant a flood of keys from one
      feature evicted another's single entry, silently ending its "once per process" guarantee
      — a fix for one feature reaching into an unrelated one.

    Eviction is wholesale (clear at the limit) and deliberate: the alternative, an LRU, would
    hide the same cardinality bug behind steadier behaviour instead of making it visible.
    """

    __slots__ = ("_seen", "_limit")

    def __init__(self, limit: int = 256) -> None:
        self._seen: set = set()
        self._limit = limit

    def first(self, key: object) -> bool:
        """True the first time ``key`` is seen (and after an eviction) — log then, not again."""
        if key in self._seen:
            return False
        if len(self._seen) >= self._limit:
            self._seen.clear()
        self._seen.add(key)
        return True

    def reset(self) -> None:
        self._seen.clear()

    def __len__(self) -> int:
        return len(self._seen)


def word_count(text: str) -> int:
    """Counts lexical tokens in a dependency-free way."""
    if not text:
        return 0
    normalized = str(text).replace("_", " ").replace("-", " ").lower()
    return len(re.findall(r"[a-z0-9]+", normalized))


def content_words(text: str) -> set[str]:
    """Extracts normalized content words from text, filtering out stop words and short words."""
    if not text:
        return set()
    normalized = str(text).replace("_", " ").replace("-", " ").lower()
    words = re.findall(r"[a-z0-9]+", normalized)
    return {
        word
        for word in words
        if len(word) > 3 and word not in STOPWORDS
    }


def extend_strings(target: list[str], values: Iterable[object] | object) -> None:
    """Safely appends non-empty string values to a target list."""
    if values is None:
        return

    if isinstance(values, str):
        value = values.strip()
        if value:
            target.append(value)
        return

    try:
        iterator = iter(values)  # type: ignore[call-overload]
    except TypeError:
        value = str(values).strip()
        if value:
            target.append(value)
        return

    for item in iterator:
        if item is None:
            continue
        value = str(item).strip()
        if value:
            target.append(value)



def parse_json_object(cleaned: str) -> "dict":
    """Parse the JSON *object* from a model response, tolerant of leading/trailing junk.

    A backend without a JSON-mode guarantee (a cloud model) sometimes emits more than one
    top-level value — e.g. an empty/partial ``{}`` followed by the real corrected object, or the
    object trailed by prose. ``json.loads`` fails ("Extra data"); a naive ``raw_decode`` returns
    the FIRST value, so ``{} {real}`` silently yields the empty object and every field falls back
    to defaults with no visible error.

    This scans every top-level value and returns the RICHEST dict (most keys) — the real payload
    outweighs a stray empty/partial object. Raises ``ValueError`` when no JSON object is present at
    all, so the caller can turn it into a visible ``StageParseError`` (the "valid dict OR error"
    contract). Non-object top-level values (numbers, arrays, strings) are skipped.
    """
    import json

    dec = json.JSONDecoder()
    objects: list[dict] = []
    idx, n = 0, len(cleaned)
    while idx < n:
        # skip whitespace / stray separators between values
        while idx < n and cleaned[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        try:
            value, end = dec.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            # junk that isn't a JSON value here — step past one char and keep scanning, so prose
            # wrapped around a valid object ("Here: {..}") still yields the object.
            idx += 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        idx = end
    if not objects:
        raise ValueError("no JSON object found in model response")
    return max(objects, key=len)


def looks_truncated(raw: str) -> bool:
    """Was this response CUT MID-FLIGHT, rather than merely malformed?

    The distinction is the whole point: a model that answers prose instead of JSON is a
    prompt problem and retrying it wastes a call; a response whose last string is left open
    was severed in transport, which is transient and worth exactly one more try.

    Observed live (2026-08-04, gpt-4o-mini, NOUMENO): the payload ended
    ``"context_turn":"The user is providing information about the volume of c`` — a string
    opened and never closed, 211 characters in, with ``max_tokens=4096`` nowhere near
    reached. Nothing upstream noticed: the OpenAI backend does not inspect ``finish_reason``,
    so a cut stream arrives looking like an ordinary answer and only fails at the parser.

    Heuristic and deliberately narrow — it must never call a genuinely malformed reply
    "truncated" and buy it a retry it cannot use. Both tests must agree that something is
    left OPEN: an odd number of unescaped quotes AND/OR more ``{``/``[`` than closers.
    """
    body = raw.strip()
    if not body:
        return False
    quotes = 0
    depth = 0
    in_string = False
    escaped = False
    for ch in body:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            quotes += 1
            continue
        if in_string:
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return in_string or depth > 0


async def generate_json_resilient(
    llm: "Any",
    system: str,
    prompt: str,
    parse: "Callable[[str], dict]",
    *,
    stage: str,
    attempts: int = 2,
    repairs: "Optional[Any]" = None,
) -> "tuple[dict, int, int, int, Optional[str], Optional[str]]":
    """``llm.generate`` + parse, retrying ONLY a response that arrived truncated.

    ``repairs`` is the caller's :class:`cogno_anima.repairs.RepairLog`, when it keeps one: a
    retry records ``truncated_retry`` on it, so the repair that used to leave only a log line
    is counted on the stage's result. Optional and write-only — the return value, the retry
    rule and every exception are the same with it or without it.

    Returns ``(data, tokens_in, tokens_out, cached_tokens, system_fingerprint, served_model)``
    with every COUNT **summed across every attempt**. A retry that bills silently would understate the turn in metering, and the
    stages fold these numbers straight into ``StageMetrics``.

    ``cached_tokens`` is the part of ``tokens_in`` the provider served from its own prompt
    cache (0 when the backend does not report it). It is summed per ATTEMPT, not read once at
    the end, for the same reason the other two are: a truncation retry re-sends the same prefix,
    so it is precisely the attempt most likely to be cached, and the number would otherwise
    describe one call while the tokens describe two.

    The last two are NOT counts and are NOT summed: they name WHO answered (see
    ``StageMetrics.system_fingerprint``), and the rule for a helper that may call twice is
    **last attempt wins**, the honest case included — a retry that reports nothing yields
    ``None``, not the first attempt's value. They are read immediately after the ``await``,
    with no suspension point in between, exactly like ``cached_tokens`` above.

    The retry is deliberately narrow. ``looks_truncated`` separates a severed stream (worth
    one more call — the next one usually completes) from a model that answered prose or the
    wrong shape (a prompt problem: retrying it buys a second identical failure plus latency
    and cost). Anything that is not truncated raises on the first attempt, exactly as before.

    Why this exists: on 2026-08-04 a cut NOUMENO response raised ``StageParseError`` and the
    turn died. Nothing along the path was equipped to notice — the OpenAI backend never reads
    ``finish_reason``, and neither cogno-host nor cogno-soma catches ``StageParseError``, so a
    provider cutting a stream reached the user as a dead turn diagnosed as "bad JSON".

    Failure is still LOUD: after the last attempt the original error propagates. No silent
    degradation — a NOUMENO that quietly fell back to pass-through would hand the NER
    un-rewritten text and lose the rewrite without anyone knowing.
    """
    total_in = total_out = total_cached = 0
    fingerprint: Optional[str] = None
    served: Optional[str] = None
    for index in range(max(1, attempts)):
        raw, tokens_in, tokens_out = await llm.generate(system, prompt)
        # Read with NO await in between — that is the contract of ``cached_tokens_of``, and it
        # is what makes a per-instance value safe on a backend shared between concurrent turns.
        total_cached += cached_tokens_of(llm)
        # Assigned, never accumulated: this attempt's answer REPLACES the previous one, so a
        # second attempt that reports nothing leaves ``None`` behind rather than the first
        # attempt's fingerprint.
        fingerprint = system_fingerprint_of(llm)
        served = served_model_of(llm)
        total_in += tokens_in
        total_out += tokens_out
        try:
            return parse(raw), total_in, total_out, total_cached, fingerprint, served
        except Exception:  # noqa: BLE001 — re-raised unless this is a retryable truncation
            if index + 1 >= max(1, attempts) or not looks_truncated(raw):
                raise
            # How long the cut reply was, never how it ended: its tail is the model's text.
            _logger.warning(
                "stage=%s event=truncated_response attempt=%d attempts=%d chars=%d — retrying",
                stage, index + 1, attempts, len(raw),
            )
            if repairs is not None:
                repairs.add(TRUNCATED_RETRY)
    # Unreachable: the loop's last iteration always re-raises. Kept explicit so a future
    # edit to the bounds fails loudly instead of returning None into a caller expecting a dict.
    raise AssertionError(f"{stage}: retry loop ended without a result or an error")
