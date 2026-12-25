"""
cogno_anima — The cognitive core intelligence pipeline library.
"""

# The ONE place the version is written; `pyproject.toml` reads the same line at build time.
from cogno_anima._version import __version__ as __version__


from cogno_anima.types import (
    call_committed,
    committed_this_turn,
    wrote_for_the_contact,
    write_attempted_this_turn,
    read_succeeded_this_turn,
    source_reads_not_called,
    held_delivered_texts,
    held_messages_with_asks,
    is_skill_proposal,
    HELD_BY_NAME_PREFIX,
    is_fully_sequenced,
    ordered_stage_metrics,
    StageMetrics,
    NoumenoResult,
    IntentResult,
    IdResult,
    ToolResult,
    ToolExecution,
    EgoStep,
    EgoResult,
    ScopeCheckResult,
    SuperegoResult,
    PiiFinding,
    DriftMetrics,
    PipelineContext,
)
from cogno_anima.errors import (
    CognoError,
    StageParseError,
    ToolExecutionError,
    MCPDispatchError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
)
from cogno_synapse import (
    LLMBackend,
    ToolCallingBackend,
    Embedder,
    OllamaBackend,
    OllamaEmbedder,
    CachingEmbedder,
    EmbeddingUsage,
    parse_tool_calls_from_text,
    OpenAIBackend,
    AnthropicBackend,
    GroqBackend,
    GeminiBackend,
    BedrockBackend,
    FallbackBackend,
    create_backend,
)
from cogno_anima.tools import ToolDispatcher, CompositeDispatcher
from cogno_anima.routing import GoalManager, AttentionFilter, IntentionTracker
from cogno_anima.stages.base import BaseStage
from cogno_anima.stages.noumeno import Noumeno
from cogno_anima.stages.ner import IntentAnalyzer
from cogno_anima.stages.id import IDStage
from cogno_anima.stages.ego import EGO_PROMPT_BLOCKS, VALID_EGO_PROMPT_PATHS, EgoStage
from cogno_anima.stages.superego import (
    SCOPE_PENDING_REQUEST_HEADER, SCOPE_TENANT_FACTS_HEADER, SCOPE_TOOL_TABLE_HEADER,
    UNREADABLE_VERDICT_CRITIQUE, SuperegoStage)
from cogno_anima.verdict import VALID_VERDICT_READS
from cogno_anima.repairs import REPAIRS_BY_STAGE, VALID_REPAIRS, closed_repairs
from cogno_anima.stages.drift import DriftCalculator, DriftThresholds
from cogno_anima.vocab import sanitize_voice_traits
from cogno_anima.security.detector import PiiDetector, PiiMatch, default_detector
from cogno_anima.security.redaction import (
    PiiRedactionOutcome,
    ProvenanceContext,
    decide_provenance,
    normalize_pii_value,
    pii_digest,
    pii_digests_in,
    redact_pii,
)
from cogno_anima.security.contact_memo import (
    contact_memo_block,
    mask_contact_memo,
    memo_spans,
    sanitize_contact_memo,
)

__all__ = [
    "sanitize_voice_traits",
    "contact_memo_block",
    "mask_contact_memo",
    "memo_spans",
    "sanitize_contact_memo",
    "call_committed",
    "committed_this_turn",
    "wrote_for_the_contact",
    "write_attempted_this_turn",
    "read_succeeded_this_turn",
    "source_reads_not_called",
    "held_delivered_texts",
    "held_messages_with_asks",
    "is_skill_proposal",
    "HELD_BY_NAME_PREFIX",
    "is_fully_sequenced",
    "ordered_stage_metrics",
    "StageMetrics",
    "NoumenoResult",
    "IntentResult",
    "IdResult",
    "ToolResult",
    "ToolExecution",
    "EgoStep",
    "EgoResult",
    "ScopeCheckResult",
    "SuperegoResult",
    "PiiFinding",
    "PiiDetector",
    "PiiMatch",
    "default_detector",
    "PiiRedactionOutcome",
    "ProvenanceContext",
    "decide_provenance",
    "normalize_pii_value",
    "pii_digest",
    "pii_digests_in",
    "redact_pii",
    "DriftMetrics",
    "PipelineContext",
    "LLMBackend",
    "ToolCallingBackend",
    "Embedder",
    "OllamaBackend",
    "OllamaEmbedder",
    "CachingEmbedder",
    "EmbeddingUsage",
    "parse_tool_calls_from_text",
    "OpenAIBackend",
    "AnthropicBackend",
    "GroqBackend",
    "GeminiBackend",
    "BedrockBackend",
    "FallbackBackend",
    "create_backend",
    "ToolDispatcher",
    "CompositeDispatcher",
    "GoalManager",
    "AttentionFilter",
    "IntentionTracker",
    "BaseStage",
    "Noumeno",
    "IntentAnalyzer",
    "IDStage",
    "EgoStage",
    "EGO_PROMPT_BLOCKS",
    "VALID_EGO_PROMPT_PATHS",
    "SCOPE_PENDING_REQUEST_HEADER",
    "SCOPE_TENANT_FACTS_HEADER",
    "SCOPE_TOOL_TABLE_HEADER",
    "UNREADABLE_VERDICT_CRITIQUE",
    "VALID_VERDICT_READS",
    "REPAIRS_BY_STAGE",
    "VALID_REPAIRS",
    "closed_repairs",
    "SuperegoStage",
    "DriftCalculator",
    "DriftThresholds",
    "CognoError",
    "StageParseError",
    "ToolExecutionError",
    "MCPDispatchError",
    "InvalidAPIKeyError",
    "MissingAPIKeyError",
]
