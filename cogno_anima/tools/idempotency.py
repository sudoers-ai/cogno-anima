"""
cogno_anima.tools.idempotency — the same effect never goes out twice without saying so.

Nothing in the pipeline stopped the SAME write from being executed twice. The paths that do it
are all ordinary: a correction loop that re-runs the executor after the judge rejected a turn
whose first attempt already wrote; a grounding repair that re-executes with the tool forced; a
"yes" answered twice to the same proposal; a model that simply issues the call again. Each one
is rare, and the damage is asymmetric — tokens spent twice recover on their own, a person who
received the same message twice or a ledger that carries the same income twice does not. The
rule: *sending the message twice and saying it was not sent is dangerous*.

**The mechanism: a key per effectful call, looked up BEFORE the call runs.** The key is a
digest of ``(scope, tool, normalised arguments)``; ``scope`` is the caller's (who is asking, in
which tenant) and opaque here. When the same key already SUCCEEDED inside the tool's declared
window, the call is **not executed** and the executor receives ``ok=True, side_effect=False``
with a note saying when it was done — so nothing is blocked in silence: the contact is always
told it was already done. ``side_effect=False`` is the truth about THIS call (it wrote nothing),
which is exactly what :func:`~cogno_anima.types.committed_this_turn` and the rest of that family
need to read: they ask :func:`~cogno_anima.types.call_committed` of each call, and this module
records a success under the same rule.

**An exact key, never a similarity.** Two messages that differ by one word are two messages; the
normalisation only removes what carries no meaning (key order, surrounding and repeated
whitespace, Unicode composition, ``None`` for an absent optional, ``150.0`` for ``150``). Case
is kept.

**Claim BEFORE, complete on success, release on a failure that committed nothing.** The claim
is atomic in the store (the second of two concurrent identical calls finds the first one's
claim), so "the same call twice at once" is covered by the same rule as "the same call twice in
a row". What a single transaction cannot give — the effect and its record committed together —
is impossible here in general: a message leaves through a channel API and a vertical writes
through its own connection. So the order is chosen for the rule instead, **at most
once**:

  * the call committed (``call_committed``) → the claim becomes a SUCCESS, and the window runs
    from now;
  * ``ok=False``, or nothing written, or a proposal (``needs_confirmation``) → the claim is
    RELEASED: nothing was committed, so an identical call may run again;
  * the call RAISED → the claim is KEPT, as PENDING: the outcome is unknown (a timeout on a send
    is precisely "it may have gone out"), and an identical call inside the window is not run but
    told exactly that. The pending claim expires with the window — it never blocks forever.

**Fail-OPEN on the store.** A store that cannot be reached must not switch off every write of
the deployment to protect against a rare repeat, so the call executes, a WARNING
``event=idempotency_store_unavailable`` is logged, and ``on_unavailable`` (the caller's hook, for
its own per-turn record) is called. The direction is written here because it is a decision.

**Fail-CLOSED is the exception a rule asks for, and only a rule (2026-11-12).** The default
above STANDS — it is still a decision, and the message tools keep it. But a few writes sit on
the other asymmetry: a repeated FINANCIAL entry or a repeated APPOINTMENT is worse than a
refusal the contact can retry a moment later, where a message withheld-in-silence would be. A
rule with ``fail_closed=True`` therefore does NOT execute when the store is unreachable — the
call is refused (``ok=False, side_effect=False``), ``event=idempotency_refused_unavailable`` is
logged, and the contact is told to try again shortly (``closed_notice``). The host declares it
per tool from its catalog; nothing is fail-closed unless its own rule says so.

**An answer this module cannot read is a store that did not answer.** Only ``CLAIMED``, ``DONE``
and ``PENDING`` mean something; any other state, or no :class:`Claim` at all, claimed nothing. It
takes the same path as an exception, in the direction the rule declares: the call executes by
default and is refused under ``fail_closed=True``.

**What this module does NOT decide** — every one of them is the caller's catalog:

  * WHICH tools are guarded and their window (``rules``, injected with no default: a tool that is
    not declared is never looked up, which is also why a read never touches the store);
  * WHO the scope is (an empty scope disables the guard rather than merging every contact into
    one key space — a false "already done" to a stranger is a leak, not a safety);
  * the SENTENCE the contact reads (``notice``, in the tenant's language — the default is
    English and generic).

**What it deliberately does not offer: a way to repeat inside the window.** Asking "shall I send
it again?" would need the confirmation to reach this guard (the gate-C return trip), and a
question whose "yes" lands on the same key would answer "already done" again — a promise the
system cannot keep. The note therefore names the exit that works: change what is sent, or let
the window pass.

**What a CALLER can do, deliberately: un-remember one key.** :meth:`IdempotencyStore.forget`
erases a key whatever its state — the one call that removes a DONE row, which
:meth:`IdempotencyStore.release` must never do. It exists for the exit the guard cannot offer
itself: a caller that has LEARNED the withheld twin was meant — a confirmed "yes, this one is a
DIFFERENT one", for a tool where two identical writes can both be legitimate (a ledger entry) —
forgets the key so the next identical call runs ONCE. The guard never calls it; it is the
caller's, by the same reasoning as the window, the scope and the sentence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Callable, Mapping, Optional, Protocol, Union, runtime_checkable

from cogno_anima.tools.binding import bind_delegated
from cogno_anima.types import ToolResult, call_committed

logger = logging.getLogger(__name__)

__all__ = [
    "CLAIMED",
    "DONE",
    "PENDING",
    "Claim",
    "IdempotencyRule",
    "IdempotencyStore",
    "InMemoryIdempotencyStore",
    "IdempotentDispatcher",
    "default_closed_notice",
    "default_notice",
    "idempotency_key",
    "normalize_arguments",
]

#: The claim is this caller's: the call may run.
CLAIMED = "claimed"
#: An identical call SUCCEEDED inside the window: the call is not run.
DONE = "done"
#: An identical call was claimed inside the window and never recorded an outcome (it is still
#: running, or it raised mid-flight): the call is not run, and the note says it MAY have gone out.
PENDING = "pending"

# Versioned, so a change to the normalisation below starts a fresh key space instead of
# comparing new keys against old ones computed by different rules.
_KEY_VERSION = "cogno-idempotency/1"


@dataclass(frozen=True)
class Claim:
    """What the store answered for one key. ``at`` is when the prior identical call succeeded
    (``DONE``) or was claimed (``PENDING``); ``None`` on ``CLAIMED``."""

    state: str
    at: Optional[datetime] = None


@dataclass(frozen=True)
class IdempotencyRule:
    """One guarded tool: its window, and which arguments make two calls "the same".

    ``key_arguments=None`` means EVERY argument — the default, and the exact reading. A subset
    is a caller's declaration that the other arguments do not distinguish two calls; it exists
    so that choice is a declaration and not a rewrite, not because any tool needs it today.

    ``fail_closed`` flips the store-unavailable direction for THIS tool only (see the module
    docstring): the default ``False`` executes when the store cannot be reached, or answers
    outside its alphabet (fail-OPEN); a ``True`` refuses the call instead, for a write where a silent repeat is worse than a
    retryable refusal. The caller declares it; a rule that does not set it keeps the default.
    """

    window_s: float
    key_arguments: Optional[tuple[str, ...]] = None
    fail_closed: bool = False


@runtime_checkable
class IdempotencyStore(Protocol):
    """The persistent record the guard consults. All three calls are keyed by the digest only;
    the store never sees an argument."""

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Claim:
        """ATOMIC test-and-set. A live row for ``key`` (one whose window has not passed) is
        answered as it is (``DONE``/``PENDING`` with its instant) and left untouched; otherwise a
        ``PENDING`` row is written for this caller and ``CLAIMED`` is returned. A read followed
        by a write would let two concurrent identical calls both read "free" and both run."""
        ...

    async def complete(self, key: str, *, now: datetime, window_s: float) -> None:
        """The claimed call succeeded: record ``DONE`` at ``now``; the window runs from here."""
        ...

    async def release(self, key: str) -> None:
        """The claimed call committed nothing: drop the PENDING claim. Must never remove a
        ``DONE`` row — releasing is not forgetting a success."""
        ...

    async def forget(self, key: str) -> None:
        """Erase the record for ``key`` WHATEVER its state — the ``DONE`` row too, which
        :meth:`release` must never touch. The one call that un-remembers a success, driven by a
        caller that has learned the withheld twin was MEANT (see the module docstring). Silent
        and idempotent on a key that is not there."""
        ...


class InMemoryIdempotencyStore:
    """Process-local record — the zero-infra implementation, and the double every test uses.
    Correct for ONE process; a deployment with several workers needs a shared store."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[str, datetime, datetime]] = {}   # key → (state, at, expires)

    async def claim(self, key: str, *, now: datetime, window_s: float) -> Claim:
        # No ``await`` between the read and the write: in single-threaded asyncio that is what
        # makes this atomic with respect to other tasks.
        for k in [k for k, row in self._rows.items() if row[2] <= now]:
            del self._rows[k]
        row = self._rows.get(key)
        if row is not None:
            return Claim(state=row[0], at=row[1])
        self._rows[key] = (PENDING, now, now + timedelta(seconds=window_s))
        return Claim(state=CLAIMED)

    async def complete(self, key: str, *, now: datetime, window_s: float) -> None:
        self._rows[key] = (DONE, now, now + timedelta(seconds=window_s))

    async def release(self, key: str) -> None:
        row = self._rows.get(key)
        if row is not None and row[0] == PENDING:
            del self._rows[key]

    async def forget(self, key: str) -> None:
        self._rows.pop(key, None)


def normalize_arguments(value: Any) -> Any:
    """The arguments as they MEAN, not as they were typed — and nothing looser than that.

    Removed: key order (the digest sorts), whitespace at the ends and runs of it inside a string,
    Unicode composition (NFC), ``None`` values (an optional left out and one passed as null are
    the same call), and the ``.0`` of an integral float. Kept: case, punctuation, every word.
    A key that treated "similar" text as the same would withhold a DIFFERENT message and tell the
    contact it was already sent — the wrong answer in the worst direction.
    """
    if isinstance(value, Mapping):
        return {str(k): normalize_arguments(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [normalize_arguments(v) for v in value]
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFC", value).split())
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def idempotency_key(scope: str, tool: str, arguments: Any, *,
                    key_arguments: Optional[tuple[str, ...]] = None) -> str:
    """The digest that names ONE effect: ``sha256`` over the scope, the tool and the normalised
    arguments (or only ``key_arguments`` of them). A digest and not the text, so the store holds
    no argument — only a pseudonymous name for the call. ``default=str`` because a key must never
    raise: an unserialisable argument makes the call harder to match, never the turn fail."""
    args = arguments if isinstance(arguments, Mapping) else {}
    if key_arguments is not None:
        args = {k: args[k] for k in key_arguments if k in args}
    payload = json.dumps([_KEY_VERSION, str(scope), str(tool), normalize_arguments(args)],
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


#: ``(tool, state, at_local) -> sentence`` — what the CONTACT is told, in the tenant's language.
Notice = Callable[[str, str, datetime], str]


def default_notice(tool: str, state: str, at_local: datetime) -> str:
    """The English, tool-agnostic fallback. A caller with a language of its own passes its own.

    It names the exit that WORKS: a different request is a different key and runs. It does not
    offer to repeat — see the module docstring for why a "yes" could not be honoured.
    """
    hhmm = at_local.strftime("%H:%M")
    if state == PENDING:
        return (f"An identical request started at {hhmm} and its result was not recorded — it may "
                f"have gone through, so I did not repeat it. If you want another one, tell me "
                f"what changes.")
    return (f"I already did exactly this at {hhmm} — I did not repeat it. If you want another "
            f"one, tell me what changes.")


def default_closed_notice(tool: str) -> str:
    """The English, tool-agnostic sentence for a fail-CLOSED refusal: the store could not be
    reached, so a write that must not run twice was held back rather than risked. A caller with a
    language of its own passes its own (``closed_notice``). It names a retry, not a failure of the
    write — nothing was attempted."""
    return ("I could not make sure this would not be recorded twice, so I did not do it — please "
            "try again in a moment.")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:
    """A naive instant is read as UTC — the store and the clock speak UTC by contract."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class IdempotentDispatcher:
    """Withholds an effectful call whose exact twin already succeeded inside its window.

    Wraps, never replaces: the tool surface, the read-only mask and both confirmation gates
    underneath are untouched — it only decides whether ``execute`` reaches the inner dispatcher.
    A call held by gate B never reaches ``execute`` at all, so the guard acts on the confirmed
    replay, which is exactly where "yes" answered twice would otherwise send twice.

    ``rules`` maps a tool name to an :class:`IdempotencyRule` (a bare number is read as the
    window in seconds). Build a FRESH instance per turn: ``scope`` is the turn's requester, and
    the two counters below are per turn.
    """

    # No ``__slots__``, and that is load-bearing — the reason
    # :class:`~cogno_anima.tools.commit_sink.CommitRecordingDispatcher` states: the policy members
    # are bound onto the INSTANCE, and a slot descriptor on the class would satisfy the protocol
    # probe for a source that declared no policy at all.

    def __init__(self, inner: Any, store: Any, *, scope: str,
                 rules: "Mapping[str, Union[IdempotencyRule, float]]",
                 clock: Callable[[], datetime] = _utcnow,
                 tz: Optional[tzinfo] = None,
                 notice: Optional[Notice] = None,
                 closed_notice: Optional[Callable[[str], str]] = None,
                 on_unavailable: Optional[Callable[[str], None]] = None) -> None:
        self._inner = inner
        self._store = store
        self._scope = str(scope or "")
        self._rules: dict[str, IdempotencyRule] = {
            str(k): (v if isinstance(v, IdempotencyRule) else IdempotencyRule(window_s=float(v)))
            for k, v in dict(rules or {}).items()}
        self._clock = clock
        self._tz = tz or timezone.utc
        self._notice = notice or default_notice
        self._closed_notice = closed_notice or default_closed_notice
        self._on_unavailable = on_unavailable
        #: Observability, per turn: calls this guard withheld, and store failures it rode over.
        self.repeats_withheld = 0
        self.store_unavailable = 0
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: dict) -> Any:
        rule = self._rules.get(name)
        if rule is None or rule.window_s <= 0 or not self._scope:
            return await self._inner.execute(name, arguments)
        key = idempotency_key(self._scope, name, arguments, key_arguments=rule.key_arguments)
        try:
            claim = await self._store.claim(key, now=_aware(self._clock()), window_s=rule.window_s)
        except Exception as exc:        # noqa: BLE001 — the rule's direction; see the docstring
            return await self._unchecked(name, arguments, rule, exc)
        state = getattr(claim, "state", None)
        if state in (DONE, PENDING):
            return self._withheld(name, claim)
        if state != CLAIMED:            # a store answering outside its alphabet claimed nothing
            return await self._unchecked(name, arguments, rule, ValueError("claim state"))

        # No ``try`` here, deliberately: a call that RAISES leaves its claim PENDING, because the
        # outcome is unknown (a send that timed out may have gone out). It expires with the window.
        result = await self._inner.execute(name, arguments)
        if call_committed(result):
            try:
                await self._store.complete(key, now=_aware(self._clock()),
                                           window_s=rule.window_s)
            except Exception as exc:    # noqa: BLE001 — the effect happened; say so, do not undo
                self._unavailable(name, "complete", exc)
        else:
            try:
                await self._store.release(key)
            except Exception as exc:    # noqa: BLE001 — a stuck claim only errs towards "not again"
                self._unavailable(name, "release", exc)
        return result

    async def _unchecked(self, name: str, arguments: dict, rule: IdempotencyRule,
                         exc: Exception) -> Any:
        """The repeat check could not run, because the store failed or because it answered
        something that is not a claim: one path for both, so the rule's direction holds for both.
        ``fail_closed`` refuses the call; otherwise it executes unchecked."""
        if rule.fail_closed:
            self._record_store_down(name, "claim")
            logger.warning("event=idempotency_refused_unavailable tool=%s error=%s — the "
                           "repeat check could not run and this write is fail-closed", name,
                           type(exc).__name__)
            return self._refused(name)
        self._unavailable(name, "claim", exc)
        return await self._inner.execute(name, arguments)

    def _withheld(self, name: str, claim: Claim) -> ToolResult:
        self.repeats_withheld += 1
        at_local = _aware(claim.at or self._clock()).astimezone(self._tz)
        hhmm = at_local.strftime("%H:%M")
        sentence = self._notice(name, claim.state, at_local)
        logger.info("event=idempotency_withheld tool=%s state=%s at=%s", name, claim.state, hhmm)
        if claim.state == PENDING:
            head = (f"NOT REPEATED. An identical `{name}` call was STARTED at {hhmm} and its "
                    f"outcome was never recorded — it MAY have gone through. It was not executed "
                    f"again now: do not say it failed, and do not say it was done now.")
        else:
            head = (f"NOT REPEATED. This exact `{name}` call already SUCCEEDED at {hhmm}. It was "
                    f"not executed again, so nothing new was sent or written now; do not call it "
                    f"again with the same arguments.")
        return ToolResult(output=f"{head} Tell the contact exactly this: «{sentence}»",
                          ok=True, side_effect=False)

    def _record_store_down(self, name: str, step: str) -> None:
        """Count the failure and tell the caller's recorder — the half the fail-OPEN and
        fail-CLOSED directions SHARE; they log differently, so the log line is not here."""
        self.store_unavailable += 1
        if self._on_unavailable is not None:
            try:
                self._on_unavailable(step)
            except Exception:           # noqa: BLE001 — a recorder must never cost the call
                logger.warning("event=idempotency_unavailable_hook_failed tool=%s", name)

    def _unavailable(self, name: str, step: str, exc: BaseException) -> None:
        """A store failure the call rides over: at ``claim`` under a rule that is not
        ``fail_closed``, and at ``complete``/``release`` always, because the effect already ran."""
        self._record_store_down(name, step)
        logger.warning("event=idempotency_store_unavailable tool=%s step=%s error=%s — "
                       "proceeding without the repeat check", name, step, type(exc).__name__)

    def _refused(self, name: str) -> ToolResult:
        """Fail-CLOSED: the store gave no usable answer and this tool's rule says a silent repeat is
        worse than a refusal, so the call did NOT run. ``ok=False`` (a recoverable refusal, like
        the other write gates), ``side_effect=False`` (nothing was written)."""
        sentence = self._closed_notice(name)
        said = (f"NOT EXECUTED. The idempotency store was unreachable and `{name}` is a write "
                f"that must not risk running twice, so it was refused WITHOUT running — nothing "
                f"was written now. Tell the contact exactly this: «{sentence}»")
        # In ``error`` too: the executor is shown a CONFIRMED call that failed by its error alone, and
        # the voice leaves out a failed call that has none.
        return ToolResult(output=said, ok=False, side_effect=False, error=said)

    def __getattr__(self, item: str) -> Any:
        """Everything else IS the inner's — a counter on a guard beneath, a finer policy
        predicate a caller reaches down for. The policy members travel the other way, through
        :func:`~cogno_anima.tools.binding.bind_delegated`, because ``__getattr__`` alone is
        invisible to the static resolution Python 3.12 uses for the protocol probe."""
        return getattr(self._inner, item)
