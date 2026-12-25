"""
cogno_anima.tools.write_policy — a write asks before it commits, by default.

A tool source says two things about a tool: that it writes, and that it is destructive. The
executor's gate B holds what is destructive. Neither says whether CREATING a record needs the
person's OK, and that is where a model that skips the "propose, wait for the yes, then write" of
its prompt does the damage: the write commits on the turn that should have proposed it, and the
"yes" of the next turn reads as an instruction still to be carried out. A gate in front of the call
does not depend on the model having read anything.

Three wrappers, each around ONE dispatcher, and the turn's signals two of them read:

* :class:`WriteConfirmingDispatcher` — every write asks. It goes around each source, INSIDE the
  router (:class:`~cogno_anima.tools.composite.CompositeDispatcher`).
* :class:`HesitantWriteDispatcher` — on a turn whose person was tentative, the writes the policy
  exempts ask too. Around the composed dispatcher.
* :class:`DeEscalationDispatcher` — on a turn of sustained frustration, the executor is offered the
  reads and what gets the person out of the conversation, and no other write. Around the composed
  dispatcher, below the one above.
* :class:`TurnSignals` — the envelope the caller places before the turn and fills after the ID.

**No tool is named here.** Which writes are exempt, which never ask, which ask by themselves and
which resolve a frustrated turn are the host's catalog, and they arrive as arguments:

``exempt``
    writes that ask nobody. Each one needs a reason of its own: it IS the confirmation (a
    professional who says "confirm the ten o'clock"), or it is the instruction itself, reversible
    and internal (a reminder). An exemption never lowers what the SOURCE declared destructive.
``self_confirming``
    ``{tool: argument}``. A tool that reads first and asks about what it READ asks better than a
    gate that knows only its name, and held by name it never gets to ask (gate C of the executor).
    It counts only while the source DECLARES that argument in its own schema, so a source without
    the capability is held as before. The argument is what the tool's own proposal hands back: it
    has to be something a caller cannot know before the proposal, or the first call commits.
``never_held``
    writes for which being asked is the harm: the way out to a human being, a registration that
    would stop half done. Whatever is here belongs in ``exempt`` as well. If asking is the harm, it
    is the harm whichever gate asks.
``allow``
    writes a frustrated turn still offers: the ones that get the person out, and everything in
    ``never_held``. Holding a write still offers it, for the next turn; masking it does not.

**What the source says needs confirmation is held.** Whatever the tables say, and whatever else the
source says about the tool: one it calls destructive and also calls a read asks. The tables waive only
the question a source did not ask for.

**What lets a write through is exactly ``False``.** Every one of these wrappers reads the policy
underneath, and a policy that raises, or answers something that is not a boolean, has not said a
write is harmless. It is read as the strict answer, with one WARNING
(``event=policy_unreadable``). A member that is absent, or ``None``, is no answer: the next one that
could tell is asked. Leaving one of the four tables out makes the policy stricter, never looser.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Mapping, Optional

from cogno_anima.tools.binding import bind_delegated

log = logging.getLogger(__name__)

__all__ = [
    "DeEscalationDispatcher",
    "HesitantWriteDispatcher",
    "TurnSignals",
    "WriteConfirmingDispatcher",
    "delegation_record",
    "signals_from_id",
]


def _names(value: "Iterable[str]") -> "frozenset[str]":
    """A table of tool names. A bare ``str`` is ONE name, never its characters."""
    return frozenset({value} if isinstance(value, str) else value)


def _answers(asked: "Callable[[str], Any]", name: str, wanted: bool) -> bool:
    """Whether a policy method answers exactly ``wanted`` about the tool ``name``.

    ``wanted`` is the answer that lets a call through, so whatever is not that answer refuses it:
    the other boolean, no boolean at all, an exception."""
    try:
        answer = asked(name)
    except Exception:       # noqa: BLE001 — a gate never opens because its question failed
        answer = None
    if answer is not True and answer is not False:
        log.warning("event=policy_unreadable tool=%s — the policy underneath raised or did not "
                    "answer with a boolean; read as the strict answer", name)
    return answer is wanted


def _may(layer: Any, member: str, name: str) -> bool:
    """Whether ``layer`` HAS this policy member and it answers anything but ``False``. A member that
    is absent, or ``None``, answers nothing."""
    asked = getattr(layer, member, None)
    return asked is not None and not _answers(asked, name, False)


class WriteConfirmingDispatcher:
    """Every tool of ``inner`` that writes requires confirmation, unless a table says otherwise, and
    every tool the source says needs one, whatever a table says.

    It satisfies ``ToolPolicyDispatcher``, so the executor's gate B holds the call and the host's
    usual return trip (the next message says yes) commits it.

    The policy members are DECLARED on the class, as the id-provenance guard's are: this wrapper
    answers for a source that has no policy, and the answer is that everything there writes. It
    forwards the protocol and :meth:`confirms_itself` / :meth:`source_requires_confirmation`, and
    nothing else: what a source carries besides is asked of the source.

    ``extra_confirm`` is read FIRST: it holds a tool the source does not mark as a write, and a name
    in both lists asks. ``aliases`` is ``{function: the name the tables use}``, for a skill whose
    several functions are one entry of the host's catalog. The tables are read under both names.
    """

    def __init__(self, inner: Any, *, exempt: "Iterable[str]" = (),
                 self_confirming: "Optional[Mapping[str, str]]" = None,
                 extra_confirm: "Iterable[str]" = (),
                 aliases: "Optional[Mapping[str, str]]" = None) -> None:
        self._inner = inner
        self._exempt = _names(exempt)
        self._self_confirming = dict(self_confirming or {})
        self._extra = _names(extra_confirm)
        self._aliases = dict(aliases or {})

    # ── ToolDispatcher (pass-through) ──────────────────────────────────────
    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: dict) -> Any:
        return await self._inner.execute(name, arguments)

    # ── ToolPolicyDispatcher ───────────────────────────────────────────────
    def is_mutating(self, name: str) -> bool:
        asked = getattr(self._inner, "is_mutating", None)
        return asked is None or not _answers(asked, name, False)

    def requires_confirmation(self, name: str) -> bool:
        known_as = {name, self._aliases.get(name, name)}
        if known_as & self._extra or self.source_requires_confirmation(name):
            return True
        if known_as & self._exempt or self.confirms_itself(name):
            return False
        return self.is_mutating(name)

    def source_requires_confirmation(self, name: str) -> bool:
        """What the SOURCE declared, without this gate's blanket rule.

        :meth:`requires_confirmation` flattens two facts, "the source marked this destructive" and
        "this writes and nobody exempted it". A wrapper above needs them apart:
        :class:`HesitantWriteDispatcher` may waive the second and never the first. A method of its
        own, and not an attribute somebody reaches down for, so a layer in between can forward it
        (:meth:`CompositeDispatcher.source_requires_confirmation
        <cogno_anima.tools.composite.CompositeDispatcher.source_requires_confirmation>` does).
        A source that has the finer predicate itself is asked both questions, and one of them is
        enough. A source with no policy declared nothing.
        """
        return (_may(self._inner, "requires_confirmation", name)
                or _may(self._inner, "source_requires_confirmation", name))

    def confirms_itself(self, name: str) -> bool:
        """Whether the tool asks by itself, per call: it is in ``self_confirming`` AND the source
        declares the argument named there.

        Read from the schema and not from the list alone. That is the difference between trusting a
        name and knowing that this source can do it. A schema that is missing, malformed or raises
        answers ``False``, and the gate holds.
        """
        argument = self._self_confirming.get(name)
        if not argument:
            return False
        try:
            for tool in self._inner.tools_schema():
                fn = tool.get("function") or {}
                if fn.get("name") == name:
                    declared = (fn.get("parameters") or {}).get("properties")
                    return isinstance(declared, dict) and argument in declared
        except Exception:       # noqa: BLE001 — a gate never opens because its question failed
            log.warning("event=self_confirming_probe_failed tool=%s — the source's schema could "
                        "not be read; the call is held", name)
        return False


class TurnSignals:
    """What the ID found out about this turn, for the wrappers built before it ran.

    The chain is built before the ID stage and the signals exist only after it, so the caller
    places this object first and fills it later. It has to be a MUTABLE placed by the caller: a
    turn's metadata is copied shallowly on the way in, so an object placed before the turn is the
    same object all the way down, while a key stamped from inside never comes back.

    One envelope, and a policy apart for each reader. ``hesitant`` is read by
    :class:`HesitantWriteDispatcher` and ``emotional_override`` by :class:`DeEscalationDispatcher`.
    The rest is for a host that hands a request over to the persona that owns its domain, and
    :func:`delegation_record` turns it into the turn's record:

    * ``delegate_to`` — the persona the hand-over is ARMED for, and ``delegation_domain`` the domain
      that decided it;
    * ``delegation_offered`` — whether the transfer tool was on the surface the executor saw.
      ``None`` means nobody asked;
    * ``delegation_withheld`` — the persona of a hand-over that was decided and NOT armed. It is not
      ``delegate_to``: arming a hand-over with nothing to call is a promise the turn cannot keep;
    * ``delegation_withheld_reason`` — why it never reached the surface, in the host's own words.
    """

    __slots__ = ("hesitant", "emotional_override", "delegate_to", "delegation_domain",
                 "delegation_offered", "delegation_withheld", "delegation_withheld_reason")

    def __init__(self, hesitant: bool = False, emotional_override: bool = False,
                 delegate_to: str = "", delegation_domain: str = "") -> None:
        self.hesitant = hesitant
        self.emotional_override = emotional_override
        self.delegate_to = delegate_to
        self.delegation_domain = delegation_domain
        self.delegation_offered: "Optional[bool]" = None
        self.delegation_withheld = ""
        self.delegation_withheld_reason = ""


def signals_from_id(id_result: Any, *, grounding_repair: bool = False) -> TurnSignals:
    """The turn's signals out of the ID's result (:class:`~cogno_anima.types.IdResult`).

    A function and not two lines inside a host's hook, so that the rule can be exercised without
    assembling a turn: a test of the wrappers alone stays green over a producer that stamps wrong.

    ``grounding_repair`` says this pass re-runs the executor to make a write an earlier answer
    claimed and never made. The hesitation does not hold there, because the write it would hold is
    the repair itself. The frustration does: a mask leaves a repair what it needs, and a frustrated
    person is not less so because the answer is being repaired. Only ``True`` drops the hesitation.
    """
    return TurnSignals(
        hesitant=(bool(getattr(id_result, "needs_confirmation", False))
                  and grounding_repair is not True),
        emotional_override=bool(getattr(id_result, "emotional_override", None)),
    )


def delegation_record(signals: TurnSignals, *, stop_reason: str = "") -> "dict[str, Any]":
    """The turn's hand-over as a record: ``domain``, ``target``, ``offered``, ``withheld_reason``.

    One invariant: **a record with a target never leaves with ``offered=None``.** ``None`` is what a
    turn with no decision leaves, and a hand-over that was decided on a turn that then ended before
    the executor (the scope guard refused it, say) has nobody to write the ``False``. It is written
    here, with the turn's own ``stop_reason`` as the reason: the hand-over does not own that fact and
    gives it no second name.

    A ``False`` always says why. When neither the host nor the turn did, the reason is ``unknown``,
    which is a fact; the empty string is the absence of one. A reason beside anything but a ``False``
    is dropped.
    """
    target = signals.delegate_to or signals.delegation_withheld
    offered, reason = signals.delegation_offered, signals.delegation_withheld_reason
    if target and offered is None:
        offered = False
    if target and offered is False and not reason:
        reason = str(stop_reason or "") or "unknown"
    return {"domain": signals.delegation_domain, "target": target, "offered": offered,
            "withheld_reason": reason if offered is False else ""}


class HesitantWriteDispatcher:
    """When the PERSON was tentative, a write asks even if the policy underneath exempts it.

    :attr:`IdResult.needs_confirmation <cogno_anima.types.IdResult.needs_confirmation>` is the ID
    saying the request was framed as a question or a possibility. An exemption argued from "they
    already told us" has nothing to stand on there: "could you maybe remind me tomorrow?" is not yet
    the instruction "remind me tomorrow" is.

    **It only tightens.** A hesitant turn adds a question and never removes one. The two tables that
    do waive something say so:

    * ``never_held`` waives this gate AND the gate underneath, on any turn: its blanket rule, and its
      ``extra_confirm``, so a name in both tables is not held. It never waives what the source itself
      declared destructive, and it is read before the inner verdict: below it, it would be unreachable
      for the very writes it names;
    * ``checked_elsewhere`` waives only the question of a tentative turn, for a write that a layer
      ABOVE this one asks about after checking the call. Name it at the one place that also builds
      that layer.

    A tool that asks by itself is not held by name here either: the call would stop before it could
    read what it proposes. The inner is asked (:meth:`WriteConfirmingDispatcher.confirms_itself`),
    and where a layer in between does not forward the question nobody answers it: the write is held.

    **A source with NO policy is not held here**, and that is the executor's own contract for gate B:
    without the protocol nothing says a tool writes, and a tentative person needs the executor to
    read freely. For the same reason ``is_mutating`` is bound only when the source has it. Declaring
    it would answer the executor's probe on behalf of a source that declared nothing.

    With no envelope (``turn`` is ``None``) every turn is a tentative one.
    """

    def __init__(self, inner: Any, *, turn: TurnSignals, never_held: "Iterable[str]" = (),
                 checked_elsewhere: "Iterable[str]" = ()) -> None:
        self._inner = inner
        self._turn = turn
        self._never_held = _names(never_held)
        self._checked_elsewhere = _names(checked_elsewhere)
        bind_delegated(self, inner, "is_mutating")

    def tools_schema(self) -> "list[dict]":
        return self._inner.tools_schema()

    async def execute(self, name: str, arguments: dict) -> Any:
        return await self._inner.execute(name, arguments)

    def requires_confirmation(self, name: str) -> bool:
        destructive = self._source_says_destructive(name)
        if name in self._never_held and not destructive:
            return False
        if destructive or _may(self._inner, "requires_confirmation", name):
            return True
        if not getattr(self._turn, "hesitant", True) or name in self._checked_elsewhere:
            return False
        asks = getattr(self._inner, "confirms_itself", None)
        if asks is not None and _answers(asks, name, True):
            return False
        held = _may(self._inner, "is_mutating", name)
        if held:
            log.info("event=hesitant_hold tool=%s — the person was tentative and the tool does not "
                     "ask by itself", name)
        return held

    def _source_says_destructive(self, name: str) -> bool:
        """Did the SOURCE mark this destructive, as opposed to a blanket rule on top of it?

        ``never_held`` says "hesitation does not hold this", never "this never asks".
        ``source_requires_confirmation`` answers it, forwarded by the router and by the wrappers in
        between. Where a layer has no such answer (it does not forward the question, or the member is
        there and is ``None``) the two facts cannot be told apart, and the flattened answer is used,
        which holds.
        """
        finer = getattr(self._inner, "source_requires_confirmation", None)
        return _may(self._inner, "requires_confirmation" if finer is None
                    else "source_requires_confirmation", name)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's — including what nobody thought to forward."""
        return getattr(self._inner, name)


class DeEscalationDispatcher:
    """On a turn of sustained frustration, offer the reads and the way out, and no other write.

    The alternative is a turn with no executor at all, which costs an angry person the answer they
    came for. Here the executor still reads, and writes only what is in ``allow``.

    **It narrows the SURFACE, not the policy.** It filters what :meth:`tools_schema` offers, and the
    executor refuses a call to a tool that was not offered. ``is_mutating`` and
    ``requires_confirmation`` are the inner's, untouched. The executor's read-only mask would do the
    opposite: it hides every write, the way out to a human being included.

    ``allow`` has no default. It is read by NAME and before any question to the policy, so the way
    out survives a source that cannot be classified, and forgetting it would close that door without
    a word. ``confirmed`` is what the person already said yes to on the turn before: a "yes, cancel
    it, and what a terrible service" is a confirmation and a frustrated message at once, and masking
    the call would drop what they just approved.

    A tool whose policy is absent, raises or does not answer with a boolean may write, so it is not
    offered. With no envelope (``turn`` is ``None``) every turn is masked.

    ``offer_unclassified=True`` is the UNSAFE legacy behaviour, kept for a host that already depends
    on it. Do not turn it on in a new one. A tool nobody classified is then offered: over a source with
    no policy that is every tool, writes included, so there is no mask at all, and one question that
    raises lifts it as well. Each time it offers something, the WARNING of a degraded mask says so
    (``offered_unclassified=True``). Only the literal ``True`` turns it on.
    """

    def __init__(self, inner: Any, *, turn: TurnSignals, allow: "Iterable[str]",
                 confirmed: "Iterable[str]" = (), offer_unclassified: bool = False) -> None:
        self._inner = inner
        self._turn = turn
        self._allow = _names(allow) | _names(confirmed)
        self._offer_unclassified = offer_unclassified is True
        bind_delegated(self, inner, "is_mutating", "requires_confirmation")

    def tools_schema(self) -> "list[dict]":
        schema = self._inner.tools_schema()
        if not getattr(self._turn, "emotional_override", True):
            return schema
        writes = getattr(self._inner, "is_mutating", None)
        kept: "list[dict]" = []
        unread = offered = False
        for tool in schema:
            answer = None
            try:
                name = (tool.get("function") or {}).get("name", "")
                if name in self._allow:
                    kept.append(tool)
                    continue
                if writes is not None:
                    answer = writes(name)
            except Exception:       # noqa: BLE001 — a mask must not be what ends the turn
                if self._offer_unclassified:
                    kept, unread, offered = list(schema), True, True
                    break
            if answer is False:
                kept.append(tool)
            elif answer is not True:
                unread = True
                if self._offer_unclassified and not answer:
                    kept.append(tool)
                    offered = True
        if unread:
            log.warning("event=deescalation_mask_degraded offered_unclassified=%s — a tool of this "
                        "turn could not be classified: the policy underneath is absent, raised or did "
                        "not answer with a boolean. It is offered only under offer_unclassified, and "
                        "a frustrated turn may then write", offered)
        return kept

    async def execute(self, name: str, arguments: dict) -> Any:
        return await self._inner.execute(name, arguments)

    def __getattr__(self, name: str) -> Any:
        """Everything else IS the inner's — including what nobody thought to forward."""
        return getattr(self._inner, name)
