"""
cogno_anima.tools.id_provenance — a guarded write must name an id READ this turn.

The finding this exists for: an executor acted on record ids recalled from an OLD
session's injected memories instead of the ids the SAME turn's read had just returned.
Every write landed as an honest no-op ("was ALREADY CONFIRMED"), the reply said so, and
the user's REAL pending records stayed untouched. A docstring plea ("ids MUST come from a
read in THIS turn") does not beat a seductive memory; this guard makes the discipline
DETERMINISTIC:

    a guarded tool call is refused (recoverably) unless its id argument literally
    appeared, EARLIER IN THE SAME TURN, in a successful result of the read that tool
    declares.

The refusal text tells the model to read first, so the recoverable-error contract
(``ToolResult(ok=False)`` is fed back and the model self-corrects) turns the guard into
exactly the read→write flow we want, at the cost of one extra cheap read. Deliberately NOT
satisfied by ids in the injected context/memories — that is precisely the stale source
being fenced off.

**Proof is per tool, never pooled.** Any tool that keeps free text is a way round a pool: the model
writes a remembered id into a reminder, a note or a draft, lists them, and the listing prints the id
although its own call never carried it. So a guarded tool that declares its read accepts the ids of
THAT read's results and no other tool's (:func:`ids_proven_by`). An id CREATED this turn is no
exception: the answer of the tool that created it is not the read, and the refusal asks for the read.

**A declared read counts whole**, also when it was asked by the id, and that puts two duties on it.
When it finds nothing it fails (``ok=False``) or does not print the id it was asked for. And it prints
no text a person or a model wrote: an id inside such text is proven like any other, because nothing
here can tell the two apart. Do not declare a read that does.

**An echo is not a read.** Where a tool declares no read there is no result to prefer, and one rule is
left: a tool that answers with the text it was given ("noted: …", "nothing found for …") prints an id
because the model wrote it into the call, so a result proves what it printed MINUS what its own call
was given. It does not see the two steps above; only declaring the read does.

**The guarded map is injected, never defaulted here.** Which tools take an id, what that
argument is called, and which read legitimises it are facts about the CALLER's tool
catalog; the core would be guessing. The read tool is part of the declaration because it
is part of the REFUSAL — naming a tool this persona does not have turns a self-correction
into a loop.

Scope notes (the caller's, and worth stating because both are load-bearing):

* **Per turn.** Build a FRESH instance each turn, so provenance never leaks across turns —
  that would recreate the staleness this fences off.
* **A confirmation turn should not be wrapped.** A call held by the confirmation gate was
  proposed from a read on the PROPOSE turn and approved by the user; demanding a re-read
  on the bare "yes" turn would break the confirmation UX.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from cogno_anima.types import ToolResult

logger = logging.getLogger(__name__)

__all__ = ["IdProvenanceDispatcher", "id_was_read", "ids_proven_by"]

#: A maximal run of id characters — letters, digits, ``-`` and ``_``. An appointment id (8 bare
#: hex, ``0b0d9cb4``), a reminder id (``ask-`` + 16 hex) or a host id (``dr_silva``) is ONE token;
#: a number embedded in a longer run of digits is not a token of its own.
_ID_TOKEN = re.compile(r"[A-Za-z0-9_-]+")


def _argument_tokens(value: object) -> "set[str]":
    """Every id token in a call's arguments, lower-cased: keys and values, at any depth.

    Each string is read as it is, never through the ``repr`` of what contains it: there a line break
    becomes the letters ``\\n`` and sticks to the id that follows it. A loop rather than a recursion,
    because the depth is the model's, and each container is walked once.
    """
    tokens: set[str] = set()
    pending: list[object] = [value]
    walked: dict[int, object] = {}        # by id, and holding the object so the id stays its own
    while pending:
        item = pending.pop()
        if isinstance(item, (Mapping, list, tuple, set, frozenset)):
            if id(item) in walked:
                continue
            walked[id(item)] = item
            pending.extend(item)          # a mapping's keys
            if isinstance(item, Mapping):
                pending.extend(item.values())
        elif item is not None:
            tokens.update(t.lower() for t in _ID_TOKEN.findall(str(item)))
    return tokens


def ids_proven_by(tool: str, arguments: object, result: object, *, for_tool: str,
                  guarded: "Mapping[str, str | tuple[str, str]]") -> "frozenset[str]":
    """The ids ONE successful result of ``tool`` proves for a call to ``for_tool``.

    ``guarded`` is the map :class:`IdProvenanceDispatcher` takes, and ``for_tool`` the tool that is
    about to receive the id. When its entry declares a read (the pair), the results of that read
    prove everything they printed and the results of any other tool prove nothing: not a listing of
    another family, not the answer of the tool that created the record.

    A bare-string entry, or a tool the map does not have, declares no read. There, any tool's result
    proves what it printed minus what its own call was given (in any case, since a tool may answer in
    another case than it was asked in), and a read some OTHER entry declares counts whole. That is
    the weaker rule: text planted through one tool and listed by another passes it.

    ``for_tool`` has no default on purpose: without it the answer would be the pooled one.

    One definition for the two readers of :func:`id_was_read`: call it once per successful result of
    the turn, with the arguments AS THE MODEL WROTE THEM, and pass what it returns as ``reads``.
    """
    entry = guarded.get(for_tool)
    if isinstance(entry, tuple) and entry[1] != tool:
        return frozenset()
    printed = frozenset(_ID_TOKEN.findall(str(result or "")))
    if any(isinstance(entry, tuple) and entry[1] == tool for entry in guarded.values()):
        return printed
    given = _argument_tokens(arguments)
    return frozenset(token for token in printed if token.lower() not in given)


def id_was_read(value: str, reads: "Iterable[str]") -> bool:
    """Did ``value`` appear as a WHOLE TOKEN in any of ``reads`` (what the OK tool results of THIS
    turn proved for the tool that takes it, see :func:`ids_proven_by`)? The one predicate the two guards share — :meth:`IdProvenanceDispatcher.execute`
    at call time, and a host-side retention guard when it decides whether to ARM
    a held call — so the two cannot disagree about what counts as "read this turn". One definition
    per rule (this repo's standing lesson; the same reason ``committed_this_turn`` is one
    function).

    **Whole token, not substring.** A forged id ``12345`` must not be legitimised by appearing
    INSIDE a printed phone (``...912345...``) or a date a read happened to show: the match is
    against the id-character tokens of each read (:data:`_ID_TOKEN`), so a real id matches as
    itself while a number embedded in a longer run does not. This is STRICTER than the historical
    substring test it replaces, and deliberately: a held call whose id is only a substring of some
    unrelated value was never read, and arming it asks the contact to confirm a record that does
    not exist.

    Exact (case-sensitive): ids are exact strings, and folding case would widen the match. A
    blank ``value`` is never "read" — there is nothing to anchor.
    """
    wanted = str(value or "").strip()
    if not wanted:
        return False
    for read in reads or ():
        if wanted in _ID_TOKEN.findall(str(read or "")):
            return True
    return False


def _well_formed(entry: object) -> bool:
    """An id argument's name, alone or paired with the name of the read that legitimises it."""
    names = entry if isinstance(entry, tuple) and len(entry) == 2 else (entry,)
    return all(isinstance(name, str) and name.strip() for name in names)


class IdProvenanceDispatcher:
    """Refuse a guarded write whose id was not returned by its read earlier this turn.

    ``guarded`` maps ``tool name → (id argument, the READ that legitimises it)``; the ids that
    read returned are the only ones the tool accepts. A bare string is accepted for the id
    argument alone, so a map written as ``{"cancel_x": "x_id"}`` keeps working against a caller
    that never needed the hint; it declares no read and gets the weaker rule of
    :func:`ids_proven_by`, whatever the hint says. Any other shape is a ``ValueError`` here,
    once, instead of an error inside the turn's tool calls.
    """

    #: What a bare-string entry means when the caller named no read tool. Deliberately
    #: neutral: the refusal then says "read the relevant list first" instead of naming a
    #: tool the persona may not have.
    DEFAULT_READ_HINT = "the corresponding list tool"

    def __init__(self, inner: Any, *,
                 guarded: "Mapping[str, str | tuple[str, str]]") -> None:
        declared = dict(guarded)
        for tool, entry in declared.items():
            if not _well_formed(entry):
                raise ValueError(
                    f"guarded[{tool!r}] must be the name of the id argument, or the pair "
                    f"(id argument, read tool); got {entry!r}")
        self._inner = inner
        self._guarded: dict[str, tuple[str, str]] = {
            k: (v if isinstance(v, tuple) else (v, self.DEFAULT_READ_HINT))
            for k, v in declared.items()}
        self._no_read = frozenset(k for k, v in declared.items() if not isinstance(v, tuple))
        # The ok results of THIS turn, by the tool that gave them: (what it was given, what it said).
        self._seen: dict[str, list[tuple[set[str], str]]] = {}
        self.refusals = 0                   # observability: refusals absorbed this turn

    def tools_schema(self) -> list[dict]:
        return self._inner.tools_schema()

    def _proven_for(self, name: str) -> Iterator[str]:
        """The ids this turn's results prove for a call to ``name``."""
        # A bare string became a pair with the HINT, which is wording and not a declaration: it is
        # asked for as a tool the map does not have.
        for_tool = "" if name in self._no_read else name
        for source, answers in self._seen.items():
            for given, said in answers:
                yield from ids_proven_by(source, given, said, for_tool=for_tool,
                                         guarded=self._guarded)

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        entry = self._guarded.get(name)
        if entry:
            arg, read_tool = entry
            wanted = str(arguments.get(arg, "") or "").strip()
            if wanted and not id_was_read(wanted, self._proven_for(name)):
                self.refusals += 1
                # The argument's NAME (the caller's catalogue) and the id's LENGTH — the id
                # itself is a value the model wrote into a call.
                logger.warning("event=id_provenance_refused tool=%s arg=%s id_len=%d", name,
                               arg, len(wanted))
                return ToolResult(output="", ok=False, error=(
                    f"'{arg}={wanted}' was not returned by any read in THIS turn — the id may "
                    f"be stale (from memory or an earlier conversation). Call "
                    f"{read_tool} first and use ONLY ids from its result."))
        given = _argument_tokens(arguments)      # before the call: a source may change them
        result = await self._inner.execute(name, arguments)
        if result.ok and result.output:
            self._seen.setdefault(name, []).append((given, result.output))
        return result

    # ── ToolPolicyDispatcher passthrough (the EGO gates keep working) ─────────────────
    #
    # Declared unconditionally, and answering the EGO's own fail-safe defaults when the
    # inner has no policy: mutating (so gate A's read-only mask hides it) and not
    # destructive (gate B is opt-in). That is the same choice
    # :class:`~cogno_anima.tools.composite.CompositeDispatcher` makes, and the opposite of
    # the recording wrappers, which bind these conditionally — the difference is that those
    # add no verdict of their own, so a probe answering True over them would be a claim
    # about a source they merely observe.
    def is_mutating(self, name: str) -> bool:
        inner = getattr(self._inner, "is_mutating", None)
        return inner(name) if inner else True

    def requires_confirmation(self, name: str) -> bool:
        inner = getattr(self._inner, "requires_confirmation", None)
        return inner(name) if inner else False

    # ── delegation for anything this wrapper does not mediate ────────────────────────
    # A wrapper that lists its methods LOSES every method it did not think of, and does it
    # in silence. A caller reaching DOWN the chain for a finer policy predicate
    # (``source_requires_confirmation`` — did the SOURCE itself call this destructive, as
    # opposed to a blanket "every unexempted write confirms" rule a gate layered on top)
    # found three wrappers in a row swallowing it, and fell back to its conservative answer,
    # which HOLDS: a contact asking to be transferred to a person was answered "shall I
    # proceed?" and never transferred.
    #
    # Forwarding by name fixes the CLASS, not one method: the next policy predicate
    # traverses without anyone having to remember this file. What this wrapper DOES mediate
    # stays mediated — an explicitly defined method always wins over ``__getattr__``.
    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)
