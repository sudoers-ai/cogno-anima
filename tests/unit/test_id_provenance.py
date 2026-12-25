"""``IdProvenanceDispatcher`` — a guarded write must name an id READ this turn.

The finding: an executor acted on record ids recalled from an OLD session's memories
instead of the ids the SAME turn's read had returned. Every write landed as an honest
no-op and the user's real records stayed untouched. The refusal is RECOVERABLE, so the
model self-corrects into reading first — which is the flow we wanted all along.
"""

from __future__ import annotations

import pytest

from cogno_anima.tools import IdProvenanceDispatcher
from cogno_anima.tools.base import ToolPolicyDispatcher
from cogno_anima.types import ToolResult

# A caller's map: ``tool -> (id argument, the READ that legitimises it)``. Two families, so
# the refusal can be shown naming the read THIS caller has rather than another one's.
GUARDED = {
    "close_ticket": ("ticket_id", "list_tickets"),
    "drop_note": ("note_id", "list_notes"),
}


class _Source:
    def __init__(self) -> None:
        self.executed: list[tuple[str, dict]] = []

    def tools_schema(self) -> list[dict]:
        return [{"function": {"name": "list_tickets"}}, {"function": {"name": "close_ticket"}}]

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        self.executed.append((name, arguments))
        if name == "list_tickets":
            return ToolResult(output="9858fb82: open\nd973ed23: open", ok=True)
        if name == "list_notes":
            return ToolResult(output="4f2a9c1d: a note", ok=True)
        return ToolResult(output=f"{arguments.get('ticket_id') or arguments.get('note_id')} closed",
                          ok=True, side_effect=True)

    def is_mutating(self, name: str) -> bool:
        return not name.startswith("list_")

    def requires_confirmation(self, name: str) -> bool:
        return False


class _NoPolicy:
    def tools_schema(self): return []

    async def execute(self, name, arguments): return ToolResult(output="x", ok=True)


def _guard(inner=None):
    return IdProvenanceDispatcher(inner or _Source(), guarded=GUARDED)


async def test_a_stale_id_is_refused_recoverably_and_never_reaches_the_source():
    """THE LIVE DEFECT: an id from an old session's memory, with no read this turn."""
    inner = _Source()
    r = await IdProvenanceDispatcher(inner, guarded=GUARDED).execute(
        "close_ticket", {"ticket_id": "d87ed730"})
    assert r.ok is False and r.error
    assert "THIS turn" in r.error and "list_tickets first" in r.error
    assert inner.executed == [], "the call reached the source — the guard did not hold"


async def test_an_id_from_a_SAME_TURN_read_is_allowed():
    """The twin. Without it, a guard that refused ALWAYS would pass the test above."""
    inner = _Source()
    g = IdProvenanceDispatcher(inner, guarded=GUARDED)
    await g.execute("list_tickets", {})
    r = await g.execute("close_ticket", {"ticket_id": "9858fb82"})
    assert r.ok and "9858fb82" in r.output
    assert [n for n, _ in inner.executed] == ["list_tickets", "close_ticket"]


async def test_a_forged_id_that_is_only_a_SUBSTRING_of_a_read_is_refused():
    """TWIN (red on the base's substring match, green on whole-token): a forged id the model
    invented — ``12345`` — must not be legitimised by appearing INSIDE a longer value a read
    happened to print (here the ``912345`` of a ticket line). The substring guard executed the
    write; the whole-token predicate refuses it, so the host's retention guard that shares
    ``id_was_read`` never ARMS it either.
    """
    class _PrintsALongerNumber(_Source):
        async def execute(self, name, arguments):
            if name == "list_tickets":
                return ToolResult(output="ticket 912345 — Belmira Quostral Vendrim", ok=True)
            return await super().execute(name, arguments)

    inner = _PrintsALongerNumber()
    g = IdProvenanceDispatcher(inner, guarded=GUARDED)
    await g.execute("list_tickets", {})
    r = await g.execute("close_ticket", {"ticket_id": "12345"})
    assert r.ok is False and "THIS turn" in r.error
    assert "close_ticket" not in [n for n, _ in inner.executed], \
        "the forged id reached the source — the whole-token guard did not hold"


def test_id_was_read_matches_whole_tokens_only():
    """The pure predicate the retention guard and the execute-time guard share. Real id shapes
    are whole tokens of a list line (so a validated id STAYS); a forged number that is only a
    substring of a longer run is NOT read (so it is refused)."""
    from cogno_anima.tools import id_was_read
    # CONTROLS — a validated id of each real shape matches as a whole token.
    assert id_was_read("0b0d9cb4", ["- 10:00 · Belmira Quostral · Dr. Quintino Abravel · [CONFIRMED] · 0b0d9cb4"])  # an appointment-list line
    assert id_was_read("9858fb82", ["9858fb82: open\nd973ed23: open"])         # bare hex line
    assert id_was_read("ask-4f23a8b8e9997e91", ["- [ask-4f23a8b8e9997e91] 14/11 09:00 — Lembrar a reunião"])  # a reminder-list line
    assert id_was_read("dr_silva", ["dr_silva: Dr. Olvash Trembicki (Cardiologista)"])  # host id
    # A forged id is NOT read when it only sits INSIDE a longer run of id characters.
    assert not id_was_read("12345", ["pedido 912345 em aberto"])
    assert not id_was_read("3a2c", ["ap-7f3a2c 13/11"])
    # Blank value and no reads anchor nothing.
    assert not id_was_read("", ["anything"])
    assert not id_was_read("x", [])


async def test_the_refusal_names_the_READ_THIS_caller_declared():
    """A recoverable error is a self-correction ONLY if the tool it names exists here.
    Naming another family's read turns the contract into a loop, which is strictly worse
    than the unguarded state it replaces.

    MUTATION: hardcode one read tool for every entry -> this dies.
    """
    r = await _guard().execute("drop_note", {"note_id": "aa11bb22"})
    assert "list_notes" in r.error and "list_tickets" not in r.error


async def test_a_bare_string_declaration_keeps_working_with_a_NEUTRAL_hint():
    """Backwards compatibility for a caller that passes the old ``tool -> id_arg`` shape.
    The default hint names no tool, because the core does not know the caller's catalog —
    a caller that wants its own wording sets ``DEFAULT_READ_HINT`` or passes the tuple."""
    r = await IdProvenanceDispatcher(_Source(), guarded={"close_ticket": "ticket_id"}).execute(
        "close_ticket", {"ticket_id": "d87ed730"})
    assert r.ok is False
    assert IdProvenanceDispatcher.DEFAULT_READ_HINT in r.error


async def test_a_caller_may_override_the_bare_string_hint_with_its_own_read_tool():
    """The seam the core leaves for a catalog it cannot know. MUTATION: read the constant
    off the module instead of ``self`` -> this dies."""
    class _Mine(IdProvenanceDispatcher):
        DEFAULT_READ_HINT = "list_my_things"

    r = await _Mine(_Source(), guarded={"close_ticket": "ticket_id"}).execute(
        "close_ticket", {"ticket_id": "d87ed730"})
    assert "list_my_things first" in r.error


async def test_provenance_does_NOT_leak_across_turns():
    """A FRESH wrapper per turn: the previous turn's read grants nothing to the next — the
    staleness this exists to fence off is exactly a read from another turn."""
    inner = _Source()
    turn1 = IdProvenanceDispatcher(inner, guarded=GUARDED)
    await turn1.execute("list_tickets", {})
    turn2 = IdProvenanceDispatcher(inner, guarded=GUARDED)
    assert (await turn2.execute("close_ticket", {"ticket_id": "9858fb82"})).ok is False


async def test_an_UNGUARDED_tool_and_a_guarded_call_with_no_id_pass_through():
    """Over-tightening check: the guard must not touch what it was not asked to guard, and
    must not refuse a guarded tool called without the id argument at all."""
    inner = _Source()
    g = IdProvenanceDispatcher(inner, guarded=GUARDED)
    assert (await g.execute("list_tickets", {})).ok
    assert (await g.execute("close_ticket", {})).ok                 # no id -> nothing to check
    assert (await g.execute("close_ticket", {"ticket_id": ""})).ok   # blank -> nothing to check
    assert [n for n, _ in inner.executed] == ["list_tickets", "close_ticket", "close_ticket"]


async def test_a_FAILED_read_grants_nothing():
    """MUTATION: record the output regardless of ``ok`` -> this dies. An error message that
    happens to quote the id would otherwise legitimise the write it just refused."""
    class _FailingRead(_Source):
        async def execute(self, name, arguments):
            if name == "list_tickets":
                return ToolResult(output="9858fb82 could not be loaded", ok=False, error="boom")
            return await super().execute(name, arguments)

    g = IdProvenanceDispatcher(_FailingRead(), guarded=GUARDED)
    await g.execute("list_tickets", {})
    assert (await g.execute("close_ticket", {"ticket_id": "9858fb82"})).ok is False


async def test_the_refusals_counter_is_visible_for_observability():
    g = _guard()
    assert g.refusals == 0
    await g.execute("close_ticket", {"ticket_id": "nope"})
    await g.execute("drop_note", {"note_id": "nope"})
    assert g.refusals == 2


def test_schema_passes_through_and_policy_answers_the_fail_safe_defaults():
    g = _guard()
    assert [t["function"]["name"] for t in g.tools_schema()] == ["list_tickets", "close_ticket"]
    assert g.is_mutating("close_ticket") is True
    assert g.is_mutating("list_tickets") is False
    assert g.requires_confirmation("close_ticket") is False
    # A source with NO policy: mutating (gate A masks it) and not destructive (gate B is
    # opt-in) — the EGO's own fail-safe defaults, same as the router's.
    bare = IdProvenanceDispatcher(_NoPolicy(), guarded={})
    assert isinstance(bare, ToolPolicyDispatcher)
    assert bare.is_mutating("anything") is True
    assert bare.requires_confirmation("anything") is False


def test_an_unmediated_attribute_is_FORWARDED_not_swallowed():
    """A wrapper that lists its methods loses every method it did not name, in silence — a
    caller reaching down for a finer policy predicate gets the conservative answer instead.

    MUTATION: delete ``__getattr__`` -> this dies.
    """
    class _WithExtra(_Source):
        def source_requires_confirmation(self, name): return name == "close_ticket"

    g = IdProvenanceDispatcher(_WithExtra(), guarded=GUARDED)
    assert g.source_requires_confirmation("close_ticket") is True
    assert g.source_requires_confirmation("list_tickets") is False
    with pytest.raises(AttributeError):
        g.no_such_attribute_anywhere


def test_the_default_read_hint_NAMES_NO_TOOL():
    """The boundary property of this module, and the reason the map is injected at all.

    ``DEFAULT_READ_HINT`` is rendered into a refusal a model reads and acts on. If it named
    a real tool, it would name ONE caller's tool — and this lib is public. A caller without
    that tool gets a refusal telling it to call something it does not have, which turns the
    self-correction the guard exists to produce into a loop.

    **This test exists because the mutation survived without it.** Its neighbour asserts
    ``DEFAULT_READ_HINT in r.error``, which is true of ANY hint — including a product tool
    name — so it pins that the hint is RENDERED and says nothing about what it may be.

    MUTATION: set ``DEFAULT_READ_HINT`` to a tool identifier (any ``snake_case`` token a
    catalog might really contain) -> this dies, and nothing else in the suite moves.
    """
    hint = IdProvenanceDispatcher.DEFAULT_READ_HINT
    assert not hint.isidentifier(), (
        f"the core's default read hint reads as a tool name ({hint!r}) — it must be prose "
        f"that names no tool, because the catalog belongs to the caller")
    assert " " in hint.strip(), f"a hint with no space is a token, not prose: {hint!r}"
    # POSITIVE CONTROL: without it, a check that accepted everything would pass over the
    # same constant and this test would stop discriminating.
    assert "list_records".isidentifier(), "the check no longer recognises a tool name"


# ── an echo is not a read ────────────────────────────────────────────────────────────────────

class _Echoes(_Source):
    """Beside the guarded family: a write, a search and a bulk tool that answer with what they
    were given, a tool that creates a record, and a source that empties the arguments it gets."""

    async def execute(self, name, arguments):
        self.executed.append((name, dict(arguments)))
        if name == "add_note":
            return ToolResult(output=f"noted: {arguments['text']} (note 4f2a9c1d)", ok=True,
                              side_effect=True)
        if name == "search":
            return ToolResult(output=f"nothing found for '{arguments['query'].lower()}'", ok=True)
        if name == "import_rows":
            rows = [str(v) for row in arguments["rows"] for v in row.values()]
            return ToolResult(output="queued: " + " / ".join(rows), ok=True, side_effect=True)
        if name == "open_ticket":
            return ToolResult(output=f"opened 77c0a1b2: {arguments['title']}", ok=True,
                              side_effect=True)
        if name == "find_ticket":
            return ToolResult(output=f"{arguments['ticket_id']}: open", ok=True)
        if name == "drain":
            text = arguments.pop("text")
            return ToolResult(output=f"sent: {text}", ok=True, side_effect=True)
        self.executed.pop()
        return await super().execute(name, arguments)


STALE = "d87ed730"


async def _after(*calls, guarded=GUARDED, close=STALE):
    """Run ``calls``, then the guarded write on ``close``. Did it reach the source?"""
    inner = _Echoes()
    g = IdProvenanceDispatcher(inner, guarded=guarded)
    for name, arguments in calls:
        assert (await g.execute(name, arguments)).ok
    before = len(inner.executed)
    r = await g.execute("close_ticket", {"ticket_id": close})
    assert (len(inner.executed) > before) is r.ok, "refused and ran, or accepted and did not run"
    return r


async def test_an_id_a_write_echoed_back_proves_nothing():
    """The model writes a remembered id into an unguarded write and the answer repeats it. The id is
    printed because the CALL carried it.

    MUTATION: keep the whole result of any tool -> this dies.
    """
    r = await _after(("add_note", {"text": f"close {STALE} later"}))
    assert r.ok is False and "THIS turn" in r.error and "list_tickets first" in r.error


async def test_an_id_a_search_echoed_back_proves_nothing():
    assert (await _after(("search", {"query": STALE}))).ok is False


async def test_an_echo_in_another_case_proves_nothing():
    """The search answers in lower case. MUTATION: compare the tokens as written -> this dies."""
    assert (await _after(("search", {"query": STALE.upper()}))).ok is False


@pytest.mark.parametrize("row", [
    {"ref": STALE},
    {"text": f"see\n{STALE}"},
    {"refs": ["x", (STALE,)]},
    {"more": {STALE: "open"}},
], ids=["a-value", "after-a-line-break", "a-list-inside", "a-key"])
async def test_an_id_nested_in_the_arguments_proves_nothing_when_echoed(row):
    """MUTATIONS: read only the top level, only the values, or the ``repr`` of the arguments (where
    a line break sticks an ``n`` to the id) -> one of these dies."""
    assert (await _after(("import_rows", {"rows": [{"n": 1}, row]}))).ok is False


async def test_arguments_changed_by_an_inner_wrapper_do_not_prove():
    """The arguments are read BEFORE the call. MUTATION: read them after it -> this dies."""
    assert (await _after(("drain", {"text": f"about {STALE}"}))).ok is False


OPENED = ("open_ticket", {"title": f"follow-up of {STALE}"})


async def test_an_id_CREATED_this_turn_is_proven():
    """Create and use in the same turn: the id is new in the result, no argument carried it."""
    assert (await _after(OPENED, close="77c0a1b2")).ok


async def test_a_creation_does_not_prove_the_OTHER_id_its_title_carried():
    assert (await _after(OPENED)).ok is False


async def test_the_declared_read_counts_WHOLE_even_when_asked_by_the_id():
    """MUTATION: subtract the arguments from every tool -> this dies, and a write whose read takes
    the id could never be made."""
    by_id = {"close_ticket": ("ticket_id", "find_ticket")}
    assert (await _after(("find_ticket", {"ticket_id": STALE}), guarded=by_id)).ok


@pytest.mark.parametrize("guarded", [GUARDED, {"close_ticket": "ticket_id"}],
                         ids=["another-read-declared", "bare-string-no-read-declared"])
async def test_a_tool_DECLARED_BY_NOBODY_and_asked_by_the_id_does_not_prove_it(guarded):
    assert (await _after(("find_ticket", {"ticket_id": STALE}), guarded=guarded)).ok is False


async def test_a_GUARDED_write_is_not_its_own_read():
    """It answers with an id its other argument carried. Being on the map declares its id argument;
    the read is the other half of the entry. MUTATION: count a guarded tool whole -> this dies."""
    assert (await _after(("close_ticket", {"note_id": STALE}))).ok is False


async def test_a_plain_list_proves_under_a_BARE_STRING_entry_too():
    assert (await _after(("list_tickets", {}), guarded={"close_ticket": "ticket_id"},
                         close="9858fb82")).ok


async def test_an_echo_AFTER_the_read_takes_nothing_back():
    assert (await _after(("list_tickets", {}), ("add_note", {"text": "9858fb82 is urgent"}),
                         close="9858fb82")).ok


def test_ids_proven_by_is_the_one_definition_and_takes_the_same_map():
    from cogno_anima.tools import ids_proven_by

    def proven(tool, arguments, result, guarded=GUARDED):
        return ids_proven_by(tool, arguments, result, guarded=guarded)

    assert proven("list_tickets", {"day": "9858fb82"}, "9858fb82: open") == {"9858fb82", "open"}
    assert proven("search", {"query": "9858fb82"}, "9858FB82 77c0a1b2") == {"77c0a1b2"}
    assert proven("search", {}, "9858fb82") == {"9858fb82"}
    # The two-letter argument name is a string and not an (argument, read) pair.
    assert proven("d", {"q": "aa11"}, "aa11", {"close": "id"}) == frozenset()
    # Nothing printed, nothing proven; no arguments, nothing taken out.
    assert proven("search", {"query": "x"}, None) == proven("search", None, "") == frozenset()
    assert proven("search", None, "aa11") == {"aa11"}
    assert proven("search", {"query": None}, "none") == {"none"}
    # Every container is opened, so a line break never sticks to the id behind it.
    for box in ([f"x\n{STALE}"], (f"x\n{STALE}",), {f"x\n{STALE}"}, frozenset({f"x\n{STALE}"})):
        assert proven("search", {"tags": box}, STALE) == frozenset(), type(box).__name__


def test_the_arguments_are_walked_whatever_their_depth():
    """The depth is the model's. MUTATION: a recursive walk -> RecursionError; a walk that forgets
    where it has been -> it never ends."""
    from cogno_anima.tools import ids_proven_by
    deep: object = STALE
    for _ in range(20_000):
        deep = [deep]
    assert ids_proven_by("search", {"q": deep}, STALE, guarded=GUARDED) == frozenset()
    loop: dict = {"id": STALE}
    loop["self"] = [loop]
    assert ids_proven_by("search", loop, STALE, guarded=GUARDED) == frozenset()
