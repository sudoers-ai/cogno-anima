"""The write policy a host stacks around its tools (``cogno_anima.tools.write_policy``).

Every rule is tried on the COMPOSED chain as well as on the class that holds it: one wrapper may be
right alone and be undone by the one below it. The tables are invented here (a seed library's desk),
because the package names no tool.

* ``lend_packet`` writes, and nobody exempts it;
* ``note_down`` writes and is exempt (the instruction is the confirmation);
* ``call_keeper`` writes, and being asked first is the harm (the way out to a human being);
* ``discard_tray`` writes and asks by itself: it reads the tray, proposes, and wants the proof back;
* ``find_packet`` reads.
"""

from __future__ import annotations

import inspect
import itertools
import logging

import pytest

from cogno_anima import metakeys as mk
from cogno_anima import tools
from cogno_anima.stages.ego import EgoStage
from cogno_anima.tools import (
    CommitRecordingDispatcher, CompositeDispatcher, ConfirmArgumentRecordingDispatcher,
    DeEscalationDispatcher, HesitantWriteDispatcher, IdProvenanceDispatcher, ToolPolicyDispatcher,
    TurnSignals, WriteConfirmingDispatcher, delegation_record, held_calls, new_confirm_args,
    signals_from_id)
from cogno_anima.tools import write_policy
from cogno_anima.types import IdResult, ToolResult
from tests.unit.test_ego import SYS, ScriptedToolCallingBackend, _ctx, _m, _tool_turn

WRITES = ("lend_packet", "note_down", "call_keeper", "discard_tray")
TOOLS = ("find_packet", *WRITES)

EXEMPT = frozenset({"note_down", "call_keeper"})
NEVER_HELD = frozenset({"call_keeper"})
SELF_CONFIRMING = {"discard_tray": "tray_proof"}
ALLOW = NEVER_HELD | {"leave_message"}

#: What a policy method may answer instead of a boolean.
UNREADABLE = [None, 0, "", "false", 1, "no", [], RuntimeError("the store is gone")]
_IDS = ["none", "zero", "blank", "text_false", "one", "text_no", "list", "raises"]


def _schema(name, *arguments):
    return {"type": "function", "function": {
        "name": name, "description": "", "parameters": {
            "type": "object", "properties": {a: {"type": "string"} for a in arguments}}}}


class _Bare:
    """A source with no policy: it offers tools and says nothing about them."""

    names = TOOLS

    def __init__(self, *, declares=("tray", "tray_proof")) -> None:
        self.declares = declares
        self.ran: "list[str]" = []

    def tools_schema(self):
        return [_schema(n, *(self.declares if n == "discard_tray" else ("x",))) for n in self.names]

    async def execute(self, name, arguments):
        self.ran.append(name)
        return ToolResult(output="done", ok=True, side_effect=name in WRITES)


class _Source(_Bare):
    """…and one with a policy. ``destructive`` is what the source itself marks so."""

    refusals = 4

    def __init__(self, *, destructive=(), **kw) -> None:
        super().__init__(**kw)
        self.destructive = frozenset(destructive)

    def is_mutating(self, name):
        return name != "find_packet"

    def requires_confirmation(self, name):
        return name in self.destructive


def _says(answer):
    def method(self, name=""):
        if isinstance(answer, Exception):
            raise answer
        return answer
    return method


def _answering(**methods):
    """A policy source whose named members answer ``methods``, whatever they are asked."""
    return type("_Answering", (_Source,), {m: _says(a) for m, a in methods.items()})()


def _gate(source=None, **over):
    return WriteConfirmingDispatcher(source or _Source(), **{
        "exempt": EXEMPT, "self_confirming": SELF_CONFIRMING, **over})


def _hesitant(inner=None, *, hesitant=True, **over):
    return HesitantWriteDispatcher(inner or _gate(), turn=TurnSignals(hesitant=hesitant), **{
        "never_held": NEVER_HELD, **over})


def _asked(dispatcher, names=TOOLS):
    return {n for n in names if dispatcher.requires_confirmation(n)}


def _offered(dispatcher):
    return {t["function"]["name"] for t in dispatcher.tools_schema()}


@pytest.fixture
def said(caplog):
    with caplog.at_level(logging.INFO, logger="cogno_anima.tools.write_policy"):
        yield lambda event="": [r.getMessage() for r in caplog.records
                                if r.getMessage().startswith(f"event={event}")]


def test_the_names_are_the_packages():
    here = {n for n in tools.__all__
            if getattr(getattr(tools, n), "__module__", "") == write_policy.__name__}
    assert here == set(write_policy.__all__) and len(here) == 6


# ── every write asks ───────────────────────────────────────────────────────────────────────

def test_a_write_asks_without_anybody_naming_it():
    assert _asked(WriteConfirmingDispatcher(_Source())) == set(WRITES)


def test_what_a_table_exempts_does_not_ask_and_the_rest_still_does():
    assert _asked(_gate()) == {"lend_packet"}


@pytest.mark.parametrize("name", ["note_down", "discard_tray"])
def test_no_table_lowers_what_the_source_marked_destructive(name):
    assert _gate(_Source(destructive={name})).requires_confirmation(name) is True


def test_a_tool_marked_destructive_asks_even_when_the_same_source_calls_it_a_read():
    """Two answers of one source that disagree. The one that asks is the one that counts."""
    marked = _answering(is_mutating=False, requires_confirmation=True)
    assert _asked(WriteConfirmingDispatcher(marked)) == _asked(_gate(marked)) == set(TOOLS)
    assert _asked(_hesitant(_gate(marked), hesitant=False)) == set(TOOLS)
    assert _gate(marked).is_mutating("lend_packet") is False, "what it says of writing is untouched"


def test_a_name_held_on_purpose_is_held_whatever_else_says():
    everywhere = _gate(exempt=TOOLS, extra_confirm=TOOLS)
    assert _asked(everywhere) == set(TOOLS), "a read named there asks too"


def test_a_source_with_no_policy_is_a_source_that_writes():
    gate = WriteConfirmingDispatcher(_Bare(), exempt=EXEMPT)
    assert isinstance(gate, ToolPolicyDispatcher)
    assert gate.is_mutating("find_packet") is True
    assert _asked(gate) == set(TOOLS) - EXEMPT
    assert gate.source_requires_confirmation("lend_packet") is False, "it declared nothing"


@pytest.mark.parametrize("answer", UNREADABLE, ids=_IDS)
def test_an_answer_that_is_no_boolean_holds(answer, said):
    assert _gate(_answering(is_mutating=answer)).is_mutating("find_packet") is True
    assert _gate(_answering(is_mutating=answer)).requires_confirmation("find_packet") is True
    unread = _gate(_answering(requires_confirmation=answer))
    assert unread.requires_confirmation("find_packet") is True, "a read asks the source too"
    assert unread.requires_confirmation("note_down") is True, "an exemption asks the source"
    assert unread.requires_confirmation("discard_tray") is True, "and so does the third door"
    assert said("policy_unreadable") and "the store is gone" not in "".join(said("policy_unreadable"))


def test_a_policy_that_answers_and_one_that_is_absent_leave_no_line(said):
    for source in (_Source(), _Bare(), _Source(destructive=WRITES)):
        for chain in (_gate(source), _hesitant(_gate(source), hesitant=False), _hesitant(source)):
            _asked(chain, {"find_packet", "lend_packet", "call_keeper"})
    _asked(_gate(_answering(tools_schema=[{"function": {"name": "discard_tray"}}])))
    assert said("policy_unreadable") == said("self_confirming_probe_failed") == []


async def test_the_gate_changes_no_schema_and_no_call():
    source = _Source()
    gate = _gate(source)
    assert gate.tools_schema() == source.tools_schema()
    assert (await gate.execute("lend_packet", {"x": "basil"})).ok and source.ran == ["lend_packet"]
    assert not hasattr(gate, "refusals"), "it forwards the protocol and nothing else"


# ── one entry of the catalog, several functions ────────────────────────────────────────────

ALIASES = {"set_bell": "bell", "stop_bell": "bell"}


@pytest.mark.parametrize("tables, held", [
    ({"exempt": {"bell"}}, set()),
    ({"exempt": {"set_bell"}}, {"stop_bell"}),
    ({"exempt": ()}, {"set_bell", "stop_bell"}),
    ({"exempt": {"bell"}, "extra_confirm": {"bell"}}, {"set_bell", "stop_bell"}),
    ({"exempt": {"bell"}, "extra_confirm": {"stop_bell"}}, {"stop_bell"}),
], ids=["the_group", "one_function", "neither", "group_held", "one_held"])
def test_the_tables_are_read_under_both_names(tables, held):
    assert _asked(_gate(aliases=ALIASES, **tables), ALIASES) == held


def test_a_group_named_to_be_held_is_held_when_the_source_calls_it_a_read():
    reads = _answering(is_mutating=False)
    assert _asked(_gate(reads, aliases=ALIASES, extra_confirm={"bell"}), ALIASES) == set(ALIASES)
    assert _asked(_gate(reads, aliases=ALIASES), ALIASES) == set()


def test_a_table_that_changes_later_opens_nothing():
    asks, known_as = dict(SELF_CONFIRMING), dict(ALIASES)
    for given in ({"self_confirming": asks}, {"aliases": known_as, "exempt": {"bell"}}):
        gate = _gate(**given)
        asks["lend_packet"], known_as["lend_packet"] = "x", "bell"
        assert gate.requires_confirmation("lend_packet") is True
        del asks["lend_packet"], known_as["lend_packet"]


def test_a_bare_name_is_one_name_and_not_its_characters():
    assert _gate(exempt="note_down").requires_confirmation("note_down") is False
    assert _gate(exempt="abc").requires_confirmation("a") is True


# ── the third door: the tool that asks by itself ───────────────────────────────────────────

def test_a_tool_that_reads_before_it_asks_is_not_held_by_name():
    assert _gate().confirms_itself("discard_tray") is True
    assert _gate().requires_confirmation("discard_tray") is False


@pytest.mark.parametrize("declares", [(), ("tray",), ("tray", "proof_of_tray")],
                         ids=["nothing", "another", "a_longer_name"])
def test_a_source_that_does_not_declare_the_argument_is_held_as_before(declares):
    gate = _gate(_Source(declares=declares))
    assert gate.confirms_itself("discard_tray") is False
    assert gate.requires_confirmation("discard_tray") is True


def test_declaring_the_argument_is_not_enough_without_the_name():
    class _Other(_Source):
        def tools_schema(self):
            return [_schema("lend_packet", "tray_proof"), *super().tools_schema()]

    assert _gate(_Other()).requires_confirmation("lend_packet") is True


@pytest.mark.parametrize("argument", ["", None, True, 1], ids=repr)
def test_an_entry_that_names_no_argument_opens_nothing(argument):
    gate = _gate(_Source(declares=("tray", "")), self_confirming={"discard_tray": argument})
    assert gate.confirms_itself("discard_tray") is False


@pytest.mark.parametrize("schema", [
    None, [], [None], [{"function": None}, {"another": "shape"}],
    [{"function": {"name": "discard_tray"}}],
    [{"function": {"name": "discard_tray", "parameters": ["properties"]}}],
    [{"function": {"name": "discard_tray", "parameters": {"properties": ["tray_proof"]}}}],
    [{"function": {"name": "discard_tray", "parameters": {"properties": "tray_proof"}}}],
], ids=["none", "empty", "no_entry", "no_function", "no_parameters", "list_parameters",
        "list_properties", "text_properties"])
def test_a_schema_that_cannot_be_read_holds(schema):
    source = _Source()
    source.tools_schema = lambda: schema
    assert _gate(source).requires_confirmation("discard_tray") is True


def test_an_entry_that_is_no_tool_hides_nobody():
    source = _Source()
    whole = [{"function": None}, *source.tools_schema()]
    source.tools_schema = lambda: whole
    assert _gate(source).confirms_itself("discard_tray") is True


def test_a_schema_that_raises_holds_and_says_so(said):
    source = _Source()
    source.tools_schema = lambda: _says(RuntimeError("transport: packet of basil"))(source)
    assert _gate(source).confirms_itself("discard_tray") is False
    (line,) = said("self_confirming_probe_failed")
    assert _gate(source).requires_confirmation("discard_tray") is True
    assert "tool=discard_tray " in line and "basil" not in line


# ── the tentative turn ─────────────────────────────────────────────────────────────────────

def test_a_firm_turn_is_the_policy_underneath():
    assert _asked(HesitantWriteDispatcher(_gate(), turn=TurnSignals())) == {"lend_packet"}
    assert _asked(_hesitant(hesitant=False)) == _asked(_gate()) == {"lend_packet"}


def test_a_tentative_turn_makes_an_exempt_write_ask():
    assert _asked(_hesitant()) == {"lend_packet", "note_down"}


def test_it_only_tightens():
    for destructive in itertools.combinations(TOOLS, 2):
        gate = _gate(_Source(destructive=destructive))
        for never_held in ((), NEVER_HELD):
            firm = _asked(_hesitant(gate, hesitant=False, never_held=never_held))
            assert firm <= _asked(_hesitant(gate, never_held=never_held))


def test_the_held_write_leaves_a_line_and_the_tool_that_asks_by_itself_does_not(said):
    chain = _hesitant()
    assert chain.requires_confirmation("note_down") is True
    assert chain.requires_confirmation("discard_tray") is False
    (line,) = said("hesitant_hold")
    assert "tool=note_down " in line


@pytest.mark.parametrize("answer", [*UNREADABLE, False], ids=[*_IDS, "false"])
def test_only_true_says_a_tool_asks_by_itself(answer):
    # The policy underneath lets it through, so this answer is what decides.
    source = _answering(requires_confirmation=False, confirms_itself=answer)
    assert _hesitant(source).requires_confirmation("discard_tray") is True
    assert _hesitant(_answering(requires_confirmation=False, confirms_itself=True)
                     ).requires_confirmation("discard_tray") is False


def test_a_layer_that_does_not_forward_the_question_holds():
    class _Opaque(CompositeDispatcher):
        confirms_itself = None

    assert _hesitant(CompositeDispatcher([_gate()])).requires_confirmation("discard_tray") is False
    assert _hesitant(_Opaque([_gate()])).requires_confirmation("discard_tray") is True


@pytest.mark.parametrize("source, held", [
    (_Source(), False), (_Source(declares=("tray",)), True),
    (_Source(destructive={"discard_tray"}), True)], ids=["asks", "cannot_ask", "destructive"])
def test_through_the_whole_chain_the_tool_that_asks_is_left_to_ask(source, held):
    chain = _chain(source, hesitant=True, exempt=EXEMPT)
    assert chain.requires_confirmation("discard_tray") is held
    assert chain.requires_confirmation("note_down") is True, "the control: a tentative turn"


@pytest.mark.parametrize("answer", UNREADABLE, ids=_IDS)
def test_a_tentative_turn_over_an_unreadable_policy_asks(answer):
    for member in ("requires_confirmation", "is_mutating"):
        source = _answering(**{"requires_confirmation": False, member: answer})
        assert _hesitant(source).requires_confirmation("find_packet") is True


def test_a_read_and_a_source_with_no_policy_do_not_ask():
    """A tentative person needs the executor to read; and without a policy gate B does not exist."""
    assert _hesitant().requires_confirmation("find_packet") is False
    bare = _hesitant(_Bare())
    assert _asked(bare) == set() and not isinstance(bare, ToolPolicyDispatcher)
    assert isinstance(_hesitant(), ToolPolicyDispatcher)


def test_a_write_checked_above_is_not_asked_twice():
    above = _hesitant(checked_elsewhere={"note_down", "lend_packet"})
    assert above.requires_confirmation("note_down") is False
    assert above.requires_confirmation("lend_packet") is True, "the policy underneath still holds it"


# ── the writes for which being asked is the harm ───────────────────────────────────────────

def _chain(source, *, hesitant, exempt):
    """Router, id provenance, mask, tentative turn, commit sink: the order a host builds."""
    turn = TurnSignals(hesitant=hesitant)
    chain = CompositeDispatcher([_gate(source, exempt=exempt)])
    chain = IdProvenanceDispatcher(chain, guarded={})
    chain = DeEscalationDispatcher(chain, turn=turn, allow=ALLOW)
    chain = HesitantWriteDispatcher(chain, turn=turn, never_held=NEVER_HELD)
    return CommitRecordingDispatcher(chain, [])


@pytest.mark.parametrize("hesitant", [True, False], ids=["tentative", "firm"])
@pytest.mark.parametrize("exempt", [EXEMPT, frozenset()], ids=["exempt_too", "not_exempt"])
def test_the_way_out_is_never_held_through_the_whole_chain(hesitant, exempt):
    """``not_exempt`` is the case that proves the ORDER: the blanket rule underneath asks, and the
    floor has to be read before that verdict."""
    chain = _chain(_Source(), hesitant=hesitant, exempt=exempt)
    assert chain.requires_confirmation("call_keeper") is False
    assert chain.requires_confirmation("lend_packet") is True, "the control: the rest still asks"


@pytest.mark.parametrize("hesitant", [True, False], ids=["tentative", "firm"])
def test_the_floor_does_not_swallow_what_the_source_marked_destructive(hesitant):
    marked = _Source(destructive={"call_keeper"})
    assert _chain(marked, hesitant=hesitant, exempt=EXEMPT).requires_confirmation("call_keeper")
    assert _hesitant(marked, hesitant=hesitant).requires_confirmation("call_keeper"), (
        "and with no finer predicate underneath, the flattened answer holds")


@pytest.mark.parametrize("wrap", [lambda s: s, _gate, lambda s: _masked(s, emotional=False)],
                         ids=["bare", "gated", "masked"])
@pytest.mark.parametrize("hesitant", [True, False], ids=["tentative", "firm"])
def test_a_finer_answer_that_is_none_is_no_answer(wrap, hesitant):
    """The member is there and holds nothing: that layer cannot tell, which is not a "no"."""
    marked = _Source(destructive={"call_keeper"})
    marked.source_requires_confirmation = None
    assert _hesitant(wrap(marked), hesitant=hesitant).requires_confirmation("call_keeper") is True
    calm = _Source()
    calm.source_requires_confirmation = None
    assert _hesitant(wrap(calm), hesitant=hesitant).requires_confirmation("call_keeper") is False


def test_a_policy_member_that_is_none_is_an_absent_one(said):
    source = _Source()
    source.is_mutating = source.requires_confirmation = source.confirms_itself = None
    assert _asked(_gate(source)) == _asked(_gate(_Bare()))
    assert _asked(_hesitant(source)) == set() == _asked(_hesitant(_Bare()))
    assert _offered(_masked(source)) == {"call_keeper"} and said("policy_unreadable") == []


@pytest.mark.parametrize("answer", UNREADABLE, ids=_IDS)
def test_the_floor_waives_nothing_over_an_unreadable_source(answer):
    source = _answering(requires_confirmation=answer)
    assert _hesitant(_gate(source)).requires_confirmation("call_keeper") is True


def test_a_name_in_both_tables_is_not_held():
    """``never_held`` is the host saying that asking is the harm, whichever gate asks. The gate alone
    still answers for its own table."""
    gate = _gate(extra_confirm=NEVER_HELD)
    assert gate.requires_confirmation("call_keeper") is True
    assert _hesitant(gate).requires_confirmation("call_keeper") is False


def test_a_bare_name_waives_and_offers_itself_and_not_its_parts():
    parts = _hesitant(never_held="call_keeper_now", checked_elsewhere="note_down_now")
    assert _asked(parts) >= {"call_keeper", "note_down"}
    assert _offered(_masked(allow="call_keeper_now", confirmed="lend_packet_now")) == {"find_packet"}
    assert _offered(_masked(allow="call_keeper")) == {"find_packet", "call_keeper"}


def test_nothing_is_waived_that_nobody_named():
    assert HesitantWriteDispatcher(_gate(exempt=()), turn=TurnSignals()).requires_confirmation(
        "call_keeper") is True


# ── the whole table ────────────────────────────────────────────────────────────────────────

ABSENT = object()
#: What a source may have where a policy method goes. The last two answer with no boolean.
MEMBERS = {"absent": ABSENT, "none": None, "no": False, "yes": True, "text": "no", "blank": ""}


def _made_of(writes, flat, finer):
    members = {"is_mutating": writes, "requires_confirmation": flat,
               "source_requires_confirmation": finer}
    return type("_MadeOf", (_Bare,), {
        n: a if a is None else _says(a) for n, a in members.items() if a is not ABSENT})()


def _has(answer):
    return answer is not ABSENT and answer is not None


def _may(answer):
    """The member is there and it does not say no."""
    return _has(answer) and answer is not False


def _held(name, writes, flat, finer, *, gated, routed, tentative, elsewhere):
    """The policy, written as the reasons to hold a call, one per line."""
    destructive = _may(flat) or _may(finer) if gated or not _has(finer) else _may(finer)
    if destructive or name in NEVER_HELD:
        return destructive
    if _may(flat) or (gated and writes is not False and name not in EXEMPT | set(SELF_CONFIRMING)):
        return True
    asks_by_itself = gated and name in SELF_CONFIRMING
    if gated:
        may_write = writes is not False
    elif routed:        # it takes a "no" from a whole policy, and assumes a write otherwise
        may_write = writes is not False or not _has(flat)
    else:
        may_write = _may(writes)
    return tentative and not elsewhere and not asks_by_itself and may_write


def _around(source, *, gated, routed, masked, turn, elsewhere):
    inner = _gate(source) if gated else source
    if routed:
        inner = CompositeDispatcher([inner])
    if masked:
        inner = DeEscalationDispatcher(inner, turn=turn, allow=ALLOW)
    return HesitantWriteDispatcher(inner, turn=turn, never_held=NEVER_HELD,
                                   checked_elsewhere=TOOLS if elsewhere else ())


@pytest.mark.parametrize("finer", MEMBERS)
@pytest.mark.parametrize("flat", MEMBERS)
@pytest.mark.parametrize("writes", MEMBERS)
def test_every_cell_of_the_decision(writes, flat, finer):
    """Each answer a source may give × the layers over it × the turn × the tables.

    Two things are held: the decision is the one :func:`_held` spells, and **a tool any layer says is
    destructive or needs confirmation is held**. That has one exception, and the exception is what
    ``never_held`` is: a layer that tells the two questions apart, and answers that the source did not
    mark it."""
    says = MEMBERS[writes], MEMBERS[flat], MEMBERS[finer]
    for gated, routed, masked, elsewhere in itertools.product((True, False), repeat=4):
        for turn, tentative in ((TurnSignals(), False), (TurnSignals(hesitant=True), True),
                                (TurnSignals(emotional_override=True), False), (None, True)):
            chain = _around(_made_of(*says), gated=gated, routed=routed, masked=masked, turn=turn,
                            elsewhere=elsewhere)
            for name in TOOLS:
                held = chain.requires_confirmation(name)
                cell = (name, gated, routed, masked, elsewhere, tentative)
                assert held is _held(name, *says, gated=gated, routed=routed, tentative=tentative,
                                     elsewhere=elsewhere), cell
                told_apart = name in NEVER_HELD and not gated and says[2] is False
                if (_may(says[1]) or _may(says[2])) and not told_apart:
                    assert held is True, cell


# ── the frustrated turn ────────────────────────────────────────────────────────────────────

def _masked(source=None, *, emotional=True, **over):
    return DeEscalationDispatcher(source or _Source(), turn=TurnSignals(emotional_override=emotional),
                                  **{"allow": ALLOW, **over})


def test_a_calm_turn_offers_the_table_as_it_is():
    source = _Source()
    assert _masked(source, emotional=False).tools_schema() == source.tools_schema()
    assert DeEscalationDispatcher(source, turn=TurnSignals(), allow=()).tools_schema() == (
        source.tools_schema())


def test_a_frustrated_turn_keeps_the_reads_and_the_way_out():
    assert _offered(_masked()) == {"find_packet", "call_keeper"}
    twice_over = _masked(allow={"find_packet", "call_keeper"}).tools_schema()
    assert len(twice_over) == 2, "a read that is also named is offered once"


def test_a_mask_that_classified_every_tool_leaves_no_line(said):
    assert _offered(_masked()) == {"find_packet", "call_keeper"}
    assert said("deescalation_mask_degraded") == []


def test_what_the_person_already_approved_stays():
    assert _offered(_masked(confirmed={"discard_tray"})) == {
        "find_packet", "call_keeper", "discard_tray"}


def test_the_way_out_has_to_be_named():
    with pytest.raises(TypeError, match="allow"):
        DeEscalationDispatcher(_Source(), turn=TurnSignals())


@pytest.mark.parametrize("answer", UNREADABLE, ids=_IDS)
def test_a_tool_nobody_could_classify_is_not_offered(answer, said):
    assert _offered(_masked(_answering(is_mutating=answer))) == {"call_keeper"}
    (line,) = said("deescalation_mask_degraded")
    assert "offered_unclassified=False " in line and "the store is gone" not in line


def test_a_source_with_no_policy_offers_the_way_out_and_nothing_else():
    bare = _masked(_Bare())
    assert _offered(bare) == {"call_keeper"} and not isinstance(bare, ToolPolicyDispatcher)


@pytest.mark.parametrize("entry", [None, "lend_packet", {"function": "lend_packet"},
                                   {"function": {"name": ["lend_packet"]}}],
                         ids=["none", "text", "text_function", "list_name"])
def test_an_entry_that_is_no_tool_is_dropped_and_the_turn_goes_on(entry):
    source = _Source()
    whole = [entry, *source.tools_schema()]
    source.tools_schema = lambda: whole
    assert _offered(_masked(source)) == {"find_packet", "call_keeper"}


@pytest.mark.parametrize("source", [
    _Bare(), _answering(is_mutating=None), _answering(is_mutating=RuntimeError("the store is gone")),
], ids=["no_policy", "no_answer", "raises"])
def test_offering_what_is_not_classified_is_an_option_and_it_says_so(source, said):
    assert _masked(source, offer_unclassified=True).tools_schema() == source.tools_schema()
    (line,) = said("deescalation_mask_degraded")
    assert "offered_unclassified=True " in line and "the store is gone" not in line


def test_that_option_offers_no_write_the_source_did_classify_and_then_says_nothing(said):
    assert _offered(_masked(offer_unclassified=True)) == {"find_packet", "call_keeper"}
    assert _masked(_Bare(), offer_unclassified=True, emotional=False).tools_schema()
    assert said("deescalation_mask_degraded") == [], "it changed nothing, on either turn"


def test_that_option_says_so_when_it_offers_one_tool_of_many(said):
    source = _Source()
    source.is_mutating = lambda name: None if name == "note_down" else name != "find_packet"
    assert _offered(_masked(source, offer_unclassified=True)) == {
        "find_packet", "call_keeper", "note_down"}
    assert "offered_unclassified=True " in said("deescalation_mask_degraded")[0]
    source.is_mutating = lambda name: 1 if name == "note_down" else name != "find_packet"
    assert _offered(_masked(source, offer_unclassified=True)) == {"find_packet", "call_keeper"}
    assert "offered_unclassified=False " in said("deescalation_mask_degraded")[1]


def test_no_envelope_is_a_turn_that_masks_and_asks():
    """The caller forgot to place it. That makes a rule stricter, and never switches it off."""
    assert _offered(DeEscalationDispatcher(_Source(), turn=None, allow=ALLOW)) == {
        "find_packet", "call_keeper"}
    assert _asked(HesitantWriteDispatcher(_gate(), turn=None, never_held=NEVER_HELD)) == {
        "lend_packet", "note_down"}


@pytest.mark.parametrize("switch", [None, 0, 1, "", "true", "false", [True]], ids=repr)
def test_only_true_turns_that_option_on(switch):
    assert _offered(_masked(_Bare(), offer_unclassified=switch)) == {"call_keeper"}


def test_masking_is_stronger_than_holding_so_both_policies_meet():
    turn = TurnSignals(hesitant=True, emotional_override=True)
    chain = HesitantWriteDispatcher(
        DeEscalationDispatcher(_gate(exempt=EXEMPT | {"leave_message"}), turn=turn,
                               allow=ALLOW | {"note_down"}),
        turn=turn, never_held=NEVER_HELD)
    assert _offered(chain) == {"find_packet", "note_down", "call_keeper"}
    assert _asked(chain, _offered(chain)) == {"note_down"}


# ── the wrappers stay transparent ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("wrap", [_hesitant, _masked], ids=["tentative", "frustrated"])
async def test_what_a_wrapper_does_not_mediate_is_the_inners(wrap):
    source = _Source()
    wrapped = wrap(source)
    for member in ("is_mutating", "requires_confirmation"):
        assert inspect.getattr_static(wrapped, member), "bound, so the executor's probe sees it"
    assert wrapped.refusals == 4 and wrapped.is_mutating("lend_packet") is True
    assert (await wrapped.execute("find_packet", {})).ok and source.ran == ["find_packet"]
    with pytest.raises(AttributeError):
        inspect.getattr_static(wrap(_Bare()), "is_mutating")


# ── the signals ────────────────────────────────────────────────────────────────────────────

def _id(**over):
    return IdResult(triad_route="EGO", metrics=_m("id"), **over)


def test_the_signals_come_from_the_id():
    calm, tentative = signals_from_id(_id()), signals_from_id(_id(needs_confirmation=True))
    assert (calm.hesitant, calm.emotional_override) == (False, False)
    assert (tentative.hesitant, tentative.emotional_override) == (True, False)
    upset = signals_from_id(_id(emotional_override="sustained_frustration"))
    assert (upset.hesitant, upset.emotional_override) == (False, True)
    nothing = signals_from_id(None)
    assert (nothing.hesitant, nothing.emotional_override) == (False, False)


@pytest.mark.parametrize("repair, hesitant", [
    (True, False), (False, True), (None, True), (1, True), ("true", True)], ids=repr)
def test_only_a_repair_drops_the_hesitation_and_it_leaves_the_frustration(repair, hesitant):
    signals = signals_from_id(
        _id(needs_confirmation=True, emotional_override="sustained_frustration"),
        grounding_repair=repair)
    assert (signals.hesitant, signals.emotional_override) == (hesitant, True)


# ── the hand-over's record ─────────────────────────────────────────────────────────────────

def _record(*, stop_reason="", offered=None, withheld="", reason="", **signals):
    turn = TurnSignals(**signals)
    turn.delegation_offered, turn.delegation_withheld = offered, withheld
    turn.delegation_withheld_reason = reason
    return delegation_record(turn, stop_reason=stop_reason)


def test_a_turn_with_no_decision_leaves_an_empty_record():
    assert _record() == {"domain": "", "target": "", "offered": None, "withheld_reason": ""}
    assert _record(offered=False)["withheld_reason"] == "", "nothing was withheld from anybody"


@pytest.mark.parametrize("given, offered, why", [
    ({"offered": True}, True, ""),
    ({"offered": True, "reason": "left over"}, True, ""),
    ({"offered": False, "reason": "no_transfer_tool"}, False, "no_transfer_tool"),
    ({"offered": False}, False, "unknown"),
    ({"stop_reason": "scope_blocked"}, False, "scope_blocked"),
    ({"stop_reason": "scope_blocked", "reason": "nobody_there"}, False, "nobody_there"),
    ({}, False, "unknown"),
    ({"stop_reason": None}, False, "unknown"),
], ids=["offered", "stale_reason", "no_tool", "no_reason", "turn_ended", "own_reason", "nobody_said",
        "no_stop"])
def test_a_target_never_leaves_without_an_answer_and_a_no_says_why(given, offered, why):
    armed = _record(delegate_to="KEEPER", delegation_domain="SEEDS", **given)
    assert armed == {"domain": "SEEDS", "target": "KEEPER", "offered": offered,
                     "withheld_reason": why}
    withheld = _record(withheld="CLERK", delegation_domain="SEEDS", **given)
    assert withheld == {**armed, "target": "CLERK"}


# ── through the executor ───────────────────────────────────────────────────────────────────

async def _turn(source, tool, **meta):
    backend = ScriptedToolCallingBackend([_tool_turn(tool, {"x": "basil"}), {"content": "Done."}])
    chain = _hesitant(CompositeDispatcher([_gate(source)]), hesitant=False)
    return (await EgoStage().process(_ctx(**meta), backend, chain, system_prompt=SYS)).ego_result


async def test_a_write_is_proposed_and_the_yes_runs_it():
    source = _Source()
    held = await _turn(source, "lend_packet")
    assert source.ran == [] and [h.tool for h in held.pending_confirmation] == ["lend_packet"]
    await _turn(source, "lend_packet", **{mk.EGO_CONFIRMED: {"lend_packet"}})
    assert source.ran == ["lend_packet"]


async def test_a_tool_marked_destructive_and_called_a_read_does_not_run_unasked():
    source = _answering(is_mutating=False, requires_confirmation=True)
    held = await _turn(source, "lend_packet")
    assert source.ran == [] and [h.tool for h in held.pending_confirmation] == ["lend_packet"]


async def test_an_exempt_write_and_a_read_run_at_once():
    source = _Source()
    for tool in ("note_down", "find_packet"):
        assert not (await _turn(source, tool)).pending_confirmation
    assert source.ran == ["note_down", "find_packet"]


# ── a tentative person, and a tool that asks by itself ─────────────────────────────────────

class _Asked(ToolResult):
    confirm_arguments: dict = {}


class _Trays(_Source):
    """``discard_tray`` reads the tray, asks about what it read, and discards on the proof of that
    question alone. A proof is made when the tool asks, and it is good once."""

    def __init__(self) -> None:
        super().__init__()
        self.proofs: "dict[str, str]" = {}
        self.discarded: "list[str]" = []

    async def execute(self, name, arguments):
        result = await super().execute(name, arguments)
        if name != "discard_tray":
            return result
        tray = arguments["tray"]
        if tray not in self.proofs or arguments.get("tray_proof") != self.proofs[tray]:
            self.proofs[tray] = f"{tray}-{len(self.ran)}"
            return _Asked(output=f"The tray of {tray} has 12 sprouts. Discard it?", ok=False,
                          needs_confirmation=True,
                          confirm_arguments={"tray_proof": self.proofs[tray]})
        del self.proofs[tray]
        self.discarded.append(tray)
        return result


async def _said(source, *calls, hesitant=False, yes_to=()):
    """One turn of the whole chain: what the executor did, and the calls it leaves to be confirmed.
    ``calls`` are what the model asks for, and ``yes_to`` the held calls the person agreed to."""
    asked = new_confirm_args()
    chain = ConfirmArgumentRecordingDispatcher(
        _chain(source, hesitant=hesitant, exempt=EXEMPT), asked)
    backend = ScriptedToolCallingBackend([*(_tool_turn(n, a) for n, a in calls), {"content": "Ok."}])
    meta = {mk.EGO_CONFIRMED: {c["tool"] for c in yes_to}, mk.EGO_CONFIRMED_CALLS: list(yes_to)}
    ctx = _ctx(**(meta if yes_to else {}))
    result = (await EgoStage().process(ctx, backend, chain, system_prompt=SYS)).ego_result
    return result, held_calls(result.pending_confirmation, confirm_arguments=asked)


BASIL, MINT = ("discard_tray", {"tray": "basil"}), ("discard_tray", {"tray": "mint"})


async def test_a_tentative_person_is_asked_by_the_tool_and_their_yes_runs_it_once():
    source = _Trays()
    proposed, held = await _said(source, BASIL, hesitant=True)
    assert source.discarded == [] and not proposed.has_side_effects
    assert [c.result for c in proposed.pending_confirmation] == [
        "The tray of basil has 12 sprouts. Discard it?"], "it read before it asked"
    done, left = await _said(source, BASIL, yes_to=held)
    assert source.discarded == ["basil"] and done.has_side_effects, "once, although it was reissued"
    assert left == []


async def test_a_no_runs_nothing():
    source = _Trays()
    await _said(source, BASIL, hesitant=True)
    refused, left = await _said(source)
    assert source.discarded == [] and left == [] and not refused.has_side_effects
    again, left = await _said(source, BASIL)
    assert source.discarded == [] and len(left) == 1, "and asking for it again is a new question"


@pytest.mark.parametrize("other, asks", [(MINT, 0), (("lend_packet", {"x": "basil"}), 1)],
                         ids=["another_tray", "another_tool"])
async def test_a_yes_is_to_the_call_that_was_proposed_and_to_no_other(other, asks):
    source = _Trays()
    _, held = await _said(source, BASIL, hesitant=True)
    done, left = await _said(source, other, yes_to=held)
    assert source.discarded == ["basil"] and "lend_packet" not in source.ran
    assert [(t.tool, t.arguments) for t in done.tools_executed if t.ok] == [
        ("discard_tray", held[0]["arguments"])]
    assert len(left) == asks


async def test_a_yes_to_a_proposal_does_not_carry_the_proof_of_another():
    source = _Trays()
    _, basil = await _said(source, BASIL, hesitant=True)
    await _said(source, MINT, hesitant=True)
    swapped = [{**basil[0], "arguments": {**basil[0]["arguments"], "tray": "mint"}}]
    await _said(source, yes_to=swapped)
    assert source.discarded == []
