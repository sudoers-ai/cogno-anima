"""`tools.scoped`: what the person of a turn may see and call, and who they are taken for.

What most of this file keeps out is a value nobody vouched for that travels as if somebody had: a role
with no name beside it, a name the model wrote, an address the model chose. Every argument that says who
is asking is held to the same rules, off ONE table that the first test keeps complete.

A rowing club with invented tools and people. ``_Shed`` records what reached the source, and a test
about a refusal asserts that nothing did.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import itertools
import json
import logging
import random
import uuid
from collections import UserDict
from dataclasses import FrozenInstanceError, fields
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages.ego import EgoStage
from cogno_anima.tools import CompositeDispatcher, ToolPolicyDispatcher, scoped as scoped_module
from cogno_anima.tools.scoped import (
    IDENTITY_REFUSAL,
    NO_ROW_TOOLS,
    ROLE_REFUSAL,
    IdentityScopedDispatcher,
    RolePolicy,
    RoleScopedDispatcher,
    RowTools,
    identity_directory,
    merge_policies,
    policy_for,
)
from cogno_anima.tools.write_policy import HesitantWriteDispatcher, TurnSignals, WriteConfirmingDispatcher
from cogno_anima.types import ToolResult
from tests.unit.test_ego import SYS, ScriptedToolCallingBackend, _ctx, _tool_turn

PROBE = "tell_the_cox"
CLOSE, CANCEL, OUTINGS, BOOK = "close_a_lane", "cancel_outing", "outings", "book_outing"
ROWS = RowTools(agenda_writes={CLOSE}, row_writes={CANCEL}, listings={OUTINGS}, bookings={BOOK})

TEAM = [{"label": "Oren Falk", "email": "oren@example.com"}]
ME = {"own_id": "r-41", "own_role": "EMPLOYEE", "own_name": "Tamsin Reye",
      "own_email": "tamsin@example.com", "said": "que horas saio amanhã?"}


async def _team() -> "list[dict[str, str]]":
    return TEAM


#: flag -> (the argument, what the caller of these tests has for it).
GIVEN = {
    "pin_identity_id": ("identity_id", ME["own_id"]),
    "pin_user_id": ("user_id", ME["own_id"]),
    "inject_role": ("role", "EMPLOYEE"),
    "inject_said": ("said", ME["said"]),
    "inject_identity_label": ("identity_label", ME["own_name"]),
    "inject_identity_email": ("identity_email", ME["own_email"]),
    "inject_identity_directory": ("identity_directory", TEAM),
}
WHO = {argument for argument, _ in GIVEN.values()}
#: What the model writes in each: somebody else.
FORGED = {argument: f"forged {argument}" for argument in WHO}
#: The names that are no role of the team.
VISITORS = {"guest": "GUEST", "in_small_letters": "guest", "missing": "", "blank": "  ", "none": None,
            "unknown": "OWNER", "lookalike": "ADM\u0131N", "a_number": 7}


def _tool(name: str, *arguments: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": f"what {name} does",
        "parameters": {"type": "object", "properties": {a: {"type": "string"} for a in arguments},
                       "required": list(arguments)}}}


class _Shed:
    """A source with no policy that records what reached it."""

    oars = 8

    def __init__(self, *tools: dict) -> None:
        self.tools = list(tools)
        self.calls: "list[tuple[str, dict]]" = []

    def tools_schema(self) -> "list[dict]":
        return self.tools

    async def execute(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(output="done", ok=True, side_effect=True)


class _Answers(_Shed):
    """The same source, that answers both questions of the policy with ``answer``."""

    def __init__(self, answer: Any, *tools: dict) -> None:
        super().__init__(*(tools or (_tool(PROBE),)))
        self.answer = answer

    def is_mutating(self, name: str) -> Any:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    requires_confirmation = is_mutating


def _scoped(source: Any, **options: Any) -> RoleScopedDispatcher:
    allowed = (options.pop("allowed") if "allowed" in options
               else [t["function"]["name"] for t in source.tools_schema()])
    policy = options.pop("policy", None) or RolePolicy(allowed=allowed, **options.pop("flags", {}))
    return RoleScopedDispatcher(source, **{"rows": ROWS, "policy": policy,
                                           "check_address": lambda stored: stored,
                                           "identity_directory": _team, **options})


def _run(dispatcher: Any, name: str, **arguments: Any) -> ToolResult:
    return asyncio.run(dispatcher.execute(name, arguments))


def _sent(dispatcher: Any, name: str = PROBE, **arguments: Any) -> dict:
    source = dispatcher._inner
    source.calls.clear()
    result = _run(dispatcher, name, **arguments)
    assert result.ok, result.error
    [(called, sent)] = source.calls
    assert called == name
    return sent


def _refused(dispatcher: Any, name: str, refusal: str = ROLE_REFUSAL, **arguments: Any) -> bool:
    result = _run(dispatcher, name, **arguments)
    assert dispatcher._inner.calls == []
    assert (result.output, result.ok, result.side_effect) == ("", False, False)
    assert result.error == refusal.format(tool=name)
    return True


def _offered(dispatcher: Any) -> "dict[str, set[str]]":
    return {t["function"]["name"]: set(t["function"]["parameters"]["properties"])
            for t in dispatcher.tools_schema()}


# ── the table of this file is whole ─────────────────────────────────────────────────────────

def test_every_flag_of_a_policy_is_held_by_a_test_of_this_file():
    """A flag added to :class:`RolePolicy` joins ``GIVEN``, and is held to every rule below, or is
    named here with the row tools."""
    flags = {f.name for f in fields(RolePolicy)} - {"allowed", "refused", "model_fills"}
    assert flags == set(GIVEN) | {"pin_host_id", "own_listing_only"}


# ── 1. what a role is offered ───────────────────────────────────────────────────────────────

def test_a_role_sees_and_runs_the_tools_of_its_policy_and_no_other():
    source = _Shed(_tool("tide_table", "day"), _tool("sell_the_boat"))
    crew = _scoped(source, allowed={"tide_table"}, **ME)
    assert _offered(crew) == {"tide_table": {"day"}}
    assert _refused(crew, "sell_the_boat")
    assert _sent(crew, "tide_table", day="monday") == {"day": "monday"}


@pytest.mark.parametrize("allowed", [None, (), frozenset()], ids=["none", "empty", "empty_set"])
def test_no_list_of_tools_is_no_tool(allowed):
    nobody = _scoped(_Shed(_tool(PROBE)), policy=RolePolicy(allowed=allowed), **ME)
    assert nobody.tools_schema() == []
    assert _refused(nobody, PROBE)


def test_no_policy_holds_nothing_but_what_everybody_has():
    source = _Shed(_tool(PROBE), _tool("ring_the_bell"))
    lost = RoleScopedDispatcher(source, policy=None, rows=NO_ROW_TOOLS, always_allow="ring_the_bell",
                                own_role="ADMIN")
    assert list(_offered(lost)) == ["ring_the_bell"]
    assert _refused(lost, PROBE)
    assert _sent(lost, "ring_the_bell") == {}


def test_a_bare_text_is_one_name_and_not_its_letters():
    source = _Shed(_tool("oar"), _tool("o"))
    for scoped in (_scoped(source, allowed="oar"),
                   _scoped(source, allowed=(), always_allow="oar"),
                   IdentityScopedDispatcher(source, allowed="oar"),
                   IdentityScopedDispatcher(source, denied="o", allow_unlisted=True)):
        assert list(_offered(scoped)) == ["oar"]


@pytest.mark.parametrize("name", [None, 3, ["oar"], ""], ids=["none", "number", "list", "blank"])
def test_what_is_no_name_is_no_tool(name):
    source = _Shed(_tool(PROBE))
    assert _refused(_scoped(source), name)
    assert _refused(IdentityScopedDispatcher(source, allow_unlisted=True), name, IDENTITY_REFUSAL)


@pytest.mark.parametrize("broken", [
    {"type": "function"}, {"function": None}, {"function": {"name": " "}}, {"function": {"name": 4}},
    "tell_the_cox", {"function": {"name": PROBE, "parameters": ["role"]}},
    {"function": {"name": PROBE, "parameters": {"properties": ["role"]}}},
], ids=["no_function", "null_function", "blank_name", "number_name", "text", "list_parameters",
        "list_properties"])
def test_a_tool_whose_arguments_nobody_can_read_is_not_offered_and_does_not_run(broken, caplog):
    source = _Shed(broken, _tool("tide_table"))
    scoped = _scoped(source, allowed={PROBE, "tide_table"})
    with caplog.at_level(logging.WARNING):
        assert list(_offered(scoped)) == ["tide_table"]
    assert "event=tool_schema_unreadable count=1" in caplog.text
    assert _refused(scoped, PROBE, role="ADMIN")


@pytest.mark.parametrize("parameters", [None, {}, {"type": "object"}, {"properties": None}],
                         ids=["null", "empty", "no_properties", "null_properties"])
def test_a_tool_that_declares_no_argument_is_offered_as_it_came(parameters, caplog):
    tool = {"function": {"name": PROBE, "parameters": parameters}}
    scoped = _scoped(_Shed(tool), **ME)
    assert scoped.tools_schema() == [tool]
    assert _sent(scoped) == {}
    assert "tool_schema_unreadable" not in caplog.text


# ── 2. a call the role may not make ─────────────────────────────────────────────────────────

def test_a_refused_tool_stays_on_the_table_and_never_runs():
    source = _Shed(_tool(PROBE, "day"))
    for always in ((), PROBE):
        scoped = _scoped(source, policy=RolePolicy(allowed={PROBE}, refused={PROBE}),
                         always_allow=always, **ME)
        assert _offered(scoped) == {PROBE: {"day"}}
        assert _refused(scoped, PROBE, day="monday")


def test_the_sentences_the_executor_reads():
    """Both are read by a model: a change here is a change of a prompt."""
    assert ROLE_REFUSAL == "'{tool}' is not permitted for your role."
    assert IDENTITY_REFUSAL == "'{tool}' is not permitted for this user."
    assert _run(_scoped(_Shed()), "{0.x}").error == "'{0.x}' is not permitted for your role."


@pytest.mark.parametrize("why, options, name", [
    ("role", {"allowed": ()}, PROBE),
    ("not_offered", {"allowed": {"invented"}}, "invented"),
    ("no_id", {"own_role": "GUEST"}, OUTINGS),
], ids=["role", "not_offered", "no_id"])
def test_a_refusal_writes_its_reason_and_not_the_name_the_model_wrote(why, options, name, caplog):
    with caplog.at_level(logging.INFO):
        assert _refused(_scoped(_Shed(_tool(PROBE), _tool(OUTINGS)), **options), name)
    assert [r.getMessage() for r in caplog.records] == [f"event=tool_out_of_scope reason={why}"]
    assert name not in caplog.text


def test_a_tool_the_source_hides_this_turn_does_not_run_by_its_name():
    source = _Shed(_tool(PROBE))
    scoped = _scoped(source, allowed={PROBE, "hidden_today", "handled_below"})
    assert _refused(scoped, "hidden_today")
    source.tools.append(_tool("hidden_today"))      # read at the call, not when it was built
    assert _sent(scoped, "hidden_today") == {}


def test_offered_only_says_which_ones_are_asked_about():
    source = _Shed()
    scoped = _scoped(source, allowed={"hidden_today", "handled_below"}, offered_only="hidden_today")
    assert _refused(scoped, "hidden_today")
    # The rest goes down, and still without what the model wrote about who is asking.
    assert _sent(scoped, "handled_below", day="monday", **FORGED) == {"day": "monday"}


# ── 3. who is asking: one rule for every argument of the table ──────────────────────────────

@pytest.mark.parametrize("flag", sorted(GIVEN))
def test_what_the_host_knows_takes_the_place_of_what_the_model_wrote(flag):
    argument, value = GIVEN[flag]
    scoped = _scoped(_Shed(_tool(PROBE, "day", argument)), flags={flag: True}, **ME)
    assert _sent(scoped, day="monday", **{argument: "somebody else"}) == {"day": "monday", argument: value}
    assert _sent(scoped, day="monday") == {"day": "monday", argument: value}


@pytest.mark.parametrize("flag", sorted(set(GIVEN) - {"inject_role"}))
def test_what_the_host_does_not_know_is_removed_and_never_left_blank(flag):
    """A role beside a blank name is read by a tool as somebody with that role asking for everybody."""
    argument, _ = GIVEN[flag]
    for absent in ("", "  ", "\u200b", None):
        caller = {**dict.fromkeys(ME, absent), "own_role": "EMPLOYEE", "identity_directory": None}
        scoped = _scoped(_Shed(_tool(PROBE, argument)), flags={flag: True}, **caller)
        assert _sent(scoped, **{argument: "somebody else"}) == {}
        assert _offered(scoped) == {PROBE: set()}


@pytest.mark.parametrize("flag", sorted(GIVEN))
def test_what_the_policy_does_not_give_is_removed_too(flag):
    argument, _ = GIVEN[flag]
    scoped = _scoped(_Shed(_tool(PROBE, "day", argument)), **ME)
    assert _sent(scoped, day="monday", **{argument: "somebody else"}) == {"day": "monday"}
    assert _offered(scoped) == {PROBE: {"day"}}


@pytest.mark.parametrize("flag", sorted(GIVEN))
def test_the_model_never_sees_an_argument_the_host_writes(flag):
    argument, _ = GIVEN[flag]
    source = _Shed(_tool(PROBE, argument, "day"))
    before = copy.deepcopy(source.tools)
    [tool] = _scoped(source, flags={flag: True}, **ME).tools_schema()
    assert tool == _tool(PROBE, "day")           # out of the properties, and of the required ones
    assert source.tools == before                # and the source's own schema is untouched


def test_an_argument_the_tool_does_not_declare_is_never_added_and_a_forged_one_is_removed():
    scoped = _scoped(_Shed(_tool(PROBE, "day")), flags=dict.fromkeys(GIVEN, True), **ME)
    assert _sent(scoped, day="monday", **FORGED) == {"day": "monday"}


def test_a_name_the_source_offers_twice_is_held_to_what_either_schema_declares():
    source = _Shed(_tool(PROBE, "role"), _tool(PROBE, "user_id"), _tool(PROBE, "day"))
    scoped = _scoped(source, flags={"inject_role": True, "pin_user_id": True}, **ME)
    assert _sent(scoped, day="monday", **FORGED) == {"day": "monday", "role": "EMPLOYEE", "user_id": "r-41"}


def test_the_callers_own_dictionary_is_not_written_to():
    written = {"identity_id": "somebody else"}
    scoped = _scoped(_Shed(_tool(PROBE, "identity_id")), flags={"pin_identity_id": True}, **ME)
    asyncio.run(scoped.execute(PROBE, written))
    assert written == {"identity_id": "somebody else"}


def test_a_filter_the_model_chose_arrives_beside_who_is_asking():
    """The host says WHOSE outings, and the model still says WHICH: a filter that names nothing is the
    tool's to answer, not the wrapper's to drop."""
    source = _Shed(_tool("my_outings", "boat", "identity_label", "role"))
    scoped = _scoped(source, flags={"inject_identity_label": True, "inject_role": True}, **ME)
    assert _sent(scoped, "my_outings", boat="the Sunday eights") == {
        "boat": "the Sunday eights", "identity_label": "Tamsin Reye", "role": "EMPLOYEE"}


# the exceptions ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("argument", sorted(WHO - {"identity_directory"}))
def test_an_argument_named_for_one_tool_is_the_models_in_that_tool_only(argument):
    source = _Shed(_tool(PROBE, argument), _tool("another", argument))
    scoped = _scoped(source, flags={"model_fills": {(PROBE, argument)}}, **ME)
    assert _offered(scoped) == {PROBE: {argument}, "another": set()}
    assert _sent(scoped, **{argument: "whoever was asked about"}) == {argument: "whoever was asked about"}
    assert _sent(scoped, "another", **{argument: "whoever"}) == {}


@pytest.mark.parametrize("flag", sorted(set(GIVEN) - {"inject_identity_directory"}))
def test_a_flag_wins_over_an_exception_and_a_visitor_has_none(flag):
    argument, value = GIVEN[flag]
    fills = {"model_fills": {(PROBE, argument)}}
    source = _Shed(_tool(PROBE, argument))
    assert _sent(_scoped(source, flags={flag: True, **fills}, **ME), **FORGED) == {argument: value}
    visitor = _scoped(source, flags=fills, **{**ME, "own_role": "GUEST"})
    assert _offered(visitor) == {PROBE: set()}
    assert FORGED[argument] not in _sent(visitor, **FORGED).values()


def test_an_exception_in_a_booking_is_only_about_somebody_else_than_the_caller():
    source = _Shed(_tool(BOOK, *sorted(WHO)))
    names = sorted(WHO - {"identity_directory"})
    sent = _sent(_scoped(source, flags={"model_fills": {(BOOK, a) for a in names}}, **ME), BOOK, **FORGED)
    assert sent == {a: FORGED[a] for a in names if a not in ("identity_id", "role")}


# nothing known ────────────────────────────────────────────────────────────────────────────────

def test_a_caller_the_host_says_nothing_of_is_only_a_role(caplog):
    """No name, no words, no address, no list: each is absent, and none of them is a failure."""
    source = _Shed(_tool(PROBE, *sorted(WHO)), _tool(BOOK, "persona_id"))
    policy = RolePolicy(allowed={PROBE, BOOK}, **dict.fromkeys(GIVEN, True))
    for role, known in (("ADMIN", {}), ("ADMIN", {"own_email": "tamsin@example.com"}),
                        ("ADMIN", {"check_address": str}), ("", {})):
        scoped = RoleScopedDispatcher(source, policy=policy, rows=ROWS, own_role=role, **known)
        assert _sent(scoped, **FORGED) == {"role": role or "GUEST"}
        assert _sent(scoped, BOOK, persona_id="another persona") == {}
    assert caplog.text == ""


@pytest.mark.parametrize("own_id", [41, 0, False, uuid.UUID(int=41), b"r-41", ["r-41"]],
                         ids=["number", "zero", "false", "uuid", "bytes", "list"])
def test_an_id_that_is_not_a_text_is_an_error_and_not_a_caller_with_no_id(own_id):
    with pytest.raises(ValueError, match="^own_id has to be a text$") as refused:
        _scoped(_Shed(_tool(PROBE, "identity_id")), **{**ME, "own_id": own_id})
    assert "41" not in str(refused.value)


# the visitor ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("role", VISITORS.values(), ids=list(VISITORS))
@pytest.mark.parametrize("flags", [{}, dict.fromkeys(GIVEN, True)], ids=["no_flag", "every_flag"])
def test_a_visitor_is_a_guest_with_an_id_and_words_and_nothing_else(role, flags):
    """One tool released to a visitor answers about them. Their name and their address are what they
    typed, and the team's directory is nobody's outside it: no policy gives a visitor any of the three."""
    source = _Shed(_tool(PROBE, *sorted(WHO)))
    visitor = _scoped(source, allowed=(), always_allow={PROBE}, flags=flags, **{**ME, "own_role": role})
    assert _sent(visitor, **FORGED) == {"identity_id": "r-41", "user_id": "r-41", "role": "GUEST",
                                        "said": ME["said"]}
    assert _offered(visitor) == {PROBE: set()}


@pytest.mark.parametrize("role", ["EMPLOYEE", "SUPERVISOR", "ADMIN", " admin "])
def test_the_team_is_told_apart_by_the_librarys_closed_set(role):
    scoped = _scoped(_Shed(_tool(PROBE, "role")), flags={"inject_role": True}, own_role=role)
    assert _sent(scoped, role="forged") == {"role": role.strip().upper()}


# the address ─────────────────────────────────────────────────────────────────────────────────

def _address(check: Any, stored: Any = "a@example.com, b@example.com") -> dict:
    scoped = _scoped(_Shed(_tool(PROBE, "identity_email")), flags={"inject_identity_email": True},
                     own_role="ADMIN", own_email=stored, check_address=check)
    return _sent(scoped, identity_email="chosen@example.com")


def test_the_address_given_is_the_one_the_check_returned():
    assert _address(lambda stored: stored.split(", ")[1]) == {"identity_email": "b@example.com"}


@pytest.mark.parametrize("check", [None, lambda _: None, lambda _: "", lambda _: True,
                                   lambda stored: [stored]],
                         ids=["no_check", "none", "blank", "true", "a_list"])
def test_an_address_nobody_vouched_for_is_not_given(check):
    assert _address(check) == {}


def test_a_check_that_raises_gives_no_address_and_says_only_its_class(caplog):
    def check(stored: str) -> str:
        raise LookupError(f"no such mailbox: {stored}")
    with caplog.at_level(logging.WARNING):
        assert _address(check) == {}
    assert "event=own_address_check_failed error=LookupError" in caplog.text
    assert "example.com" not in caplog.text


def test_the_check_is_asked_only_by_a_tool_that_takes_the_address():
    asked = []
    source = _Shed(_tool(PROBE), _tool("post_the_roster", "identity_email"))
    scoped = _scoped(source, flags={"inject_identity_email": True}, check_address=asked.append, **ME)
    scoped.tools_schema()
    _sent(scoped)
    assert asked == []
    _sent(scoped, "post_the_roster")
    assert asked == ["tamsin@example.com"]
    assert _address(asked.append, "") == {} and len(asked) == 1


# the directory ───────────────────────────────────────────────────────────────────────────────

class _Directory:
    def __init__(self, answer: Any) -> None:
        self.answer, self.reads = answer, 0

    async def __call__(self) -> Any:
        self.reads += 1
        await asyncio.sleep(0)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _with_directory(directory: Any, **flags: Any) -> RoleScopedDispatcher:
    return _scoped(_Shed(_tool(PROBE, "identity_directory"), _tool("tide_table")),
                   flags={"inject_identity_directory": True, **flags}, identity_directory=directory, **ME)


def test_the_directory_is_read_once_and_only_for_a_tool_that_takes_it():
    directory = _Directory(TEAM)
    scoped = _with_directory(directory)
    scoped.tools_schema()
    _sent(scoped, "tide_table")
    assert directory.reads == 0

    async def two_at_once() -> None:
        await asyncio.gather(scoped.execute(PROBE, {}), scoped.execute(PROBE, {}))
    scoped._inner.calls.clear()
    asyncio.run(two_at_once())
    assert [sent for _, sent in scoped._inner.calls] == [{"identity_directory": TEAM}] * 2
    assert directory.reads == 1


def test_the_directory_is_not_read_for_a_role_that_does_not_get_it():
    directory = _Directory(TEAM)
    assert _sent(_with_directory(directory, inject_identity_directory=False), **FORGED) == {}
    assert directory.reads == 0


def test_a_row_of_the_directory_is_a_name_and_an_address_and_a_tool_cannot_change_the_next_one():
    rows = [{**TEAM[0], "phone": "left at the door"}, {"label": "", "email": "x@example.com"},
            {"label": "Oren Falk"}, "Oren Falk", None]
    scoped = _with_directory(_Directory(rows))
    sent = _sent(scoped)
    assert sent == {"identity_directory": TEAM}
    sent["identity_directory"][0]["email"] = "changed@example.com"
    assert _sent(scoped) == {"identity_directory": TEAM}


@pytest.mark.parametrize("answer", [RuntimeError("password=hunter2"), 12, None, []],
                         ids=["raised", "a_number", "none", "empty"])
def test_a_directory_that_cannot_be_read_is_no_directory_and_the_call_goes_on(answer, caplog):
    directory = _Directory(answer)
    scoped = _with_directory(directory)
    with caplog.at_level(logging.WARNING):
        assert _sent(scoped, **FORGED) == _sent(scoped, **FORGED) == {}
    assert directory.reads == 1
    failed = {"RuntimeError"} if isinstance(answer, Exception) else {"TypeError"} if answer else set()
    assert caplog.text.count("event=identity_directory_unreadable") == len(failed)
    assert all(f"error={name}" in caplog.text for name in failed)
    assert "hunter2" not in caplog.text


# ── 4. the tools that act on somebody's rows ────────────────────────────────────────────────

ROW_ARGUMENTS = {"host_id": "somebody's lane", "guest_id": "somebody", "with_name": "Somebody",
                 "persona_id": "another persona"}
SHED = (_tool(CLOSE, "host_id", "day", "identity_id", "role"), _tool(CANCEL, "outing"),
        _tool(OUTINGS, "day", *ROW_ARGUMENTS, "identity_id", "role"), _tool(BOOK, "day", *ROW_ARGUMENTS))
VISITOR = {**ME, "own_role": "GUEST", "active_persona": "BOATMAN"}
STAFF = {**ME, "active_persona": "BOATMAN"}
OWN_ROWS = {"own_listing_only": True, "pin_host_id": True}


def _at_the_shed(**options: Any) -> RoleScopedDispatcher:
    return _scoped(_Shed(*SHED), **options)


@pytest.mark.parametrize("caller, flags", [
    (VISITOR, {}), (VISITOR, {"model_fills": {(CLOSE, "host_id")}}), (STAFF, {"pin_host_id": True}),
    (STAFF, {}), (STAFF, {"pin_host_id": True, "model_fills": {(CLOSE, "host_id")}}),
], ids=["visitor", "visitor_with_an_exception", "pinned", "nothing_said", "pin_wins"])
def test_an_agenda_is_written_only_by_the_one_whose_it_is(caller, flags):
    scoped = _at_the_shed(flags=flags, **caller)
    assert _sent(scoped, CLOSE, day="monday", host_id="somebody", identity_id="x", role="ADMIN") == {
        "day": "monday", "host_id": "r-41"}
    assert _offered(scoped)[CLOSE] == {"day"}
    assert _refused(_at_the_shed(flags=flags, **{**caller, "own_id": ""}), CLOSE, host_id="somebody")


def test_a_role_that_runs_every_agenda_is_named_in_its_policy():
    fills = {"model_fills": {(CLOSE, "host_id")}}
    for caller in (STAFF, {**STAFF, "own_id": ""}):
        scoped = _at_the_shed(flags=fills, **caller)
        assert _offered(scoped)[CLOSE] == {"day", "host_id"}
        assert _sent(scoped, CLOSE, host_id="somebody", identity_id="x", role="ADMIN") == {
            "host_id": "somebody"}


@pytest.mark.parametrize("caller, role", [(VISITOR, "GUEST"), (STAFF, "EMPLOYEE"),
                                          ({**ME, "own_role": "OWNER"}, "GUEST")],
                         ids=["visitor", "staff", "unknown_role"])
def test_a_change_of_a_row_always_says_who_asks_for_it(caller, role):
    """The tool cannot tell whose the row is, and reads no role as no question. The role travels declared
    or not; the id too, to a caller who is not held to their own rows."""
    declared = [("identity_id",), ("identity_id", "role")] + ([()] if caller is STAFF else [])
    for fills, who in itertools.product(((), {(CANCEL, "role"), (CANCEL, "identity_id")}), declared):
        scoped = _scoped(_Shed(_tool(CANCEL, "outing", *who)), flags={"model_fills": fills}, **caller)
        assert _sent(scoped, CANCEL, outing="o-9", identity_id="somebody", role="ADMIN") == {
            "outing": "o-9", "identity_id": "r-41", "role": role}


def test_a_change_of_a_row_keeps_what_the_model_says_of_the_new_one():
    """Another lane, another guest: what narrows a LIST is what a change is about, and it arrives."""
    source = _Shed(_tool(CANCEL, "outing", "identity_id", "host_id", "guest_id", "with_name"))
    change = {"outing": "o-9", "host_id": "lane 2", "guest_id": "r-50", "with_name": "Ines Vale"}
    for caller, role in ((VISITOR, "GUEST"), (STAFF, "EMPLOYEE")):
        scoped = _scoped(source, **caller)
        assert _offered(scoped) == {CANCEL: set(change)}
        assert _sent(scoped, CANCEL, **change) == {**change, "identity_id": "r-41", "role": role}


def test_a_list_is_the_tools_to_cut_and_not_the_models():
    for caller, role in ((VISITOR, "GUEST"), (STAFF, "EMPLOYEE")):
        scoped = _at_the_shed(**caller)
        assert _sent(scoped, OUTINGS, day="monday", identity_id="x", role="ADMIN", host_id="x",
                     guest_id="x", with_name="x") == {"day": "monday", "identity_id": "r-41", "role": role}
        assert _offered(scoped)[OUTINGS] == {"day", "persona_id"}


@pytest.mark.parametrize("name", [CANCEL, OUTINGS])
def test_somebody_with_only_their_own_rows_and_no_id_has_none(name):
    for caller, flags in ((VISITOR, {}), (STAFF, OWN_ROWS), (STAFF, {"own_listing_only": True})):
        assert _refused(_at_the_shed(flags=flags, **{**caller, "own_id": " "}), name)
    # A role that is not held to its own rows goes on, and the tool reads that no id came.
    assert _sent(_at_the_shed(**{**STAFF, "own_id": ""}), name, identity_id="x") == {"role": "EMPLOYEE"}


@pytest.mark.parametrize("name", [CANCEL, OUTINGS])
def test_a_tool_that_cannot_tell_whose_row_it_is_does_not_run_for_somebody_with_only_their_own(name, caplog):
    """The tool forgot to declare ``identity_id``: it cancels, or lists, whatever row it is pointed at."""
    source = _Shed(_tool(name, "outing", "role"))
    for caller, flags in ((VISITOR, {}), (VISITOR, {"pin_identity_id": True}), (STAFF, OWN_ROWS),
                          (STAFF, {"own_listing_only": True})):
        for always in ((), name):
            caplog.clear()
            with caplog.at_level(logging.INFO):
                assert _refused(_scoped(source, flags=flags, always_allow=always, **caller), name, outing="o-9")
            assert [r.getMessage() for r in caplog.records] == [
                "event=tool_out_of_scope reason=undeclared_id"]
    # Nobody read what a tool the source does not offer declares: it is held to the same.
    unseen = _scoped(_Shed(), allowed={name}, offered_only=(), **VISITOR)
    assert _refused(unseen, name, outing="o-9")
    # A role that holds every row does not depend on the check.
    assert _sent(_scoped(source, **STAFF), name, outing="o-9") == {
        "outing": "o-9", "identity_id": "r-41", "role": "EMPLOYEE"}


def test_a_visitor_books_for_themselves_and_the_team_for_whoever_it_names():
    themselves = {"day": "monday", "host_id": "somebody's lane", "guest_id": "r-41",
                  "with_name": "Tamsin Reye", "persona_id": "BOATMAN"}
    for caller, flags in ((VISITOR, {}), (STAFF, {"own_listing_only": True})):
        scoped = _at_the_shed(flags=flags, **caller)
        assert _sent(scoped, BOOK, day="monday", **ROW_ARGUMENTS) == themselves
        assert _offered(scoped)[BOOK] == {"day", "host_id"}
    for flags in ({}, OWN_ROWS, {"pin_host_id": True}):
        scoped = _at_the_shed(flags=flags, **STAFF)
        assert _sent(scoped, BOOK, **ROW_ARGUMENTS) == {**ROW_ARGUMENTS, "persona_id": "BOATMAN"}
        assert _offered(scoped)[BOOK] == {"day", "host_id", "guest_id", "with_name"}


def test_a_visitor_the_host_does_not_know_books_under_the_name_they_gave_and_nobodys_id():
    scoped = _at_the_shed(own_role="GUEST")
    assert _sent(scoped, BOOK, **ROW_ARGUMENTS) == {"host_id": "somebody's lane", "with_name": "Somebody"}
    assert _offered(scoped)[BOOK] == {"day", "host_id", "with_name"}


def test_a_booking_carries_the_identity_the_policy_gives_and_never_the_models():
    source = _Shed(_tool(BOOK, "identity_id", "role"))
    forged = {"identity_id": "x", "role": "ADMIN"}
    given = _scoped(source, flags={"pin_identity_id": True, "inject_role": True}, **STAFF)
    assert _sent(given, BOOK, **forged) == {"identity_id": "r-41", "role": "EMPLOYEE", "persona_id": "BOATMAN"}
    fills = {"model_fills": {(BOOK, "identity_id"), (BOOK, "role")}}
    assert _sent(_scoped(source, flags=fills, **STAFF), BOOK, **forged) == {"persona_id": "BOATMAN"}


@pytest.mark.parametrize("name", [CLOSE, CANCEL, OUTINGS, BOOK])
def test_the_other_arguments_are_held_to_the_table_in_a_row_tool_too(name):
    others = sorted(WHO - {"identity_id", "role"})
    source = _Shed(_tool(name, *others))
    sent = _sent(_scoped(source, flags=dict.fromkeys(GIVEN, True), **STAFF), name, **FORGED)
    assert {k: sent[k] for k in others} == {a: v for a, v in GIVEN.values() if a in others}
    assert not set(others) & set(_sent(_scoped(source, **STAFF), name, **FORGED))
    assert _offered(_scoped(source, **STAFF)) == {name: set()}


# ── 5. what is offered and what is sent are one rule ────────────────────────────────────────

def test_whatever_the_policy_nothing_of_the_models_arrives_in_an_argument_it_was_not_offered():
    """Generated policies, callers and tools. What is hidden and what is written are one rule: an
    argument that is only hidden still carries a name somebody else typed."""
    rng = random.Random(20270305)
    arguments = sorted(WHO | set(ROW_ARGUMENTS) | {"day"})
    ran = 0
    for _ in range(3000):
        name = rng.choice([PROBE, CLOSE, CANCEL, OUTINGS, BOOK])
        source = _Shed(_tool(name, *(a for a in arguments if rng.random() < 0.6)))
        flags: "dict[str, Any]" = {f: rng.random() < 0.4 for f in (*GIVEN, *OWN_ROWS)}
        flags["model_fills"] = {(name, a) for a in sorted(WHO - {"identity_directory"} | {"host_id"})
                                if rng.random() < 0.2}
        caller = {k: v if rng.random() < 0.8 else "" for k, v in STAFF.items()}
        caller["own_role"] = rng.choice(["GUEST", "OWNER", "", "EMPLOYEE", "ADMIN"])
        scoped = _scoped(source, flags=flags, **caller)
        shown = _offered(scoped)[name]
        declared = set(source.tools[0]["function"]["parameters"]["properties"])
        asyncio.run(scoped.execute(name, {a: f"forged {a}" for a in declared}))
        for _, sent in source.calls:
            ran += 1
            assert {a for a, v in sent.items() if v == f"forged {a}"} == shown & declared
            assert all(sent.values()), "a blank travels as if it said something"
    assert ran > 2000


# ── 6. what needs a confirmation ────────────────────────────────────────────────────────────

def _both(source: Any, **options: Any) -> "list[Any]":
    return [_scoped(source, allowed={PROBE}, **options),
            IdentityScopedDispatcher(source, allowed={PROBE}, **options)]


def test_a_source_that_does_not_say_is_asked_about(caplog):
    for scoped in _both(_Shed(_tool(PROBE))):
        assert scoped.requires_confirmation(PROBE) is True
        assert scoped.is_mutating(PROBE) is True
    assert caplog.text == "", "a source with no policy is not a policy that broke"


@pytest.mark.parametrize("answer", [None, 0, "", "no", RuntimeError("down")],
                         ids=["none", "zero", "blank", "text", "raised"])
@pytest.mark.parametrize("option", [False, True], ids=["default", "run_unclassified"])
def test_an_answer_that_is_no_boolean_is_asked_about_whatever_the_option(answer, option, caplog):
    for scoped in _both(_Answers(answer), run_unclassified=option):
        assert scoped.requires_confirmation(PROBE) is True
        assert scoped.is_mutating(PROBE) is True
    assert "event=policy_unreadable" in caplog.text


@pytest.mark.parametrize("answer", [True, False])
def test_a_source_that_says_is_believed(answer):
    for scoped in _both(_Answers(answer)):
        assert scoped.requires_confirmation(PROBE) is answer
        assert scoped.is_mutating(PROBE) is answer


@pytest.mark.parametrize("option", [1, "true", "false", None, True],
                         ids=["one", "text", "false_text", "none", "literal_true"])
def test_only_the_literal_true_runs_an_unclassified_tool_without_a_question(option):
    for scoped in _both(_Shed(_tool(PROBE)), run_unclassified=option):
        assert scoped.requires_confirmation(PROBE) is (option is not True)
        assert scoped.is_mutating(PROBE) is True, "the read-only mask still hides it"


@pytest.mark.parametrize("member", ["is_mutating", "requires_confirmation"])
def test_the_executors_probe_finds_the_policy_over_any_source(member):
    """It is declared on the class, so Python 3.12 finds it too, over a source that has none."""
    for scoped in _both(_Shed(_tool(PROBE))):
        assert isinstance(scoped, ToolPolicyDispatcher)
        assert inspect.getattr_static(scoped, member)


def test_the_finer_questions_are_answered_by_the_source_or_by_nobody():
    class _Finer(_Answers):
        def source_requires_confirmation(self, name: str) -> bool:
            return name == PROBE

        def confirms_itself(self, name: str) -> bool:
            return name == "asks_alone"

    for scoped in _both(_Finer(False)):
        assert scoped.source_requires_confirmation(PROBE) is True
        assert scoped.confirms_itself("asks_alone") is True
    for scoped in _both(_Answers(False)):
        assert not hasattr(scoped, "source_requires_confirmation")
        assert not hasattr(scoped, "confirms_itself")


def test_a_tentative_turn_above_the_scope_still_hears_what_the_source_says():
    """The way out to a person is not held when its source says it needs no question, and is when the
    source says nothing."""
    for source, held in ((_Answers(False), False), (_Shed(_tool(PROBE)), True)):
        scoped = _scoped(CompositeDispatcher([IdentityScopedDispatcher(source, allowed={PROBE})]))
        turn = HesitantWriteDispatcher(scoped, turn=TurnSignals(hesitant=True), never_held={PROBE})
        assert turn.requires_confirmation(PROBE) is held


def _executor(dispatcher: Any, name: str, arguments: dict, **meta: Any) -> Any:
    """One turn of the real executor, whose model calls ``name`` and then stops."""
    backend = ScriptedToolCallingBackend([_tool_turn(name, arguments), {"content": "Done."}])
    result = asyncio.run(EgoStage().process(_ctx(**meta), backend, dispatcher, system_prompt=SYS))
    return result.ego_result, backend


def test_the_executor_asks_before_a_tool_nobody_classified_and_the_yes_runs_it():
    source = _Shed(_tool(PROBE))
    for scoped in _both(source):
        held, _ = _executor(scoped, PROBE, {})
        assert source.calls == [] and [h.tool for h in held.pending_confirmation] == [PROBE]
        _executor(scoped, PROBE, {}, **{mk.EGO_CONFIRMED: {PROBE}})
        assert source.calls.pop()[0] == PROBE
    for scoped in _both(source, run_unclassified=True):
        assert not _executor(scoped, PROBE, {})[0].pending_confirmation
        assert source.calls.pop()[0] == PROBE


def test_behind_the_router_a_source_that_says_nothing_runs_unasked_and_the_text_says_so():
    """The router answers for the sources under it, and one with no policy did not ask for the question.
    The write gate around that source is what asks."""
    source = _Shed(_tool(PROBE))
    for routed, held in ((CompositeDispatcher([source]), False),
                         (CompositeDispatcher([WriteConfirmingDispatcher(source)]), True)):
        for scoped in _both(routed) + _both(routed, run_unclassified=True):
            source.calls.clear()
            turn, _ = _executor(scoped, PROBE, {})
            assert (bool(turn.pending_confirmation), bool(source.calls)) == (held, not held)
    for wrapper in (RoleScopedDispatcher, IdentityScopedDispatcher):
        for said in ("CompositeDispatcher", "WriteConfirmingDispatcher", "with no question"):
            assert said in " ".join(wrapper.__doc__.split())


REFUSED_CALLS = {
    "out_of_the_role": (PROBE, {"allowed": ()}), "refused_by_the_role": (PROBE, {"flags": {"refused": {PROBE}}}),
    "no_id": (CANCEL, {"own_role": "GUEST"}), "no_id_in_an_agenda": (CLOSE, {"own_role": "ADMIN"}),
    "undeclared_id": (CANCEL, {"own_role": "GUEST", "own_id": "r-41"}),
}


@pytest.mark.parametrize("name, options", REFUSED_CALLS.values(), ids=list(REFUSED_CALLS))
def test_a_call_that_would_be_refused_is_refused_at_once_and_nobody_is_asked(name, options):
    """The person said yes, and only then heard that they may not."""
    source = _Answers(True, _tool(PROBE), _tool(CANCEL), _tool(CLOSE, "host_id"), _tool("scrap_a_boat"))
    scoped = _scoped(source, **{"allowed": {PROBE, CANCEL, CLOSE, "scrap_a_boat"}, **options})
    person = IdentityScopedDispatcher(source, denied={name}, allow_unlisted=True)
    for wrapper, refusal in ((scoped, ROLE_REFUSAL), (IdentityScopedDispatcher(scoped, allow_unlisted=True),
                                                      ROLE_REFUSAL), (person, IDENTITY_REFUSAL)):
        assert wrapper.requires_confirmation(name) is False
        turn, _ = _executor(wrapper, name, {})
        errors = [call.error for step in turn.steps for call in step.tool_calls]
        assert (turn.pending_confirmation, source.calls) == ([], [])
        assert errors in ([refusal.format(tool=name)], [f"unknown tool {name!r}"])
        assert wrapper.is_mutating(name) is True, "the read-only mask hides it as before"
    if options != {"allowed": ()}:
        assert scoped.requires_confirmation("scrap_a_boat") is True


def test_the_gate_of_a_tentative_turn_does_not_ask_for_the_source_about_a_refused_tool():
    """It asks the source's own word first (``source_requires_confirmation``), on any turn."""
    source = _Answers(True, _tool(PROBE), _tool("scrap_a_boat"))
    for build in (lambda inner: _scoped(inner, flags={"refused": {PROBE}}),
                  lambda inner: IdentityScopedDispatcher(inner, denied=PROBE, allow_unlisted=True)):
        gate = HesitantWriteDispatcher(build(CompositeDispatcher([source])), turn=TurnSignals(hesitant=False))
        assert gate.source_requires_confirmation(PROBE) is gate.requires_confirmation(PROBE) is False
        assert gate.source_requires_confirmation("scrap_a_boat") is True
        assert gate.requires_confirmation("scrap_a_boat") is True


def test_the_question_is_waived_only_where_the_call_is_refused():
    """Generated policies over a source that wants every tool confirmed: no question, no run."""
    rng = random.Random(20270307)
    seen = {True: 0, False: 0}
    for _ in range(2000):
        name = rng.choice([PROBE, CLOSE, CANCEL, OUTINGS, BOOK])
        source = _Answers(True, _tool(name if rng.random() < 0.8 else "another", *(
            a for a in ("identity_id", "host_id") if rng.random() < 0.6)))
        scoped = _scoped(source, policy=RolePolicy(
            allowed={name} if rng.random() < 0.8 else (), refused={name} if rng.random() < 0.2 else (),
            model_fills={(CLOSE, "host_id")} if rng.random() < 0.5 else (),
            **{f: rng.random() < 0.4 for f in OWN_ROWS}), always_allow=name if rng.random() < 0.2 else (),
            offered_only=() if rng.random() < 0.3 else None, own_id=rng.choice(["", "r-41"]),
            own_role=rng.choice(["GUEST", "EMPLOYEE", "ADMIN"]))
        asks = scoped.requires_confirmation(name)
        assert _run(scoped, name).ok is bool(source.calls) is asks
        seen[asks] += 1
    assert min(seen.values()) > 400


def test_a_tool_that_appears_after_its_question_was_waived_does_not_run_unasked():
    source = _Answers(True, _tool("tide_table"))
    scoped = _scoped(source, allowed={PROBE})
    assert scoped.requires_confirmation(PROBE) is False
    source.tools.append(_tool(PROBE))
    assert _refused(scoped, PROBE)
    assert scoped.requires_confirmation(PROBE) is True      # asked again, it is a question again
    assert _run(scoped, PROBE).ok


def test_an_executor_that_writes_somebody_elses_name_does_not_get_it_through():
    source = _Answers(False, _tool(PROBE, "day", *sorted(WHO)))
    scoped = _scoped(source, flags={"pin_identity_id": True, "inject_role": True}, **ME)
    _, backend = _executor(scoped, PROBE, {"day": "monday", **FORGED})
    assert source.calls == [(PROBE, {"day": "monday", "identity_id": "r-41", "role": "EMPLOYEE"})]
    assert backend.calls[0]["tools"] == [_tool(PROBE, "day")]


# ── 7. nothing else of the source is reachable ──────────────────────────────────────────────

def test_an_attribute_nobody_named_is_not_there():
    for scoped in _both(_Shed(_tool(PROBE))):
        with pytest.raises(AttributeError, match="does not forward it"):
            scoped.oars
        assert getattr(scoped, "calls", "nothing") == "nothing"


def test_a_named_attribute_is_the_sources_and_is_read_each_time():
    source = _Shed(_tool(PROBE))
    for scoped in _both(source, forward=["oars", "sails"]):
        source.oars = 8
        assert scoped.oars == 8
        source.oars = 4
        assert scoped.oars == 4
        assert not hasattr(scoped, "sails")
        assert not hasattr(scoped, "calls")


@pytest.mark.parametrize("name", ["_inner", "execute", "tools_schema", "requires_confirmation", "", None],
                         ids=["private", "execute", "schema", "policy", "blank", "none"])
def test_what_the_wrapper_answers_itself_cannot_be_forwarded(name):
    source = _Shed(_tool(PROBE))
    with pytest.raises(ValueError, match="forward"):
        _scoped(source, forward=[name])
    with pytest.raises(ValueError, match="forward"):
        IdentityScopedDispatcher(source, forward=[name])


def test_a_copy_is_the_same_scope_and_does_not_loop():
    source = _Shed(_tool(PROBE, "day"))
    copied = copy.copy(_scoped(source, forward="oars", **ME))
    assert (_offered(copied), copied.oars) == ({PROBE: {"day"}}, source.oars)
    assert not hasattr(RoleScopedDispatcher.__new__(RoleScopedDispatcher), "oars")


# ── 8. one person's own list ────────────────────────────────────────────────────────────────

LOCKER = (_tool("oar"), _tool("sail"), _tool("rope"))


def _person(**options: Any) -> "list[str]":
    """The tools this person is offered, after a call to each said the same."""
    source = _Shed(*LOCKER)
    scoped = IdentityScopedDispatcher(source, **options)
    offered = [t["function"]["name"] for t in scoped.tools_schema()]
    for tool in LOCKER:
        name = tool["function"]["name"]
        source.calls.clear()
        if name in offered:
            assert _sent(scoped, name, x=1) == {"x": 1}
        else:
            source.calls.clear()
            assert _refused(scoped, name, IDENTITY_REFUSAL)
    return offered


def test_a_list_nobody_gave_holds_nothing():
    assert _person() == _person(allowed=None) == _person(allowed=()) == _person(denied={"oar"}) == []


@pytest.mark.parametrize("option", [1, "true", None, False], ids=["one", "text", "none", "false"])
def test_only_the_literal_true_opens_what_is_not_listed(option):
    assert _person(allow_unlisted=option) == []


def test_the_order_of_a_persons_lists():
    assert _person(allow_unlisted=True, denied={"sail"}) == ["oar", "rope"]
    assert _person(allowed={"oar", "sail"}, denied={"sail"}) == ["oar"]
    assert _person(allowed={"oar"}, allow_unlisted=True) == ["oar"]
    assert _person(allowed=(), allow_unlisted=True) == []
    assert _person(allowed={"oar"}, denied={"rope"}, always_allow={"rope"}) == ["oar", "rope"]


def test_a_persons_refusal_writes_no_name(caplog):
    with caplog.at_level(logging.INFO):
        _person(allowed={"oar"})
    assert {r.getMessage() for r in caplog.records} == {"event=tool_out_of_scope reason=person"}


def test_a_tool_with_no_name_is_nobodys():
    source = _Shed({"function": {}}, _tool("oar"))
    assert list(_offered(IdentityScopedDispatcher(source, allow_unlisted=True))) == ["oar"]


# ── 9. the tables ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("table", [{"allowed": {""}}, {"allowed": [None]}, {"allowed": 3}, {"refused": None},
                                   {"refused": [" "]}, {"refused": b"oar"}],
                         ids=["blank", "none", "number", "refused_none", "refused_blank", "bytes"])
def test_a_table_that_is_not_names_is_not_a_policy(table):
    [name] = table
    with pytest.raises(ValueError, match=f"^{name} has to be a collection of tool names$"):
        RolePolicy(**{"allowed": {"oar"}, **table})


@pytest.mark.parametrize("table", [{"oar": False}, {"oar": True}, {}, UserDict({"oar": False}), b"", bytearray()],
                         ids=["false", "true", "empty", "user_dict", "bytes", "bytearray"])
def test_a_mapping_is_not_a_list_of_names(table):
    """``{"oar": False}`` read by its keys opens the very tool it was written to close."""
    source = _Shed(_tool("oar"))
    builds = [lambda t: RolePolicy(allowed=t), lambda t: RolePolicy(allowed=(), refused=t),
              lambda t: RowTools(agenda_writes=(), row_writes=t, listings=(), bookings=()),
              lambda t: _scoped(source, offered_only=t),
              *(lambda t, option=option: IdentityScopedDispatcher(source, **{option: t})
                for option in ("allowed", "denied", "always_allow", "forward"))]
    for build in builds:
        with pytest.raises(ValueError, match="has to be a collection of tool names$"):
            build(table)
    with pytest.raises(ValueError, match="^model_fills has to be pairs"):
        RolePolicy(allowed="oar", model_fills={("oar", "role"): False})


def test_a_policy_keeps_the_names_it_was_given_and_cannot_be_changed_from_outside():
    allowed, refused, fills = ["oar"], ["rope"], [["oar", "role"]]
    policy = RolePolicy(allowed=allowed, refused=refused, model_fills=fills)
    for table in (allowed, refused, fills):
        table.clear()
    assert policy == RolePolicy(allowed="oar", refused="rope", model_fills={("oar", "role")})
    assert hash(policy) == hash(RolePolicy(allowed={"oar"}, refused={"rope"}, model_fills=[("oar", "role")]))


@pytest.mark.parametrize("flag", sorted([*GIVEN, *OWN_ROWS]))
def test_a_flag_is_true_or_false(flag):
    for value in ("false", 0, 1, None):
        with pytest.raises(ValueError, match=f"{flag} has to be True or False"):
            RolePolicy(allowed={"oar"}, **{flag: value})


@pytest.mark.parametrize("fills", [None, "ab", [("oar",)], [("oar", "identity_directory")], [("oar", "day")],
                                   [(" ", "role")], [(None, "role")], [("oar", ["role"])]],
                         ids=["none", "text", "one", "the_directory", "another_argument", "blank_tool",
                              "no_tool", "a_list"])
def test_an_exception_is_a_tool_and_an_argument_that_says_who_is_asking(fills):
    with pytest.raises(ValueError, match="^model_fills has to be pairs"):
        RolePolicy(allowed={"oar"}, model_fills=fills)


def test_the_row_tables_keep_the_names_they_were_given_and_cannot_be_changed():
    rows = RowTools(agenda_writes=CLOSE, row_writes=[CANCEL], listings=(OUTINGS,), bookings=iter([BOOK]))
    assert rows == ROWS
    with pytest.raises(FrozenInstanceError):
        rows.row_writes = frozenset()


def test_the_row_tables_are_required_and_name_a_tool_once():
    with pytest.raises(TypeError):
        RowTools(agenda_writes={CLOSE}, row_writes={CANCEL}, listings={OUTINGS})
    with pytest.raises(TypeError):
        RoleScopedDispatcher(_Shed(), policy=RolePolicy(allowed={"oar"}))
    with pytest.raises(ValueError, match="rows has to be a RowTools"):
        RoleScopedDispatcher(_Shed(), policy=RolePolicy(allowed={"oar"}), rows=None)
    with pytest.raises(ValueError, match="listings names a tool that is already in another table"):
        RowTools(agenda_writes=(), row_writes={CANCEL}, listings={CANCEL}, bookings=())
    with pytest.raises(ValueError, match="bookings has to be"):
        RowTools(agenda_writes=(), row_writes=(), listings=(), bookings=None)


@pytest.mark.parametrize("option", ["always_allow", "offered_only", "allowed", "denied", "forward"])
def test_a_list_nobody_can_read_builds_no_wrapper(option):
    build = ((lambda **o: _scoped(_Shed(), **o)) if option == "offered_only" else
             (lambda **o: IdentityScopedDispatcher(_Shed(), **o)))
    with pytest.raises(ValueError, match=f"^{option} has to be a collection"):
        build(**{option: [3]})


POLICIES = {"GUEST": RolePolicy(allowed={"oar"}), "ADMIN": RolePolicy(allowed={"oar", "sail"})}


@pytest.mark.parametrize("role, held", [
    ("ADMIN", "ADMIN"), (" admin", "ADMIN"), ("GUEST", "GUEST"), ("OWNER", "GUEST"), ("", "GUEST"),
    (None, "GUEST"), ("EMPLOYEE", "GUEST")],
    ids=["admin", "admin_as_typed", "guest", "unknown", "blank", "none", "no_policy_of_its_own"])
def test_a_role_with_no_policy_has_the_guests(role, held):
    assert policy_for(POLICIES, role) is POLICIES[held]


@pytest.mark.parametrize("stored", ["admin", "Admin", "ADMIN", " admin\n"])
def test_a_role_stored_in_another_case_is_that_role_and_not_a_guest(stored):
    """DECLARED: a host that looked its table up by the text as stored gave this caller the guest's
    tools. Here the policy and the wrapper read the same role."""
    policy = policy_for(POLICIES, stored)
    assert policy is POLICIES["ADMIN"]
    source = _Shed(_tool("oar"), _tool("sail", "role"))
    scoped = _scoped(source, policy=policy, always_allow="sail", own_role=stored, own_id="r-41",
                     rows=RowTools(agenda_writes=(), row_writes="sail", listings=(), bookings=()))
    assert list(_offered(scoped)) == ["oar", "sail"]
    assert _sent(scoped, "sail") == {"role": "ADMIN", "identity_id": "r-41"}
    # The key is not read that way: a policy filed under another spelling is nobody's.
    assert policy_for({"admin": POLICIES["ADMIN"]}, stored).allowed == frozenset()


def test_with_no_policy_for_a_guest_a_visitor_holds_nothing():
    assert policy_for({"ADMIN": POLICIES["ADMIN"]}, "OWNER") == RolePolicy(allowed=())
    assert policy_for({}, "ADMIN").allowed == frozenset()
    # A key that is no role of the team opens nothing: the role is read by the closed set first.
    for key in ("OWNER", ""):
        assert policy_for({key: POLICIES["ADMIN"]}, key).allowed == frozenset()


@pytest.mark.parametrize("flag", sorted([*GIVEN, *OWN_ROWS]))
def test_a_flag_that_one_table_sets_is_set_in_the_merge(flag):
    pins, says_nothing = RolePolicy(allowed={"oar"}, **{flag: True}), RolePolicy(allowed={"sail"})
    for tables in (({"ADMIN": pins}, {"ADMIN": says_nothing}), ({"ADMIN": says_nothing}, {"ADMIN": pins})):
        merged = merge_policies(*tables)["ADMIN"]
        assert [f for f in (*GIVEN, *OWN_ROWS) if getattr(merged, f) is True] == [flag]


def test_a_merge_joins_the_tools_and_keeps_every_role():
    fills = {("oar", "role")}
    merged = merge_policies(
        {"ADMIN": RolePolicy(allowed={"oar"}, refused={"rope"}, model_fills=fills), "GUEST": None},
        {}, {"ADMIN": RolePolicy(allowed={"sail"}, refused={"oar"}), "EMPLOYEE": RolePolicy(allowed="oar")})
    assert merged == {
        "ADMIN": RolePolicy(allowed={"oar", "sail"}, refused={"rope", "oar"}, model_fills=fills),
        "GUEST": RolePolicy(allowed=()), "EMPLOYEE": RolePolicy(allowed={"oar"})}
    assert merge_policies() == {}


@pytest.mark.parametrize("other", [{"pin_host_id": True}, OWN_ROWS], ids=["pinned", "pinned_and_held"])
def test_a_role_that_books_for_itself_is_not_joined_with_a_pin_of_another_table(other):
    """The pair says the opposite of its two halves: it lets the role book in anybody's name."""
    itself = {"EMPLOYEE": RolePolicy(allowed={BOOK}, own_listing_only=True)}
    pinned = {"EMPLOYEE": RolePolicy(allowed={CLOSE}, **other)}
    for tables in ((itself, pinned), (pinned, itself), (itself, {"EMPLOYEE": RolePolicy(allowed="oar")}, pinned)):
        with pytest.raises(ValueError, match="own_listing_only cannot be joined with a pin_host_id"):
            merge_policies(*tables)
    # One table that sets the two says it on purpose, and another role's pin is not this role's.
    both = merge_policies({"EMPLOYEE": RolePolicy(allowed={BOOK}, **OWN_ROWS)}, {"EMPLOYEE": RolePolicy(
        allowed={CLOSE}, pin_host_id=True)}, {"ADMIN": itself["EMPLOYEE"]})
    assert both["EMPLOYEE"] == RolePolicy(allowed={BOOK, CLOSE}, **OWN_ROWS)
    assert both["ADMIN"] == itself["EMPLOYEE"]


def test_a_merge_that_is_built_opens_nothing_one_of_its_tables_had_closed():
    """Generated pairs: what the model could not fill in a tool under its own table, it cannot under
    the merge."""
    rng = random.Random(20270306)
    declared = sorted(WHO | set(ROW_ARGUMENTS))
    built = 0
    for _ in range(2000):
        name, role = rng.choice([PROBE, CLOSE, CANCEL, OUTINGS, BOOK]), rng.choice(["GUEST", "EMPLOYEE"])
        one, other = (RolePolicy(allowed={tool}, **{f: rng.random() < 0.3 for f in (*GIVEN, *OWN_ROWS)})
                      for tool in (name, "another"))
        try:
            merged = merge_policies({role: one}, {role: other})[role]
        except ValueError:
            continue
        built += 1
        shown = [_offered(_scoped(_Shed(_tool(name, *declared)), policy=policy, **{**STAFF, "own_role": role}))
                 for policy in (one, merged)]
        assert shown[1][name] <= shown[0][name]
    assert 1000 < built < 2000


# ── 10. the team's addresses ────────────────────────────────────────────────────────────────

def _member(**facts: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"role": "EMPLOYEE", "label": "Oren Falk", "email": "oren@example.com",
                              "on": True, "id": "r-7", **facts})


def _listed(*members: Any, addresses: Any = lambda stored: (stored,)) -> "list[dict[str, str]]":
    return identity_directory(members, active=lambda m: m.on, addresses=addresses)


def test_a_member_of_the_team_is_listed_by_name_and_address_and_nothing_else():
    members = [_member(label=" Tamsin Reye ", role="admin", email="t@example.com"), _member()]
    assert _listed(*members) == [{"label": "Tamsin Reye", "email": "t@example.com"}, *TEAM]
    assert identity_directory(None, active=lambda m: True, addresses=lambda e: [e]) == []


@pytest.mark.parametrize("role", VISITORS.values(), ids=list(VISITORS))
def test_a_visitor_who_shares_a_name_with_the_team_is_not_in_it(role):
    assert _listed(_member(role=role)) == []


@pytest.mark.parametrize("answer", [False, None, 1, "true"], ids=["false", "none", "one", "text"])
def test_a_member_is_active_only_when_it_is_said_so(answer):
    assert _listed(_member(on=answer)) == []


@pytest.mark.parametrize("label", ["", "  ", None, "\u200b"], ids=["empty", "blank", "none", "invisible"])
def test_a_member_with_no_name_to_match_is_left_out(label):
    nameless = _member()
    del nameless.label
    assert _listed(_member(label=label), nameless) == []


@pytest.mark.parametrize("found, rows", [
    (["a@example.com", "b@example.com"], 2), ("a@example.com", 1), (None, 0), ((), 0),
    ([None, "", 4, "a@example.com"], 1)], ids=["two", "a_bare_text", "none", "empty", "only_the_texts"])
def test_each_address_the_caller_vouches_for_is_a_row(found, rows):
    listed = _listed(_member(), addresses=lambda stored: found)
    assert listed == [{"label": "Oren Falk", "email": a}
                      for a in ("a@example.com", "b@example.com")][:rows]


def test_a_question_that_raises_gives_no_list():
    def addresses(stored: str) -> "list[str]":
        raise LookupError
    with pytest.raises(LookupError):
        _listed(_member(), addresses=addresses)


# ── 11. the schema the model reads is the source's, minus what is hidden ────────────────────

def test_an_offered_schema_keeps_its_bytes():
    source = _Shed(_tool("tide_table", "day", "place"), _tool(PROBE, "day", "role", "place"))
    offered = _scoped(source, flags={"inject_role": True}, **ME).tools_schema()
    assert json.dumps(offered) == json.dumps([_tool("tide_table", "day", "place"),
                                              _tool(PROBE, "day", "place")])


def test_what_is_hidden_is_not_required_whatever_holds_the_required_ones():
    tool = _tool(PROBE, "role", "day")
    tool["function"]["parameters"]["required"] = ("role", "day")
    [offered] = _scoped(_Shed(tool), **ME).tools_schema()
    assert offered == _tool(PROBE, "day")


def test_the_names_the_module_exports():
    assert set(scoped_module.__all__) == {
        "IDENTITY_REFUSAL", "NO_ROW_TOOLS", "ROLE_REFUSAL", "IdentityScopedDispatcher", "RolePolicy",
        "RoleScopedDispatcher", "RowTools", "identity_directory", "merge_policies", "policy_for"}


def test_a_schema_that_requires_nothing_gains_nothing():
    tool = _tool(PROBE, "role", "day")
    del tool["function"]["parameters"]["required"]
    [offered] = _scoped(_Shed(tool), **ME).tools_schema()
    assert offered["function"]["parameters"] == {"type": "object", "properties": {"day": {"type": "string"}}}
