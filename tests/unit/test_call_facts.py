"""`tools.call_facts`: the protocol a host answers about its tools, and the name of the list."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import pytest

from cogno_anima.tools.call_facts import CallFacts, executions
from cogno_anima.types import executions_of

METHODS = ("delivered_text", "third_party", "recipient_name", "composed_when", "schedule_when")


@dataclass(frozen=True)
class _Catalog:
    """What a host writes: a table of declarations behind the five questions."""

    about: str = "subject"
    rows: "dict[str, dict]" = field(default_factory=lambda: {
        "post_card": {"text": "body", "third_party": True, "name": "to", "when": "send_at"}})

    def _row(self, tool: str) -> dict:
        return self.rows.get(tool, {})

    def delivered_text(self, tool: str) -> str:
        return self._row(tool).get("text", "")

    def third_party(self, tool: str) -> bool:
        return self._row(tool).get("third_party", False)

    def recipient_name(self, tool: str) -> str:
        return self._row(tool).get("name", "")

    def composed_when(self, tool: str) -> str:
        return self._row(tool).get("composed", "")

    def schedule_when(self, tool: str) -> str:
        return self._row(tool).get("when", "")


def test_a_read_only_catalog_satisfies_the_protocol():
    facts: CallFacts = _Catalog()
    assert isinstance(facts, CallFacts)
    assert (facts.about, facts.delivered_text("post_card"), facts.third_party("post_card"),
            facts.recipient_name("post_card"), facts.composed_when("post_card"),
            facts.schedule_when("post_card")) == ("subject", "body", True, "to", "", "send_at")
    assert facts.delivered_text("unknown") == "" and facts.third_party("unknown") is False


@pytest.mark.parametrize("missing", METHODS + ("about",))
def test_every_member_of_the_protocol_is_required(missing):
    members = {name: (lambda self, tool: "") for name in METHODS if name != missing}
    if missing != "about":
        members["about"] = ""
    assert not isinstance(type("Partial", (), members)(), CallFacts)


def test_the_members_and_their_arguments_are_the_published_ones():
    """Other packages take these names as a parameter, so a rename here breaks them in silence."""
    public = {name for name in vars(CallFacts) if not name.startswith("_")}
    assert public == set(METHODS) | {"about"}
    for name in METHODS:
        assert list(inspect.signature(getattr(CallFacts, name)).parameters) == ["self", "tool"]


def test_executions_is_the_one_walk_of_the_turn():
    assert executions is executions_of
