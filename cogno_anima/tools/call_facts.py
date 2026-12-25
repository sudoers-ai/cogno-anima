"""
cogno_anima.tools.call_facts — what a host DECLARES about its tools, and what the turn ran.

A rule about a held or an executed call often has to know what one of its arguments IS: the text
another person will read, the hour a send is scheduled for, the name of who receives it. The core
names no tool and guesses nothing from a name, so the answer is the host's declaration. This
module is the shape of that declaration: ONE protocol, so that every rule asks the same question
in the same words and a host answers it in one place.

Beside it, :data:`executions` is the other half of what such a rule reads: the calls the turn
really made, from :func:`cogno_anima.types.executions_of`.

There is no implementation here on purpose. A default that answered "nothing is declared" would
turn every rule built on it off, in silence.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cogno_anima.types import executions_of

__all__ = ["CallFacts", "executions"]

#: ``executions(ctx) -> list``: every execution record of the turn, once each. The same function
#: as :func:`cogno_anima.types.executions_of`, under the name a rule takes it by as a parameter.
executions = executions_of


@runtime_checkable
class CallFacts(Protocol):
    """What the host's catalog declares about one tool, asked by the tool's name.

    Every method that names an argument answers the argument's NAME, never its value, and ``""``
    when the tool declares none. ``""`` is also the answer for a tool the catalog does not know:
    an undeclared tool has no facts, and a rule must not read a fact into the silence.
    """

    @property
    def about(self) -> str:
        """The argument that carries the CONTEXT of a message (what it is about), which travels
        with the text and is not part of it. One name for the whole catalog; ``""`` for none."""

    def delivered_text(self, tool: str) -> str:
        """The argument holding the text ``tool`` sends to a person, word for word."""

    def third_party(self, tool: str) -> bool:
        """Is the reader of that text ANOTHER person, not the one who asked? ``False`` for a tool
        that delivers no text, and for one whose text goes back to the requester."""

    def recipient_name(self, tool: str) -> str:
        """The argument holding the NAME of the person ``tool`` delivers to."""

    def composed_when(self, tool: str) -> str:
        """The argument that, when true, makes ``tool`` compose its text at the moment of the
        send, so the text in the call is not the one that will be read."""

    def schedule_when(self, tool: str) -> str:
        """The argument holding the date and hour ``tool`` is to send at."""
