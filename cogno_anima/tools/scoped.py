"""
cogno_anima.tools.scoped — what the person of this turn may see and call, and who they are taken for.

A tool source is blind to roles on purpose: it does its work for whoever calls it. The host knows who
is asking. Two wrappers around the composed dispatcher put that knowledge in front of every call:

* :class:`RoleScopedDispatcher` — the ROLE. Three rules, in this order:

  1. **visibility**: a role is offered the tools of its :class:`RolePolicy` and runs no other;
  2. **refusal**: a tool may stay on the table and be refused when it is called (``refused``), so the
     executor reports the refusal instead of improvising around a tool that is not there;
  3. **identity**: the arguments that say WHO is asking are written by the host, whatever the model
     wrote in them, and are not in the schema the model reads.

* :class:`IdentityScopedDispatcher` — the PERSON: a list of tools of their own, on top of the role.

**No tool is named here.** Which role holds which tool (:class:`RolePolicy`) and which tools act on
somebody's rows (:class:`RowTools`) are the host's tables. A role this library does not know is a
visitor (:func:`~cogno_anima.security.redaction.sanitize_reader_role`), and so is a missing one.

**What the host writes, and under which name.** A tool takes what the host knows by declaring one of
these arguments. The model never sees them, and what it writes there never arrives:

==========================  ============================  =========================================
Argument                    Flag of the policy            What the tool gets
==========================  ============================  =========================================
``identity_id``             ``pin_identity_id``           the caller's id
``user_id``                 ``pin_user_id``               the caller's id, as the person asked about
``role``                    ``inject_role``               the caller's role; ``GUEST`` for a visitor
``said``                    ``inject_said``               the message of the turn, as it was written
``identity_label``          ``inject_identity_label``     the caller's name; never a visitor's
``identity_email``          ``inject_identity_email``     the caller's address; never a visitor's
``identity_directory``      ``inject_identity_directory``  the team's addresses; never to a visitor
==========================  ============================  =========================================

An argument the policy does not give is REMOVED from the call, and so is one the host has no value
for: absent has to mean "nobody" to the tool, never "everybody". For a visitor the first four are
given whatever the policy says. A visitor's name and address are what they typed, and are given to no
tool that could take them for somebody. The one way to leave an argument to the model is to name it,
for one tool, in ``RolePolicy.model_fills``. Only the arguments at the top of the call are read.

Build both fresh per turn.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, fields
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

from cogno_anima.security.redaction import sanitize_reader_role
from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.binding import bind_delegated
from cogno_anima.tools.write_policy import _answers
from cogno_anima.types import ToolResult

log = logging.getLogger(__name__)

__all__ = [
    "IDENTITY_REFUSAL",
    "NO_ROW_TOOLS",
    "ROLE_REFUSAL",
    "IdentityScopedDispatcher",
    "RolePolicy",
    "RoleScopedDispatcher",
    "RowTools",
    "identity_directory",
    "merge_policies",
    "policy_for",
]

#: What the executor reads when the role does not hold the call.
ROLE_REFUSAL = "'{tool}' is not permitted for your role."
#: What the executor reads when this person's own list does not hold it.
IDENTITY_REFUSAL = "'{tool}' is not permitted for this user."

_GUEST = "GUEST"

# What the host may write into an argument. ``_NOTHING`` removes it.
_NOTHING, _ID, _ROLE, _NAME, _SAID = "", "id", "role", "name", "said"
_PERSONA, _ADDRESS, _DIRECTORY = "persona", "address", "directory"

#: argument -> (the flag of the policy, what the host writes, whether a visitor's is written too).
_WHO_IS_ASKING: "dict[str, tuple[str, str, bool]]" = {
    "identity_id": ("pin_identity_id", _ID, True),
    "user_id": ("pin_user_id", _ID, True),
    "role": ("inject_role", _ROLE, True),
    "said": ("inject_said", _SAID, True),
    "identity_label": ("inject_identity_label", _NAME, False),
    "identity_email": ("inject_identity_email", _ADDRESS, False),
    "identity_directory": ("inject_identity_directory", _DIRECTORY, False),
}
_OWNER = "host_id"
#: What ``RolePolicy.model_fills`` may name. The directory is the host's for every role.
_MODEL_MAY_FILL = (frozenset(_WHO_IS_ASKING) - {"identity_directory"}) | {_OWNER}


def _text(value: Any) -> str:
    """``value`` as it came when it is a text with something to read in it, else ``""``."""
    return value if isinstance(value, str) and visible_text(value).strip() else ""


def _no_list(value: Any) -> bool:
    """What can be walked and is still no list of names: a mapping, whose values would go unread, and
    bytes."""
    return isinstance(value, (bytes, bytearray)) or hasattr(value, "keys")


def _tools(value: Any, table: str) -> "frozenset[str]":
    """A table of tool names. A bare text is ONE name, never its letters; anything that is not a list
    of names is a ``ValueError`` that says which table, because a table read wrong opens a tool. A
    mapping is one of those: read by its keys, ``{"wipe": False}`` would open ``wipe``."""
    try:
        if _no_list(value):
            raise TypeError
        names = frozenset({value} if isinstance(value, str) else value)
    except TypeError:
        names = frozenset({None})
    if not all(_text(name) for name in names):
        raise ValueError(f"{table} has to be a collection of tool names")
    return names


@dataclass(frozen=True)
class RolePolicy:
    """What one role may see and do. The module's table says what each flag writes.

    ``allowed`` are the tools it is offered. ``None`` is none, never all. Each table is a collection of
    names: a mapping raises ``ValueError``, whatever its values say.

    ``refused`` are tools that stay on the table, with the same schema, and are refused when called.
    It is a rule of the role, so it wins over ``allowed`` and over ``always_allow``.

    ``pin_host_id`` and ``own_listing_only`` are about :class:`RowTools`. The first holds the agenda
    writes to the caller's own agenda. The second says the role holds its own rows only, so a caller
    with no id lists and changes none, and a tool of rows that does not declare ``identity_id``, and so
    cannot check whose the row is, is refused; without the first, the role books for itself as a visitor does.

    ``model_fills`` are the exceptions, as pairs ``(tool, argument)``: an argument of the module's table,
    or the ``host_id`` of an agenda write, that THIS role's model fills in THIS tool. A role that sees
    everybody asks about a person by naming them (``("spending_report", "user_id")``), and to another
    tool ``role`` is data and not a claim. Naming ``identity_email`` lets the model choose who is written
    to. A flag wins over it, a visitor has none of it, and ``identity_directory`` cannot be named.

    A flag that is not ``True`` or ``False`` raises ``ValueError``: no reading of it is safe for all.
    """

    allowed: "frozenset[str]"
    pin_host_id: bool = False
    own_listing_only: bool = False
    pin_identity_id: bool = False
    inject_role: bool = False
    inject_identity_label: bool = False
    inject_said: bool = False
    inject_identity_email: bool = False
    inject_identity_directory: bool = False
    pin_user_id: bool = False
    refused: "frozenset[str]" = frozenset()
    model_fills: "frozenset[tuple[str, str]]" = frozenset()

    def __post_init__(self) -> None:
        for flag in _flags():
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} has to be True or False")
        allowed = () if self.allowed is None else self.allowed
        object.__setattr__(self, "allowed", _tools(allowed, "allowed"))
        object.__setattr__(self, "refused", _tools(self.refused, "refused"))
        try:
            if _no_list(self.model_fills):
                raise TypeError
            pairs = frozenset((tool, argument) for tool, argument in self.model_fills)
        except (TypeError, ValueError):
            pairs = frozenset({("", "")})
        if not all(_text(tool) and argument in _MODEL_MAY_FILL for tool, argument in pairs):
            raise ValueError("model_fills has to be pairs of a tool name and an argument that says who "
                             "is asking")
        object.__setattr__(self, "model_fills", pairs)


def _flags() -> "tuple[str, ...]":
    """The scoping flags, read from the dataclass: a flag added to it is never left out of a merge."""
    return tuple(f.name for f in fields(RolePolicy) if isinstance(f.default, bool))


@dataclass(frozen=True)
class RowTools:
    """Which tools act on somebody's rows: an agenda, its bookings. The four tables have no default,
    because a tool missing from one of them loses its scoping without a word. ``()`` says there is none.

    ``agenda_writes``
        change an agenda named by ``host_id``. The host writes the caller's own id there, unless the
        role's ``model_fills`` leaves the argument to the model. With no id to write, the call is refused.
    ``row_writes``
        change a row they know only by its id (cancel, reschedule, confirm). They cannot tell whose row
        it is, so ``identity_id`` and ``role`` always travel, declared or not, and **the tool has to
        check the row against them**. One that does not declare ``identity_id`` says it does not check,
        so it is refused to a visitor and to a role with ``own_listing_only``.
    ``listings``
        list rows. The same two travel, the same refusal holds, and what the model would narrow or widen the list by
        (``with_name``, ``host_id``, ``guest_id``) is removed: the tool answers with what they may see.
    ``bookings``
        create a row for somebody. A visitor books for themselves: ``guest_id`` is their id, and
        ``with_name`` their name when there is one. The team books for others, and the model fills both.
        ``persona_id`` records which persona is answering, and is the host's for every role.

    In every one of them ``identity_id`` and ``role`` are the host's, and ``model_fills`` does not reach
    them. A tool is in one table at most.
    """

    agenda_writes: "frozenset[str]"
    row_writes: "frozenset[str]"
    listings: "frozenset[str]"
    bookings: "frozenset[str]"

    def __post_init__(self) -> None:
        seen: "set[str]" = set()
        for table in ("agenda_writes", "row_writes", "listings", "bookings"):
            names = _tools(getattr(self, table), table)
            if names & seen:
                raise ValueError(f"{table} names a tool that is already in another table")
            seen |= names
            object.__setattr__(self, table, names)


#: For a host with no tool of that kind.
NO_ROW_TOOLS = RowTools(agenda_writes=frozenset(), row_writes=frozenset(), listings=frozenset(),
                        bookings=frozenset())


def policy_for(policies: "Mapping[str, RolePolicy]", role: Any) -> RolePolicy:
    """The policy of ``role``, by its name in capitals. A role nobody declared gets the ``GUEST`` one,
    and with no ``GUEST`` policy either, one that holds nothing.

    Case and the blanks around do not matter in ``role``: ``"admin"`` gets the ``ADMIN`` policy. A host
    that used to look its table up by the text as stored gave that caller the ``GUEST`` tools, so it has
    to check the roles it has stored before it adopts this. The keys of ``policies`` are in capitals."""
    held = policies.get(sanitize_reader_role(role) or _GUEST) or policies.get(_GUEST)
    return RolePolicy(allowed=frozenset()) if held is None else held


def merge_policies(*policies: "Mapping[str, RolePolicy]") -> "dict[str, RolePolicy]":
    """One policy per role out of several tables, one for each group of tools.

    The tools and the exceptions are joined, and a flag any table sets is set. A flag is read per tool,
    by the arguments that tool declares, so what one table pins does not reach a tool that has no such
    argument; and since a flag wins over ``model_fills``, a merge never opens what a table pinned.

    The one pair that would is refused: ``own_listing_only`` alone has the role book for itself, and
    with ``pin_host_id`` beside it the role books for whoever it names. Set in one table the two are a
    decision. Joined from two they are nobody's, and that is a ``ValueError``."""
    out: "dict[str, RolePolicy]" = {}
    for role in dict.fromkeys(role for table in policies for role in table):
        held = [table[role] for table in policies if table.get(role) is not None]
        if (any(p.pin_host_id for p in held)
                and any(p.own_listing_only and not p.pin_host_id for p in held)):
            raise ValueError("own_listing_only cannot be joined with a pin_host_id of another table: the "
                             "role would book in anybody's name; set both in the same policy")
        out[role] = RolePolicy(
            allowed=frozenset().union(*(p.allowed for p in held)),
            refused=frozenset().union(*(p.refused for p in held)),
            model_fills=frozenset().union(*(p.model_fills for p in held)),
            **{flag: any(getattr(p, flag) for p in held) for flag in _flags()})
    return out


def identity_directory(members: "Optional[Iterable[Any]]", *, active: "Callable[[Any], Any]",
                       addresses: "Callable[[Any], Any]") -> "list[dict[str, str]]":
    """The team's addresses, ``[{"label", "email"}]``, in the order the members came: what
    ``RoleScopedDispatcher(identity_directory=…)`` hands to a tool that writes to people by name.

    A member has a ``role``, a ``label`` and an ``email``. One of them is in the list only when the role
    is one of the team's (a visitor who shares a name with a member never is), ``active(member)`` is
    ``True`` and nothing else, and the label is not blank. ``addresses(email)`` gives the addresses to
    write to out of what is stored, one row for each; an entry it does not vouch for it leaves out.
    Both are the caller's, with no default. Nothing else of the member leaves: not the id, not the role.

    Pure, and it swallows nothing: one of the two that raises gives no list, and the dispatcher reads a
    list it could not get as none.
    """
    rows: "list[dict[str, str]]" = []
    for member in members or ():
        label = str(getattr(member, "label", "") or "").strip()
        if not (_text(label) and sanitize_reader_role(getattr(member, "role", ""))
                and active(member) is True):
            continue
        stored = addresses(getattr(member, "email", None)) or ()
        rows.extend({"label": label, "email": address}
                    for address in ((stored,) if isinstance(stored, str) else stored) if _text(address))
    return rows


def _rows(value: Any) -> "list[dict[str, str]]":
    """What a directory may hand to a tool: a name and an address per row, and nothing else."""
    return [{"label": row["label"], "email": row["email"]} for row in value or ()
            if isinstance(row, Mapping) and _text(row.get("label")) and _text(row.get("email"))]


def _declared(tool: Any) -> "tuple[str, Optional[frozenset[str]]]":
    """A schema's name and the arguments it declares; ``("", None)`` for one nobody can call, and
    ``(name, None)`` when its arguments cannot be read."""
    function = tool.get("function") if isinstance(tool, Mapping) else None
    if not isinstance(function, Mapping) or not _text(function.get("name")):
        return "", None
    name = str(function["name"])
    parameters = function.get("parameters") or {}
    properties = (parameters.get("properties") or {}) if isinstance(parameters, Mapping) else None
    return name, frozenset(properties) if isinstance(properties, Mapping) else None


def _without(tool: "Mapping[str, Any]", hidden: "frozenset[str]") -> "dict[str, Any]":
    """``tool`` without the arguments in ``hidden``. The source's own schema is not touched."""
    function = dict(tool["function"])
    parameters = dict(function["parameters"])
    parameters["properties"] = {k: v for k, v in parameters["properties"].items() if k not in hidden}
    if isinstance(parameters.get("required"), (list, tuple)):
        parameters["required"] = [r for r in parameters["required"] if r not in hidden]
    function["parameters"] = parameters
    return {**tool, "function": function}


class _Scope:
    """What the two wrappers share: the policy of the source, and what is let through from it.

    The executor's two questions are DECLARED here, so its probe finds them over any source. A source
    that does not say whether a tool writes is read as one that does, and one that does not say whether
    it needs a confirmation is read as one that DOES need it: a member that is missing, raises or
    answers with something that is no boolean gave no answer.

    That is about the object right under the wrapper. A router answers for the sources under IT, and
    :class:`~cogno_anima.tools.composite.CompositeDispatcher` answers that a tool of a source with no
    policy needs no confirmation: around the router such a tool RUNS WITH NO QUESTION, and nothing here
    can tell. :class:`~cogno_anima.tools.write_policy.WriteConfirmingDispatcher` around that source,
    inside the router, is what asks.

    **A call that would be refused needs no confirmation**, so nobody says yes and only then hears that
    they may not. That is the one case where the answer is ``False`` over a source that says otherwise,
    and it binds the wrapper: a tool that a source starts to offer after its question was waived does not
    run until it is asked about again.

    ``source_requires_confirmation`` and ``confirms_itself``, the finer questions a wrapper above asks,
    are bound when the source has them, the first with the same exception. **Nothing else of the source
    is reachable** except the names in ``forward``, read from it each time. What a wrapper above asks for
    and does not find it reads as its own strict answer, so a predicate that waives something has to be
    named here to be heard.
    """

    def __init__(self, inner: Any, *, always_allow: "Iterable[str]", forward: "Iterable[str]",
                 run_unclassified: bool) -> None:
        self._inner = inner
        self._always_allow = _tools(always_allow, "always_allow")
        self._run_unclassified = run_unclassified is True
        self._waived: "dict[str, str]" = {}      # tool -> why its question was not put to anybody
        self._forward = _tools(forward, "forward")
        if any(name.startswith("_") or hasattr(type(self), name) for name in self._forward):
            raise ValueError("forward names a private member, or one this wrapper answers itself")
        bind_delegated(self, inner, "source_requires_confirmation", "confirms_itself")
        finer = vars(self).get("source_requires_confirmation")
        if finer is not None:
            self.source_requires_confirmation = lambda name: not self._waives(name) and finer(name)

    def is_mutating(self, name: str) -> bool:
        asked = getattr(self._inner, "is_mutating", None)
        return asked is None or not _answers(asked, name, False)

    def _why_refused(self, name: Any) -> str:
        """The reason ``execute`` refuses this tool now, or ``""``."""
        raise NotImplementedError

    def _waives(self, name: Any) -> bool:
        """Is nobody asked about this tool, because ``execute`` refuses it? What is answered is kept."""
        why = self._why_refused(name)
        if not why:
            self._waived.pop(name, None)
        elif isinstance(name, str):
            self._waived[name] = why
        return bool(why)

    def requires_confirmation(self, name: str) -> bool:
        if self._waives(name):
            return False
        asked = getattr(self._inner, "requires_confirmation", None)
        if asked is None:
            return not self._run_unclassified
        return not _answers(asked, name, False)

    def _refuse(self, name: Any, refusal: str, why: str) -> ToolResult:
        """Recoverable: the executor reads it and says so, and the turn goes on."""
        # The name is the executor's word, and no table knew it: it is in the answer, not in the line.
        log.info("event=tool_out_of_scope reason=%s", why)
        return ToolResult(output="", ok=False, error=refusal.format(tool=name))

    def __getattr__(self, name: str) -> Any:
        """Only what ``forward`` names."""
        if name in self.__dict__.get("_forward", ()):
            return getattr(self._inner, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r} and does not forward it")


class RoleScopedDispatcher(_Scope):
    """``inner`` as one caller of one role may use it. See the module for the three rules.

    ``policy`` is the role's (:func:`policy_for`); ``None`` holds nothing. ``rows`` is required, and
    :data:`NO_ROW_TOOLS` says there are none. ``always_allow`` are tools any caller of this wrapper has,
    whatever the policy (registering, asking for a human being, one released to this person). What the
    host writes is written for them too; only ``refused`` stops one.

    The caller, each a fact and never a guess: ``own_id``, the stable id; ``own_role``, read by the
    library's closed set; ``own_name``; ``own_email``, given only as the ONE address that
    ``check_address(own_email)`` returns, so with no check, or one that raises or returns nothing, no
    address is given; ``said``, the message of the turn; ``active_persona``, who is answering. A blank
    one, or ``None``, is absent. An ``own_id`` that is there and is not a text (a number, a ``UUID``)
    raises ``ValueError``: read as absent, it would make somebody the host knows a caller with no rows.

    ``identity_directory`` is a coroutine function that returns the rows of :func:`identity_directory`.
    It is awaited when a tool that declares the argument is called by a role that gets it, once in the
    life of this instance. One that fails is no list, and never fails the call.

    ``offered_only`` are the tools that run only while the source offers them, and by default that is
    every tool, since a layer below may hide a tool for one turn without refusing it. Given a
    collection, any other permitted name is sent down whether it is offered or not: use it only where
    every source refuses by itself.

    ``run_unclassified=True`` is the UNSAFE legacy answer for a source with no
    ``requires_confirmation``: its tools, the destructive ones included, run with no question. Only the
    literal ``True`` arms it, and it does not cover a source that was asked and gave no usable answer.
    Leaving it out asks only when that source is right under this wrapper. Around a
    ``CompositeDispatcher``, which answers for its sources, the tools of one with no policy run with no
    question either way: put a ``WriteConfirmingDispatcher`` around that source.
    ``forward`` names the members of the source a caller above may read; by default, none but the policy.
    """

    def __init__(self, inner: Any, *, policy: "Optional[RolePolicy]", rows: RowTools, own_id: str = "",
                 own_name: str = "", own_role: str = "", own_email: str = "", active_persona: str = "",
                 said: str = "", always_allow: "Iterable[str]" = (),
                 identity_directory: "Optional[Callable[[], Awaitable[Any]]]" = None,
                 check_address: "Optional[Callable[[str], Optional[str]]]" = None,
                 offered_only: "Optional[Iterable[str]]" = None, forward: "Iterable[str]" = (),
                 run_unclassified: bool = False) -> None:
        super().__init__(inner, always_allow=always_allow, forward=forward,
                         run_unclassified=run_unclassified)
        if not isinstance(rows, RowTools):
            raise ValueError("rows has to be a RowTools; NO_ROW_TOOLS says there are none")
        if own_id is not None and not isinstance(own_id, str):
            raise ValueError("own_id has to be a text")
        self._policy = RolePolicy(allowed=frozenset()) if policy is None else policy
        self._rows = rows
        staff = sanitize_reader_role(own_role)
        self._visitor = not staff
        self._facts = {_ID: _text(own_id), _ROLE: staff or _GUEST, _NAME: _text(own_name),
                       _SAID: _text(said), _PERSONA: _text(active_persona).strip()}
        self._own_email = _text(own_email)
        self._check_address = check_address
        self._offered_only = None if offered_only is None else _tools(offered_only, "offered_only")
        self._load_directory = identity_directory
        self._directory: "Optional[list[dict[str, str]]]" = None
        self._directory_read = asyncio.Lock()

    def _permitted(self, name: Any) -> bool:
        return isinstance(name, str) and (name in self._policy.allowed or name in self._always_allow)

    # ── visibility ─────────────────────────────────────────────────────────
    def tools_schema(self) -> "list[dict]":
        """The role's tools, without the arguments the host writes.

        What the model writes there never arrives, and a model that reads "do not fill this" on a
        destructive tool tends to not call it at all. A tool whose schema cannot be read is not
        offered: nobody could say which of its arguments are the host's."""
        out: "list[dict]" = []
        unread = []
        for tool in self._inner.tools_schema():
            name, declared = _declared(tool)
            if declared is None:
                unread.append(name)
            elif self._permitted(name):
                hidden = declared & self._host_writes(name, declared).keys()
                out.append(_without(tool, frozenset(hidden)) if hidden else tool)
        if unread:
            log.warning("event=tool_schema_unreadable count=%d — a tool of the source has no name or "
                        "no readable arguments; it is not offered", len(unread))
        return out

    def _offered(self, name: Any) -> "Optional[frozenset[str]]":
        """The arguments the source declares for ``name`` now, or ``None`` when it does not offer it."""
        found: "Optional[frozenset[str]]" = None
        for tool in self._inner.tools_schema():
            named, declared = _declared(tool)
            if named == name and declared is not None:
                found = declared | (found or frozenset())
        return found

    # ── who is asking ──────────────────────────────────────────────────────
    def _host_writes(self, name: str, declared: "frozenset[str]") -> "dict[str, str]":
        """``{argument: what the host writes there}`` for one tool: THE rule of the module, read both by
        what is offered and by what is sent, so the two cannot disagree. ``_NOTHING`` removes it."""
        rows, policy = self._rows, self._policy
        owned = rows.row_writes | rows.listings
        writes: "dict[str, str]" = {}
        for argument, (flag, fact, a_visitors_too) in _WHO_IS_ASKING.items():
            pinned = getattr(policy, flag) or self._visitor
            # The other row tools have these two written below, whatever the exceptions say.
            always_the_hosts = name in rows.bookings and argument in ("identity_id", "role")
            if not pinned and not always_the_hosts and (name, argument) in policy.model_fills:
                continue
            given = pinned and argument in declared and (a_visitors_too or not self._visitor)
            writes[argument] = fact if given else _NOTHING
        if name in owned:
            writes.update(identity_id=_ID, role=_ROLE)
            if name in rows.listings:
                writes.update(with_name=_NOTHING, host_id=_NOTHING, guest_id=_NOTHING)
        elif name in rows.agenda_writes:
            writes.update(identity_id=_NOTHING, role=_NOTHING)
            if self._own_agenda(name):
                writes[_OWNER] = _ID
        elif name in rows.bookings:
            writes["persona_id"] = _PERSONA
            if self._visitor or (policy.own_listing_only and not policy.pin_host_id):
                writes["guest_id"] = _ID
                if self._facts[_NAME]:
                    writes["with_name"] = _NAME
        return writes

    def _own_agenda(self, name: str) -> bool:
        return (self._visitor or self._policy.pin_host_id
                or (name, _OWNER) not in self._policy.model_fills)

    def _own_rows(self, name: str) -> bool:
        """Is this a tool of rows, called by somebody who holds only their own?"""
        return (name in self._rows.row_writes | self._rows.listings
                and (self._visitor or self._policy.own_listing_only))

    def _why_refused(self, name: Any) -> str:
        return self._out_of_scope(name, self._offered(name))

    def _out_of_scope(self, name: Any, declared: "Optional[frozenset[str]]") -> str:
        """Why a call does not go down, or ``""``. ``declared`` is what the source says of the tool now."""
        # ``refused`` is read here and not in ``_permitted``: the tool stays on the table.
        if not self._permitted(name) or name in self._policy.refused:
            return "role"
        if declared is None and (self._offered_only is None or name in self._offered_only):
            return "not_offered"
        own_rows = self._own_rows(name)
        if not self._facts[_ID] and (own_rows or (name in self._rows.agenda_writes and self._own_agenda(name))):
            return "no_id"
        # The host writes the id all the same, and a tool that does not declare it does not read it.
        return "undeclared_id" if own_rows and "identity_id" not in (declared or ()) else ""

    # ── the call ───────────────────────────────────────────────────────────
    async def execute(self, name: str, arguments: dict) -> Any:
        declared = self._offered(name)
        why = self._out_of_scope(name, declared) or self._waived.get(name)
        if why:
            return self._refuse(name, ROLE_REFUSAL, why)
        args = dict(arguments)
        for argument, fact in self._host_writes(name, declared or frozenset()).items():
            value = await self._value(fact)
            if value:
                args[argument] = value
            else:
                args.pop(argument, None)
        return await self._inner.execute(name, args)

    async def _value(self, fact: str) -> Any:
        if fact == _DIRECTORY:
            return await self._team()
        return self._address() if fact == _ADDRESS else self._facts.get(fact)

    def _address(self) -> str:
        if self._check_address is None or not self._own_email:
            return ""
        try:
            return _text(self._check_address(self._own_email))
        except Exception as exc:      # noqa: BLE001 — an address nobody vouched for is not given
            log.warning("event=own_address_check_failed error=%s — the caller's check raised; no "
                        "address is given", type(exc).__name__)
            return ""

    async def _team(self) -> "list[dict[str, str]]":
        """The directory, read once; two calls at the same time wait for the same read."""
        if self._load_directory is None:
            return []
        async with self._directory_read:
            if self._directory is None:
                try:
                    self._directory = _rows(await self._load_directory())
                except Exception as exc:      # noqa: BLE001 — the tool answers without the directory
                    log.warning("event=identity_directory_unreadable error=%s — the tool gets no "
                                "directory", type(exc).__name__)
                    self._directory = []
            return [dict(row) for row in self._directory]


class IdentityScopedDispatcher(_Scope):
    """``inner`` cut to one person's own list, on top of what their role holds.

    ``allowed`` are the only tools they are offered and run. ``None`` is no list, and holds NOTHING.
    ``denied`` are never offered and never run. ``always_allow`` wins over both: what this person must
    not lose whatever somebody sets for them (registering, asking for a human being).

    ``allow_unlisted=True`` reads ``allowed=None`` as every tool but the denied ones. It is right only
    around a dispatcher that is already cut to the person, such as :class:`RoleScopedDispatcher`:
    anywhere else, a list that was never read opens every tool. Only the literal ``True`` arms it, and a
    list that is there always wins over it.

    ``forward`` and ``run_unclassified`` are the ones of :class:`RoleScopedDispatcher`, and so is the
    limit of the second: around a ``CompositeDispatcher`` a tool of a source with no policy runs with no
    question, unless a ``WriteConfirmingDispatcher`` is around that source.
    """

    def __init__(self, inner: Any, *, allowed: "Optional[Iterable[str]]" = None,
                 denied: "Iterable[str]" = (), always_allow: "Iterable[str]" = (),
                 allow_unlisted: bool = False, forward: "Iterable[str]" = (),
                 run_unclassified: bool = False) -> None:
        super().__init__(inner, always_allow=always_allow, forward=forward,
                         run_unclassified=run_unclassified)
        self._allowed = None if allowed is None else _tools(allowed, "allowed")
        self._denied = _tools(denied, "denied")
        self._allow_unlisted = allow_unlisted is True

    def _permitted(self, name: Any) -> bool:
        if not _text(name):
            return False
        if name in self._always_allow:
            return True
        if name in self._denied:
            return False
        return self._allow_unlisted if self._allowed is None else name in self._allowed

    def _why_refused(self, name: Any) -> str:
        return "" if self._permitted(name) else "person"

    def tools_schema(self) -> "list[dict]":
        return [tool for tool in self._inner.tools_schema() if self._permitted(_declared(tool)[0])]

    async def execute(self, name: str, arguments: dict) -> Any:
        why = self._why_refused(name)
        if why:
            return self._refuse(name, IDENTITY_REFUSAL, why)
        return await self._inner.execute(name, arguments)
