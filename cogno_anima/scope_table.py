"""The turn's TABLE of tools, rendered into the scope the guard reads.

The scope guard (:meth:`~cogno_anima.stages.superego.SuperegoStage.check_input_scope`) decides
whether a request is this persona's before the executor runs. It takes a ``scope_prompt`` STRING
and no dispatcher, so what the turn can actually DO reaches it only if the host writes it there.
This module writes it: one line per tool, under the header the core owns
(:data:`~cogno_anima.stages.superego.SCOPE_TOOL_TABLE_HEADER`), with a rubric that says what the
list may and may not do to the verdict. ::

    table = build_tool_table(dispatcher.tools_schema(), max_tools=20, max_desc=80,
                             keep={"hand_over"})
    scope_prompt = scope_with_the_table(scope_prompt, table.text)

**What is rendered, and what is cut.** The guard is the cheap call in front of the executor, and
the descriptions are written for the executor, so they do not go in whole:

* one LINE per tool: the first line and the first sentence of its description, at most
  ``max_desc`` characters (:func:`one_line`);
* at most ``max_tools`` tools, and a counted line for the rest;
* sorted by name, so the same surface renders the same bytes whatever order the sources have.

Both limits are the caller's: they are a cost of ITS prompt, and this module has no measurement
of it to offer as a default.

**Who stays when the table is cut.** Without ``keep`` the end of the alphabet falls off, whatever
it holds. ``keep`` names the tools the cut never drops. The ones that belong there answer a
question no scope definition is going to name, because it is about the system and not about the
business: to be handed to somebody else, to change one's own registration. A request the
definition names is allowed without the table; one it does not name depends on it. ``keep`` never
adds: a name the turn does not offer renders nothing, and the ceiling is the same with it.

**A cut is not silent.** One WARNING per set of dropped tools, naming them, and
:class:`ToolTable` carries how many tools the table names beside how many the turn offered.

**The direction it may move a verdict is one.** The rubric says a request one of the tools serves
is in scope, and that the list never puts an unrelated one there. An empty table and an empty
slot are both the identity (:func:`scope_with_the_table`): a guard the host skipped stays skipped.

**The text is a third party's.** A name and a description come from the source that offers the
tool, which may be a server somebody else runs. They reach the prompt as visible text, on one
line, through the prompt guard (:func:`~cogno_anima.security.prompt_guard.defang_structure`): no
section, fence or marker of a prompt can be opened from here. A description that imitates none of
them is the same bytes. What it SAYS is still read by the guard: a source the host does not trust
should not describe its own tools. A note about the room (:func:`scope_with_the_room`) goes the
same way, because the room's members name it.

Pure: no dispatcher, no I/O beyond that one WARNING.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, NamedTuple, Optional

from cogno_anima.security.prompt_guard import defang_structure, reserved_headers
from cogno_anima.security.visible_text import visible_text
from cogno_anima.stages.superego import SCOPE_TOOL_TABLE_HEADER
from cogno_anima.utils import WarnOnce

log = logging.getLogger(__name__)

__all__ = [
    "MAX_NAME",
    "TABLE_HEADER",
    "TABLE_RUBRIC",
    "ToolTable",
    "build_tool_table",
    "offered_desc_chars",
    "one_line",
    "render_tool_table",
    "scope_with_the_room",
    "scope_with_the_table",
    "tool_lines",
]

#: The section's header — the core's own constant, not a copy. The guard finds the table by this
#: line and its inventory counts it by this line, so a second spelling would render a table
#: neither of them sees.
TABLE_HEADER = SCOPE_TOOL_TABLE_HEADER

#: What the list may do to a verdict. The second sentence is the half that keeps the guard a
#: guard.
TABLE_RUBRIC = (
    "A request that one of these tools serves IS in scope, even when the definition above "
    "does not name it. This list NEVER puts an unrelated request in scope: a message no tool "
    "here serves is judged exactly as it would be without this list."
)

#: The most characters of a tool's NAME a line holds. The model APIs refuse a longer one, so it
#: bounds what a source may write here and cuts no name a turn could call.
MAX_NAME = 128

#: How much of a text is looked at, in times what its line may hold. A line holds the opening
#: clause, so what comes after this could not reach it.
_READ_AHEAD = 64

#: How much of that, once its blanks are folded, the FILTERS read. They read one character at a
#: time, so they are what a long text costs. More than one, because a character no screen shows is
#: read here and holds no place on the line.
_FILTERED = 4

#: A first "sentence" shorter than this is an ABBREVIATION: the split met "(e.g." or "cf." and
#: stopped there.
_MIN_SENTENCE = 24

#: How many dropped tools the WARNING names. The two counts beside them say how many there were.
_NAMES_IN_A_LINE = 40

#: The cuts already announced, by the set of tools dropped: two surfaces that lose different
#: tools are two facts, and the same loss on every turn is one.
_ANNOUNCED = WarnOnce()


def _limit(value: Any, name: str) -> int:
    """``value`` when it is a whole number of at least 1. Anything else is refused by name: a
    zero, a negative or an infinity here would be a table nobody meant."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1")
    return value


def _read(entry: Any, field: str) -> str:
    """``field`` of a tool schema: of its ``function`` (the shape the model APIs take), or of the
    entry itself. ``""`` when neither holds a text."""
    if not isinstance(entry, dict):
        return ""
    fn = entry.get("function")
    for holder in (fn, entry):
        value = holder.get(field) if isinstance(holder, dict) else None
        if isinstance(value, str) and value:
            return value
    return ""


def _opening(text: str, most: int) -> str:
    """The opening of ``text``, visible and on one line: what a line of ``most`` characters is made
    from. The cut comes BEFORE the filter, so a long text costs what its line does."""
    flat = " ".join(text[:_READ_AHEAD * most].split())
    return " ".join(visible_text(flat[:_FILTERED * most]).split())


def _guarded(text: str) -> str:
    """``text`` through the prompt guard, read as if a ``>`` came right after it.

    A tag that opens in ``text`` may have lost its end to a cut, and the prompt goes on after it:
    the next ``>``, whoever wrote it, would end the tag. With an end of its own here, it is broken
    here. The added character is taken off again."""
    return defang_structure(text + ">")[:-1]


def _name_of(entry: Any) -> str:
    """The tool's name as a line shows it: visible, on one line, at most :data:`MAX_NAME`."""
    return _opening(_read(entry, "name"), MAX_NAME)[:MAX_NAME]


def one_line(description: str, *, max_desc: int) -> str:
    """The first LINE, then the first SENTENCE, then a cap at a WORD boundary — in that order.

    A description is written for the executor and often carries argument rules, examples and
    warnings over several paragraphs. What the scope guard needs is the SUBJECT, which is the
    opening clause. A short description passes through untouched.

    Three details are not cosmetic, because the reader is a small model deciding whether to
    refuse a person:

    * reST markup (``double backticks``) is dropped: it is addressed to whoever reads the source,
      and left in it is the loudest token on the line;
    * the sentence cut is REFUSED when it lands on an abbreviation (too short, or leaving a
      parenthesis open): "Looks a contact up in the directory (e.g" reads as a truncated thought
      where the whole first line reads as a capability;
    * the cap falls back to the last word boundary, so the ellipsis marks a missing CLAUSE
      instead of half a word.

    What the filters read is cut first (:data:`_FILTERED`), and the prompt guard runs before the
    line is made, over what it is made from (:func:`_guarded`).
    """
    max_desc = _limit(max_desc, "max_desc")
    raw = description[:_READ_AHEAD * max_desc] if isinstance(description, str) else ""
    text = _opening(raw.replace("``", ""), max_desc).replace("``", "")
    text = _guarded(" ".join(text.split()))
    if not text:
        return ""
    head = text.split(". ")[0].rstrip(".")
    if len(head) < _MIN_SENTENCE or head.count("(") != head.count(")"):
        head = text
    if len(head) > max_desc:
        cut = head[: max_desc - 1]
        space = cut.rfind(" ")
        head = (cut[:space] if space > max_desc // 2 else cut).rstrip(" ,;:-—(") + "…"
    return head


def _by_name(schemas: "Optional[Iterable[Any]]") -> "tuple[tuple[str, str], ...]":
    """``(name, whole description)`` per tool, sorted by name, the first of two duplicates."""
    seen: "dict[str, str]" = {}
    for entry in (schemas or ()):
        name = _name_of(entry)
        if name and name not in seen:
            seen[name] = _read(entry, "description")
    return tuple(sorted(seen.items()))


def tool_lines(schemas: "Optional[Iterable[Any]]", *,
               max_desc: int) -> "tuple[tuple[str, str], ...]":
    """``(name, one-line description)`` per tool, sorted by name, duplicates dropped.

    Sorted rather than in the order of the schemas: a dispatcher over several sources iterates
    them in an order that is a detail of how it was built, and a prompt that reshuffles between
    two identical turns cannot be compared when one of them misbehaves. The first of two tools
    with one name wins, as in :class:`~cogno_anima.tools.composite.CompositeDispatcher`.
    """
    max_desc = _limit(max_desc, "max_desc")
    return tuple((name, one_line(said, max_desc=max_desc)) for name, said in _by_name(schemas))


def offered_desc_chars(schemas: "Optional[Iterable[Any]]") -> "dict[str, int]":
    """``{tool name: length of its whole description}`` — what each offered tool costs the
    EXECUTOR's prompt in characters, not what the table renders.

    The larger of two duplicates counts. A tool with no name or no description is left out, so an
    empty result means there was nothing to measure, and a caller keeping a record writes no row
    of zeros.
    """
    out: "dict[str, int]" = {}
    for entry in (schemas or ()):
        name, chars = _name_of(entry), len(_read(entry, "description"))
        if name and chars:
            out[name] = max(out.get(name, 0), chars)
    return out


class ToolTable(NamedTuple):
    """One turn's table and the two numbers that describe it, out of one pass.

    ``text`` is the block (``""`` for a turn with no tools), ``named`` how many tools it NAMES and
    ``total`` how many the turn offered. ``named < total`` exactly when the counted line for the
    rest was rendered. A record that keeps only ``total`` says the guard read tools it never saw.
    """

    text: str
    named: int
    total: int


def _cut(lines: "tuple[tuple[str, str], ...]", keep: "frozenset[str]",
         max_tools: int) -> "tuple[tuple[str, str], ...]":
    """The tools the table names: all of them up to ``max_tools``. Above it, first the ones in
    ``keep``, then the rest in the order of the name until it is full, back in that order."""
    if len(lines) <= max_tools:
        return lines
    kept = [row for row in lines if row[0] in keep][:max_tools]
    rest = [row for row in lines if row[0] not in keep][:max_tools - len(kept)]
    shown = tuple(sorted(kept + rest))
    dropped = sorted({name for name, _ in lines} - {name for name, _ in shown})
    if _ANNOUNCED.first(frozenset(dropped)):
        log.warning(
            "stage=superego event=scope_table_truncated dropped=%s named=%d probed=%d cap=%d — "
            "the scope guard does not see the dropped tools, so a request only they serve is "
            "judged by the scope definition alone and can be refused; a tool that answers a "
            "question no definition names belongs in keep",
            ",".join(dropped[:_NAMES_IN_A_LINE]), len(shown), len(lines), max_tools)
    return shown


def build_tool_table(schemas: "Optional[Iterable[Any]]", *, max_tools: int, max_desc: int,
                     keep: "Iterable[str]" = ()) -> ToolTable:
    """The table of ``schemas`` (a dispatcher's ``tools_schema()``), with what it names and what
    was offered — see :class:`ToolTable`.

    A turn with no tools renders NOTHING rather than a header saying so. A persona that runs
    nothing by design would otherwise be handed a section announcing its own emptiness, and a
    guard that fails open is not served by being told the answer is probably no.

    ``keep`` is a collection of names; a bare ``str`` is one name, never its characters.
    """
    max_tools, max_desc = _limit(max_tools, "max_tools"), _limit(max_desc, "max_desc")
    tools = _by_name(schemas)
    if not tools:
        return ToolTable("", 0, 0)
    shown = _cut(tools, frozenset({keep} if isinstance(keep, str) else keep), max_tools)
    # A description is read only for a tool the table names.
    lines = [(name, one_line(said, max_desc=max_desc)) for name, said in shown]
    rows = [f"- {name} — {desc}" if desc else f"- {name}" for name, desc in lines]
    if len(tools) > len(shown):
        rows.append(f"- (+{len(tools) - len(shown)} more tools of the same kind)")
    # Over the rows as ONE text: a name was not guarded yet, and two rows may hold the two ends of
    # one tag. Not over the header, which is the prompt's own.
    return ToolTable("\n".join((TABLE_HEADER, TABLE_RUBRIC, _guarded("\n".join(rows)))),
                     len(shown), len(tools))


def render_tool_table(schemas: "Optional[Iterable[Any]]", *, max_tools: int, max_desc: int,
                      keep: "Iterable[str]" = ()) -> str:
    """The text of :func:`build_tool_table`, for a caller that keeps neither number."""
    return build_tool_table(schemas, max_tools=max_tools, max_desc=max_desc, keep=keep).text


def scope_with_the_room(scope_prompt: str, note: str) -> str:
    """Append ``note`` to the scope slot: what the guard must know about a message that comes from
    a group conversation, such as whose request it is judging.

    The sentence is the host's, in the language of its scope definitions, and it may name the room,
    whose name is typed by its members. So the note is ONE line, whatever it holds: every line break
    in it (the ones :meth:`str.splitlines` knows) becomes a blank, and it goes through the prompt
    guard. It opens with no reserved header either, not even one that goes on into a longer word: a
    reader that compares only the header's own characters would take that for the header.

    An EMPTY slot or an empty note is the identity, for the reason of :func:`scope_with_the_table`.
    """
    line = " ".join(part for part in map(str.strip, (note or "").splitlines()) if part)
    if not scope_prompt or not line:
        return scope_prompt
    line = _guarded(line)
    if line.startswith(reserved_headers()):
        line = "\\" + line
    return f"{scope_prompt}\n\n{line}"


def scope_with_the_table(scope_prompt: str, table: str) -> str:
    """Append ``table`` to the scope slot. Both empties are the identity.

    An EMPTY ``scope_prompt`` means the host already decided not to ask the guard on this turn. A
    skip is a decision NOT to call the model, so there is nothing to inform, and appending text
    would arm a guard the host disarmed.
    """
    if not scope_prompt or not table:
        return scope_prompt
    return f"{scope_prompt}\n\n{table}"
