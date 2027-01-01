"""`tools.held_recipient`: a held message goes to exactly one person, or it is not proposed.

Only one outcome lets a proposal go on, so most of these tests are about the ones that do not. The
people, companies and tools are invented.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import unicodedata
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.held_recipient import (
    JOINED,
    MAX_NAME_CHARS,
    MAX_OPTIONS,
    MAX_PEOPLE,
    NOBODY,
    ONE,
    OTHER_COMPANY,
    RECIPIENT_OUTCOMES,
    SELF,
    SEVERAL,
    SHOWN_RECIPIENT,
    TOO_MANY,
    UNREADABLE,
    DeclaredMessage,
    HeldRecipient,
    JoinedNames,
    Person,
    Recipient,
    align_held_recipients,
    as_written,
    declared_message,
    person_shown,
    recipient_mark,
    resolve_recipient,
    shown_recipients,
    split_unresolved,
    stamp_recipients,
)

ME = Person("p0", "Tove Lindqvar", "harbour")
WREN = Person("p1", "Wren Oduya", "harbour")
ISKO = Person("p2", "Isko Brandt", "harbour")
WREN_B = Person("p3", "Wren Falk", "harbour")
ABROAD = Person("q1", "Maro Tessaly", "marina")
PEOPLE = [ME, WREN, ISKO, WREN_B, ABROAD]
SECRET = "zzkestrelzz"

TEXT_TOOL, PLAIN_TOOL, GROUP_TOOL = "send_postcard", "read_wind", "post_on_board"


class Facts:
    about = ""

    def delivered_text(self, tool: str) -> str:
        return "text" if tool in (TEXT_TOOL, GROUP_TOOL) else ""

    def third_party(self, tool: str) -> bool:
        return tool in (TEXT_TOOL, GROUP_TOOL)

    def recipient_name(self, tool: str) -> str:
        return "to" if tool == TEXT_TOOL else ""

    def composed_when(self, tool: str) -> str:
        return "as_poem" if tool == TEXT_TOOL else ""

    def schedule_when(self, tool: str) -> str:
        return "at" if tool == TEXT_TOOL else ""


def _option(person_id: Any, score: Any = 1) -> Any:
    return SimpleNamespace(id=person_id, score=score)


def _rule(outcome: str, *options: Any, chosen: Any = None) -> Any:
    """A rule that gives one answer about the others, and knows nothing of the sender."""
    def rule(query: str, entries: Any, said: str = "") -> Any:
        if [i for i, _label in entries] == [ME.id]:
            return SimpleNamespace(outcome="none", options=())
        return SimpleNamespace(outcome=outcome, options=options, chosen=chosen)
    return rule


def by_word(query: str, entries: Any, said: str = "") -> Any:
    """A small honest rule: every word looked for is in the name, or some of them are."""
    wanted = set(query.lower().split())
    whole = [_option(i) for i, label in entries if wanted <= set(label.lower().split())]
    part = [_option(i, 0.5) for i, label in entries if wanted & set(label.lower().split())]
    if len(whole) == 1:
        return SimpleNamespace(outcome="sure", chosen=whole[0], options=())
    return SimpleNamespace(outcome="ask" if whole or part else "none", chosen=None,
                           options=whole or part)


#: How a text joins two names: its own tests are in `test_one_text_two_people.py`.
JOINS = JoinedNames(words=("and",), before=("the",), fold=str.casefold, typed=lambda part, said: True)


def the_send(name: str) -> Recipient:
    """A send that finds the first person whose registered name this is, or is a part of."""
    return Recipient(ONE, person=next(p for p in PEOPLE if name.casefold() in p.label.casefold()))


def _who(name: Any, rule: Any = None, people: Any = PEOPLE, sender: Any = ME, **kw: Any) -> Recipient:
    return resolve_recipient(name, people=people, sender=sender, joins=JOINS, search_name=rule, **kw)


# ── one person ───────────────────────────────────────────────────────────────────────────────

def test_an_equal_name_is_that_person():
    assert _who("Wren Oduya") == Recipient(ONE, person=WREN)
    assert _who("  Wren Oduya ").person == WREN


@pytest.mark.parametrize("name", ["wren oduya", "Wren", "Wren Odúya", "Wren  Oduya", "Wren Oduyas"])
def test_without_a_rule_a_near_name_is_nobody_and_nothing_is_suggested(name):
    assert _who(name) == Recipient(NOBODY)


def test_the_rule_says_who_a_near_name_is():
    assert _who("oduya", by_word).person == WREN


def test_the_rule_is_given_the_persons_words_and_the_company_only():
    asked = []

    def rule(query: str, entries: Any, said: str = "") -> Any:
        asked.append((query, entries, said))
        return SimpleNamespace(outcome="none", options=())

    _who(" Brandt ", rule, said="tell Brandt the tide is in")
    assert {(q, s) for q, _e, s in asked} == {("Brandt", "tell Brandt the tide is in")}
    in_company = next(e for _q, e, _s in asked if len(e) > 1)
    assert in_company == [(p.id, p.label) for p in (WREN, ISKO, WREN_B)]


def test_people_may_be_plain_triples():
    who = resolve_recipient("Isko Brandt", people=[tuple(p) for p in PEOPLE], sender=tuple(ME), joins=JOINS)
    assert who.person == ISKO and isinstance(who.person, Person)


def test_somebody_with_two_names_is_found_by_either_and_named_by_the_first():
    twice = [ISKO, Person("p2", "Captain Brandt", "harbour")]
    assert _who("Captain Brandt", people=twice).person == ISKO
    assert _who("captain", by_word, people=twice).person == ISKO


def test_a_name_two_people_share_as_their_second_one_is_a_question():
    people = [ISKO, Person("p2", "Captain", "harbour"), Person("p9", "Captain", "harbour")]
    who = _who("Captain", people=people)
    assert who.outcome == SEVERAL and {p.id for p in who.options} == {"p2", "p9"}


def test_the_rule_is_never_given_a_name_nobody_has():
    given = []

    def rule(query: str, entries: Any, said: str = "") -> Any:
        given.append([label for _i, label in entries])
        return SimpleNamespace(outcome="none")

    nameless = Person("p4", " ", "harbour")
    assert _who("Wren", rule, people=[nameless, WREN, ABROAD], sender=ME._replace(label=" ")) == Recipient(
        NOBODY)
    assert given == [["Wren Oduya"], ["Maro Tessaly"]]


# ── several, too many, nobody ────────────────────────────────────────────────────────────────

def test_a_name_that_fits_two_is_a_question():
    who = _who("Wren", by_word)
    assert (who.outcome, who.person, who.options) == (SEVERAL, None, (WREN_B, WREN))


@pytest.mark.parametrize("count, outcome", [(MAX_OPTIONS, SEVERAL), (MAX_OPTIONS + 1, TOO_MANY)])
def test_past_the_maximum_no_name_is_listed(count, outcome):
    crew = [Person(f"c{i}", f"Deckhand {i}", "harbour") for i in range(count)]
    who = _who("Deckhand", by_word, people=crew)
    assert who.outcome == outcome and len(who.options) == (count if outcome == SEVERAL else 0)


@pytest.mark.parametrize("rule", [None, by_word, _rule("sure", chosen=_option("p1"))],
                         ids=["equal", "by_word", "sure"])
@pytest.mark.parametrize("label", ["Wren Oduya", "wren  oduya"])
def test_two_people_registered_under_one_name_are_several_whatever_the_rule_says(rule, label):
    namesake = Person("p9", label, "harbour")
    people = [WREN, ISKO, namesake] if rule or label == WREN.label else [WREN, Person("p9", WREN.label,
                                                                                     "harbour")]
    who = _who("Wren Oduya", rule, people=people)
    assert who.outcome == SEVERAL and {p.id for p in who.options} == {"p1", "p9"}


def _first_that_reads_alike(query: str, entries: Any, said: str = "") -> Any:
    """A rule that reads names as they are shown, and takes the first."""
    alike = [i for i, label in entries if visible_text(label) == visible_text(query)]
    return SimpleNamespace(outcome="sure" if alike else "none", options=(),
                           chosen=_option(alike[0]) if alike else None)


@pytest.mark.parametrize("rule", [None, _first_that_reads_alike], ids=["equal", "rule"])
@pytest.mark.parametrize("label", ["Wren\u200b Oduya", "Wren Oduya\u2060", "\u202aWren Oduya\u202c",
                                   "Wre\u00adn Oduya", "Wren\u200b \u200bOduya", "Wre\u200b\u0301n Oduya"],
                         ids=["zero_width", "joiner", "direction", "soft_hyphen", "around_the_space", "accent"])
def test_two_names_that_are_shown_the_same_are_several(rule, label):
    """The person reads one name twice, and the send would have to choose."""
    twin = Person("p9", label, "harbour")
    here = Person("p1", unicodedata.normalize("NFC", visible_text(label)), "harbour")
    for people in ([here, twin], [twin, here]):
        for name in (here.label, twin.label):
            who = _who(name, rule, people=people)
            assert who.outcome == SEVERAL and who.person is None
            assert {p.id for p in who.options} == {"p1", "p9"}


def test_a_name_with_an_invisible_character_and_no_namesake_is_one_person():
    alone = Person("p9", "Isko\u200b Brandt", "harbour")
    assert _who("Isko\u200b Brandt", people=[ME, WREN, alone]) == Recipient(ONE, person=alone)


def test_a_name_that_is_near_is_offered_and_not_chosen():
    who = _who("Oduya Vance", by_word)
    assert (who.outcome, who.person, who.near) == (NOBODY, None, (WREN,))


def test_near_names_past_the_maximum_are_not_offered():
    crew = [Person(f"c{i}", f"Deckhand {i}", "harbour") for i in range(MAX_OPTIONS + 1)]
    assert _who("Deckhand Vance", by_word, people=crew) == Recipient(NOBODY)
    assert len(_who("Deckhand Vance", by_word, people=crew[1:]).near) == MAX_OPTIONS


@pytest.mark.parametrize("score", [0.99, None, "1", True, float("nan")],
                         ids=["under", "none", "text", "true", "nan"])
def test_only_a_whole_fit_counts_among_several(score):
    who = _who("Wren", _rule("ask", _option("p1", score), _option("p3", score)), people=PEOPLE[:4])
    assert who.outcome == NOBODY


def test_an_answer_says_what_its_word_says():
    """The options of a "none" are only near, however well they fit, and one option is no question."""
    here = PEOPLE[:4]
    fits = (_option("p1"), _option("p3"))
    assert _who("Wren", _rule("none", *fits), people=here).near == (WREN, WREN_B)
    assert _who("Wren", _rule("none", *fits), people=here).outcome == NOBODY
    assert _who("Wren", _rule("ask", fits[0]), people=here) == Recipient(NOBODY, near=(WREN,))
    empty = _rule("none")
    assert _who("Wren", lambda *a, **k: SimpleNamespace(outcome=empty(*a, **k).outcome, options=None),
                people=here) == Recipient(NOBODY)
    assert _who("Wren", _rule("maybe", chosen=_option("p1")), people=here).reason == "rule_failed"


def test_the_limits_are_the_documented_ones():
    assert (MAX_OPTIONS, MAX_NAME_CHARS, MAX_PEOPLE) == (4, 200, 20_000)


def test_nobody_is_nobody_when_there_is_nobody():
    assert _who("Wren Oduya", by_word, people=[]) == Recipient(NOBODY)
    assert _who("Wren Oduya", by_word, people=[Person("p1", "  ", "harbour")]).outcome == NOBODY


# ── the sender ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rule", [None, by_word], ids=["equal", "by_word"])
@pytest.mark.parametrize("people", [PEOPLE, PEOPLE[1:], [], None],
                         ids=["listed", "not_listed", "empty", "no_directory"])
def test_the_sender_is_never_the_recipient(rule, people):
    assert _who("Tove Lindqvar", rule, people=people) == Recipient(SELF)


def test_a_name_that_is_the_senders_and_wholly_somebody_elses_is_the_other_person():
    other = Person("p8", "Tove Marsh", "harbour")
    assert _who("Tove", by_word, people=[other]).person == other


@pytest.mark.parametrize("order", [1, -1], ids=["the_sender_first", "the_sender_last"])
def test_with_the_sender_among_the_people_such_a_name_is_a_question(order):
    """The caller lists them, so the name is read with them there. Out of the list it could only be the other one."""
    other = Person("p8", "Tove Marsh", "harbour")
    people = [ME, ISKO, other][::order]
    assert _who("Tove", by_word, people=people) == Recipient(SEVERAL, options=(ME, other))
    assert _who("Marsh", by_word, people=people).person == other, "the sender's name has no such word"
    assert _who("Tove Marsh", by_word, people=people).person == other
    assert _who("Isko", by_word, people=people).person == ISKO


@pytest.mark.parametrize("answer, expected", [
    (lambda ids: SimpleNamespace(outcome="sure", chosen=_option("p0")), Recipient(SELF)),
    (lambda ids: SimpleNamespace(outcome="sure", chosen=_option("p1")), Recipient(SEVERAL, options=(ISKO, WREN))),
    (lambda ids: SimpleNamespace(outcome="none", options=[_option("p0"), _option("p3")]),
     Recipient(NOBODY, near=(WREN_B,))),
    (lambda ids: SimpleNamespace(outcome="none", options=[_option(i) for i in ids] * 2), Recipient(NOBODY)),
    (lambda ids: SimpleNamespace(outcome="maybe"), Recipient(UNREADABLE, reason="rule_failed")),
], ids=["it_is_the_senders", "it_is_a_third_persons", "it_is_nobodys", "nobodys_and_too_many_near", "no_answer"])
def test_nobody_is_held_when_the_reading_with_the_sender_is_another(answer, expected):
    crowd = [ME, WREN, ISKO, WREN_B, *(Person(f"p{i}", f"Ebb {i}", "harbour") for i in range(10, 10 + MAX_OPTIONS))]

    def rule(query: str, entries: Any, said: str = "") -> Any:
        ids = [i for i, _label in entries]
        if ids == [ME.id]:
            return SimpleNamespace(outcome="none", options=())
        return answer(ids) if ME.id in ids else SimpleNamespace(outcome="sure", chosen=_option(ISKO.id))

    assert _who("Isko", rule, people=crowd[1:]).person == ISKO
    assert _who("Isko", rule, people=crowd) == expected


@pytest.mark.parametrize("score, outcome", [(1, ONE), (0.9, SELF)])
def test_a_near_fit_does_not_take_the_name_from_the_sender(score, outcome):
    def rule(query: str, entries: Any, said: str = "") -> Any:
        return SimpleNamespace(outcome="sure", chosen=_option(entries[0][0], score))

    assert _who("Tove", rule, people=PEOPLE[1:]).outcome == outcome


def test_a_colleague_with_the_senders_own_name_can_be_written_to():
    namesake = Person("p6", ME.label, "harbour")
    assert _who(ME.label, people=[namesake]).person == namesake
    assert _who(ME.label, people=[ME, namesake]) == Recipient(SEVERAL, options=(ME, namesake))


def test_a_name_of_the_sender_that_fits_several_others_is_still_the_question():
    others = [Person("p7", "Tove Marsh", "harbour"), Person("p8", "Tove Hale", "harbour")]
    assert _who("Tove", by_word, people=[ME, *others]).outcome == SEVERAL


@pytest.mark.parametrize("sender", [("", "Tove", "harbour"), ("p0", "Tove", " "), ("p0", "Tove", None)],
                         ids=["no_id", "no_company", "null_company"])
def test_a_sender_nobody_can_place_is_refused_out_loud(sender):
    with pytest.raises(ValueError) as caught:
        _who("Wren Oduya", sender=sender)
    assert "Tove" not in str(caught.value)


def test_a_sender_without_a_name_can_still_write():
    assert _who("Wren Oduya", by_word, sender=Person("p0", "", "harbour")).person == WREN


@pytest.mark.parametrize("missing", ["people", "sender", "joins"])
def test_what_decides_who_it_is_has_no_default(missing):
    given = {"people": PEOPLE, "sender": ME, "joins": JOINS}
    given.pop(missing)
    with pytest.raises(TypeError):
        resolve_recipient("Wren Oduya", **given)


# ── another company ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rule, name", [(None, "Maro Tessaly"), (by_word, "tessaly")],
                         ids=["equal", "by_word"])
def test_somebody_of_another_company_is_not_a_recipient_and_is_not_named(rule, name):
    who = _who(name, rule)
    assert who == Recipient(OTHER_COMPANY)
    assert who.person is None and who.options == () and who.near == ()


def test_a_name_that_fits_several_elsewhere_is_still_elsewhere():
    abroad = [ABROAD, Person("q2", "Maro Quill", "marina")]
    assert _who("Maro", by_word, people=abroad) == Recipient(OTHER_COMPANY)


def test_somebody_elsewhere_never_makes_a_name_here_ambiguous():
    assert _who("Wren Oduya", people=[*PEOPLE, Person("q9", "Wren Oduya", "marina")]).person == WREN


def test_a_near_name_elsewhere_is_not_offered():
    assert _who("Tessaly Vance", by_word) == Recipient(NOBODY)


def test_the_company_is_compared_as_it_is_written():
    assert _who("Wren Oduya", people=[WREN._replace(company="Harbour")]).outcome == OTHER_COMPANY


# ── what cannot be read ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", [None, "", "   ", 7, ["Wren Oduya"], "W" * (MAX_NAME_CHARS + 1)],
                         ids=["none", "empty", "blank", "number", "list", "long"])
def test_a_name_that_is_not_one(name):
    assert _who(name, by_word) == Recipient(UNREADABLE, reason="bad_name")


def test_the_longest_name_is_still_looked_for():
    long = Person("p5", "W" * MAX_NAME_CHARS, "harbour")
    assert _who(long.label, people=[long]).person == long


def test_no_directory_is_not_an_empty_one():
    assert _who("Wren Oduya", people=None) == Recipient(UNREADABLE, reason="no_directory")


def _half() -> Any:
    yield WREN
    raise ConnectionError(SECRET)


@pytest.mark.parametrize("people", [
    [WREN, None], [WREN, ("p2", "Isko Brandt")], [WREN, ("p2", "Isko Brandt", None)],
    [WREN, (2, "Isko Brandt", "harbour")], [WREN, (" ", "Isko Brandt", "harbour")], 7],
    ids=["null", "pair", "no_company", "number_id", "blank_id", "not_a_list"])
def test_a_directory_with_an_entry_nobody_can_read_is_not_a_shorter_one(people):
    assert _who("Wren Oduya", people=people) == Recipient(UNREADABLE, reason="bad_directory")


def test_a_directory_that_breaks_half_way_is_not_a_shorter_one():
    assert _who("Wren Oduya", people=_half()) == Recipient(UNREADABLE, reason="bad_directory")


def test_a_directory_past_the_maximum_is_not_cut():
    crowd = [Person(f"c{i}", f"Deckhand {i}", "harbour") for i in range(MAX_PEOPLE)]
    assert _who("Deckhand 5", people=crowd).outcome == ONE
    assert _who("Deckhand 5", people=[*crowd, WREN]).reason == "bad_directory"


def _raises(*_: Any, **__: Any) -> Any:
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("rule", [
    _raises, _rule("maybe"), _rule("sure"), _rule("sure", chosen=_option("p99")),
    _rule("sure", chosen=_option(ABROAD.id)), _rule("ask", _option("p1"), _option("p99")),
    _rule("ask", _option(["p1"])), lambda *a, **k: None, lambda query, entries: None],
    ids=["raises", "other_word", "nobody_chosen", "unknown_id", "id_elsewhere", "unknown_option",
         "id_is_a_list", "none", "takes_no_said"])
def test_a_rule_that_gives_no_answer_is_never_the_next_best_name(rule):
    assert _who("Wren Oduya", rule, sender=ME._replace(label="")) == Recipient(
        UNREADABLE, reason="rule_failed")


def test_every_outcome_is_in_the_closed_list():
    assert RECIPIENT_OUTCOMES == {ONE, SEVERAL, JOINED, TOO_MANY, NOBODY, SELF, OTHER_COMPANY, UNREADABLE}


def test_no_name_is_in_the_repr():
    shown = repr([_who("Wren Oduya"), _who("Wren", by_word), _who("Oduya Vance", by_word),
                  HeldRecipient(0, TEXT_TOOL, _who("Wren Oduya"), name="Wren Oduya")])
    assert "Wren" not in shown and "p1" not in shown


# ── the catalog ──────────────────────────────────────────────────────────────────────────────

def test_the_catalog_is_read_once_and_whole():
    assert declared_message(Facts(), TEXT_TOOL) == DeclaredMessage(TEXT_TOOL, True, "text", "to", "at",
                                                                   "as_poem")
    assert declared_message(Facts(), PLAIN_TOOL) == DeclaredMessage(PLAIN_TOOL, False)


@pytest.mark.parametrize("member, answer", [
    ("third_party", lambda tool: None), ("third_party", lambda tool: 1), ("third_party", _raises),
    ("recipient_name", lambda tool: None), ("delivered_text", _raises), ("schedule_when", _raises),
    ("composed_when", lambda tool: True)],
    ids=["party_none", "party_one", "party_raises", "name_none", "text_raises", "when_raises",
         "composed_true"])
def test_a_catalog_that_cannot_answer_declares_a_message_nobody_can_check(member, answer):
    facts = Facts()
    setattr(facts, member, answer)
    assert declared_message(facts, PLAIN_TOOL) == DeclaredMessage(PLAIN_TOOL, True, readable=False)


# ── the held calls ───────────────────────────────────────────────────────────────────────────

def _call(name: Any = "oduya", tool: str = TEXT_TOOL) -> Any:
    return SimpleNamespace(tool=tool, arguments={"to": name, "text": "The tide is in."})


def _align(held: Any, **over: Any) -> Any:
    given: "dict[str, Any]" = {"facts": Facts(), "people": PEOPLE, "sender": ME, "joins": JOINS,
                               "sends_to": the_send, "search_name": by_word, **over}
    return align_held_recipients(held, **given)


def test_the_registered_name_is_written_where_the_send_reads_it():
    held = [_call(), {"tool": TEXT_TOOL, "arguments": {"to": "brandt"}}]
    records = _align(held)
    assert held[0].arguments == {"to": "Wren Oduya", "text": "The tide is in."}
    assert held[1]["arguments"] == {"to": "Isko Brandt"}
    assert [(r.index, r.tool, r.name, r.recipient.person) for r in records] == [
        (0, TEXT_TOOL, "oduya", WREN), (1, TEXT_TOOL, "brandt", ISKO)]


@pytest.mark.parametrize("switch, written", [(False, "oduya"), (0, "Wren Oduya"), (None, "Wren Oduya")],
                         ids=["false", "zero", "none"])
def test_only_the_literal_false_leaves_the_name_as_it_was(switch, written):
    held = [_call()]
    assert _align(held, write_label=switch)[0].recipient.person == WREN
    assert held[0].arguments["to"] == written


@pytest.mark.parametrize("name", ["Wren", "nobody at all", "Tove Lindqvar", "Maro Tessaly", None])
def test_a_name_that_is_not_one_person_is_left_as_it_was(name):
    held = [_call(name)]
    record = _align(held)[0]
    assert record.recipient.outcome != ONE and held[0].arguments["to"] is name
    assert record.name == (name or "")


def test_a_tool_that_declares_no_recipient_has_no_record_and_the_places_stay_true():
    held = [_call(tool=PLAIN_TOOL), _call(tool=GROUP_TOOL), _call()]
    assert [r.index for r in _align(held)] == [2]
    assert _align([]) == [] and _align(None) == []


def test_a_call_that_does_not_say_to_whom_has_a_record():
    held = [SimpleNamespace(tool=TEXT_TOOL, arguments={"text": "x"}),
            SimpleNamespace(tool=TEXT_TOOL, arguments=None),
            SimpleNamespace(tool=TEXT_TOOL, arguments="oduya")]
    assert [r.recipient.reason for r in _align(held)] == ["bad_name", "bad_name", "bad_call"]


def test_a_catalog_that_breaks_makes_every_call_unreadable():
    facts = Facts()
    facts.recipient_name = _raises      # type: ignore[method-assign]
    held = [_call()]
    record = _align(held, facts=facts)[0]
    assert record.recipient == Recipient(UNREADABLE, reason="catalog")
    assert held[0].arguments["to"] == "oduya"


def test_a_directory_read_once_serves_every_call():
    records = _align([_call(), _call("brandt")], people=iter(PEOPLE))
    assert [r.recipient.person for r in records] == [WREN, ISKO]
    broken = _align([_call(), _call("brandt")], people=_half())
    assert [r.recipient.reason for r in broken] == ["bad_directory"] * 2
    assert _align([_call()], people=None)[0].recipient.reason == "no_directory"
    assert _align([_call()], people=[])[0].recipient == Recipient(NOBODY)
    crowd = (Person(f"c{i}", f"Deckhand {i}", "harbour") for i in range(MAX_PEOPLE + 1))
    assert _align([_call()], people=crowd)[0].recipient.reason == "bad_directory"


# ── the calls to ask about ───────────────────────────────────────────────────────────────────

def test_the_calls_that_resolved_are_kept_and_the_others_are_asked_about():
    held = [_call(), _call(tool=PLAIN_TOOL), _call("Wren"), _call("nobody"), _call("Maro Tessaly")]
    records = _align(held)
    split = split_unresolved(held, records)
    assert split is not None
    assert split.kept == held[:2]
    assert [(c, r.recipient.outcome) for c, r in split.apart] == [
        (held[2], SEVERAL), (held[3], NOBODY), (held[4], OTHER_COMPANY)]


def test_the_most_common_batch_has_nobody_apart():
    held = [_call(), _call("brandt")]
    records = _align(held)
    split = split_unresolved(held, records)
    assert split is not None and split.kept == held and split.apart == []
    assert split.records == records
    assert split_unresolved(None, []) == ([], [], [])      # type: ignore[arg-type]


def test_the_records_of_what_is_kept_say_the_places_it_has_now():
    held = [_call("Nobody Here"), _call(tool=PLAIN_TOOL), _call(), _call("wren"), _call("brandt")]
    records = _align(held)
    split = split_unresolved(held, records)
    assert split is not None and split.kept == [held[1], held[2], held[4]]
    assert [(r.index, r.tool, r.recipient.person, r.name) for r in split.records] == [
        (1, TEXT_TOOL, WREN, "oduya"), (2, TEXT_TOOL, ISKO, "brandt")]
    # The ones to ask about keep the place they had, and nothing is written in the caller's records.
    assert [record.index for _call_of_it, record in split.apart] == [0, 3]
    assert [record.index for record in records] == [0, 2, 3, 4]
    assert split_unresolved(split.kept, split.records) == (split.kept, [], split.records)


@pytest.mark.parametrize("name", ["Tove Lindqvar", None], ids=["self", "unreadable"])
def test_a_batch_with_a_call_that_is_no_question_is_refused_whole(name):
    held = [_call(), _call(name)]
    assert split_unresolved(held, _align(held)) is None


def test_records_of_other_calls_split_nothing():
    held = [_call(), _call("brandt")]
    records = _align(held)
    for wrong in (None, tuple(records), [{"tool": TEXT_TOOL}], [records[0], records[0]],
                  [HeldRecipient(2, TEXT_TOOL, Recipient(ONE, WREN))],
                  [HeldRecipient(-1, TEXT_TOOL, Recipient(ONE, WREN))],
                  [HeldRecipient(0, PLAIN_TOOL, Recipient(ONE, WREN))]):
        assert split_unresolved(held, wrong) is None


# ── who was shown, and the yes ───────────────────────────────────────────────────────────────

def _row(to: Any = "Wren Oduya", tool: str = TEXT_TOOL, **more: Any) -> "dict[str, Any]":
    return {"tool": tool, "arguments": {"to": to, "text": "The tide is in."}, **more}


def _shown(person: Person, written: Any = "", tool: str = TEXT_TOOL) -> "tuple[Any, ...]":
    return (tool, person.label, person.id, written or person.label)


def _stamped(*shown: Any) -> "list[Any]":
    return stamp_recipients([_row(entry[1], entry[0]) for entry in shown], shown, facts=Facts())


def _marks(rows: Any, facts: Any = None, tool: str = TEXT_TOOL) -> "dict[str, str]":
    return shown_recipients(rows, tool=tool, facts=facts or Facts())


def _to(mark: Any, name: str, people: Any = PEOPLE, sender: Any = ME, called: Any = None) -> "Person | None":
    """Whom the send of a confirmed message finds, when the proposal showed ``name``."""
    return person_shown(people, mark, sender=sender, still_called=called or (lambda p: p.label == name))


def test_the_mark_is_of_the_id_and_an_id_that_is_none_has_no_mark():
    assert recipient_mark("p1") == hashlib.sha256(b"p1").hexdigest()[:16]
    assert len({recipient_mark(i) for i in ("p1", " p1", "P1", "p10", "\ud800")}) == 5, "as it is written"
    for none in (None, "", "  ", 7, b"p1", ["p1"]):
        assert recipient_mark(none) == ""


def test_the_stamp_adds_its_key_and_changes_nothing_else():
    rows = [_row(tool=PLAIN_TOOL), _row(read="d:15"), _row("Isko Brandt"), _row("Wren Falk"), "somebody else's row"]
    shown = [_shown(WREN, "oduya"), _shown(ISKO)]
    given = copy.deepcopy(rows)
    stamped = stamp_recipients(rows, shown, facts=Facts())
    assert stamped == [
        rows[0], {**rows[1], SHOWN_RECIPIENT: {"id": recipient_mark("p1"), "written": "oduya"}},
        {**rows[2], SHOWN_RECIPIENT: {"id": recipient_mark("p2")}}, *rows[3:]]
    assert rows == given, "the rows of the caller are not written in"
    # the state is json, and two messages in one yes keep each its own
    kept = json.loads(json.dumps(stamped))
    assert kept == stamped
    assert _marks(kept) == {"Wren Oduya": recipient_mark("p1"), "Isko Brandt": recipient_mark("p2"), "Wren Falk": ""}
    assert stamp_recipients(kept, shown, facts=Facts()) == kept
    assert stamp_recipients(rows, None, facts=Facts()) == rows and stamp_recipients(None, shown, facts=Facts()) == []


@pytest.mark.parametrize("written, kept", [
    ("oduya", {"written": "oduya"}), (" Wren Oduya ", {}), ("  ", {}), (None, {}), (7, {})], ids=str)
def test_the_name_that_was_written_is_kept_when_it_is_another_one(written, kept):
    shown = [(TEXT_TOOL, "Wren Oduya", "p1", written)]
    assert stamp_recipients([_row()], shown, facts=Facts())[0][SHOWN_RECIPIENT] == {"id": recipient_mark("p1"), **kept}


def test_blanks_around_a_name_do_not_make_it_another_one():
    row = _row("  Wren Oduya ")
    stamped = stamp_recipients([row], [(TEXT_TOOL, "Wren Oduya ", "p1", "Wren Oduya")], facts=Facts())
    assert stamped == [{**row, SHOWN_RECIPIENT: {"id": recipient_mark("p1")}}]
    assert _marks(stamped) == {"Wren Oduya": recipient_mark("p1")}


def test_two_messages_to_one_person_have_a_stamp_each():
    first, second, third = _stamped(_shown(WREN, "oduya"), _shown(WREN, "our Wren"), _shown(WREN))
    assert [row[SHOWN_RECIPIENT].get("written") for row in (first, second, third)] == ["oduya", "our Wren", None]
    assert _marks([first, second, third]) == {"Wren Oduya": recipient_mark("p1")}


def test_when_more_messages_have_a_name_than_were_shown_none_of_them_has_a_stamp():
    """Somebody gives the rows of two turns. The name was somebody else's in the first one, and a yes to that
    message alone would go to the person of this turn."""
    before, now = {"tool": TEXT_TOOL, "arguments": {"to": "Wren Oduya", "text": "Of yesterday."}}, _row()
    for rows in ([before, now], [now, before]):
        assert stamp_recipients(rows, [_shown(WREN)], facts=Facts()) == rows
        assert [_marks([row]) for row in stamp_recipients(rows, [_shown(WREN)], facts=Facts())] == [{"Wren Oduya": ""}] * 2
    # another name of the same turn has nothing to do with it
    rows = stamp_recipients([before, now, _row("Isko Brandt")], [_shown(WREN), _shown(ISKO)], facts=Facts())
    assert [SHOWN_RECIPIENT in row for row in rows] == [False, False, True]


@pytest.mark.parametrize("other", ["p3", "", None], ids=["somebody_else", "blank", "no_id"])
def test_one_name_that_is_two_people_marks_nobody(other):
    shown = [_shown(WREN), (TEXT_TOOL, "Wren Oduya", other, "wren")]
    for order in (shown, shown[::-1]):
        assert stamp_recipients([_row(), _row()], order, facts=Facts()) == [_row(), _row()]


@pytest.mark.parametrize("nobody", ["", "  ", None], ids=["empty", "blank", "none"])
def test_somebody_with_no_id_has_no_stamp(nobody):
    assert stamp_recipients([_row()], [(TEXT_TOOL, "Wren Oduya", nobody, "wren")], facts=Facts()) == [_row()]


def test_a_row_that_was_stamped_on_the_turn_that_showed_it_keeps_its_person():
    before = _stamped(_shown(WREN))[0]
    now = stamp_recipients([before, _row()], [(TEXT_TOOL, "Wren Oduya", "p9", "wren")], facts=Facts())
    assert now[0] == before and now[1][SHOWN_RECIPIENT]["id"] == recipient_mark("p9")
    assert _marks(now) == {"Wren Oduya": ""}, "one name, two people: nobody"


@pytest.mark.parametrize("stamp", [
    None, recipient_mark("p1"), [recipient_mark("p1")], {}, {"id": None}, {"id": ""}, {"id": recipient_mark("p1")[:15]},
    {"id": recipient_mark("p1") + "0"}, {"id": "z" * 16}, {"written": 7}, {"written": "  "}],
    ids=["none", "text", "list", "empty", "no_id", "blank", "short", "long", "no_hex", "an_odd_name", "a_blank_name"])
def test_a_mark_nobody_can_read_is_no_mark(stamp):
    row = _row(**{SHOWN_RECIPIENT: stamp})
    assert _marks([row]) == _marks([_row()]) == {"Wren Oduya": ""}
    assert as_written([row], facts=Facts()) == [row]
    assert stamp_recipients([row], [_shown(WREN)], facts=Facts()) == [row], "it is of an earlier turn all the same"


def test_what_was_confirmed_is_told_from_nothing_that_was():
    assert _marks(None) == _marks([]) == _marks([_row(tool=PLAIN_TOOL), _row(tool=GROUP_TOOL)]) == {}
    assert _marks([_row(None)]) == _marks([{"tool": TEXT_TOOL, "arguments": "odd"}]) == {"": ""}
    broken = Facts()
    broken.recipient_name = _raises      # type: ignore[method-assign]
    assert _marks(_stamped(_shown(WREN)), broken) == {"": ""}


def test_the_row_of_another_tool_has_no_say_in_who_a_message_goes_to():
    both = Facts()
    both.recipient_name = lambda tool: "to"      # type: ignore[method-assign]

    def of(person: Person, tool: str) -> Any:
        return stamp_recipients([_row(tool=tool)], [(tool, WREN.label, person.id, "")], facts=both)[0]
    note, letter = of(WREN, TEXT_TOOL), of(WREN, GROUP_TOOL)
    assert stamp_recipients([_row(tool=GROUP_TOOL)], [_shown(WREN)], facts=both) == [_row(tool=GROUP_TOOL)]
    for rows, mark in (
            ([note], "p1"), ([note, _row(tool=GROUP_TOOL)], "p1"), ([note, of(WREN_B, GROUP_TOOL)], "p1"),
            ([note, _row()], ""), ([note, _row(), note], ""), ([note, of(WREN_B, TEXT_TOOL)], ""),
            # the mark of the other one is lent to nobody: not to a row without one, nor to one name with two
            ([letter], ""), ([letter, _row()], ""), ([letter, note, of(WREN_B, TEXT_TOOL)], "")):
        assert _marks(rows, both) == _marks(rows[::-1], both) == {"Wren Oduya": recipient_mark(mark)}, rows
    assert _marks([note, of(WREN_B, GROUP_TOOL)], both, GROUP_TOOL) == {"Wren Oduya": recipient_mark("p3")}


def test_the_yes_finds_the_person_who_was_shown():
    for person in (WREN, ISKO):
        mark = _marks(_stamped(_shown(person)))[person.label]
        assert _to(mark, person.label) == person
        assert _to(mark, person.label, people=[tuple(p) for p in PEOPLE], sender=tuple(ME)) == person


#: What may happen to the people between the proposal and its yes. The proposal showed Wren Oduya, p1.
@pytest.mark.parametrize("people", [
    [ME, WREN._replace(label="Wren Falk"), ISKO],
    [ME, WREN._replace(id="p9"), ISKO],
    [ME, WREN._replace(label="Ilka Sund"), WREN._replace(id="p9")],
    [ME, WREN._replace(company="marina"), ISKO], [ME, WREN._replace(company="harbour 2"), ISKO],
    [ME, ISKO], [], None, [ME, WREN, ("p4", "Ilka Sund")], [ME, WREN, Person("", "Ilka Sund", "harbour")],
    [ME, WREN] * MAX_PEOPLE],
    ids=["another_name", "another_id", "the_name_changed_hands", "another_company", "a_company_that_begins_like_it",
         "gone", "nobody", "no_directory", "an_entry_nobody_can_read", "an_entry_with_no_id", "too_many"])
def test_when_the_person_shown_is_not_there_the_yes_finds_nobody(people):
    assert _to(recipient_mark("p1"), "Wren Oduya", people=people) is None
    assert _to(recipient_mark("p1"), "Wren Oduya") == WREN, "the control"


@pytest.mark.parametrize("mark", [None, "", "p1", "Wren Oduya", 7, recipient_mark("p9"), recipient_mark("q1"),
                                  recipient_mark("p0"), recipient_mark("p1").upper() + "0"],
                         ids=["none", "blank", "an_id", "a_name", "number", "nobodys", "of_another_company",
                              "of_the_sender", "odd"])
def test_without_a_mark_of_somebody_here_the_yes_finds_nobody(mark):
    asked = []
    assert _to(mark, "", called=lambda person: asked.append(person) or True) is None
    assert asked == [], "and nobody is asked about"


@pytest.mark.parametrize("called", [lambda p: 1, lambda p: "yes", lambda p: None, lambda p: False, lambda: True, _raises, 7],
                         ids=["one", "text", "none", "false", "odd", "raises", "no_function"])
def test_only_true_says_that_it_is_still_their_name(called):
    assert _to(recipient_mark("p1"), "Wren Oduya", called=called) is None


@pytest.mark.parametrize("sender", [ME._replace(id=" "), ME._replace(company=""), None, ("p0",)],
                         ids=["no_id", "no_company", "none", "odd"])
def test_a_sender_nobody_can_tell_apart_writes_to_nobody(sender):
    nowhere = [p._replace(company="") for p in PEOPLE]
    assert _to(recipient_mark("p1"), "Wren Oduya", sender=sender) is None
    assert _to(recipient_mark("p1"), "Wren Oduya", people=nowhere, sender=sender) is None


def test_somebody_with_two_names_is_asked_about_under_each():
    people = [ME, WREN._replace(label=""), WREN._replace(label="Wrennie"), WREN]
    assert _to(recipient_mark("p1"), "Wren Oduya", people=people) == WREN
    assert _to(recipient_mark("p1"), "Wrennie", people=people).label == "Wrennie"
    assert _to(recipient_mark("p1"), "", people=people).id == "p1", "a blank name is the caller's to judge"


def test_two_people_of_one_mark_are_nobody(monkeypatch):
    monkeypatch.setattr("cogno_anima.tools.held_recipient.recipient_mark", lambda person_id: "0" * 16)
    assert _to("0" * 16, "Wren Oduya", people=[WREN, WREN]) == WREN
    assert _to("0" * 16, "Wren Oduya", people=[WREN, ISKO]) is None


def test_the_rows_as_they_were_written_are_for_comparing_and_the_hold_is_not_changed():
    rows = [*_stamped(_shown(WREN, "oduya"), _shown(ISKO)), _row(tool=PLAIN_TOOL), "somebody else's row"]
    given = copy.deepcopy(rows)
    written = as_written(rows, facts=Facts())
    assert written == [{**rows[0], "arguments": {**rows[0]["arguments"], "to": "oduya"}}, *rows[1:]]
    assert rows == given and as_written(written, facts=Facts()) == written and as_written(None, facts=Facts()) == []
    broken = Facts()
    broken.recipient_name = _raises      # type: ignore[method-assign]
    assert as_written(rows, facts=broken) == rows


@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
async def test_no_prompt_has_the_mark_or_the_name_that_was_written(native):
    from cogno_anima import metakeys as mk
    from cogno_anima.stages.ego import EgoStage
    from tests.unit.test_ego import ScriptedToolCallingBackend, StubDispatcher, _ctx

    async def sent(rows: Any) -> str:
        backend = ScriptedToolCallingBackend([{"content": "done"}], native=native)
        ctx = _ctx()
        ctx.metadata.update({mk.EGO_CONFIRMED: {TEXT_TOOL}, mk.EGO_CONFIRMED_CALLS: rows})
        await EgoStage().process(ctx, backend, StubDispatcher.with_tools(TEXT_TOOL), system_prompt="Keep the harbour.")
        return json.dumps(backend.calls, default=str)

    rows = _stamped(_shown(WREN, "oduya"))
    assert await sent(rows) == await sent([_row()])
    assert "oduya" not in (await sent(rows)).replace("Wren Oduya", "")


# ── the log ──────────────────────────────────────────────────────────────────────────────────

def test_no_line_carries_a_name(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    _align([_call()])
    assert caplog.records == []
    _align([_call(SECRET), _call("Wren")], said=SECRET)
    _align([_call(SECRET)], search_name=_raises)
    facts = Facts()
    facts.third_party = _raises      # type: ignore[method-assign]
    _align([_call(SECRET, tool=SECRET)], facts=facts)
    rows = stamp_recipients([_row(SECRET, SECRET)], [(SECRET, SECRET, SECRET, "wren")], facts=facts)
    _marks(rows, facts)
    as_written(rows, facts=facts)
    _to(recipient_mark(SECRET), SECRET, people=[Person(SECRET, SECRET, "harbour")], called=_raises)
    lines = [r.getMessage() for r in caplog.records]
    assert {line.split("event=")[1].split()[0] for line in lines} == {
        "held_recipient_unresolved", "recipient_rule_failed", "call_facts_unreadable"}
    assert not [line for line in lines if SECRET in line or "Wren" in line or recipient_mark(SECRET) in line]
