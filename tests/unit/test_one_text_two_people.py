"""`tools.held_recipient`: one text that names two people is held for neither, and the send has the last word.

The executor writes one call for "Wren and Isko". Held for one of them, the other is dropped and nobody is
told. Held for nobody the send would find, the yes is spent and nothing leaves. The people are invented, and
so are the words that join them: a host brings its own.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from types import SimpleNamespace
from typing import Any

import pytest

from cogno_anima.security.visible_text import visible_text
from cogno_anima.tools.held_recipient import (
    JOINED,
    MAX_JOINED,
    NOBODY,
    ONE,
    OTHER_COMPANY,
    SELF,
    SEVERAL,
    TOO_MANY,
    UNREADABLE,
    HeldRecipient,
    JoinedNames,
    Person,
    Recipient,
    align_held_recipients,
    one_call_each,
    resolve_recipient,
    split_unresolved,
)
from tests.unit.test_held_recipient import GROUP_TOOL, PLAIN_TOOL, SECRET, TEXT_TOOL, Facts

HERE = "harbour"
ME = Person("p0", "Tove Lindqvar", HERE)
WREN, ISKO = Person("p1", "Wren Oduya", HERE), Person("p2", "Isko Brandt", HERE)
SUNNA, REED = Person("p3", "Sunna Vale", HERE), Person("p4", "Reed e Filhos", HERE)
QUIST = Person("p5", "Dr. Halvor Quist", HERE)
DECK_11, DECK_12 = Person("p6", "Deckhand Mole 11", HERE), Person("p7", "Deckhand Mole 12", HERE)
PILOT, ROOM = Person("p8", "Osk, coordinator", HERE), Person("p9", "Room 4 / Olga", HERE)
ABROAD = Person("q1", "Maro Tessaly", "marina")
CREW = [ME, WREN, ISKO, SUNNA, REED, QUIST, DECK_11, DECK_12, PILOT, ROOM, ABROAD]


def fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def words(text: str) -> "set[str]":
    return set(re.findall(r"[^\W_]+", fold(text)))


def _option(entry: Any, score: float = 1) -> Any:
    return SimpleNamespace(id=entry[0], score=score)


def by_name(query: str, entries: Any, said: str = "") -> Any:
    """The rule of these tests: an equal name; else every word looked for in one name, or in several; else a
    fuller form of one name of two words or more. The words before a name are no part of it."""
    query = re.sub(r"^(?:(?:o|a|os|as|to|the|para)\s+)+", "", query, flags=re.IGNORECASE)
    wanted = words(query)
    equal = [e for e in entries if fold(e[1]) == fold(query)]
    whole = equal or [e for e in entries if wanted and wanted <= words(e[1])]
    fuller = [e for e in entries if len(words(e[1])) >= 2 and words(e[1]) <= wanted] if not whole else []
    if len(whole) == 1 or len(fuller) == 1:
        return SimpleNamespace(outcome="sure", chosen=_option((whole or fuller)[0], 1 if whole else 0.9),
                               options=())
    return SimpleNamespace(outcome="ask" if whole else "none", chosen=None, options=[_option(e) for e in whole])


def loose(query: str, entries: Any, said: str = "") -> Any:
    """A rule that does not count the short words, as many do: "Ilka e Maren" has every word of Ilka Maren."""
    return by_name(" ".join(w for w in re.findall(r"[^\W_]+", query) if len(w) > 2), entries, said)


def _typed(part: str, said: str) -> bool:
    """Did the person write a word of it, and is it more than a class of people?"""
    return bool({w for w in words(part) if len(w) > 2} & words(said)) and not words(part) & {"pilot", "teacher"}


JOINS = JoinedNames(words=("e", "and", "y"), before=("o", "a", "os", "as", "to", "the", "para"), fold=fold,
                    typed=_typed, first_name=lambda label: fold(label).removeprefix("dr. ").split()[0],
                    bare=lambda name: re.sub(r"\s*\((radio|lamp)(, ?\w+)?\)\s*$", "", name))


def _who(name: Any, *, people: Any = CREW, rule: Any = by_name, said: "str | None" = None, joins: Any = JOINS,
         sender: Person = ME) -> Recipient:
    said = f"tell {name} that the tide is in" if said is None else said
    return resolve_recipient(name, people=people, sender=sender, joins=joins, search_name=rule, said=said)


# ── more than one name ───────────────────────────────────────────────────────────────────────

TWO = ["Wren e Isko", "Wren, Isko", "Wren and Isko", "Wren/Isko", "Wren & Isko", "Wren&Isko", "Wren + Isko",
       "Wren y Isko", "a Wren e o Isko", "WREN E ISKO", "Wren; Isko", "Wren | Isko", "Wren\nIsko",
       "Wren\r\nIsko", "Wren\u2028Isko", "Wren\u3001Isko", "Wren\uff0cIsko", "Wren \uff06 Isko", "Wren\uff0fIsko",
       "Wren\u00a0e\u00a0Isko", "Wre\u200bn \u200be Isko", "Wren Oduya e Isko Brandt", "Wren Oduya e Isko",
       "Wren e Isko Brandt", "Wren Oduya, Isko Brandt", "Wren Oduya/Isko Brandt", "Wren Oduya and Isko",
       "Wren Oduya/Isko (radio)", "Wren Mariela Oduya/Isko", "Wren, and Isko"]
MORE = ["Wren, Isko e Sunna", "Wren, Isko, and Sunna", "Reed e Filhos e Wren", "Wren e Reed e Filhos",
        "Tove e Wren", "Wren, Tove Lindqvar", "Dr. Quist e Wren", "Deckhand Mole e Wren", "Osk, coordinator e Wren",
        "Wren e Zenna", "Wren Oduya e Zenna", "Zenna Hale and Wren", "Wren Oduya and the pilot", "Wren & Zenna",
        "Reed and Sons"]


@pytest.mark.parametrize("rule", [by_name, loose], ids=["whole_words", "short_words_left_out"])
@pytest.mark.parametrize("name", TWO + MORE)
def test_a_text_with_two_names_is_nobodys(name, rule):
    who = _who(name, rule=rule)
    assert who.outcome == JOINED and who.person is None
    held = [SimpleNamespace(tool=TEXT_TOOL, arguments={"to": name, "text": "The tide is in."})]
    assert _align(held, search_name=rule)[0].recipient.outcome == JOINED
    assert held[0].arguments == {"to": name, "text": "The tide is in."}


@pytest.mark.parametrize("name", TWO)
def test_the_two_are_said_when_each_is_one_person(name):
    assert _who(name).options == (WREN, ISKO)


@pytest.mark.parametrize("name, options", [
    ("Wren, Isko e Sunna", (WREN, ISKO, SUNNA)), ("Reed e Filhos e Wren", (REED, WREN)), ("Tove e Wren", (ME, WREN)),
    ("Wren e Zenna", ()), ("Wren, Isko e Zenna", ()), ("Deckhand Mole e Wren", ()), ("Wren e Oduya", ()),
    ("Wren e Wren", ())],
    ids=["three", "a_name_with_a_join", "the_sender", "one_unknown", "two_and_one_unknown", "one_tie",
         "one_person_twice", "twice"])
def test_who_they_are_is_said_whole_or_not_at_all(name, options):
    """A list without one of them would be read as the whole of it."""
    assert _who(name).options == options


#: The directory, and the texts that name two people in it.
ILKA = Person("m1", "Ilka Maren", HERE)
OTHERS = [Person("m2", "Ilka Vale", HERE), Person("m3", "Maren Rossa", HERE)]
JOINED_FORMS = ["Ilka e Maren", "Ilka and Maren", "a Ilka e a Maren", "Ilka & Maren", "Ilka, Maren", "Ilka/Maren"]


@pytest.mark.parametrize("rule", [by_name, loose], ids=["whole_words", "short_words_left_out"])
@pytest.mark.parametrize("others", [[], OTHERS[1:], OTHERS], ids=["nobody_else", "another_maren", "another_of_each"])
@pytest.mark.parametrize("label", ["Ilka Maren", "Ilka Maren e Rossa", "Ilka Maren, coordinator"],
                         ids=["two_first_names", "with_a_join_further_on", "with_a_role"])
def test_two_first_names_are_never_the_one_who_has_both(label, others, rule):
    """She would receive what nobody asked to send her."""
    people = [ME, ILKA._replace(label=label), *others]
    for name in JOINED_FORMS:
        who = _who(name, people=people, rule=rule)
        assert who.outcome == JOINED and who.person is None, name
    assert _who(label, people=people, rule=rule).person == people[1]


def test_her_own_two_names_are_her():
    for people in ([ME, ILKA], [ME, ILKA, *OTHERS]):
        assert _who("Ilka Maren", people=people).person == ILKA


# ── one name ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, person", [
    ("Wren", WREN), ("Reed e Filhos", REED), ("reed e filhos", REED), ("o Reed e Filhos", REED), ("Reed", REED),
    ("Reed & Filhos", REED), ("Reed e Filhos Ltda", REED), ("Filhos, Reed", REED), ("Oduya, Wren", WREN),
    ("Osk, coordinator", PILOT), ("Room 4 / Olga", ROOM), ("Wren Oduya / Room 7", WREN), ("Wren Oduya +55", WREN),
    ("Wren Oduya & 12", WREN), ("Wren Oduya, 12", WREN), ("Wren Oduya, teacher", WREN), ("Wren Mariela Oduya", WREN),
    ("Wren Oduya (radio)", WREN), ("Wren Oduya (radio, pilot)", WREN), ("Dr. Quist", QUIST)])
def test_one_name_is_one_person_whatever_is_written_in_it(name, person):
    assert _who(name).person == person


def test_an_article_before_a_whole_name_does_not_make_two_of_it():
    both = [ME, SUNNA, Person("p20", "Sunna Vale e Rossa", HERE), REED, Person("p21", "Reed Marsh", HERE),
            Person("p22", "Maren Rossa", HERE)]
    for name, person in (("a Sunna Vale e Rossa", both[2]), ("Sunna Vale e Rossa", both[2]),
                         ("para a Sunna Vale e Rossa", both[2]), ("a Sunna Vale", SUNNA), ("o Reed e Filhos", REED)):
        assert _who(name, people=both).person == person, name


def test_a_join_that_two_registered_names_have_is_the_question_about_the_two():
    both = [ME, REED, Person("p21", "Reed e Filhos Norte", HERE)]
    who = _who("Reed e Filhos", people=both, rule=lambda q, e, said="": by_name(q + " ", e))
    assert who.outcome == SEVERAL and len(who.options) == 2


def test_a_number_beside_a_name_with_a_join_is_asked_about():
    """Nobody reads "7" as a person, and nobody can say that the rest is one name."""
    numbered = [ME, REED, Person("p21", "Vane & Costa, 12", HERE)]
    assert _who("7 e Reed e Filhos").outcome == _who("Reed e Filhos, 7").outcome == JOINED
    assert _who("Reed e Filhos,").person == _who("& Reed e Filhos").person == REED, "a sign that joins nothing"
    assert _who("Vane & Costa, 12", people=numbered).person == numbered[2]
    assert _who("Vane & Costa, 7", people=numbered).outcome == JOINED
    assert _who("Oduya, Wren, 7", rule=loose).outcome == _who("Reed e Filhos, 7", rule=loose).outcome == JOINED
    assert _who("Mole, Deckhand, 11", people=[ME, DECK_11]).person == DECK_11, "the number is in his name"
    assert _who("Mole, Deckhand, 11").outcome == JOINED, "and each of the two words is also his neighbour's"

    def by_the_first(query: str, entries: Any, said: str = "") -> Any:
        """A rule that knows a firm by its first name, and by no other word of it."""
        return by_name(query, entries if "vane" in words(query) else [])

    firm = [ME, Person("p21", "Vane & Costa", HERE)]
    assert _who("Vane & Costa Ltda", people=firm, rule=by_the_first).person == firm[1]
    for more in ("Vane & Costa, 7", "Vane & Costa & Zenna"):
        assert _who(more, people=firm, rule=by_the_first).outcome == JOINED, more


def test_a_name_with_a_join_does_not_cover_the_name_after_it():
    """The rule may say that the whole text is the firm. The executor wrote the other name, and the person did not."""
    def the_firm(query: str, entries: Any, said: str = "") -> Any:
        there = [e for e in entries if fold(e[1]) in fold(query)]
        if not there:
            return by_name(query, entries)
        return SimpleNamespace(outcome="sure", chosen=_option(there[0]), options=())

    assert _who("Reed e Filhos Ltda", rule=the_firm).person == REED
    assert _who("Reed e Filhos e Zenna", rule=the_firm, said="avisa Reed e Filhos").outcome == JOINED


@pytest.mark.parametrize("rule", [by_name, loose], ids=["whole_words", "short_words_left_out"])
@pytest.mark.parametrize("name", ["Reed, Filhos", "Reed/Filhos", "Reed; e Filhos", "Filhos e Reed"])
def test_a_join_of_another_kind_is_not_the_one_of_the_record(name, rule):
    """"Reed, Filhos" is a list, "Filhos e Reed" are two, and nobody is registered with either."""
    assert _who(name, rule=rule).outcome == JOINED
    assert _who("Reed & Filhos", rule=loose).person == _who("Reed + Filhos", rule=loose).person == REED


@pytest.mark.parametrize("rule", [by_name, loose], ids=["whole_words", "short_words_left_out"])
def test_a_piece_of_a_name_with_a_join_may_be_two_other_people(rule):
    rossa = Person("p20", "Sunna Vale e Rossa", HERE)
    ilka, maren = Person("p21", "Ilka Vale", HERE), Person("p22", "Maren Rossa", HERE)
    for others in ([], [ilka], [maren]):
        assert _who("Vale e Rossa", people=[ME, rossa, *others], rule=rule).person == rossa
    crowd = [ME, rossa, ilka, maren]
    assert _who("Vale e Rossa", people=crowd, rule=rule).outcome == JOINED
    assert _who("Sunna Vale e Rossa", people=crowd, rule=rule).person == rossa, "her whole name is hers"


def test_a_fuller_form_with_another_name_in_it_is_two():
    costa = [ME, Person("p20", "Vane & Costa", HERE), Person("p21", "Rui Costa Lima", HERE)]
    assert _who("Vane & Costa Ltda", people=costa).person == costa[1]
    assert _who("Vane & Costa Lima", people=costa).outcome == JOINED
    for name in ("Oduya e Wren Ltda", "Oduya, Wren Ltda"):
        assert _who(name).outcome == JOINED, "her two names, and nobody is registered with that join"


def test_a_name_that_is_whole_in_one_part_leaves_the_other_part_out():
    """"Vane & Costa Vane": the firm is all in the second half. Whose the first is, nobody can say."""
    def two_words(query: str, entries: Any, said: str = "") -> Any:
        return by_name(query, entries if len(words(query)) > 1 else [])

    firm = Person("p20", "Vane & Costa", HERE)
    assert _who("Vane & Costa Ltda", people=[ME, firm], rule=two_words).person == firm
    for name in ("Vane & Costa Vane", "Vane & Costa Vane Ltda"):
        assert _who(name, people=[ME, firm], rule=two_words).outcome == JOINED, name
        assert _who(name, people=[ME, firm]).outcome == JOINED, name


@pytest.mark.parametrize("name", ["Zenna", "Zenna e Paol", "Zenna, Paol", "Costa e Marsh", "&", "55, 12"])
def test_names_nobody_has_are_nobodys(name):
    assert _who(name).outcome == NOBODY


def test_a_fuller_form_with_a_second_registered_name_in_it_is_asked_about():
    """The rule takes the first of the names in the text. "Maren Rossa" is in it as well, across the join."""
    def the_first(query: str, entries: Any, said: str = "") -> Any:
        inside = [e for e in entries if len(words(e[1])) > 1 and words(e[1]) <= words(query)]
        got = by_name(query, entries)
        return got if got.outcome != "none" or not inside else SimpleNamespace(
            outcome="sure", chosen=_option(inside[0], 0.9), options=())

    both, firm = Person("p20", "Ilka Maren e Rossa", HERE), Person("p20", "Vane & Costa", HERE)
    for more, outcome in ((Person("p21", "Maren Rossa", HERE), JOINED), (Person("p21", "Rossa", HERE), ONE),
                          (Person("p21", "Ilka, Maren Rossa", HERE), JOINED), (Person("p21", "Maren Falk", HERE), ONE),
                          (Person("p21", "Ilka e Maren e Rossa", HERE), JOINED),
                          (both._replace(id="p21"), SEVERAL)):
        assert _who("Ilka Maren e Rossa Ltda", people=[ME, both, more], rule=the_first).outcome == outcome, more
    assert _who("Ilka Maren e Rossa Ltda", people=[ME, both], rule=the_first).person == both
    for label, outcome in (("Vane Costa", JOINED), ("Vane Falk", ONE)):
        people = [ME, firm, Person("p21", label, HERE)]
        assert _who("Vane & Costa Ltda", people=people, rule=the_first).outcome == outcome, label


@pytest.mark.parametrize("told", [False, True], ids=["with_nothing_typed", "as_all_they_typed"])
def test_each_name_is_asked_about_in_two_ways_and_the_stricter_answer_stands(told):
    """A rule may know "Brandt" only when nothing was typed, or only when the person typed it."""
    def one_way(query: str, entries: Any, said: str = "") -> Any:
        return by_name("Zenna", entries) if query == "Brandt" and bool(said) is not told else by_name(query, entries)

    assert _who("Wren/Brandt", rule=one_way).outcome == JOINED
    assert _who("Wren/Brandt", rule=one_way).options == (WREN, ISKO)
    split = _who("Wren e Brandt", rule=one_way)
    assert (split.outcome, split.one_call_each) == (JOINED, False), "it is his surname, and nobody said Isko"


# ── a list, a role and a room ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, said, outcome", [
    ("Wren Oduya, Zenna Hale", None, JOINED), ("Zenna Hale; Wren Oduya", None, JOINED),
    ("Wren Oduya, Joseph Hale", "tell Wren Oduya and Jos\u00e9 Hale", JOINED),
    ("Wren Oduya, Navigation", "tell everybody of the timetable", ONE), ("Wren Oduya, Navigation", " ", JOINED),
    ("Wren Oduya / Navigation", None, ONE), ("Wren Oduya, the pilot", None, ONE)],
    ids=["typed", "typed_first", "half_typed", "not_typed", "nothing_typed", "after_a_slash", "a_class"])
def test_somebody_after_a_comma_is_not_dropped(name, said, outcome):
    """What the person did not write may be a subject or a room. What they did write is somebody."""
    assert _who(name, said=said).outcome == outcome


def test_only_false_says_that_a_name_was_not_typed():
    for answer, outcome in ((False, ONE), (None, JOINED), (0, JOINED), (True, JOINED)):
        joins = JoinedNames(("e",), (), fold, lambda part, said, answer=answer: answer)
        assert _who("Wren Oduya, Zenna", joins=joins).outcome == outcome, answer


def test_a_surname_first_is_one_person_only_when_the_parts_are_nobody_else():
    assert _who("Oduya, Wren").person == WREN
    for extra in (Person("p30", "Wren Falk", HERE), Person("p31", "Marit Oduya", HERE)):
        assert _who("Oduya, Wren", people=[*CREW, extra]).outcome == JOINED


@pytest.mark.parametrize("score", [0.9, 1], ids=["near", "as_if_whole"])
def test_a_surname_first_has_no_word_that_is_not_in_the_name(score):
    """The rule finds her, whole and in each part. Whose "Falk" is, it does not say."""
    def near(query: str, entries: Any, said: str = "") -> Any:
        there = [e for e in entries if words(e[1]) & words(query)]
        if not there:
            return by_name(query, [])
        return SimpleNamespace(outcome="sure", chosen=_option(there[0], score), options=())

    assert _who("Wren Falk", rule=near).person == WREN
    assert _who("Oduya, Wren Falk", rule=near).outcome == JOINED
    assert _who("Oduya, Wren", rule=near).outcome == (ONE if score == 1 else JOINED), "for the rule, and for us"


def test_a_surname_nobody_is_known_by_is_still_hers():
    def no_surname(query: str, entries: Any, said: str = "") -> Any:
        return by_name(query, entries if fold(query) != "oduya" else [])

    assert _who("Oduya, Wren", rule=no_surname).person == WREN


def test_a_surname_first_that_two_people_share_is_the_question_about_the_two():
    who = _who("Oduya, Wren", people=[ME, WREN, WREN._replace(id="p30")])
    assert who.outcome == SEVERAL and len(who.options) == 2


def test_a_list_of_two_registered_names_is_two_whatever_the_rule_offers():
    """The rule offers both as if each had every word. Each of the two names is one of them, and no more."""
    here, there = Person("p20", "Ilka Rossa 7", HERE), Person("p21", "Rossa Ilka 7", HERE)
    who = _who("Ilka Rossa 7; Rossa Ilka 7", people=[ME, there, here])
    assert (who.outcome, who.options) == (JOINED, (here, there))
    first, second = Person("p20", "Dr. Vale Ilka", HERE), Person("p21", "Dr. Ilka Rossa", HERE)

    def both(query: str, entries: Any, said: str = "") -> Any:
        got = by_name(query, entries, said)
        if got.outcome != "none":
            return got
        return SimpleNamespace(outcome="ask", chosen=None, options=[_option(e) for e in entries])

    who = _who("Dr. Vale Ilka, Dr. Ilka Rossa", people=[first, second], rule=both, sender=ME._replace(label=" "))
    assert (who.outcome, who.options) == (JOINED, (first, second))


def test_a_registered_name_is_read_as_it_is_shown():
    split = WREN._replace(label="Wren Odu\u200bya")

    def shown(query: str, entries: Any, said: str = "") -> Any:
        return by_name(query, [(who, visible_text(label)) for who, label in entries])

    assert _who("Oduya, Wren", people=[ME, split, ISKO], rule=shown).person == split


@pytest.mark.parametrize("text", ["Wren; Isko Brandt", "Wren | Isko Brandt", "Wren, Isko Brandt", "Wren/Isko Brandt",
                                  "Wren\nIsko Brandt", "Wren & Isko Brandt"])
@pytest.mark.parametrize("hidden", ["\u200b", "\u200e", "\u2060"], ids=ascii)
def test_somebody_registered_with_a_character_no_screen_shows_is_one_of_the_two(text, hidden):
    """The names of the text are read as they are seen. With the directory read otherwise she would be nobody, and
    the message would be held for the one beside her."""
    wren = WREN._replace(label=f"Wr{hidden}en Oduya")
    for people, sender in (([ME, wren, ISKO], ME), ([wren, ISKO], wren), ([ISKO], wren)):       # she may be the sender
        who = _who(text, people=people, sender=sender, said="tell them that the tide is in")
        assert who.outcome == JOINED and {person.id for person in who.options} == {WREN.id, ISKO.id}
    assert _who("Isko Brandt", people=[ME, wren, ISKO], said="").person == ISKO


def test_somebody_whose_name_shows_nothing_is_never_a_blank_name_to_the_rule():
    """A rule that looks for a registered name inside the text would find a blank one in every text."""
    def inside(query: str, entries: Any, said: str = "") -> Any:
        hits = [e for e in entries if fold(e[1]) in fold(query)]
        return SimpleNamespace(outcome="sure" if len(hits) == 1 else "ask" if hits else "none",
                               chosen=_option(hits[0]) if len(hits) == 1 else None, options=[_option(e) for e in hits])

    people = [ME, WREN, ISKO, Person("p30", "\u200b\u2060", HERE)]
    assert _who("Wren Oduya; Isko Brandt", people=people, rule=inside).options == (WREN, ISKO)


@pytest.mark.parametrize("people, options", [
    ([Person("k1", "Marit Holm", HERE), Person("k2", "Jonas Varde", HERE)], 2),
    ([Person("k3", "Marit Varde", HERE)], 0)],
    ids=["two_people", "one_who_lacks_the_middle"])
def test_a_surname_with_a_joining_word_that_the_record_lacks_is_asked_about(people, options):
    """Probably one person. Held for the half that is registered, or split into two calls, the message reaches
    somebody nobody named."""
    who = _who("Marit Holm e Varde", people=[ME, *people])
    assert who.outcome == JOINED and len(who.options) == options and not (options and who.one_call_each)


def test_the_executors_words_for_two_people_are_not_the_one_that_was_typed():
    """It translated both names. The rule finds one of them in what the person wrote, and the other is lost."""
    def typed_in_full(query: str, entries: Any, said: str = "") -> Any:
        found = by_name(query, entries)
        there = [e for e in entries if said and fold(e[1]) in fold(said)]
        if found.outcome == "none" and len(there) == 1:
            return SimpleNamespace(outcome="sure", chosen=_option(there[0], 0.9), options=())
        return found

    said = "avisa o Marujo do Molhe e o Deckhand Mole 11 que a mar\u00e9 subiu"
    assert _who("Pier Sailor", rule=typed_in_full, said=said).person == DECK_11
    # Nor is the executor told to split them: the call for each would find that same person.
    assert _who("Pier Sailor and Quay Sailor 11", rule=typed_in_full, said=said) == Recipient(JOINED)
    # ... while a registered name that has a join may still be found that way.
    assert _who("Cane and Sons", rule=typed_in_full, said="avisa Reed e Filhos").person == REED
    # Beside it, what the person wrote is somebody, and what only the executor wrote may be a subject.
    for name, said, outcome in (
            ("Zenna, Pier Sailor", "avisa a Zenna e o Deckhand Mole 11", JOINED),
            ("Pier Sailor; Zenna Hale", "avisa o Deckhand Mole 11 e a Zenna", JOINED),
            ("Pier Sailor, Navigation", "avisa o Deckhand Mole 11", ONE),
            ("Pier Sailor,", "avisa o Deckhand Mole 11 do pier", ONE),
            ("Pier Sailor 11, Mole", "avisa o Deckhand Mole 11", ONE),
            ("Cane and Sons and Zenna", "avisa Reed e Filhos e a Zenna", JOINED),
            ("Cane and Sons and Zenna", "avisa Reed e Filhos", ONE)):
        assert _who(name, rule=typed_in_full, said=said).outcome == outcome, (name, said)


def test_a_rule_that_wants_the_name_typed_still_knows_each_of_them():
    """Told nothing, it would know neither, and the text would be the one person its whole is."""
    def typed_only(query: str, entries: Any, said: str = "") -> Any:
        return by_name(query, entries if words(query) & words(said) else [])

    assert _who("Wren", rule=typed_only, said="").outcome == NOBODY
    assert _who("Wren e Isko", rule=typed_only).options == (WREN, ISKO)
    assert _who("Zenna Hale, Wren Oduya 7", rule=typed_only).outcome == JOINED
    assert _who("Wren Oduya and the pilot", rule=typed_only, said="avisa a Wren e o piloto").outcome == JOINED


def test_the_rule_never_reads_one_of_two_names_in_the_whole_of_what_was_typed():
    asked = []

    def rule(query: str, entries: Any, said: str = "") -> Any:
        asked.append((query, said, len(entries)))
        return by_name(query, entries)

    _who("a Wren e o Isko", rule=rule, said=SECRET)
    everybody = len(CREW) - 1
    each = [("Wren", ""), ("Isko", ""), ("Wren", "Wren"), ("Isko", "Isko")]
    assert asked[1:] == [("Wren e o Isko", "Wren e o Isko", everybody), *((*one, everybody) for one in each),
                         *((*one, everybody - 1) for one in each)], "the second time without the sender"
    asked.clear()
    _who("Wren", rule=rule, said=SECRET)
    assert asked == [("Wren", SECRET, n) for n in (1, everybody - 1, everybody)], "one name is asked about whole"


def test_without_a_rule_the_equal_names_count():
    assert _who("Wren Oduya e Isko Brandt", rule=None).options == (WREN, ISKO)
    assert _who("Reed e Filhos", rule=None).person == REED
    assert _who("Wren e Isko", rule=None).outcome == NOBODY


def test_past_the_maximum_nobody_is_looked_for():
    asked = []

    def rule(query: str, entries: Any, said: str = "") -> Any:
        asked.append(query)
        return by_name(query, entries)

    crowd = [f"n{chr(97 + i)}" for i in range(MAX_JOINED + 1)]
    assert MAX_JOINED == 20
    assert _who(",".join(crowd[:-1]), rule=rule).outcome == NOBODY and len(asked) > MAX_JOINED
    asked.clear()
    assert _who(",".join(crowd), rule=rule) == Recipient(JOINED) and len(asked) == 1


def test_somebody_of_another_company_is_not_said_to_be_one_of_the_two():
    who = _who("Wren e Maro")
    assert who.outcome == JOINED and who.options == ()
    assert _who("Maro Tessaly", rule=by_name).outcome == OTHER_COMPANY


# ── may the executor split it ────────────────────────────────────────────────────────────────

HOLM, VARDE = Person("k1", "Marit Holm", HERE), Person("k2", "Jonas Varde", HERE)
SPLIT = {"Wren e Isko": True, "a Wren e o Isko": True, "Wren Oduya, Isko Brandt e Sunna": True, "Wren e Zenna": True,
         "Wren, Isko": True, "Wren/Isko": True,
         "Deckhand Mole e Wren": True, "Marit Holm e Jonas": True, "Reed e Filhos e Wren": False,
         "Marit Holm e Varde": False, "Marit Holm e Varde e Zenna": False, "Dr. Quist e Wren": False,
         "Wren e Brandt": False, "Wren e Wren": False, "Wren Oduya, Zenna Hale": False}


@pytest.mark.parametrize("name", SPLIT)
def test_the_executor_splits_only_a_text_that_calls_each_by_the_first_name(name):
    """Told to call for "Varde", it would reach a Jonas Varde whom nobody named."""
    who = _who(name, people=[*CREW, HOLM, VARDE])
    assert (who.outcome, who.one_call_each) == (JOINED, SPLIT[name])


def test_without_first_names_the_executor_never_splits():
    joins = JoinedNames(JOINS.words, JOINS.before, fold, _typed)
    assert _who("Wren e Isko", joins=joins) == Recipient(JOINED, options=(WREN, ISKO))


@pytest.mark.parametrize("first", ["", " ", "."], ids=["empty", "blank", "no_word"])
def test_a_person_with_no_first_name_is_not_called_by_it(first):
    joins = JoinedNames(("e",), (), fold, _typed, first_name=lambda label: first)
    assert not _who("Wren e Isko", joins=joins).one_call_each


def test_a_sender_with_no_name_is_not_among_the_people():
    seen: "list[str]" = []

    def rule(query: str, entries: Any, said: str = "") -> Any:
        seen.extend(label for _id, label in entries)
        return by_name(query, entries)

    assert _who("Wren e Isko", rule=rule, sender=ME._replace(label=" ")).options == (WREN, ISKO)
    assert seen and all(label.strip() for label in seen)


def test_the_sender_is_nobody_for_the_calls_that_would_be_made():
    """Alone, "Vale" is the sender's own name, and the call for it would reach Sunna by her surname."""
    vale = Person("p0", "Vale", HERE)
    assert _who("Vale e Zenna", people=[SUNNA], sender=vale) == Recipient(JOINED)
    assert _who("Vale e Zenna", people=[ISKO], sender=vale).one_call_each, "that call finds nobody"
    assert _who("Tove e Tove Lindqvar") == Recipient(JOINED), "the sender twice"


def test_a_first_name_of_two_words_is_both_of_them():
    joins = JoinedNames(("e",), (), fold, _typed, first_name=lambda label: label)
    assert _who("Wren Oduya e Isko Brandt", joins=joins).one_call_each
    assert not _who("Wren Oduya e Isko", joins=joins).one_call_each


def _align(held: Any, **over: Any) -> Any:
    given: "dict[str, Any]" = {"facts": Facts(), "people": CREW, "sender": ME, "joins": JOINS,
                               "sends_to": lambda name: _who(name, said=""), "search_name": by_name,
                               "said": "tell Wren and Isko that the tide is in", **over}
    return align_held_recipients(held, **given)


def _call(name: Any, tool: str = TEXT_TOOL) -> Any:
    return SimpleNamespace(tool=tool, arguments={"to": name, "text": "The tide is in."})


@pytest.mark.parametrize("names, split", [
    (["Wren e Isko"], True), (["Wren e Isko", "Isko e Sunna"], True), (["Wren e Isko", "Zenna"], True),
    (["Wren e Isko", "Maro Tessaly"], True), (["Wren e Isko", "Dr. Quist e Wren"], False),
    (["Dr. Quist e Wren", "Wren e Isko"], False), (["Wren e Isko", "Deckhand Mole"], False),
    (["Wren e Isko", "Sunna"], False), (["Wren e Isko", "Tove"], False), (["Wren e Isko", None], False),
    (["Zenna"], False), (["Sunna"], False), ([], False)],
    ids=["one", "two", "beside_nobody", "beside_elsewhere", "one_that_cannot", "that_one_first", "beside_a_tie",
         "beside_one_that_resolved", "beside_the_sender", "beside_no_name", "nobody", "resolved", "nothing"])
def test_the_batch_is_split_by_the_executor_or_asked_about(names, split):
    held = [_call(name) for name in names]
    assert one_call_each(held, _align(held)) is split


def test_beside_another_call_the_question_goes_apart():
    held = [_call("Sunna"), _call("Wren e Isko"), _call(None, PLAIN_TOOL)]
    records = _align(held)
    parted = split_unresolved(held, records)
    assert parted is not None and parted.kept == [held[0], held[2]]
    assert [(c, r.recipient.outcome) for c, r in parted.apart] == [(held[1], JOINED)]
    assert not one_call_each(held, records) and not one_call_each(held[1:], _align(held[1:]))
    assert not one_call_each(held[1:2], records), "the records of another batch say nothing"


# ── the send has the last word ───────────────────────────────────────────────────────────────

def test_the_send_is_asked_about_the_name_the_call_will_carry():
    asked: "list[str]" = []

    def sends_to(name: str) -> Recipient:
        asked.append(name)
        return _who(name)

    held = [_call("oduya"), _call("Wren e Isko"), _call("Zenna"), _call("Tove"), _call(None), _call("Deckhand Mole"),
            _call(None, GROUP_TOOL)]
    assert [r.recipient.outcome for r in _align(held, sends_to=sends_to)] == [
        ONE, JOINED, NOBODY, SELF, UNREADABLE, SEVERAL]
    assert asked == ["Wren Oduya"] and held[0].arguments["to"] == "Wren Oduya"
    asked.clear()
    held = [_call("oduya")]
    assert _align(held, sends_to=sends_to, write_label=False)[0].recipient.person == WREN
    assert asked == ["oduya"] and held[0].arguments["to"] == "oduya"


@pytest.mark.parametrize("sent", [
    Recipient(SEVERAL, options=(WREN, ISKO)), Recipient(TOO_MANY), Recipient(NOBODY, near=(WREN,)), Recipient(SELF),
    Recipient(OTHER_COMPANY), Recipient(JOINED), Recipient(UNREADABLE, reason="no_directory")],
    ids=lambda sent: sent.outcome)
def test_nothing_is_held_for_a_name_the_send_refuses(sent):
    held = [_call("oduya")]
    records = _align(held, sends_to=lambda name: sent)
    assert records == [HeldRecipient(0, TEXT_TOOL, sent, "oduya")]
    assert held[0].arguments["to"] == "oduya", "the name stays as the executor wrote it"


def test_a_send_that_picks_the_sender_or_somebody_else_holds_nothing():
    disagrees = Recipient(UNREADABLE, reason="send_disagrees")
    for picked, answer in ((ME, Recipient(SELF)), (ISKO, disagrees), (WREN._replace(id="p77"), disagrees)):
        held = [_call("oduya")]
        assert _align(held, sends_to=lambda name, picked=picked: Recipient(ONE, person=picked)
                      )[0].recipient == answer
        assert held[0].arguments["to"] == "oduya"


def _raises(*_: Any, **__: Any) -> Any:
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("sends_to", [
    _raises, lambda name: None, lambda name: WREN, lambda name: True, lambda name: Recipient(ONE),
    lambda name: Recipient("whoever", WREN), lambda name: SimpleNamespace(outcome=ONE, person=WREN)],
    ids=["raises", "none", "person", "true", "nobody_in_it", "other_word", "alike"])
def test_a_send_that_gives_no_answer_holds_nothing(sends_to, caplog):
    held = [_call("oduya")]
    record = _align(held, sends_to=sends_to)[0]
    assert record.recipient == Recipient(UNREADABLE, reason="send_failed") and held[0].arguments["to"] == "oduya"
    assert "event=recipient_send_unread" in caplog.text and SECRET not in caplog.text


def test_the_send_and_the_joins_have_no_default():
    given = {"facts": Facts(), "people": CREW, "sender": ME, "joins": JOINS, "sends_to": _who}
    for missing in ("joins", "sends_to"):
        with pytest.raises(TypeError):
            align_held_recipients([], **{k: v for k, v in given.items() if k != missing})
    with pytest.raises(TypeError):
        _align([], sends_to=None)
    for joins in (None, ("e",), {"words": ("e",)}):
        with pytest.raises(TypeError):
            _who("Wren", joins=joins)


# ── the caller's half, and the log ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("over", [
    {"words": "e"}, {"before": "o"}, {"words": ("e", " ")}, {"words": ("e", 7)}, {"words": None}, {"fold": None},
    {"typed": True}, {"first_name": "Wren"}, {"bare": ""}],
    ids=["bare_word", "bare_article", "blank", "number", "none", "fold", "typed", "first_name", "bare"])
def test_joins_nobody_can_use_are_not_built(over):
    given: "dict[str, Any]" = {"words": ("e",), "before": ("o",), "fold": fold, "typed": _typed, **over}
    with pytest.raises(TypeError):
        JoinedNames(**given)


def test_with_no_words_the_signs_still_join():
    signs = JoinedNames((), (), fold, _typed)
    assert _who("Wren & Isko", joins=signs).outcome == _who("Wren, Isko", joins=signs).outcome == JOINED
    assert _who("Wren e Isko", joins=signs).outcome == NOBODY
    odd = JoinedNames(("w.",), ("(the)",), fold, _typed)
    assert _who("(the) Wren w. Isko", joins=odd).options == (WREN, ISKO), "a word is a word, never a pattern"


@pytest.mark.parametrize("over", [{"fold": _raises}, {"fold": lambda text: ""}, {"fold": lambda text: None},
                                  {"typed": _raises}, {"first_name": _raises}, {"bare": _raises},
                                  {"bare": lambda name: None}],
                         ids=["fold", "fold_empty", "fold_none", "typed", "first_name", "bare", "bare_none"])
def test_a_text_that_cannot_be_read_for_a_join_is_nobodys(over, caplog):
    given: "dict[str, Any]" = {"words": ("e",), "before": ("o",), "fold": fold, "typed": _typed,
                               "first_name": lambda label: label, **over}
    name = "Wren Oduya, Zenna" if "typed" in over else "Wren e Isko"
    assert _who(name, joins=JoinedNames(**given)) == Recipient(UNREADABLE, reason="rule_failed")
    assert "event=recipient_join_failed" in caplog.text and SECRET not in caplog.text


def test_no_line_carries_a_name(caplog):
    caplog.set_level(logging.DEBUG, logger="cogno_anima")
    _align([_call(f"{SECRET} e Wren"), _call("Wren e Isko")], said=SECRET)
    _align([_call("oduya")], sends_to=lambda name: Recipient(ONE, person=ISKO))
    _align([_call("oduya")], sends_to=_raises)
    lines = [r.getMessage() for r in caplog.records]
    assert {line.split("event=")[1].split()[0] for line in lines} == {
        "held_recipient_unresolved", "recipient_send_disagrees", "recipient_send_unread"}
    assert not [line for line in lines if SECRET in line or "Wren" in line or "Isko" in line]
    assert "Wren" not in repr(_who("Wren e Isko")) and "Wren" not in repr(_align([_call("Wren e Isko")]))
