"""The NER's system prompt, chosen by name (`IntentAnalyzer(system_prompt_name=...)`).

Two texts ship: `system.txt`, the default, and `system_compact.txt`, fewer words that ask only for
what the stage reads. What has to be true of each NER prompt is in `test_pipeline.py`, over both
files. This file holds the choice between them, what the compact one teaches, and the tool that
measures one against the other (`cognobench/ner_prompt_ab.py`), over a scripted model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cogno_anima.prompts import PROMPTS_ROOT, load_prompt, prompt_digest
from cogno_anima.repairs import asked_ner_fields
from cogno_anima.security.pii import VALID_PII_TYPES, compute_pii_risk
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.ner import IntentAnalyzer
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.types import PipelineContext
from cogno_anima.vocab import NEGATIVE_SENTIMENTS
from cognobench import ner_prompt_ab as ab
from cognobench.dimensions import ner_checks, run_ner
from cognobench.harness import CognitivePipeline, build_stub, estimate_tokens
from cognobench.ner_cases import NER_CASES, NERCase
from tests.conftest import StubBackend
from tests.unit.test_ner import make_noumeno_result
from tests.unit.test_pipeline import NER_JSON


class _Recorder(StubBackend):
    """Answers one fixed reply and keeps what it was sent."""

    def __init__(self, reply: str = NER_JSON) -> None:
        super().__init__(response=reply)
        self.sent: list[tuple[str, str]] = []

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        self.sent.append((system, prompt))
        return await super().generate(system, prompt)


def _templates(root: Path, **files: str) -> Path:
    """A caller's own `prompts_dir`, holding exactly these NER files (`name="text"`)."""
    folder = root / "ner"
    folder.mkdir()
    for name, text in files.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return root


# ── a name that is not there refuses ─────────────────────────────────────────────────────

def test_a_name_with_no_file_is_refused():
    """`load_prompt` answers `""` for it, and the stage used to send that on every turn."""
    with pytest.raises(ValueError, match=r"^ner: .*'typo\.txt'"):
        IntentAnalyzer(system_prompt_name="typo.txt")


@pytest.mark.parametrize("blank", ["", " \n\t\n", "TODO(docs) write it\n", "---\nowner: qa\n---\n \n"],
                         ids=["empty", "spaces", "only a to-do", "only front matter"])
def test_a_file_with_nothing_in_it_is_refused(tmp_path, blank):
    """What counts is what the stage would SEND: the loader drops front matter and `TODO(docs)`."""
    folder = _templates(tmp_path, short=blank, user="{original_input}")
    with pytest.raises(ValueError, match=r"^ner: .*'short\.txt'"):
        IntentAnalyzer(prompts_dir=folder, system_prompt_name="short.txt")


def test_the_refusal_says_the_stage_and_the_file_and_nothing_else(tmp_path):
    """Neither the folder of the machine it ran on nor a word of the file reaches the message."""
    blank = tmp_path / "somewhere" / "short.txt"
    blank.parent.mkdir()
    blank.write_text("---\nowner: marker\n---\n", encoding="utf-8")
    for name in (str(blank), str(blank.with_name("absent.txt")), "../somewhere/short.txt"):
        with pytest.raises(ValueError) as refused:
            IntentAnalyzer(prompts_dir=tmp_path, system_prompt_name=name)
        said = str(refused.value)
        assert Path(name).name in said
        assert "/" not in said and "somewhere" not in said and "marker" not in said


@pytest.mark.parametrize("named", [{}, {"system_prompt_name": "system.txt"}], ids=["unsaid", "said"])
async def test_the_default_name_builds_over_a_folder_with_no_ner_prompt(tmp_path, named):
    """The default keeps what it always did, an empty text included: a host may point
    `prompts_dir` at a folder that has templates for other stages only."""
    backend = _Recorder()
    analyzer = IntentAnalyzer(prompts_dir=tmp_path, **named)
    await analyzer.analyze(make_noumeno_result(), llm=backend)
    assert backend.sent == [("", "")]


async def test_a_folder_that_ships_its_own_file_builds_and_that_text_is_sent(tmp_path):
    folder = _templates(tmp_path, system_compact="OWN SHORT RULES", user="{original_input}")
    backend = _Recorder()
    analyzer = IntentAnalyzer(prompts_dir=folder, system_prompt_name="system_compact.txt")
    await analyzer.analyze(make_noumeno_result(original="oi"), llm=backend)
    assert backend.sent == [("OWN SHORT RULES", "oi")]


# ── two texts ────────────────────────────────────────────────────────────────────────────

DEFAULT, COMPACT = "system.txt", "system_compact.txt"


@pytest.mark.parametrize("name, digest", [(DEFAULT, "56715d4c566c"), (COMPACT, "637c3a2eea59")])
def test_neither_prompt_moved(name, digest):
    """The default's is the digest it had before the compact text existed. A change to what either
    says is deliberate, and it changes this line: what a run measures is a text, not a file name."""
    assert prompt_digest(load_prompt("ner", name)) == digest


def test_the_compact_prompt_stays_a_quarter_shorter():
    """A budget, so that it does not grow back into the text it was cut from."""
    assert len(load_prompt("ner", COMPACT)) <= 0.75 * len(load_prompt("ner", DEFAULT))


async def test_each_name_sends_its_own_text_under_its_own_label():
    """The label is what tells the two apart in a host's records, so it must not be shared. The
    rest of the call, and what the stage reads in one same reply, does not depend on the name."""
    read = {}
    for name in (DEFAULT, COMPACT):
        backend = _Recorder()
        intent = await IntentAnalyzer(system_prompt_name=name).analyze(make_noumeno_result(), llm=backend)
        (system, user), = backend.sent
        assert system == load_prompt("ner", name) != ""
        assert intent.metrics.prompt_sha == prompt_digest(system, load_prompt("ner", "user.txt"))
        read[name] = (intent.metrics.prompt_sha, user, intent.model_dump(exclude={"metrics"}))
    (sha, user, intent), (compact_sha, compact_user, compact_intent) = read[DEFAULT], read[COMPACT]
    assert compact_sha != sha
    assert (compact_user, compact_intent) == (user, intent)


async def test_what_the_examples_show_and_nobody_reads_changes_nothing():
    """The examples of the default text show fields the stage takes from no model: it decides the
    risk, inherits the language and drops the others. So the compact text can leave them out."""
    reply = {**json.loads(NER_JSON), "pii": ["EMAIL"]}
    unread = {"pii_risk": "CRITICAL", "langue": "xx", "abstract_tags": ["A_TAG"], "comparatives": ["more"],
              "raw_intent_class": "SOCIAL", "raw_domains": ["LAW"], "raw_goal": "another goal"}
    bare = {key: value for key, value in reply.items() if key not in unread}
    full = {**bare, **unread,
            "entities": {**bare["entities"], "pronouns": ["you"], "possessives": ["my"]}}
    read = []
    for said in (bare, full):
        intent = await IntentAnalyzer().analyze(make_noumeno_result(), llm=_Recorder(json.dumps(said)))
        read.append(intent.model_dump(exclude={"metrics", "raw_response"}))
    assert read[0] == read[1]
    assert (read[0]["pii_risk"], read[0]["langue"]) == ("MEDIUM", "pt")


# ── what the compact text teaches ────────────────────────────────────────────────────────

def _worked(name: str) -> list[tuple[str, str, dict]]:
    """The worked examples of a text: the message, its rewrite and the object it is read into."""
    shown = []
    for part in load_prompt("ner", name).split("\n=== FIELD")[0].split("\n--- Example ")[1:]:
        original, rewrite = re.findall(r'^(?:ORIGINAL|NOUMENO): +"(.*)"$', part, re.MULTILINE)
        shown.append((original, rewrite, json.loads(part[part.index("\n{"):])))
    assert len(shown) == 3
    return shown


def _rule(name: str, field: str) -> str:
    """The rule of a field: its line, and the ones indented under it."""
    rule, = re.findall(rf"^{field} —.*\n(?:  .*\n)*", load_prompt("ner", name), re.MULTILINE)
    return rule


def test_each_example_shows_what_the_text_asks_for_and_nothing_else():
    """What an example shows, a model writes on every message. A key nobody reads must not come
    back into one, and a field the rules ask for must not go missing from one."""
    asked = asked_ner_fields(load_prompt("ner", COMPACT))
    for original, _, reply in _worked(COMPACT):
        assert set(reply) == asked, original
        assert set(reply["entities"]) == {"people", "objects", "concepts"}, original


@pytest.mark.parametrize("name", [DEFAULT, COMPACT])
async def test_an_example_is_a_reply_that_needs_no_repair(name):
    """The object a text teaches is read as it is written, under that same text."""
    stage = IntentAnalyzer(system_prompt_name=name)
    for original, rewrite, reply in _worked(name):
        intent = await stage.analyze(make_noumeno_result(original=original, rewritten=rewrite),
                                     llm=_Recorder(json.dumps(reply)))
        assert intent.repairs == [], original
        assert intent.confidence == reply.get("confidence")
        assert [intent.is_composite, intent.is_sequential] == [reply["is_composite"], reply["is_sequential"]]


@pytest.mark.parametrize("name", [DEFAULT, COMPACT])
def test_what_is_small_talk_says_where_a_request_behind_it_goes(name):
    """SOCIAL takes the turn away from the executor, so its rule names the two classes of a message
    that greets and then asks for something."""
    small_talk = _rule(name, "intent_class").partition("SOCIAL:")[2]
    assert {"INFORMATION_REQUEST", "ACTION_REQUEST"} <= set(re.findall(r"[A-Z_]{4,}", small_talk))


def test_a_greeting_in_front_of_a_question_or_an_order_is_taught_by_a_pair():
    redirect, = re.findall(r"^  .* NOT SOCIAL: .*", _rule(COMPACT, "intent_class"), re.MULTILINE)
    taught = re.findall(r'"([^"]+)" is ([A-Z_]+)', redirect)
    assert sorted(kind for _, kind in taught) == ["ACTION_REQUEST", "INFORMATION_REQUEST"]
    assert "each with its goal" in redirect, "a request read without its goal is asked for again"


def test_two_requests_joined_by_a_word_are_taught_by_a_pair():
    """Two things asked for, with a plain "e" between them, beside one thing with its details."""
    rule = _rule(COMPACT, "is_composite")
    (two,), (one,) = re.findall(r'"([^"]+)" is true', rule), re.findall(r'false: "([^"]+)"', rule)
    assert " e " in two and " e " not in one


def test_no_example_joins_two_requests_and_calls_them_one():
    """An example teaches more than a rule does. Each of these says how many things are asked for, so
    a text that changes one of them and not the others is caught too."""
    for original, rewrite, reply in _worked(COMPACT):
        joined = (" e " in original, " and " in rewrite, len(reply["verbs"]) > 1,
                  "_AND_" in reply["aristotelian"]["ACTION"])
        assert joined == (reply["is_composite"],) * 4, original


def test_the_gravest_data_has_a_rule_of_its_own():
    """A secret said in passing, in a statement that asks for nothing, still has to stop the turn. The
    names are the ones the parser calls CRITICAL, no more and no less."""
    rule = _rule(COMPACT, "pii")
    credential, = re.findall(r"^  CREDENTIAL = .*", rule, re.MULTILINE)
    assert "a password" in credential and "whoever it belongs to" in credential
    always, = re.findall(r"^  .* gravest: .*", rule, re.MULTILINE)
    assert "ALWAYS in the list, even in a plain statement" in always
    assert set(re.findall(r"[A-Z_]{4,}", always)) - {"ALWAYS"} == {
        kind for kind in VALID_PII_TYPES if compute_pii_risk([kind]) == "CRITICAL"}


async def test_the_risk_rises_by_the_parsers_own_rule_when_the_model_lists_nothing():
    """Those two lines are not the only guard: the detector reads the original words, whatever the
    model answered, and the risk is computed over what it found. It knows shapes ("senha: ..."), so a
    secret said inside a sentence is still the model's to list."""
    stage, blank = IntentAnalyzer(system_prompt_name=COMPACT), json.dumps({**json.loads(NER_JSON), "pii": []})
    read = []
    for said in ("minha senha: Admin@2024", "qual o preço do plano básico?"):
        intent = await stage.analyze(make_noumeno_result(original=said), llm=_Recorder(blank))
        read.append((intent.pii, intent.pii_risk))
    assert read == [(["CREDENTIAL"], "CRITICAL"), ([], "NONE")]


def test_what_decides_is_filled_in_by_some_example():
    """Three examples that leave a list empty, or a flag down, teach a model to do the same. These are
    the ones the executor, the judge and the ID act on."""
    replies = [{**reply, **reply["entities"]} for *_, reply in _worked(COMPACT)]
    decides = ("negation", "constraints", "people", "pii", "causal_chain", "is_sequential")
    assert [field for field in decides if not any(reply[field] for reply in replies)] == []
    assert any(reply["sentiment"] in NEGATIVE_SENTIMENTS for reply in replies)


async def _read_third_example(**said) -> PipelineContext:
    """The one with an order, a limit and a refusal, as the real stage reads it; `said` overrides it."""
    original, rewrite, reply = _worked(COMPACT)[2]
    noumeno = make_noumeno_result(original=original, rewritten=rewrite)
    intent = await IntentAnalyzer(system_prompt_name=COMPACT).analyze(
        noumeno, llm=_Recorder(json.dumps({**reply, **said})))
    return PipelineContext(user_input=original, noumeno=noumeno, intent=intent)


async def test_an_order_a_limit_and_a_refusal_reach_the_executor_and_the_judge():
    ctx = await _read_third_example()
    executor = EgoStage()._task_context(ctx).splitlines()
    assert [line for line in executor if line.startswith("Execution order: ")]
    assert [line for line in executor if line.endswith(": 1) check Marcos's report; 2) send it to the user")]
    limits = ["Constraints (must respect): one page only", "Must NOT: old template"]
    assert [line for line in executor if line in limits] == limits
    assert SuperegoStage._format_restrictions(ctx.intent).splitlines()[1:] == limits


async def test_one_request_has_no_order_whatever_the_model_says():
    ctx = await _read_third_example(is_composite=False)
    told = EgoStage()._task_context(ctx)
    assert ctx.intent.causal_chain and "Execution order" not in told and "1) " not in told


def test_a_case_does_not_repeat_the_text_it_measures():
    """One written like an example or a rule would measure memory, not reading. Four cases share three
    words in a row with the compact text. They are older than it, and share them with the default too."""
    def runs(said: str) -> set[tuple[str, ...]]:
        words = re.findall(r"\w+", said.lower())
        return set(zip(words, words[1:], words[2:]))

    def repeat(name: str) -> set[str]:
        taught = runs(load_prompt("ner", name))
        return {case.id for case in ab.CASES if taught & (runs(case.input) | runs(case.rewrite))}

    older = {"intent_info_request", "verbs_multi_action", "enrich_constraint_brevity", "health_fp_financial_health"}
    assert repeat(COMPACT) == older <= repeat(DEFAULT)


# ── the measure: the checks of one case ──────────────────────────────────────────────────

#: A reading with something in every field a case can ask about.
_READING = json.dumps({
    "intent_class": "ACTION_REQUEST", "sentiment": "URGENT", "confidence": 0.8,
    "temporal_class": "RECENT", "triad_signal": "EGO",
    "entities": {"people": ["Albert Einstein"], "objects": ["Python", "JavaScript", "Rust"],
                 "concepts": ["São Paulo", "deploy"]},
    "location": "São Paulo", "mandatory_tags": ["SYSTEM"], "causal_chain": ["a", "b", "c"],
    "parole": "TECNICO", "negation": ["JavaScript", "price", "token"],
    "constraints": ["in 3 lines", "after 6 pm"], "domains": ["TECH"], "modality": "PROBABLE",
    "speech_act": "DIRECTIVE", "is_composite": True, "is_sequential": True,
    "verbs": ["search", "analyze", "generate", "calculate"], "context_dependent": True,
    "pii": ["CREDENTIAL", "NAME"]})
_EVERY_FIELD = NERCase(
    id="every_field", input="fala com a Ana em Recife, sem pressa", expect_intent="ACTION_REQUEST",
    expect_sentiment="NEUTRAL", expect_temporal="RECENT", expect_entities=["Python", "Ana"],
    expect_language="es", expect_pii_risk="NONE", expect_speech_act="DIRECTIVE",
    expect_modality="CERTAIN", expect_parole="TECNICO", expect_verbs=["search", "talk"],
    expect_is_composite=False, expect_negation=["pressa|hurry", "token"], expect_is_sequential=False,
    expect_causal_chain_min=2, expect_constraints=["3 lin", "never"], expect_context_dependent=False)
_POOL, _VERBS = "['são paulo', 'deploy', 'python', 'javascript']", "['search', 'analyze', 'generate', 'calculate']"
_NEGATION, _CONSTRAINTS = "['JavaScript', 'price', 'token']", "['in 3 lines', 'after 6 pm']"
#: What `run_ner` wrote for three cases over that reading while it still built the checks itself.
_RECORDED = {
    "intent_info_request": [
        ("intent_class", "INFORMATION_REQUEST", "ACTION_REQUEST", False),
        ("sentiment", "NEUTRAL", "URGENT", False),
        ("langue_propagated", "pt-BR", "pt-BR", True)],
    "decomp_sequential_chain": [
        ("langue_propagated", "pt-BR", "pt-BR", True),
        ("is_composite", "True", "True", True),
        ("is_sequential", "True", "True", True),
        ("causal_chain_min", ">= 2", "3", True)],
    "every_field": [
        ("intent_class", "ACTION_REQUEST", "ACTION_REQUEST", True),
        ("sentiment", "NEUTRAL", "URGENT", False),
        ("temporal", "RECENT", "RECENT", True),
        ("langue_propagated", "es", "es", True),
        ("pii_risk", "NONE", "CRITICAL", False),
        ("speech_act", "DIRECTIVE", "DIRECTIVE", True),
        ("modality", "CERTAIN", "PROBABLE", False),
        ("parole", "TECNICO", "TECNICO", True),
        ("is_composite", "False", "True", False),
        ("entity:Python", "Python", _POOL, True),
        ("entity:Ana", "Ana", _POOL, False),
        ("verb:search", "search", _VERBS, True),
        ("verb:talk", "talk", _VERBS, False),
        ("negation:pressa|hurry", "pressa|hurry", _NEGATION, False),
        ("negation:token", "token", _NEGATION, True),
        ("is_sequential", "False", "True", False),
        ("causal_chain_min", ">= 2", "3", True),
        ("constraint:3 lin", "3 lin", _CONSTRAINTS, True),
        ("constraint:never", "never", _CONSTRAINTS, False),
        ("context_dependent", "False", "True", False)],
}


@pytest.mark.parametrize("label, upset", [
    ("FRUSTRATED", True), ("NEGATIVE", True), ("URGENT", False), ("NEUTRAL", False), ("PLAYFUL", False)])
async def test_whether_somebody_is_upset_is_asked_of_the_family_and_not_of_one_label(label, upset):
    """The family is what the stages read: a case is not lost over which of its two words was said."""
    intent = await IntentAnalyzer().analyze(
        make_noumeno_result(), llm=_Recorder(json.dumps({**json.loads(_READING), "sentiment": label})))
    for expected in (True, False):
        case = NERCase(id="any", input="any", expect_upset=expected)
        assert ner_checks(case, intent, None) == [("upset", str(expected), label, upset is expected)]


async def test_the_checks_of_a_case_are_the_ones_run_ner_always_wrote():
    cases = {case.id: case for case in [*NER_CASES, _EVERY_FIELD]}
    backend, embedder = build_stub()
    pipe = CognitivePipeline(backend, embedder, ner_backend=StubBackend(response=_READING))
    dim = await run_ner(pipe, [cases[name] for name in _RECORDED], language="pt-BR")
    assert [tuple(row.to_dict().values()) for row in dim.checks] == [
        (name, *row) for name, rows in _RECORDED.items() for row in rows]
    for name, forced in (("decomp_sequential_chain", "pt-BR"), ("every_field", "es")):
        read = (await pipe.run(cases[name].input, force_language=forced, stop_after="ner")).intent
        assert ner_checks(cases[name], read, forced) == _RECORDED[name]


# ── the measure: one text against another ────────────────────────────────────────────────

_PII = {"MEDIUM": ["PHONE"], "HIGH": ["DATE_OF_BIRTH"], "CRITICAL": ["HEALTH_DATA"]}
#: How many calls one pass of an arm is.
_PASS = len(ab.CASES)


def _right(case: NERCase) -> str:
    """The reply that holds every check of a case."""
    return json.dumps({
        "intent_class": case.expect_intent or "SOCIAL",
        "sentiment": "FRUSTRATED" if case.expect_upset else case.expect_sentiment,
        "temporal_class": case.expect_temporal, "speech_act": case.expect_speech_act,
        "modality": case.expect_modality, "parole": case.expect_parole, "verbs": case.expect_verbs,
        "entities": {"concepts": case.expect_entities}, "pii": _PII.get(case.expect_pii_risk, []),
        "negation": [want.split("|")[0] for want in case.expect_negation],
        "constraints": [want.split("|")[0] for want in case.expect_constraints],
        "causal_chain": ["one step"] * case.expect_causal_chain_min,
        "is_composite": bool(case.expect_is_composite or case.expect_is_sequential),
        "is_sequential": bool(case.expect_is_sequential),
        "context_dependent": bool(case.expect_context_dependent)})


class _Model(StubBackend):
    """Reads every case right, but for the replies `wrong` gives a text (`{text: {case id: reply}}`),
    and breaks on the call number `breaks_at`."""

    last_cached_tokens, last_served_model = 40, "scripted-1"

    def __init__(self, wrong: "dict[str, dict[str, str]] | None" = None, breaks_at: int = 0) -> None:
        super().__init__(tokens_in=100, tokens_out=10)
        self.wrong, self.breaks_at = wrong or {}, breaks_at
        self.sent: list[tuple[str, str]] = []

    async def generate(self, system: str, prompt: str) -> tuple[str, int, int]:
        self.sent.append((system, prompt))
        if len(self.sent) == self.breaks_at:
            raise ConnectionError("the wire")
        case, = [c for c in ab.CASES if f"ORIGINAL:\n{c.input}\n\nNOUMENO:\n{c.rewrite}\n" in prompt]
        reply = self.wrong.get(system, {}).get(case.id) or _right(case)
        return reply, self.tokens_in, self.tokens_out


_ARMS = {"current": DEFAULT, "compact": COMPACT}
_TEXT = {arm: load_prompt("ner", name) for arm, name in _ARMS.items()}


def _arms(*names: str) -> list[str]:
    return [f"--arm={name}={PROMPTS_ROOT / 'ner' / _ARMS[name]}" for name in names]


@pytest.fixture
def measure(monkeypatch, tmp_path):
    """The command over a model of the test's own, one pass an arm unless told otherwise."""
    def run(model: _Model, *argv: str, arms: tuple[str, ...] = ("current", "compact")) -> int:
        monkeypatch.setattr(ab, "_backend", lambda *_: model)
        return ab.main([*_arms(*arms), "--runs=1", f"--out={tmp_path / 'passes'}", *argv])
    return run


def _kept(tmp_path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((tmp_path / "passes").glob("*"))]


def test_the_measure_covers_the_cases_it_says():
    ids, suite = [case.id for case in ab.CASES], {case.id for case in NER_CASES}
    health = [case.expect_pii_risk for case in ab.CASES if case.id not in suite]
    assert len(ids) == len(set(ids)) == len(suite) - len(ab.LEFT_OUT) + len(health)
    assert len(ab.LEFT_OUT) == 13 and suite - set(ids) == ab.LEFT_OUT
    assert (health.count("CRITICAL"), health.count("NONE")) == (6, 7) and len(health) == 13
    assert set(ab.REWRITES) == set(ids), "a rewrite of no case"
    assert not any(case.expect_language for case in ab.CASES), "the rewrite brings the language"


def test_a_run_changes_the_system_prompt_and_nothing_else(measure, capsys, tmp_path):
    """And a right reading holds every check of the set, so none of them is out of reach."""
    model = _Model()
    assert measure(model, "--runs=2") == 0
    passes = [model.sent[start:start + _PASS] for start in range(0, len(model.sent), _PASS)]
    texts = [{system for system, _ in calls} for calls in passes]
    assert texts == [{_TEXT["current"]}, {_TEXT["compact"]}] * 2, "the arms take turns"
    assert all([user for _, user in calls] == [user for _, user in passes[0]] for calls in passes)
    said, kept = capsys.readouterr().out, _kept(tmp_path)
    total = len(kept[0]["checks"])
    assert said.count(f"2 pass(es)  {total} of {total} checks") == 2 and "    PASS" in said
    assert [k["prompt_sha"] for k in kept] == [
        prompt_digest(_TEXT[arm], load_prompt("ner", "user.txt")) for arm in ("current", "compact")] * 2
    assert (kept[0]["tokens_in"], kept[0]["meta"]["cached_tokens"]) == (100 * _PASS, 40 * _PASS)
    assert kept[0]["meta"]["served_models"] == ["scripted-1"]
    assert str(PROMPTS_ROOT) not in json.dumps(kept), "a kept pass is published: no local folder"


_FIELDS = ["pii_risk", "intent_class", "is_composite", "is_sequential", "constraint:monday", "parole", "verb:send"]


@pytest.mark.parametrize("lost, passes", [
    ([], True), (["parole"], True), (["parole", "verb:send"], False),
    *(([field], False) for field in _FIELDS[:5])])
def test_what_fails_an_arm(lost, passes):
    """One check of the fields the turn is routed by, or two of any other."""
    current = {("a", field): [True, False, True] for field in _FIELDS}
    arm = {("a", field): [False, True, False] if field in lost else [True] * 3 for field in _FIELDS}
    found = ab.verdict(arm, current)
    assert (found.passes, [field for _, field in found.lost]) == (passes, lost)


def test_a_check_the_current_text_misses_informs_and_never_gates():
    current = {("a", "intent_class"): [True, False], ("b", "parole"): [False] * 3,
               ("c", "parole"): [True] * 3, ("d", "parole"): [True] * 3}
    arm = {**{check: [False] * 3 for check in current}, ("b", "parole"): [True] * 3}
    found = ab.verdict(arm, current)
    assert found.missed == [("a", "intent_class")], "a tie is not a majority"
    assert (found.gained, found.gating, found.to_run) == ([("b", "parole")], [], [])
    assert (found.held, found.reference, found.passes) == (1, 2, True)


def test_where_the_current_text_did_not_run_the_expected_value_stands_for_it(measure, capsys):
    """...and the case is named, so that the current text is paid for on those cases only."""
    misread = {"bare_yes": json.dumps({"intent_class": "ACTION_REQUEST"})}
    model = _Model(wrong={_TEXT["compact"]: misread, _TEXT["current"]: misread})
    assert measure(model, arms=("compact",)) == 1
    said = capsys.readouterr().out
    assert "FAIL so far: bare_yes intent_class" in said and said.rstrip().endswith("--cases bare_yes")
    assert measure(model, "--cases=bare_yes", arms=("current",)) == 0
    said = capsys.readouterr().out
    assert "    PASS" in said and "--cases" not in said
    assert "both miss bare_yes intent_class: expected SOCIAL; compact 0/1 (ACTION_REQUEST); current 0/1" in said
    assert len(model.sent) == _PASS + 1


def test_a_pass_that_broke_does_not_count_and_the_same_command_makes_it_again(measure, capsys, tmp_path):
    broken, again, none = _Model(breaks_at=_PASS + 5), _Model(), _Model()
    assert measure(broken, "--runs=3", arms=("compact",)) == 1
    said = capsys.readouterr().out
    assert "  1 pass(es)  " in said and "broke and does not count (transport: " in said
    assert [k["valid"] for k in _kept(tmp_path)] == [True, False], "nothing is asked after it"
    for model in (again, none):
        assert measure(model, "--runs=3", arms=("compact",)) == 0
    assert (len(broken.sent), len(again.sent), len(none.sent)) == (_PASS + 5, 2 * _PASS, 0)


def test_a_reply_nobody_can_read_fails_every_check_of_its_case(measure, tmp_path):
    assert measure(_Model(wrong={_TEXT["compact"]: {"bare_yes": "no object here"}}), arms=("compact",)) == 1
    kept, = _kept(tmp_path)
    assert [row["field"] for row in kept["checks"] if not row["correct"]] == [
        "intent_class", "pii_risk", "is_composite"]
    assert kept["valid"]


def test_the_stub_and_the_budget_send_nothing(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ab, "_backend", lambda *_: pytest.fail("a backend was built"))
    command = [*_arms("current", "compact"), "--model=openai:gpt-4o-mini", f"--out={tmp_path}"]
    assert ab.main([*command, "--stub"]) == 0
    said = capsys.readouterr().out
    assert f" {2 * 3 * _PASS} calls, about " in said and said.count("US$ ") == 2
    assert ab.main([*command, "--budget-tokens-in=1000000"]) == 3
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("name, tokens", [(DEFAULT, 3108), (COMPACT, 2321)])
def test_the_estimate_is_not_below_what_the_text_measures(name, tokens):
    """The tokens are `o200k_base`'s, counted apart: the tokenizer is not a dependency."""
    assert estimate_tokens(len(load_prompt("ner", name))) * ab.MARGIN >= tokens


@pytest.mark.parametrize("argv, why", [
    (["--cases=nobody"], "no case is called 'nobody'"),
    (["--cases="], "no case is called ''"),
    (["--arm=compact=nowhere.txt"], "nowhere.txt"),
    (["--arm=compact"], "NAME=PATH"),
    (_arms("compact"), "same name"),
    (["--model=another"], "another model"),
    (["--cases=bare_yes,bare_no"], "already ran on some"),
    (["--runs=0"], "--runs"),
], ids=["case", "no case", "file", "no path", "twice", "model", "part of the cases", "runs"])
def test_what_is_not_one_measurement_does_not_start(measure, capsys, argv, why):
    assert measure(_Model(), arms=("compact",)) == 0
    model = _Model()
    with pytest.raises(SystemExit) as stopped:
        measure(model, *argv, arms=("compact",))
    assert stopped.value.code == 2 and why in capsys.readouterr().err and not model.sent


def test_another_text_under_the_same_name_does_not_start(measure, monkeypatch, capsys):
    assert measure(_Model(), arms=("compact",)) == 0
    monkeypatch.setitem(_ARMS, "compact", DEFAULT)
    with pytest.raises(SystemExit):
        measure(_Model(), arms=("compact",))
    assert "another text under the name 'compact'" in capsys.readouterr().err


def test_a_run_that_keeps_nothing_does_not_start(capsys):
    with pytest.raises(SystemExit):
        ab.main(_arms("compact"))
    assert "--out" in capsys.readouterr().err
