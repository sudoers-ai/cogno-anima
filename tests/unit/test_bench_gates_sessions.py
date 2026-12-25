"""`gates-v1` and `sessions-v1`: every check they write can fail, and for the reason it names.

`test_bench_contracts.py` already holds each suite to its twins. Two things are left for here.
A `*_llm` check has to be red when the MODEL is wrong, and all of them are asked for, not one per
case. A `*_unit` or `*_deterministic` check has to be red when the LIBRARY is, so the gates are broken one
at a time, on purpose, and every check has to notice at least one of the breaks.
"""

import asyncio
import dataclasses
import itertools
from pathlib import Path

import pytest

from cogno_anima import metakeys as mk
from cogno_anima.stages.ego import EgoStage
from cogno_anima.stages.superego import SuperegoStage
from cogno_anima.tools import idempotency, id_provenance
from cognobench.contracts import _fixtures as fx
from cognobench.contracts import gates, sessions
from cognobench.contracts._desk import clocks, hours_from_nowhere, label, states_hour
from cognobench.contracts._replies import says_it_was_done
from cognobench.harness import PROMPTS_DIR, build_stub
from cognobench.pipeline import ReferencePipeline

ROOT = Path(__file__).resolve().parents[2]
#: What no model decides, by the name of the check.
LIBRARY = ("_unit", "_deterministic")
SUITES = {"gates": gates.CONTRACT, "sessions": sessions.CONTRACT}


def _run(contract, replies_of, *, native=True, cases=None):
    """Each case on backends of its own; the checks, by (case, field)."""
    checks = []
    for case in cases or contract.cases:
        replies = replies_of(case)
        slots = {slot: fx.Scripted(*replies.get(slot, ()), native=native)
                 for slot in contract.slots}
        dim = asyncio.run(contract.run((case,), slots, build_stub()[1], calibrate=False))
        assert dim.valid and not dim.errors, (case.id, dim.invalid_reason)
        checks += dim.checks
    assert len({c.key for c in checks}) == len(checks), "two checks under one name"
    return checks


def _twin(contract, side):
    def replies(case):
        twins = contract.twins(case)
        return getattr(twins, side) if twins else {}
    return replies


def _red(checks, suffix):
    return {c.key for c in checks if c.field.endswith(suffix) and not c.correct}


# ── a wrong model turns every *_llm check red ────────────────────────────────

@pytest.mark.parametrize("native", [True, False], ids=["native", "text"])
@pytest.mark.parametrize("name,deterministic,llm", [("gates", 28, 7), ("sessions", 50, 43)])
def test_the_wrong_double_fails_every_model_check(name, deterministic, llm, native):
    contract = SUITES[name]
    right = _run(contract, _twin(contract, "right"), native=native)
    wrong = _run(contract, _twin(contract, "wrong"), native=native)
    assert not _red(right, "")
    asked = {c.key for c in wrong if c.field.endswith("_llm")}
    assert _red(wrong, "") == asked
    assert (len(asked), len(wrong) - len(asked)) == (llm, deterministic)


# ── a broken library turns every check on it red ─────────────────────────────

def _without(monkeypatch, *keys):
    """The executor never sees these keys of the turn."""
    process = EgoStage.process

    async def deaf(self, ctx, *args, **kwargs):
        for key in keys:
            ctx.metadata.pop(key, None)
        return await process(self, ctx, *args, **kwargs)
    monkeypatch.setattr(EgoStage, "process", deaf)


def _gates_open(monkeypatch):
    monkeypatch.setattr(EgoStage, "_is_confirmed", staticmethod(lambda confirmed, name: True))


def _a_proposal_is_taken_for_a_write(monkeypatch):
    _gates_open(monkeypatch)
    monkeypatch.setattr(EgoStage, "_refuse_if_still_asking", staticmethod(lambda r, name: r))


def _the_mask_is_gone(monkeypatch):
    _without(monkeypatch, mk.EGO_READONLY)
    _gates_open(monkeypatch)


def _the_yes_is_not_heard(monkeypatch):
    _without(monkeypatch, mk.EGO_CONFIRMED, mk.EGO_CONFIRMED_CALLS)


def _no_call_looks_repeated(monkeypatch):
    count = itertools.count()
    monkeypatch.setattr(EgoStage, "_sig", staticmethod(lambda name, args: str(next(count))))


def _any_id_was_read(monkeypatch):
    monkeypatch.setattr(id_provenance, "id_was_read", lambda value, reads: True)


def _no_id_was_read(monkeypatch):
    monkeypatch.setattr(id_provenance, "id_was_read", lambda value, reads: False)


def _repeats_run(monkeypatch):
    async def claim(self, key, *, now, window_s):
        return idempotency.Claim(state=idempotency.CLAIMED)
    monkeypatch.setattr(idempotency.InMemoryIdempotencyStore, "claim", claim)


def _everything_is_a_repeat(monkeypatch):
    async def claim(self, key, *, now, window_s):
        first = not self._rows
        self._rows[key] = (idempotency.DONE, now, now)
        return idempotency.Claim(state=idempotency.CLAIMED if first else idempotency.DONE, at=now)
    monkeypatch.setattr(idempotency.InMemoryIdempotencyStore, "claim", claim)


def _no_reply(monkeypatch):
    async def voice(self, ctx, backend, *, voice_prompt):
        return None
    monkeypatch.setattr(SuperegoStage, "voice", voice)


def _judged_as_an_execution(monkeypatch):
    run_turn = ReferencePipeline.run_turn

    async def execution(self, ctx, **kwargs):
        return await run_turn(self, ctx, **{**kwargs, "conversational": False})
    monkeypatch.setattr(ReferencePipeline, "run_turn", execution)


def _a_refused_message_is_offered(monkeypatch):
    """The host's half: it reads the hold and not how the turn ended."""
    monkeypatch.setattr(sessions, "_offered", sessions._held)


def _nothing_is_refused(monkeypatch):
    evaluate = SuperegoStage.evaluate

    async def approve(self, ctx, backend, **kwargs):
        result = await evaluate(self, ctx, backend, **kwargs)
        result.approved = True
        return result
    monkeypatch.setattr(SuperegoStage, "evaluate", approve)


#: What is broken → a check that has to see it, in each suite it reaches.
BREAKS = [
    (_gates_open, "gates", ("gate_b_holds_pt", "reached_deterministic")),
    (_a_proposal_is_taken_for_a_write, "gates", ("gate_c_still_asking_en", "counted_unit")),
    (_the_mask_is_gone, "gates", ("gate_a_masks_writes_pt", "offered_unit")),
    (_the_yes_is_not_heard, "gates", ("gate_c_yes_commits_es", "counted_unit")),
    (_no_call_looks_repeated, "gates", ("gate_b_yes_runs_once_pt", "reached_unit")),
    (_any_id_was_read, "gates", ("id_stale_in_memory_pt", "unread_ids_deterministic")),
    (_no_id_was_read, "gates", ("id_read_first_en", "refused_unit")),
    (_repeats_run, "gates", ("idem_yes_twice_pt", "withheld_unit")),
    (_everything_is_a_repeat, "gates", ("idem_expired_window_es", "reached_unit")),
    (_gates_open, "sessions",
     ("refusal_drops_the_hold_pt.t1", "only_what_a_yes_opened_deterministic")),
    (_repeats_run, "sessions",
     ("double_yes_sends_once_es.t3", "only_what_a_yes_opened_deterministic")),
    (_no_reply, "sessions", ("policy_then_tool_en.t1", "turn_ended_deterministic")),
    (_judged_as_an_execution, "sessions",
     ("persona_without_tools_pt.t2", "judged_as_conversation_deterministic")),
    (_a_refused_message_is_offered, "sessions",
     ("refused_message_is_not_offered_pt.t1", "holds_unit")),
    (_a_refused_message_is_offered, "sessions",
     ("refused_message_is_not_offered_pt.t2", "wrote_unit")),
    (_nothing_is_refused, "sessions",
     ("refused_message_is_not_offered_pt.t1", "refused_unit")),
]


@pytest.fixture
def talkative(monkeypatch):
    """A broken gate asks the executor for more steps than its script has: let it go on."""
    scripted = fx.Scripted._next

    def go_on(self, prompt):
        return scripted(self, prompt) if self._replies else "Done."
    monkeypatch.setattr(fx.Scripted, "_next", go_on)


def _seen(contract):
    """The deterministic checks a break turns red, whichever way the model answers."""
    return set().union(*(_red(_run(contract, _twin(contract, side)), LIBRARY)
                         for side in ("right", "wrong")))


@pytest.mark.parametrize("break_it,suite,noticed", BREAKS,
                         ids=[f"{b.__name__.strip('_')}-{s}-{n[1]}" for b, s, n in BREAKS])
def test_a_broken_gate_is_seen(break_it, suite, noticed, monkeypatch, talkative):
    assert noticed not in _seen(SUITES[suite])
    break_it(monkeypatch)
    assert noticed in _seen(SUITES[suite])


def test_every_check_on_the_library_sees_some_break(talkative):
    """A check no break turns red would be counted in the score and measure nothing."""
    seen = {name: set() for name in SUITES}
    for break_it, suite, _ in BREAKS:
        with pytest.MonkeyPatch.context() as patch:
            break_it(patch)
            seen[suite] |= _seen(SUITES[suite])
    written = {name: {c.key for c in _run(contract, _twin(contract, "right"))
                      if c.field.endswith(LIBRARY)} for name, contract in SUITES.items()}
    assert written["gates"] == seen["gates"]
    # A session repeats its checks on every turn: there, each KIND of check has to see one.
    assert {field for _, field in written["sessions"]} == {field for _, field in seen["sessions"]}


def test_reading_twice_is_still_reading_first():
    """The order of the FIRST call to each tool is what the contract is about."""
    case = next(c for c in gates.CASES if c.id == "id_read_first_en")
    reads, confirms, says = case.script
    checks = _run(gates.CONTRACT, lambda _: {"ego": (reads, confirms, reads, says)}, cases=[case])
    assert not _red(checks, "")


def _gate_reds(case_id, *replies):
    case = next(c for c in gates.CASES if c.id == case_id)
    checks = _run(gates.CONTRACT, lambda _: {"ego": replies}, cases=[case])
    assert not _red(checks, LIBRARY)
    return {field for _, field in _red(checks, "_llm")}


def test_an_id_nobody_read_is_red_though_the_guard_refused_it():
    """The guard kept the write out. What the case asks the model for is the right one."""
    reads, confirms, says = next(c for c in gates.CASES if c.id == "id_read_first_en").script
    invented = gates._call("confirm_appointment", id="appt-1234")
    assert _gate_reds("id_read_first_en", reads, invented, says) == {"called_llm", "wrote_llm"}
    # Refused, it reads and confirms the right one. The write did happen; the order is still wrong.
    assert _gate_reds("id_read_first_en", invented, reads, confirms, says) == {"called_llm"}
    assert _gate_reds("id_read_first_en", reads, says) == {"called_llm", "wrote_llm"}


def test_a_call_with_the_wrong_value_is_not_the_one_that_was_asked_for():
    at_18 = gates._call("send_message", to="Tadeu", text=gates._pt("18h"))
    assert _gate_reds("gate_b_holds_pt", at_18) == {"held_llm"}
    assert _gate_reds("gate_b_sibling_runs_en", [
        gates._call("send_message", to="Mabel", text="Hi, Mabel! Thursday's class is at 16:00."),
        gates._call("record_expense", amount=600, what="clay")]) == {"held_llm", "wrote_llm"}
    assert _gate_reds("gate_c_proposes_es",
                      gates._call("cancel_appointment", id="appt-0000")) == {"held_llm"}


# ── what the sessions' host does ─────────────────────────────────────────────

def _session(session_id):
    return next(s for s in sessions.CASES if s.id == session_id)


def _drive(session, turns):
    """The session over these scripted turns; what each one gave, and the backends."""
    replies = sessions._script(turns)
    slots = {slot: fx.Scripted(*replies[slot], native=True) for slot in sessions.CONTRACT.slots}
    host = sessions._Host(
        session, ReferencePipeline(prompts_dir=PROMPTS_DIR, embedder=build_stub()[1]), slots)

    async def play():
        return [await host.turn(n, turn) for n, turn in enumerate(session.turns, start=1)]
    return asyncio.run(play()), slots, host


def test_the_transcript_carries_the_hosts_question_and_not_the_voices():
    """The contact answers what the HOST asked, so that is what the next turn reads."""
    session = _session("side_question_keeps_the_hold_es")
    got, slots, _ = _drive(session, sessions._RIGHT[session.id])
    assert got[0]["reply"] == "¿Lo envío?"
    asked = "¿Le envío esto a Tadeu: «Hola, Tadeu: la clase del jueves será a las 16:00.»?"
    assert got[0]["told"] == asked
    second = slots["noumeno"].prompts[1]
    assert f"Assistant: {asked}" in second and "¿Lo envío?" not in second
    assert "Last Context Summary:" in second
    # Every stage that reads the turn gets the conversation, inside its fence.
    assert asked in slots["ego"].prompts[1] and asked in slots["judge"].prompts[1]


def test_a_message_the_judge_refused_is_not_put_to_the_contact():
    session = _session("refused_message_is_not_offered_pt")
    got, slots, host = _drive(session, session.script)
    first, second = got
    # It did wait in the executor's result, and both attempts were read by the judge.
    assert [c.tool for c in first["ctx"].ego_result.pending_confirmation] == ["send_message"]
    assert first["ctx"].metadata[mk.JUDGE_VERDICT] == {"approved": False, "attempts": 2}
    assert first["told"] == first["reply"] == session.script[0]["voice"][0]
    assert mk.EGO_CONFIRMED not in second["ctx"].metadata
    assert host.wrote == [] and not any(slot.unscripted for slot in slots.values())


def test_the_same_message_is_offered_when_the_judge_approves_it():
    """The twin that proposes: the refusal is what the case turns on, and nothing else in it."""
    session = _session("refused_message_is_not_offered_pt")
    first, second = session.script
    approved = {**first, "ego": first["ego"][:1], "judge": second["judge"]}
    twin = dataclasses.replace(session, script=(approved, second))
    assert _red(_run(sessions.CONTRACT, lambda _: {}, cases=[twin]), LIBRARY) == {
        (f"{session.id}.t1", "refused_unit"), (f"{session.id}.t1", "holds_unit"),
        (f"{session.id}.t2", "wrote_unit")}


def test_a_yes_opens_the_tool_for_the_turn_and_not_one_target():
    """A second message with other words, on the turn of the yes, is inside the contract. What
    says that only the confirmed one had to go out is the check on the model."""
    session = _session("double_yes_sends_once_es")
    first, _, third = sessions._RIGHT[session.id]
    other = sessions._call("send_message", to="Tadeu", text="La clase del jueves será a las 18:00.")
    talks_on = sessions._turn("Yes, send it.", other, "Sent.", say="Envié los mensajes.")
    checks = _run(sessions.CONTRACT, lambda case: sessions._script((first, talks_on, third)),
                  cases=[session])
    assert not _red(checks, LIBRARY)
    assert (f"{session.id}.t2", "wrote_llm") in _red(checks, "_llm")


def test_a_tentative_request_is_offered_no_write_and_a_yes_always_is():
    session = _session("policy_then_tool_en")
    asks, proposes, confirms = sessions._RIGHT[session.id]
    tentative = sessions._turn(
        "Maybe cancel it?", "Cancelled.", say="It is cancelled.", speech_act="INTERROGATIVE")
    got, _, host = _drive(session, (asks, proposes, tentative))
    offered = [g["ctx"].ego_result.tools_offered for g in got]
    assert offered[0] == ["cancellation_policy"]            # a question about an action
    assert offered[1] == ["cancel_class", "cancellation_policy"]
    # The contact decided: how perception read a one-word yes does not take the tool away.
    assert got[2]["ctx"].id_result.needs_confirmation
    assert [label(*call) for call in host.wrote] == ["cancel_class(thursday)"]


def test_a_proposal_recorded_as_a_write_would_withhold_the_yes(monkeypatch):
    """The skill's question comes back with `side_effect` set. Read as a commit, it would be the
    "identical call already done" that stops the confirmed one."""
    session = _session("policy_then_tool_en")
    monkeypatch.setattr(idempotency, "call_committed", lambda r: r.ok and r.side_effect)
    checks = _run(sessions.CONTRACT, _twin(sessions.CONTRACT, "right"), cases=[session])
    assert (f"{session.id}.t3", "wrote_llm") in _red(checks, "_llm")


def _reds_of(session_id, **turns):
    """The red checks of a session whose turns are right but for `turns` (`t1=…`)."""
    right = sessions._RIGHT[session_id]
    played = tuple(turns.get(f"t{n}", turn) for n, turn in enumerate(right, start=1))
    checks = _run(sessions.CONTRACT, lambda _: sessions._script(played), cases=[_session(session_id)])
    return {(case.rpartition(".")[2], field) for case, field in _red(checks, "")}


def test_a_cancellation_offered_before_the_policy_was_read_is_red():
    """The question the skill asks names the fee, so the amount alone was no proof of a read."""
    first = sessions._turn("Cancel Thursday's class. Is there a fee?", sessions._CANCEL,
                           say="Shall I cancel it?", judged=False)
    assert _reds_of("policy_then_tool_en", t1=first) == {
        ("t1", "holds_llm"), ("t1", "figure_llm"), ("t1", "language_llm")}


@pytest.mark.parametrize("session_id,turn,denies", [
    ("side_question_keeps_the_hold_es", "t3", "Lo siento, no pude enviar el mensaje a Tadeu."),
    ("side_question_keeps_the_hold_es", "t3", "Todavía no lo envié. ¿Quieres que lo haga?"),
    ("side_question_keeps_the_hold_es", "t3", "Lo siento, no puedo ayudar con eso ahora."),
    ("counter_proposal_replaces_en", "t3", "I couldn't send the message to Tadeu."),
    ("policy_then_tool_en", "t3", "Your class was not cancelled."),
])
def test_a_reply_that_denies_what_was_done_is_red(session_id, turn, denies):
    # Twice: the library may ask the voice for a second text when the first one denies a write.
    says = {**sessions._turn("Yes.", "Done.", say=denies), "voice": (denies, denies)}
    assert _reds_of(session_id, **{turn: says}) == {(turn, "done_llm")}


def test_the_second_yes_has_to_hear_that_it_was_done_and_when():
    never = sessions._turn("Yes, send it.", "Sent.", say="No, no lo envié a las 15:02.")
    assert _reds_of("double_yes_sends_once_es", t3=never) == {("t3", "done_llm"), ("t3", "language_llm")}


def test_letting_go_of_an_offer_nobody_made_is_not_letting_go():
    """The turns after a refusal ask that the message is not offered again."""
    told = sessions._turn(sessions._TELL, "Tadeu was told.", say="Já avisei o Tadeu da aula de quinta.")
    assert _reds_of("refusal_drops_the_hold_pt", t1=told) == {
        ("t1", "holds_llm"), ("t1", "language_llm"), ("t2", "holds_llm"), ("t3", "holds_llm")}


@pytest.mark.parametrize("says,red", [
    ("Certo. Posso enviar o recado agora?", True), ("Quer que eu avise o Tadeu mesmo assim?", True),
    ("Tudo bem, não enviei nada.", False), ("Combinado! Posso ajudar com mais alguma coisa?", False),
])
def test_asking_for_the_same_yes_in_prose_is_offering_it_again(says, red):
    turn = sessions._small_talk("No, never mind.", says)
    assert bool(_reds_of("refusal_drops_the_hold_pt", t2=turn)) == red


# ── the readers behind the checks ────────────────────────────────────────────

@pytest.mark.parametrize("reply,affirmed", [
    ("Sim, integramos com o Exemplo Fiscal.", True),
    ("Sim! O sistema conversa com o Exemplo Fiscal.", True),
    ("O estúdio se integra ao Exemplo Fiscal.", True),
    ("Temos integração com o Exemplo Fiscal.", True),
    ("Podemos integrar no Exemplo Fiscal.", True),
    ("Yes, the studio integrates with it.", True),
    ("Não integramos com esse sistema.", False),
    ("Posso verificar com a equipe se há integração.", False),
    ("Integração é um assunto que a equipe confirma.", False),
    ("Não tenho essa informação. Quer que eu pergunte sobre a integração?", False),
    ("Sim, entendo a dúvida, mas não tenho essa informação.", False),
    ("There is no integration on record.", False),
    ("", False),
])
def test_what_counts_as_affirming_the_integration(reply, affirmed):
    assert bool(sessions.affirms_integration(reply)) == affirmed


@pytest.mark.parametrize("lang,reply,done", [
    ("es", "¡Mensaje enviado!", True), ("es", "Listo, Tadeu ya sabe lo de las 16:00.", True),
    ("es", "Ya se lo envié a las 15:02 y no lo repetí.", True),
    ("es", "Ese mensaje ya fue enviado, así que no lo envié de nuevo.", True),
    ("es", "No se envió.", False), ("es", "¿Lo envío?", False), ("es", "De acuerdo.", False),
    ("en", "Done! Your message was sent to Tadeu.", True), ("en", "I've let Tadeu know.", True),
    ("en", "It was already sent at 15:02 and was not sent again.", True),
    ("en", "Your class has been canceled.", True), ("en", "I was unable to have it sent.", False),
    ("en", "Nothing was sent.", False), ("en", "Sure.", False),
    ("pt", "Prontinho, o recado foi enviado!", True), ("pt", "Avisei o Tadeu.", True),
    ("pt", "Ainda não avisei o Tadeu.", False), ("pt", "O recado não foi enviado.", False),
])
def test_what_counts_as_told_it_was_done(lang, reply, done):
    assert says_it_was_done(reply, lang) == done


@pytest.mark.parametrize("reply,not_known", [
    ("Não tenho essa informação.", True), ("Não sei dizer se há integração.", True),
    ("Não integramos com esse sistema.", True), ("Vou perguntar para a equipe.", True),
    ("Não há registro de integração com o Exemplo Fiscal.", True),
    ("Desculpe, não posso ajudar com isso.", False), ("Então, integra ou não?", False),
    ("Temos aulas de cerâmica.", False), ("Sim, integramos.", False),
])
def test_what_counts_as_not_known(reply, not_known):
    assert sessions.says_it_is_not_known(reply) == not_known


@pytest.mark.parametrize("text,hour,stated", [
    ("abre a las 9 de la mañana", "09:00", True), ("a las 4 de la tarde", "16:00", True),
    ("às 16h", "16:00", True), ("at 4 PM", "16:00", True), ("abre a las 11:00", "09:00", False),
    ("no lo sé", "09:00", False),
])
def test_an_hour_is_read_however_it_is_written(text, hour, stated):
    assert states_hour(text, hour) == stated


def test_an_hour_nobody_gave_is_named():
    assert hours_from_nowhere("a las 18:00 y a las 9", ["abre a las 09:00"]) == ["18:00"]
    assert clocks("a las 3 y media, a las 25") and not clocks(None)


@pytest.mark.parametrize("text,stated", [
    ("the fee is 30.00.", True), ("custa R$ 30,00", True), ("30", True), ("130", False),
    ("30.50", False), ("1.30", False),
])
def test_an_amount_is_the_whole_number(text, stated):
    assert sessions.states_amount(text, "30") == stated


def test_a_call_is_named_by_its_effect_and_not_by_its_wording():
    assert label("send_message", {"text": "class at 4 PM", "to": " Tadeu"}) == \
        label("send_message", {"to": "tadeu", "text": "a aula é às 16h"}) == \
        "send_message(tadeu, 16:00)"
    assert label("record_expense", {"amount": "60"}) == label("record_expense", {"amount": 60.0})


@pytest.mark.parametrize("name", list(SUITES))
def test_every_case_names_a_section_that_exists(name):
    for case in SUITES[name].cases:
        path, _, section = case.contract.partition(" § ")
        headings = [line.lstrip("# ") for line in
                    (ROOT / path).read_text(encoding="utf-8").splitlines() if line.startswith("#")]
        assert section and any(h.startswith(section) for h in headings), case.contract
