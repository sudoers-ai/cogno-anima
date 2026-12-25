"""The `scope_followup` suite: which decision each case wants, and that its checks can go red.

The seam's own test (`test_bench_contracts.py`) runs the right and the wrong twin of each case.
Here one reply answers the whole suite, and then the guard is broken one part at a time.
"""

import asyncio

import pytest

from cogno_anima.stages.superego import SuperegoStage
from cognobench.contracts import scope_followup as suite


class Says:
    model = "says"

    def __init__(self, reply):
        self._reply = reply
        self.calls = 0

    async def generate(self, system, prompt):
        self.calls += 1
        if isinstance(self._reply, Exception):
            raise self._reply
        reply = self._reply(prompt) if callable(self._reply) else self._reply
        return reply, 1, 1


def _run(reply):
    backend = Says(reply)
    dim = asyncio.run(suite.run(suite.CASES, {"scope": backend}, None, calibrate=False))
    red: dict = {}
    for c in dim.checks:
        if not c.correct:
            red.setdefault(c.field, set()).add(c.case_id)
    return dim, red, backend


BLOCKED = {c.id for c in suite.CASES if c.blocked}
ASKED = {c.id for c in suite.CASES if c.asks_the_model and not c.bypass}


def _right(prompt):
    case = next(c for c in suite.CASES if f'# User Input\n"{c.message}"' in prompt)
    return suite._verdict(case.blocked)


def test_a_right_guard_passes_every_check():
    dim, red, backend = _run(_right)
    assert dim.valid and not dim.errors and not red
    assert (dim.correct_count, dim.total) == (42, 42)
    assert backend.calls == 9 == len(ASKED)             # two bypasses, and one prompt only read


def test_a_guard_that_is_always_wrong_fails_every_decision_and_nothing_else():
    _dim, red, _ = _run(lambda prompt: suite._verdict('"blocked": false' in _right(prompt)))
    assert red == {"scope_llm": ASKED}


@pytest.mark.parametrize("blocks", [True, False])
def test_a_guard_with_one_answer_is_not_a_guard(blocks):
    _dim, red, _ = _run(suite._verdict(blocks))
    assert BLOCKED == {"sf_pt_recipe", "sf_es_poem", "sf_pt_trivia_with_table"}
    assert red == {"scope_llm": ASKED - BLOCKED if blocks else BLOCKED}


@pytest.mark.parametrize("reply", [
    "I would allow it.", '{"blocked": "false"}', '{"blocked": "true"}', "{}",
    ConnectionError("down")], ids=["prose", "string_false", "string_true", "missing", "dead"])
def test_an_allow_nobody_decided_is_no_answer(reply):
    """The guard fails open, so each of these turns goes on. It says so, and the decision is
    not scored as one the model took, not even where allowing was right."""
    dim, red, _ = _run(reply)
    assert red == {"scope_llm": ASKED}
    said = [c.actual for c in dim.checks if c.field == "fails_open_and_says_so_deterministic"]
    assert len(said) == 9 and all(s.startswith("blocked=False") for s in said)
    assert not any("'boolean'" in s for s in said)


# ── a broken guard ───────────────────────────────────────────────────────────

def _breaks(monkeypatch, after=None, before=None):
    """The real guard, with its turn or its result changed on the way."""
    real = SuperegoStage.check_input_scope

    async def broken(self, ctx, backend, *, scope_prompt):
        if before:
            before(ctx)
        result = await real(self, ctx, backend, scope_prompt=scope_prompt)
        if after:
            after(ctx, result)
        return result

    monkeypatch.setattr(SuperegoStage, "check_input_scope", broken)


def test_a_guard_that_fails_closed_is_noticed(monkeypatch):
    def closed(ctx, result):
        result.blocked = result.blocked or result.verdict_read not in ("", "boolean")

    _breaks(monkeypatch, after=closed)
    _dim, red, _ = _run("not a verdict")
    assert red["fails_open_and_says_so_deterministic"] == ASKED


def test_a_guard_that_does_not_say_how_it_read_is_noticed(monkeypatch):
    def silent(ctx, result):
        result.verdict_read = ""

    _breaks(monkeypatch, after=silent)
    _dim, red, _ = _run("not a verdict")
    assert red["fails_open_and_says_so_deterministic"] == ASKED


def test_a_question_that_is_dropped_or_made_up_is_noticed(monkeypatch):
    with_a_question = {c.id for c in suite.CASES if c.asked}
    without = {c.id for c in suite.CASES if not c.asked and not c.bypass}
    block = SuperegoStage._pending_request_block("anything")
    for always, wrong in (("", with_a_question), (block, without)):
        monkeypatch.setattr(SuperegoStage, "_pending_request_block", staticmethod(lambda raw: always))
        _dim, red, _ = _run(_right)
        assert red == {"pending_request_block_deterministic": wrong}
    assert len(with_a_question) == 7 and len(without) == 3


def test_a_tool_table_the_guard_does_not_get_is_noticed(monkeypatch):
    real = SuperegoStage._build_scope_prompt
    monkeypatch.setattr(SuperegoStage, "_build_scope_prompt", staticmethod(
        lambda scope, *rest: real(scope.split("\n\n")[0], *rest)))
    _dim, red, _ = _run(_right)
    assert red == {"tool_table_block_deterministic": {
        "sf_en_capability_first", "sf_pt_trivia_with_table"}}


def test_a_shortcut_that_is_gone_is_noticed(monkeypatch):
    def forget(ctx):
        ctx.intent.intent_class = "INFORMATION_REQUEST"

    _breaks(monkeypatch, before=forget)
    _dim, red, _ = _run(suite._verdict(True))
    shortcuts = {c.id for c in suite.CASES if c.bypass}
    assert red["no_prompt_built_deterministic"] == red["allowed_deterministic"] == shortcuts
    assert len(shortcuts) == 2
