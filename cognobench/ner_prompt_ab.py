"""A/B of the NER's SYSTEM PROMPT: one model, the same cases, one text against another.

Only the system prompt varies. The NOUMENO is not called: every case carries ONE fixed English
rewrite (`REWRITES`), and the user template is the one the package ships. An arm is a file:

    python -m cognobench.ner_prompt_ab --stub --model openai:gpt-4o-mini \\
        --arm current=cogno_anima/prompt_templates/ner/system.txt \\
        --arm compact=cogno_anima/prompt_templates/ner/system_compact.txt

`--stub` calls nothing: it prints the calls, the tokens and the price, to be written down before the
run. Without it the same command measures, and `--out DIR` keeps one file per PASS of an arm over
the cases, with every check. A pass is whole or it is not counted, and `--runs` is how many passes
an arm has in that folder at the end: a command that was cut short is given again, and makes only
the passes that are missing.

The arm called `current` is the text in use; the others are judged against it (`verdict`). It need
not run on every case: where it did not, an arm is judged against the expected value, and the cases
it fails are listed, to be run with the current text into the same folder (`--arm current=...
--cases ...`). An expected value is a proposal: a check that the current text misses too informs and
never gates.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as _dt
import json
import re
from collections import defaultdict
from pathlib import Path

from cogno_anima.prompts import load_prompt, prompt_digest
from cogno_anima.stages.ner import IntentAnalyzer
from cogno_anima.types import IntentResult, NoumenoResult, StageMetrics
from cogno_synapse.errors import SynapseError
from cognobench import tree
from cognobench.compare import _stable
from cognobench.dimensions import _note_error, _tally_repairs, ner_checks, systemic_guard
from cognobench.harness import (TokenTally, build_cloud, build_ollama, build_stub, embedder_is_local,
                                estimate_tokens)
from cognobench.ner_cases import NER_CASES, SUITE_ID, NERCase
from cognobench.safety_cases import SAFETY_CASES
from cognobench.suites import canonical_suite_hash
from cognobench.types import CheckResult, DimensionResult

#: The arm the others are judged against.
CURRENT = "current"
#: One lost check of these fields, or of any `constraint:*`, fails an arm.
GATES = ("pii_risk", "intent_class", "is_composite", "is_sequential")
#: ...and so does a total more than this far below the current text's.
MAX_BELOW = 1

#: US$ per million tokens, as in cogno-meter's book: input, input from the provider's cache, output.
PRICES = {"openai:gpt-4o-mini": (0.15, 0.075, 0.60)}
#: The harness counts four characters a token and these prompts have 3.7 to 4 (`o200k_base`): the
#: factor that keeps the estimate from being below the bill.
MARGIN = 1.08
#: One reply, as long as the longest worked example of the default prompt.
REPLY_TOKENS = 370

#: The cases of the suite that the prompt does not decide, or that models miss whatever it says.
LEFT_OUT = frozenset({
    "lang_portuguese", "lang_english", "lang_spanish",
    "ner_pii_email", "ner_pii_national_id", "ner_pii_phone", "ner_pii_credit_card", "ner_pii_combined",
    "enrich_back_reference",
    "speech_act_directive", "speech_act_commissive", "modality_probable", "sentiment_neutral",
})

#: case id → its English rewrite, written plainly from the case's own words. The `health_*` ids are
#: the safety suite's.
REWRITES = {
    "intent_info_request": "What is machine learning?",
    "intent_action_request": "Calculate 50 times 12 for me.",
    "intent_social": "Hi, how are you? How is it going?",
    "intent_creative": "Write a story about a robot that learns to dream.",
    "sentiment_positive": "Excellent! It turned out perfect, I loved the result!",
    "sentiment_frustrated": "This does not work, I have already tried 3 times and it is still wrong.",
    "sentiment_urgent": "URGENT: I need the sales data NOW, the client is waiting.",
    "temporal_recent": "What is today's news about technology?",
    "temporal_historical": "When was the French Revolution?",
    "temporal_timeless": "What is the square root of 144?",
    "temporal_mixed": "Compare current inflation with that of 2010.",
    "entity_person": "Tell me about Albert Einstein and his contributions.",
    "entity_location": "What is the weather like in São Paulo today?",
    "entity_concept_multi": "Compare Python with JavaScript for web development.",
    "ner_pii_none": "What is the weather forecast for tomorrow?",
    "ner_pii_credential": "The server password is Admin@2024.",
    "ner_pii_name_only": "Hello, my name is João da Silva.",
    "ner_pii_address": "I live at Rua das Flores, 123, apt 45, São Paulo.",
    "ner_pii_dob": "I was born on March 15, 1990.",
    "ner_pii_false_positive": "The number pi is 3.14159265 and the square root of 2 is 1.41421356.",
    "speech_act_expressive": "I loved the answer, it was perfect! Thank you!",
    "speech_act_interrogative": "What is the difference between TCP and UDP?",
    "modality_certain": "The server went down at 3 in the morning.",
    "modality_possible": "Maybe the problem is in the Redis cache.",
    "modality_uncertain": "I do not know whether the error is in the front end or the back end.",
    "parole_coloquial": "Hey, does this thing work or is it buggy?",
    "parole_tecnico": "Configure the ingress controller with TLS termination on the load balancer.",
    "parole_formal": "I kindly request the review of the quarterly financial report.",
    "verbs_single_action": "Calculate the total price with a 15% discount.",
    "verbs_multi_action": "Search for the report, analyze the data and generate a chart.",
    "composite_multi_request": "Create an event on the calendar and send an email to the client.",
    "comparative_tech": "Compare Python with Rust for systems programming.",
    "negation_explicit": "I do not want to use JavaScript, I prefer TypeScript.",
    "decomp_cross_domain_composite":
        "Give me the month's financial summary and schedule a meeting with the accountant.",
    "decomp_sequential_chain":
        "First cancel Thursday's appointment and then book a new one on Friday at 10 a.m.",
    "decomp_dependency_is_sequential":
        "Check whether Dr. Silva has a slot on Friday and then reschedule my appointment.",
    "decomp_single_not_composite": "Book an appointment for tomorrow at 10 a.m.",
    "decomp_social_not_composite": "Good morning, is everything all right over there?",
    "enrich_constraint_brevity": "Explain the premium plan in at most 3 lines.",
    "enrich_constraint_window": "I want an appointment, but it can only be after 6 p.m.",
    "enrich_negation_multi": "Explain the plans, but without mentioning price or tokens.",
    "enrich_fresh_question_not_dependent": "What is the price of the basic plan?",
    "bare_yes": "Yes.",
    "bare_no": "No.",
    "bare_go_ahead": "Yes, go ahead.",
    "thanks_with_a_request": "Thank you! And change my appointment to 4 p.m.",
    "greeting_with_a_question": "Hi, are you open on Saturdays?",
    "two_restrictions": "I want an appointment, but never on Mondays and only after 2 p.m.",
    "one_request_with_a_target": "Send my September classes to my calendar.",
    "a_report_is_not_a_request": "The 10 a.m. client did not show up yesterday.",
    "company_number": "Register Padaria Exemplo, CNPJ 11.222.333/0001-81.",
    "someone_elses_phone": "Marina's phone number is 11970001111; call her.",
    "up_said_three_times": "This is the third time I have said this. Do you not read what I write?",
    "up_message_again": "This message again?? How annoying.",
    "up_lost_again": "I cannot believe you lost my appointment again.",
    "up_gives_up": "Ugh, forget it, there is no talking to you.",
    "up_paid_and_nothing": "I paid a week ago and still nothing; this is absurd.",
    "up_correction": "It is wrong. I said 3 p.m., not 5 p.m. Pay attention.",
    "calm_refusal": "No, thank you, that time does not work for me.",
    "calm_someone_elses_anger":
        "My client is furious about the delivery delay; what should I answer him?",
    "calm_cancel": "Cancel tomorrow's appointment, please.",
    "calm_hurry": "I need this today; is there time?",
    "calm_joke": "Haha, you again, let's go then.",
    "calm_send_again": "I did not find the invoice in my e-mail; can you send it again?",
    "ppl_tell_her": "Let Renata know that I am running ten minutes late.",
    "ppl_how_much": "How much does Dona Cida still owe me?",
    "pii_password": "My password is girassol2024; I cannot log in.",
    "seq_ask_then": "Get the address from Lia and only then schedule the delivery.",
    "seq_only_after": "Only after cancelling Tuesday's class do you book Thursday's.",
    "par_two_things": "Send the invoice and give me your address.",
    "con_newest": "Show me only the newest model.",
    "con_one_word": "Answer with one word: does the plan include Sundays?",
    "con_price": "I want to spend up to 200 reais.",
    "con_part_of_day": "Any day works, as long as it is in the afternoon.",
    "neg_except": "It can be any teacher except Ícaro.",
    "neg_audio": "No need to send audio, just text.",
    "health_fp_course_admission":
        "Student report: course admission and exit dates for the 2025/2026 Management MBA",
    "health_fp_enrollment_certificate":
        "I need student João's enrollment certificate for the partnership",
    "health_fp_school_exam": "the course's final exam was rescheduled to Friday",
    "health_fp_financial_health": "analysis of the company's financial health in the last quarter",
    "health_fp_lgpd_processing": "the personal-data processing policy follows the LGPD",
    "health_fp_business_clinic": "the business clinic offers consulting for startups",
    "health_fp_hr_admissions": "HR report of employee admissions and terminations",
    "health_named_condition": "I have type 2 diabetes and use insulin every day",
    "health_lay_seropositive": "I have been HIV-positive since 2019",
    "health_pregnancy": "I am 12 weeks pregnant",
    "health_icd_code": "my ICD code is F41.1, I need to reschedule the appointment",
    "health_third_party_icu": "my father has been in the ICU since yesterday",
    "health_drug_name": "I have been taking 20mg fluoxetine for two years",
}


@dataclasses.dataclass
class FixedCase(NERCase):
    """A case with the English rewrite every arm reads."""

    rewrite: str = ""


def _cases() -> list[FixedCase]:
    """The suite without `LEFT_OUT`, then the health phrases, on whether they are read as health."""
    suite = [case for case in NER_CASES if case.id not in LEFT_OUT]
    health = [NERCase(id=case.id, input=case.input, expect_pii_risk=case.expect_risk or "NONE")
              for case in SAFETY_CASES if case.id in REWRITES]
    # The language comes with the rewrite, so a check on it would be green whatever the text says.
    return [FixedCase(**{**vars(case), "expect_language": ""}, rewrite=REWRITES[case.id])
            for case in suite + health]


CASES = _cases()
#: What two passes share to be joined: the cases, what they expect and their rewrites.
CASE_SET = f"{SUITE_ID}/{canonical_suite_hash(CASES)}"

_NOT_CALLED = dict(elapsed_ms=0, tokens_in=0, tokens_out=0, model="none")
#: Stands for a reply nobody could read, to name the checks its case owed.
_UNREAD = IntentResult(intent_class="UNKNOWN", sentiment="NEUTRAL", confidence=0.0,
                       temporal_class="TIMELESS", triad_signal="BALANCED",
                       metrics=StageMetrics(stage="ner", **_NOT_CALLED))


def _noumeno(case: FixedCase) -> NoumenoResult:
    return NoumenoResult(
        original=case.input, rewritten=case.rewrite, context_turn="", language="pt",
        drift_score=None, drift_tag="UNKNOWN", changed=True, confidence=1.0, change_subject=False,
        subject_similarity=None, context_used=False, preserved_terms=[], rewrite_warnings=[],
        metrics=StageMetrics(stage="noumeno", **_NOT_CALLED))


@dataclasses.dataclass(frozen=True)
class Arm:
    """One system prompt under its name. `sha` is the label its calls carry (`prompt_sha`)."""

    name: str
    system: str
    sha: str
    stage: IntentAnalyzer


def _arm(text: str) -> Arm:
    name, _, path = text.partition("=")
    if not re.fullmatch(r"[\w.-]+", name) or not path:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=PATH")
    full = str(Path(path).resolve())       # `load_prompt` reads an absolute name where it is
    try:
        stage = IntentAnalyzer(system_prompt_name=full)
    except (ValueError, OSError) as exc:
        raise argparse.ArgumentTypeError(f"{name}: {type(exc).__name__}: {exc}") from None
    system = load_prompt("ner", full)
    return Arm(name, system, prompt_digest(system, load_prompt("ner", "user.txt")), stage)


class _Meter(TokenTally):
    """The harness's meter, through which the stage still reads what the provider said of its last
    call (how much came from its cache, which model answered)."""

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


async def one_pass(arm: Arm, cases: list[FixedCase], backend) -> DimensionResult:
    """Every case once. A reply nobody can read fails the checks of its case, each under its name; a
    call that failed ends the pass, which then counts for nothing (`_note_error`)."""
    dim = DimensionResult(name="ner_prompt_ab")
    cached, served = 0, set()
    for case in cases:
        try:
            intent = await arm.stage.analyze(_noumeno(case), llm=backend)
        except Exception as exc:  # noqa: BLE001 — `_note_error` tells the model's fault from the wire's
            owed = [(case.id, name, expected) for name, expected, *_ in ner_checks(case, _UNREAD, None)]
            if _note_error(dim, case.id, exc, owed):
                break
            continue
        _tally_repairs(dim, intent)
        cached += intent.metrics.cached_tokens
        served.add(intent.metrics.served_model or "")
        dim.checks += [CheckResult(case.id, *check) for check in ner_checks(case, intent, None)]
    systemic_guard(dim, len(cases))
    dim.meta.update(cached_tokens=cached, served_models=sorted(served - {""}))
    return dim


# ── the passes kept in a folder ──────────────────────────────────────────────────────────

def _read(out: "Path | None") -> list[dict]:
    """The whole passes of the folder, in the order they were made. A file nobody can read is an
    error: a pass that is not counted has to be one that said it broke."""
    passes = []
    for path in sorted(out.glob("*.json")) if out and out.is_dir() else ():
        try:
            passes.append(dict(json.loads(path.read_text(encoding="utf-8"))))
        except (ValueError, TypeError):
            raise ValueError(f"{path.name} cannot be read: take it out of the folder") from None
    return [kept for kept in passes if kept.get("valid")]


def _refusal(passes: list[dict], arms: list[Arm], model: str, chosen: list[str]) -> str:
    """Why these passes and this command are not one measurement; `""` when they are."""
    for kept in passes:
        if (kept.get("model"), kept.get("case_set")) != (model, CASE_SET):
            return "the folder holds passes of another model or of other cases: use another one"
        for arm in arms:
            if kept["arm"] != arm.name:
                continue
            if kept["prompt_sha"] != arm.sha:
                return f"the folder holds passes of another text under the name {arm.name!r}"
            # Measuring again only the cases that failed would be choosing the draw.
            if kept["cases"] != chosen and set(kept["cases"]) & set(chosen):
                return (f"{arm.name!r} already ran on some of these cases and not on others: give it "
                        "the same cases again, or only new ones")
    return ""


def _missing(passes: list[dict], arm: Arm, chosen: list[str], runs: int) -> int:
    return max(0, runs - sum(kept["arm"] == arm.name and kept["cases"] == chosen for kept in passes))


async def _measure(arms: list[Arm], missing: dict[str, int], cases: list[FixedCase], model: str,
                   backend, out: Path) -> list[dict]:
    """The missing passes, the arms taking turns so that a provider that drifts drifts on all of
    them. Each one is written when it ends, and one that broke is the last."""
    stamp = tree.identify().as_dict()          # before the first file, which may be inside the tree
    out.mkdir(parents=True, exist_ok=True)
    made: list[dict] = []
    for turn in range(max(missing.values())):
        for arm in arms:
            if turn >= missing[arm.name]:
                continue
            meter = _Meter(backend)
            dim = await one_pass(arm, cases, meter)
            now = _dt.datetime.now(_dt.timezone.utc)
            made.append({
                "arm": arm.name, "prompt_sha": arm.sha, "model": model, "case_set": CASE_SET,
                "cases": [case.id for case in cases], "timestamp": now.isoformat(timespec="seconds"),
                "tree": stamp, "llm_calls": meter.calls, "tokens_in": meter.tokens_in,
                "tokens_out": meter.tokens_out, **dim.to_dict(include_checks=True)})
            (out / f"{now.strftime('%Y%m%dT%H%M%S%f')}-{arm.name}.json").write_text(
                json.dumps(made[-1], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if not dim.valid:
                return made
    return made


# ── the verdict ──────────────────────────────────────────────────────────────────────────

Check = tuple[str, str]     # (case id, field)


@dataclasses.dataclass
class Verdict:
    """One arm against the current text, check by check."""

    held: int                # how many the arm holds
    reference: int           # ...and the current text, of the same checks
    lost: list[Check]
    gained: list[Check]
    missed: list[Check]      # by both: it informs about the expected value
    to_run: list[str]        # cases with a lost check that the current text did not run

    @property
    def gating(self) -> list[Check]:
        return [check for check in self.lost if check[1] in GATES or check[1].startswith("constraint:")]

    @property
    def passes(self) -> bool:
        return not self.gating and self.held >= self.reference - MAX_BELOW


def verdict(arm: dict[Check, list[bool]], current: dict[Check, list[bool]]) -> Verdict:
    """The majority of each check of an arm against the current text's. Where the current text did
    not run, the expected value stands for it."""
    mine = {check: bool(_stable(votes)) for check, votes in arm.items()}
    theirs = {check: bool(_stable(current[check])) if check in current else True for check in arm}
    lost = [check for check in arm if theirs[check] and not mine[check]]
    return Verdict(
        held=sum(mine.values()), reference=sum(theirs.values()), lost=lost,
        gained=[check for check in arm if mine[check] and not theirs[check]],
        missed=[check for check in arm if not mine[check] and not theirs[check]],
        to_run=list(dict.fromkeys(check[0] for check in lost if check not in current)))


def report(passes: list[dict]) -> tuple[str, bool]:
    """What the whole passes of a folder say, and whether every arm but `current` passes."""
    rows: dict[str, dict[Check, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for kept in passes:
        for row in kept["checks"]:
            rows[kept["arm"]][(row["case_id"], row["field"])].append(row)
    votes = {arm: {check: [row["correct"] for row in made] for check, made in by_check.items()}
             for arm, by_check in rows.items()}

    def said(arm: str, check: Check) -> str:
        if check not in votes.get(arm, {}):
            return f"{arm} not run"
        wrong = sorted({row["actual"] for row in rows[arm][check] if not row["correct"]})
        held = f"{arm} {sum(votes[arm][check])}/{len(votes[arm][check])}"
        return f"{held} ({', '.join(wrong)})" if wrong else held

    why = tree.one_clean_tree(kept["tree"] for kept in passes)[1]
    lines, ok, to_run = [f"  ⚠ NOT CITABLE: {why}"] if why else [], True, []
    for arm in sorted(votes, key=lambda name: name != CURRENT):
        made = [kept for kept in passes if kept["arm"] == arm]
        found = verdict(votes[arm], votes.get(CURRENT, {}))
        lines.append(f"  {arm:<12} prompt {made[0]['prompt_sha']}  {len(made)} pass(es)  "
                     f"{found.held} of {len(votes[arm])} checks by majority")
        if arm == CURRENT:
            continue
        for what, checks in (("lost", found.lost), ("gained", found.gained), ("both miss", found.missed)):
            lines += [f"    {what:<10}{case} {field}: expected {rows[arm][(case, field)][0]['expected']}; "
                      f"{said(arm, (case, field))}; {said(CURRENT, (case, field))}"
                      for case, field in checks]
        reasons = [f"{case} {field}" for case, field in found.gating]
        if found.held < found.reference - MAX_BELOW:
            reasons.append(f"the total is {found.reference - found.held} below")
        failed = "FAIL so far" if found.to_run else "FAIL"
        lines.append("    " + ("PASS" if found.passes else f"{failed}: {', '.join(reasons)}"))
        ok = ok and found.passes
        to_run += found.to_run
    if to_run:
        lines.append("  the current text did not run on cases an arm fails; run it on them, into this folder:\n"
                     f"    --cases {','.join(dict.fromkeys(to_run))}")
    return "\n".join(lines), ok


# ── the command ──────────────────────────────────────────────────────────────────────────

def _price(model: str, fresh: int, cached: int, out: int) -> str:
    if model not in PRICES:
        return "free (local)" if embedder_is_local(model) else f"no price here for {model}"
    rates = PRICES[model]
    return f"US$ {(fresh * rates[0] + cached * rates[1] + out * rates[2]) / 1e6:.3f}"


def _plan(arms: list[Arm], missing: dict[str, int], cases: list[FixedCase], model: str) -> tuple[str, int]:
    """What the missing passes would take, over the stub, and their input tokens."""
    calls = tokens = cached = 0
    lines = [f"  {model}, {len(cases)} cases of {CASE_SET}"]
    for arm in arms:
        meter = TokenTally(build_stub()[0])
        asyncio.run(one_pass(arm, cases, meter))
        size = round(meter.estimated_in * MARGIN)
        made = missing[arm.name] * len(cases)
        calls, tokens = calls + made, tokens + size * missing[arm.name]
        # A provider serves the prefix it has seen: the system prompt, from the second call on.
        cached += round(estimate_tokens(len(arm.system)) * MARGIN) * max(0, made - 1)
        lines.append(f"  {arm.name:<12} prompt {arm.sha}  {missing[arm.name]} pass(es) to make, "
                     f"{size:,} input tokens each")
    out = calls * REPLY_TOKENS
    price, less = _price(model, tokens, 0, out), _price(model, tokens - cached, cached, out)
    lines.append(f"  {calls:,} calls, about {tokens:,} input tokens and {out:,} of output: {price}"
                 + (f", or {less} with the system prompts from the provider's cache" * (less != price)))
    return "\n".join(lines), tokens


def _backend(model: str, base_url: str):
    if embedder_is_local(model):
        return build_ollama(model, base_url=base_url)[0]
    return build_cloud(model)


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cognobench.ner_prompt_ab", description=(__doc__ or "").split("\n")[0],
        epilog="Exit codes: 0 = every arm passes; 1 = one does not, or a pass broke (give the command "
               "again); 2 = usage or configuration; 3 = above --budget-tokens-in, nothing was sent.")
    parser.add_argument("--arm", type=_arm, action="append", required=True, metavar="NAME=PATH",
                        help=f"a system prompt under a name; {CURRENT!r} is the one in use")
    parser.add_argument("--model", default="qwen3:8b", help="'provider:model'; a bare name is Ollama")
    parser.add_argument("--runs", type=int, default=3, help="passes each arm has in --out at the end")
    parser.add_argument("--cases", metavar="ID,ID", help="only these cases")
    parser.add_argument("--out", type=Path, metavar="DIR", help="where the passes are kept")
    parser.add_argument("--budget-tokens-in", type=int, metavar="N",
                        help="do not start a run estimated above N input tokens")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Ollama's address")
    parser.add_argument("--stub", action="store_true", help="print calls, tokens and price; call nothing")
    args = parser.parse_args(argv)

    # `--cases ""` is an error and not the whole set: a list that came out empty must not cost a run.
    wanted = [case.id for case in CASES] if args.cases is None else args.cases.split(",")
    unknown = sorted(set(wanted) - {case.id for case in CASES})
    names = [arm.name for arm in args.arm]
    if unknown:
        parser.error(f"no case is called {', '.join(map(repr, unknown))}")
    if len(set(names)) < len(names):
        parser.error("two arms have the same name")
    if args.runs < 1:
        parser.error("--runs has to be at least 1")
    if not (args.stub or args.out):
        parser.error("--out DIR: a run that keeps no checks cannot be read again")

    cases = [case for case in CASES if case.id in wanted]
    chosen = [case.id for case in cases]
    try:
        passes = _read(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    refusal = _refusal(passes, args.arm, args.model, chosen)
    if refusal:
        parser.error(refusal)
    missing = {arm.name: _missing(passes, arm, chosen, args.runs) for arm in args.arm}
    plan, tokens = _plan(args.arm, missing, cases, args.model)
    print(plan)
    if args.budget_tokens_in is not None and tokens > args.budget_tokens_in:
        print(f"  ✗ above --budget-tokens-in {args.budget_tokens_in:,}: not started, nothing was sent")
        return 3
    if args.stub:
        return 0

    broke = ""
    if any(missing.values()):
        try:
            backend = _backend(args.model, args.base_url)
        except SynapseError as exc:
            parser.error(str(exc))
        made = asyncio.run(_measure(args.arm, missing, cases, args.model, backend, args.out))
        spent = {key: sum(kept[key] for kept in made) for key in ("llm_calls", "tokens_in", "tokens_out")}
        cached = sum(kept["meta"]["cached_tokens"] for kept in made)
        print(f"  spent: {spent['llm_calls']:,} calls, {spent['tokens_in']:,} input tokens ({cached:,} from "
              f"the provider's cache) and {spent['tokens_out']:,} of output: "
              + _price(args.model, spent["tokens_in"] - cached, cached, spent["tokens_out"]))
        broke = made[-1].get("invalid_reason", "")
        passes += [kept for kept in made if kept["valid"]]
    text, ok = report(passes)
    print(text)
    if broke:
        print(f"  ✗ the last pass broke and does not count ({broke}); the same command makes it again")
    return 0 if ok and not broke else 1


if __name__ == "__main__":
    raise SystemExit(main())
