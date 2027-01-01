"""Puts the same fixed situations to several models and compares the answers.

What can be counted is counted. Whether the Persian is natural and in character is for people
to judge, from a sheet that hides which model wrote what.
"""

import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from som.agents.llm_policy import LanguageModelPolicy
from som.agents.observation import Conversation, Observation
from som.agents.policy import Decision
from som.agents.rule_based import RuleBasedPolicy
from som.engine.actions import DayPlan, Give, Talk, Utterance
from som.engine.events import Draft, Event
from som.engine.rules import find_partner, resolve
from som.engine.state import TownState, apply
from som.experiments.runner import RunHeader, Simulation
from som.llm.cassette import Cassette
from som.llm.models import ModelSpec
from som.story import GOODS, JOBS, PLACES

PER_TASK = 15


class Case(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    task: Literal["plan", "speak"]
    seen: Observation
    conversation: Conversation | None = None
    state: TownState
    """The whole town at that moment, to test a plan against. Models never see it."""


class Score(BaseModel):
    case: str
    task: str
    valid: bool
    first_try: bool
    clean_persian: bool
    unknown_references: int
    proposed: int = 0
    feasible: int = 0
    news_to_judge: int = 0
    news_judged: int = 0


# --- The situations -------------------------------------------------------------------------


class _Collector:
    """Lives through a run with the rule-based minds and keeps every situation they met."""

    def __init__(self, header: RunHeader) -> None:
        self._minds = RuleBasedPolicy(header.seed)
        self.cases: list[Case] = []
        self._town = Simulation(header, self)
        self._town.run()

    def _keep(
        self, task: Literal["plan", "speak"], seen: Observation, talk: Conversation | None = None
    ) -> None:
        turn = f"-{len(talk.lines)}" if talk else ""
        case_id = f"{task}-{seen.me.id}-d{seen.day}p{seen.phase}{turn}"
        state = self._town.state.model_copy(deep=True)
        self.cases.append(Case(id=case_id, task=task, seen=seen, conversation=talk, state=state))

    def plan_day(self, seen: Observation) -> Decision[DayPlan]:
        self._keep("plan", seen)
        return self._minds.plan_day(seen)

    def speak(self, seen: Observation, conversation: Conversation) -> Decision[Utterance]:
        self._keep("speak", seen, conversation)
        return self._minds.speak(seen, conversation)


def build_cases(header: RunHeader) -> list[Case]:
    """Take situations from everyone in turn, and prefer those where there is news to judge."""
    dice = random.Random(header.seed)
    everything = _Collector(header).cases
    chosen = []
    for task in ("plan", "speak"):
        waiting: dict[str, list[Case]] = defaultdict(list)
        for case in everything:
            if case.task == task:
                waiting[case.seen.me.id].append(case)
        for cases in waiting.values():
            dice.shuffle(cases)
            cases.sort(key=lambda c: any(k.my_confidence is None for k in c.seen.claims))
        picked: list[Case] = []
        while len(picked) < PER_TASK and any(waiting.values()):
            picked += [cases.pop() for _, cases in sorted(waiting.items()) if cases]
        chosen += picked[:PER_TASK]
    return chosen


def write_cases(path: Path, cases: list[Case]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8", newline="\n"
    )


def read_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines]


# --- Asking and scoring ---------------------------------------------------------------------


def answer(case: Case, mind: LanguageModelPolicy) -> Decision[DayPlan] | Decision[Utterance]:
    if case.conversation is None:
        return mind.plan_day(case.seen)
    return mind.speak(case.seen, case.conversation)


def score(case: Case, decision: Decision[DayPlan] | Decision[Utterance]) -> Score:
    value = decision.value
    valid = decision.origin == "model"
    known = {claim.id for claim in case.seen.claims}
    unjudged = {claim.id for claim in case.seen.claims if claim.my_confidence is None}
    judged = {belief.claim for belief in value.beliefs}
    unknown = len(judged - known)
    proposed = feasible = 0
    if isinstance(value, DayPlan):
        text = value.reason
        people = set(case.seen.trust)
        named = [a.to for a in value.actions if isinstance(a, Give | Talk) and a.to is not None]
        unknown += sum(person not in people for person in named)
        proposed, feasible = _try_out(case, value)
    else:
        text = value.text
        unknown += len(set(value.shares) - known)
    return Score(
        case=case.id,
        task=case.task,
        valid=valid,
        first_try=valid and decision.attempts == 1,
        clean_persian=valid and is_clean_persian(text),
        unknown_references=unknown if valid else 0,
        proposed=proposed if valid else 0,
        feasible=feasible if valid else 0,
        news_to_judge=len(unjudged),
        news_judged=len(unjudged & judged) if valid else 0,
    )


def _try_out(case: Case, plan: DayPlan) -> tuple[int, int]:
    """Carry out the plan in a town where nobody else moves; count what the rules allow."""
    town = case.state.model_copy(deep=True)
    who = case.seen.me.id
    actions = plan.actions[: town.rules.phases_per_day]
    feasible = 0
    for phase, action in enumerate(actions, start=1):
        if isinstance(action, Talk):
            # Who will be around later is unknowable in the morning, so only the name counts.
            partner = find_partner(town, who, action, phase, random.Random(0))
            refused = isinstance(partner, Draft) and partner.data["reason"] == "unknown_person"
        else:
            drafts = resolve(town, who, action)
            refused = drafts[0].type == "rejected"
            for draft in drafts:
                apply(town, Event(seq=0, day=town.day, phase=phase, **draft.model_dump()))
        feasible += not refused
    return len(actions), feasible


def is_clean_persian(text: str) -> bool:
    """Only Persian letters: no other script, and no Arabic forms of Persian letters."""
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    return bool(letters) and all("\u0600" <= c <= "\u06ff" and c not in "يكة" for c in letters)


def summarise(scores: list[Score], calls: Cassette, spec: ModelSpec | None) -> dict[str, float]:
    recorded = list(calls.calls.values())
    plans = [s for s in scores if s.task == "plan"]
    inputs = sum(c.input_tokens or 0 for c in recorded)
    outputs = sum(c.output_tokens or 0 for c in recorded)

    def share(part: int, whole: int) -> float:
        return round(100 * part / whole, 1) if whole else 0.0

    return {
        "valid first try %": share(sum(s.first_try for s in scores), len(scores)),
        "valid %": share(sum(s.valid for s in scores), len(scores)),
        "feasible actions %": share(sum(s.feasible for s in plans), sum(s.proposed for s in plans)),
        "actions per plan": round(sum(s.proposed for s in plans) / max(1, len(plans)), 1),
        "news judged %": share(
            sum(s.news_judged for s in scores), sum(s.news_to_judge for s in scores)
        ),
        "clean Persian %": share(sum(s.clean_persian for s in scores), len(scores)),
        "unknown references": sum(s.unknown_references for s in scores),
        "input tokens per call": round(inputs / max(1, len(recorded))),
        "output tokens per call": round(outputs / max(1, len(recorded))),
        "neurons per call": round(spec.neurons(inputs, outputs) / max(1, len(recorded)), 1)
        if spec
        else 0,
        "seconds per call": round(sum(c.seconds for c in recorded) / max(1, len(recorded)), 1),
    }


# --- The blind sheet ------------------------------------------------------------------------


def blind_sheet(
    cases: list[Case], answers: dict[str, dict[str, str]], seed: int = 0
) -> tuple[str, dict[str, dict[str, str]]]:
    """A Persian page to judge, and the key that says who wrote what."""
    dice = random.Random(seed)
    page = ["# مقایسهٔ پاسخ‌ها، بدون نام مدل\n"]
    key: dict[str, dict[str, str]] = {}
    for number, case in enumerate(cases, start=1):
        models = sorted(answers)
        dice.shuffle(models)
        labels = dict(zip("ABCDEFGH", models, strict=False))
        key[case.id] = labels
        me = case.seen.me
        page.append(f"## {number}. {me.name.fa} ({me.speech})\n")
        if case.conversation is None:
            goods = "، ".join(f"{n} {GOODS[g]}" for g, n in case.seen.goods.items()) or "هیچ"
            page.append(
                f"برنامهٔ روز {case.seen.day} · {JOBS[case.seen.job]} · در"
                f" {PLACES[case.seen.location]} · انرژی {case.seen.energy} · دارایی: {goods}\n"
            )
        else:
            page.append(f"گفت‌وگو با {case.conversation.partner.name}\n")
            names = {me.id: me.name.fa}
            for line in case.conversation.lines:
                speaker = names.get(line.speaker, case.conversation.partner.name)
                page.append(f"> {speaker}: {line.text}\n")
        for claim in case.seen.claims:
            page.append(f"خبر شنیده‌شده: «{claim.text}»\n")
        page += [f"- **{label}**: {answers[model][case.id]}" for label, model in labels.items()]
        page.append("")
    return "\n".join(page), key


def readable(decision: Decision[DayPlan] | Decision[Utterance]) -> str:
    if decision.origin != "model":
        return "(پاسخ معتبر نداد)"
    value = decision.value
    beliefs = "".join(f" [باور: {b.confidence}]" for b in value.beliefs)
    if isinstance(value, Utterance):
        return value.text + beliefs
    steps = " ← ".join(
        " ".join(str(part) for part in action.model_dump(exclude_none=True).values())
        for action in value.actions
    )
    return f"{value.reason}{beliefs} `{steps}`"


def write_report(
    folder: Path,
    cases: list[Case],
    summaries: dict[str, dict[str, float]],
    answers: dict[str, dict[str, str]],
) -> None:
    sheet, key = blind_sheet(cases, answers)
    (folder / "blind.md").write_text(sheet, encoding="utf-8")
    for name, content in (("key", key), ("summary", summaries)):
        (folder / f"{name}.json").write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
