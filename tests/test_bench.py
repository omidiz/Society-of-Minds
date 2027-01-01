import json

from helpers import ROOT
from som.agents.policy import Decision
from som.engine.actions import BeliefUpdate, Consume, DayPlan, Give, Move, Utterance, Work
from som.experiments.bench import blind_sheet, is_clean_persian, read_cases, score

CASES = read_cases(ROOT / "benchmarks" / "cases.jsonl")


def plan(*actions, **extra) -> Decision[DayPlan]:
    return Decision(DayPlan(reason="کار می‌کنم.", actions=actions, **extra), "model", 1)


def test_the_situations_cover_everyone():
    assert len(CASES) == len({case.id for case in CASES}) == 30
    for task in ("plan", "speak"):
        people = {case.seen.me.id for case in CASES if case.task == task}
        assert len(people) == 8
    assert any(c.my_confidence is None for case in CASES for c in case.seen.claims)


def test_a_plan_is_tested_against_the_rules():
    case = next(
        c
        for c in CASES
        if c.task == "plan" and c.seen.job == "farmer" and c.seen.location == "countryside"
    )
    result = score(
        case,
        plan(
            Work(),
            Move(to="countryside"),
            Consume(resource="food", quantity=99),
            Give(to="nobody", resource="food", quantity=1),
        ),
    )
    assert (result.proposed, result.feasible, result.unknown_references) == (4, 1, 1)


def test_invented_and_ignored_news_is_counted():
    case = next(c for c in CASES if c.task == "speak" and c.seen.claims[0].my_confidence is None)
    told = case.seen.claims[0].id
    good = Utterance(text="باور نمی‌کنم.", beliefs=[BeliefUpdate(claim=told, confidence=10)])
    result = score(case, Decision(good, "model", 2))
    assert (result.news_judged, result.news_to_judge, result.first_try) == (1, 1, False)
    invented = score(case, Decision(Utterance(text="چه خبر؟", shares=["war"]), "model", 1))
    assert (invented.news_judged, invented.unknown_references) == (0, 1)


def test_persian_is_told_from_look_alikes():
    assert is_clean_persian("سلام، امروز ۳ بار کار می‌کنم!")
    for text in ("میروم به square", "كتاب", "你好", "123"):
        assert not is_clean_persian(text)


def test_the_blind_sheet_names_no_model():
    answers = {name: {case.id: f"پاسخ {i}" for case in CASES} for i, name in enumerate("xyz")}
    answers = {f"model-{name}": value for name, value in answers.items()}
    sheet, key = blind_sheet(CASES, answers)
    assert "model-" not in sheet
    assert all(sorted(labels.values()) == sorted(answers) for labels in key.values())
    assert len({json.dumps(labels) for labels in key.values()}) > 1
