import json

from helpers import persona, simulate, small_town, town_header
from som.agents.llm_policy import LanguageModelPolicy
from som.agents.observation import observe
from som.agents.rule_based import RuleBasedPolicy
from som.engine.actions import DayPlan, Rest
from som.engine.state import Belief
from som.llm.providers.fake import FakeProvider
from som.llm.types import ModelRequest


class Scripted:
    """Answers with the given texts, one per call, and remembers what it was asked."""

    name = "scripted"

    def __init__(self, *answers: str) -> None:
        self._answers = list(answers)
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> str:
        self.requests.append(request)
        return self._answers.pop(0)


PEOPLE = {"ali": persona("ali"), "sara": persona("sara")}
GOOD = DayPlan(reason="-", actions=[Rest()]).model_dump_json()


def view(**goods):
    return observe(small_town(ali=goods, sara={}), PEOPLE, "ali", [])


def test_people_do_not_see_what_others_own_or_believe():
    town = small_town(ali={"food": 1}, sara={"tool": 77})
    town.claims = {"flood": "سیل می‌آید", "secret": "راز"}
    town.agents["ali"].beliefs["flood"] = Belief(heard_day=1)
    town.agents["sara"].beliefs["secret"] = Belief(heard_day=1)
    seen = observe(town, PEOPLE, "ali", [])
    text = seen.model_dump_json()
    assert seen.goods == {"food": 1}
    assert [c.id for c in seen.claims] == ["flood"]
    assert "77" not in text and "راز" not in text


def test_no_prompt_reveals_that_the_news_is_false():
    provider = Recorder(FakeProvider(7))
    simulate(town_header("rumour", days=12), LanguageModelPolicy(provider))
    about_news = [p for p in provider.prompts if "field-blight" in p]
    assert about_news
    for prompt in about_news:
        assert "is_true" not in prompt
        assert "told_to" not in prompt
        assert "rumour" not in prompt


class Recorder:
    name = "recorder"

    def __init__(self, inner: FakeProvider) -> None:
        self._inner = inner
        self.prompts: list[str] = []

    def complete(self, request: ModelRequest) -> str:
        self.prompts.append(request.system + request.prompt)
        return self._inner.complete(request)


def test_the_prompt_alone_is_enough_to_act_like_the_rules():
    header = town_header("rumour", days=12)
    fake = simulate(header, LanguageModelPolicy(FakeProvider(7)))
    rules = simulate(header, RuleBasedPolicy(7))
    assert fake.state == rules.state


def test_a_malformed_answer_is_asked_for_again():
    provider = Scripted('{"reason": "نیمه', GOOD)
    decision = LanguageModelPolicy(provider).plan_day(view())
    assert (decision.origin, decision.attempts) == ("model", 2)
    assert "<rejected_answer>" in provider.requests[1].prompt


def test_two_bad_answers_lead_to_a_safe_plan():
    fly = json.dumps({"reason": "-", "actions": [{"kind": "fly"}]})
    decision = LanguageModelPolicy(Scripted(fly, "no")).plan_day(view(food=2))
    assert decision.origin == "fallback"
    assert [a.kind for a in decision.value.actions] == ["consume", "rest"]


def test_a_fenced_answer_is_accepted():
    decision = LanguageModelPolicy(Scripted(f"```json\n{GOOD}\n```")).plan_day(view())
    assert (decision.origin, decision.attempts) == ("model", 1)
