"""Characters driven by a language model.

The model's answer is untrusted text. It is parsed strictly, asked for once more if it is
malformed, and replaced by a dull but safe choice if it is malformed again.
"""

import json
from importlib.resources import files

from pydantic import BaseModel, ValidationError

from som.agents.observation import Conversation, Observation
from som.agents.policy import Decision
from som.engine.actions import Consume, DayPlan, Rest, Utterance
from som.llm.types import ModelRequest, Provider

ATTEMPTS = 2


def _template(name: str) -> str:
    return (files("som.agents") / "prompts" / f"{name}.fa.md").read_text(encoding="utf-8")


def _schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), ensure_ascii=False)


def _section(tag: str, content: BaseModel) -> str:
    return f"<{tag}>\n{content.model_dump_json()}\n</{tag}>"


class LanguageModelPolicy:
    def __init__(self, provider: Provider) -> None:
        self._provider = provider

    def plan_day(self, seen: Observation) -> Decision[DayPlan]:
        system = _template("plan").format(
            name=seen.me.name.fa, phases=seen.rules.phases_per_day, schema=_schema(DayPlan)
        )
        request = ModelRequest(system, _section("observation", seen), "plan")
        return self._ask(request, DayPlan, _safe_plan(seen))

    def speak(self, seen: Observation, conversation: Conversation) -> Decision[Utterance]:
        system = _template("speak").format(
            name=seen.me.name.fa,
            partner=conversation.partner.name,
            schema=_schema(Utterance),
        )
        prompt = _section("observation", seen) + "\n" + _section("conversation", conversation)
        fallback = Utterance(text="ببخشید، حواسم جای دیگری بود.")
        return self._ask(ModelRequest(system, prompt, "speak"), Utterance, fallback)

    def _ask[T: BaseModel](self, request: ModelRequest, shape: type[T], fallback: T) -> Decision[T]:
        prompt = request.prompt
        for attempt in range(1, ATTEMPTS + 1):
            reply = self._provider.complete(ModelRequest(request.system, prompt, request.task))
            try:
                return Decision(
                    shape.model_validate_json(_strip_fence(reply.text)), "model", attempt
                )
            except ValidationError as error:
                problems = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'JSON'}: {e['msg']}"
                    for e in error.errors()[:5]
                )
                prompt = (
                    f"{request.prompt}\n<rejected_answer>\n{problems}\n</rejected_answer>\n"
                    "پاسخ قبلی معتبر نبود. فقط JSON درست را برگردان."
                )
        return Decision(fallback, "fallback", ATTEMPTS)


def _strip_fence(answer: str) -> str:
    text = answer.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```")
    return text


def _safe_plan(seen: Observation) -> DayPlan:
    for dish in ("meal", "food"):
        if seen.goods.get(dish, 0) and seen.energy < seen.rules.max_energy:
            return DayPlan(
                reason="امروز نتوانستم درست تصمیم بگیرم.",
                actions=[Consume(resource=dish, quantity=1), Rest()],
            )
    return DayPlan(reason="امروز نتوانستم درست تصمیم بگیرم.", actions=[Rest()])
