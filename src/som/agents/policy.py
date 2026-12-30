"""The contract between a mind and the town. Rule-based and model-driven minds share it."""

from dataclasses import dataclass
from typing import Literal, Protocol

from som.agents.observation import Conversation, Observation
from som.engine.actions import DayPlan, Utterance


@dataclass(frozen=True)
class Decision[T]:
    value: T
    origin: Literal["rules", "model", "fallback"] = "rules"
    attempts: int = 0
    """Model calls spent on this decision."""


class Policy(Protocol):
    def plan_day(self, seen: Observation) -> Decision[DayPlan]: ...

    def speak(self, seen: Observation, conversation: Conversation) -> Decision[Utterance]: ...
