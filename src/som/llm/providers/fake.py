"""An offline stand-in for a language model.

It reads the same prompt a real model would get, answers with the rule-based policy, and
now and then answers badly, so the whole path is exercised without network or cost.
"""

import hashlib
import re

from som.agents.observation import Conversation, Observation
from som.agents.rule_based import RuleBasedPolicy
from som.llm.types import ModelReply, ModelRequest


class FakeProvider:
    def __init__(self, seed: int, malformed_percent: int = 5) -> None:
        self._mind = RuleBasedPolicy(seed)
        self._malformed_percent = malformed_percent

    def complete(self, request: ModelRequest) -> ModelReply:
        seen = Observation.model_validate_json(_read(request.prompt, "observation"))
        if request.task == "plan":
            answer = self._mind.plan_day(seen).value.model_dump_json()
        else:
            conversation = Conversation.model_validate_json(_read(request.prompt, "conversation"))
            answer = self._mind.speak(seen, conversation).value.model_dump_json()
        retrying = "<rejected_answer>" in request.prompt
        lot = int.from_bytes(hashlib.sha256(request.prompt.encode()).digest()[:4]) % 100
        if lot < self._malformed_percent and not retrying:
            answer = answer[: len(answer) // 2]
        return ModelReply(answer)


def _read(prompt: str, tag: str) -> str:
    found = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", prompt, re.DOTALL)
    if found is None:
        raise ValueError(f"the prompt has no <{tag}> section")
    return found.group(1)
