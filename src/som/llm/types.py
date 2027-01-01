"""The little a language model provider has to do for us: text in, text out."""

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ModelRequest:
    system: str
    prompt: str
    task: Literal["plan", "speak"]


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int | None = None
    """None when the provider did not say."""
    output_tokens: int | None = None


class Provider(Protocol):
    def complete(self, request: ModelRequest) -> ModelReply: ...


class ModelStopped(Exception):
    """The run cannot go on right now. What was answered so far is kept, so it can resume."""


class QuotaExhausted(ModelStopped):
    """Today's allowance is used up."""


class ModelUnavailable(ModelStopped):
    """The service refused us or stayed unreachable."""


class ReplayMismatch(ModelStopped):
    """The code now asks something other than what was recorded."""
