"""The little a language model provider has to do for us: text in, text out."""

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ModelRequest:
    system: str
    prompt: str
    task: Literal["plan", "speak"]


class Provider(Protocol):
    name: str

    def complete(self, request: ModelRequest) -> str: ...
