"""Keeps every answer a model gave, so a run can be repeated or continued without asking again."""

import hashlib
import json
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from som.llm.types import ModelReply, ModelRequest, Provider, ReplayMismatch


class Recorded(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    task: str
    text: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float


class Cassette:
    """Answers from the recording where it can, and from `live` after the recording ends."""

    def __init__(self, path: Path, identity: str, live: Provider | None) -> None:
        self._path = path
        self._identity = identity
        self._live = live
        self.calls = {call.key: call for call in read_calls(path)}
        self._unused = set(self.calls)
        self.live_calls = 0

    def complete(self, request: ModelRequest) -> ModelReply:
        key = self._key(request)
        if key not in self.calls:
            self._record(key, request)
        self._unused.discard(key)
        call = self.calls[key]
        return ModelReply(call.text, call.input_tokens, call.output_tokens)

    def _record(self, key: str, request: ModelRequest) -> None:
        if self._live is None or self._unused:
            raise ReplayMismatch(
                "the recording has no answer to this question; the code, the prompts or the"
                " characters have changed since it was made"
            )
        started = time.monotonic()
        reply = self._live.complete(request)
        call = Recorded(
            key=key,
            task=request.task,
            text=reply.text,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            seconds=round(time.monotonic() - started, 3),
        )
        self.calls[key] = call
        self.live_calls += 1
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(call.model_dump_json() + "\n")

    def _key(self, request: ModelRequest) -> str:
        material = json.dumps([self._identity, request.system, request.prompt])
        return hashlib.sha256(material.encode()).hexdigest()


def read_calls(path: Path) -> list[Recorded]:
    if not path.exists():
        return []
    content = path.read_text(encoding="utf-8")
    complete, _, torn = content.rpartition("\n")
    if torn:  # the process died while writing; that answer is lost, the rest is fine
        path.write_text(complete + "\n" if complete else "", encoding="utf-8", newline="\n")
    try:
        return [Recorded.model_validate_json(line) for line in complete.splitlines() if line]
    except ValidationError:
        raise ValueError(f"{path} is damaged") from None
