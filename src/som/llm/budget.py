"""Keeps the day's spending under a limit, across all runs on this machine."""

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from som.llm.models import ModelSpec
from som.llm.types import ModelReply, ModelRequest, Provider, QuotaExhausted

DAILY_LIMIT = 9_500
"""A little under Cloudflare's free 10,000, which resets at 00:00 UTC."""
TEMPLATE_TOKENS = 50
"""Allowance for what a service wraps around our text."""


def today() -> date:
    return datetime.now(UTC).date()


class Ledger:
    def __init__(self, path: Path, clock: Callable[[], date] = today) -> None:
        self._path = path
        self._clock = clock

    def spent_today(self) -> float:
        if not self._path.exists():
            return 0
        day = self._clock().isoformat()
        with self._path.open(encoding="utf-8") as file:
            entries = [json.loads(line) for line in file if line.strip()]
        return sum(entry["neurons"] for entry in entries if entry["day"] == day)

    def add(self, model: str, neurons: float) -> None:
        entry = {"day": self._clock().isoformat(), "model": model, "neurons": round(neurons, 3)}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(entry) + "\n")


class Budgeted:
    """Refuses a call that could, at worst, take the day over its limit."""

    def __init__(self, inner: Provider, spec: ModelSpec, ledger: Ledger, limit: float) -> None:
        self._inner = inner
        self._spec = spec
        self._ledger = ledger
        self._limit = limit

    def complete(self, request: ModelRequest) -> ModelReply:
        # A token is at least one byte, so this can only overestimate.
        longest_input = len((request.system + request.prompt).encode()) + TEMPLATE_TOKENS
        worst = self._spec.neurons(longest_input, self._spec.max_output_tokens)
        spent = self._ledger.spent_today()
        if spent + worst > self._limit:
            raise QuotaExhausted(
                f"{spent:,.0f} neurons are spent today and the next call could pass the limit of"
                f" {self._limit:,.0f}"
            )
        reply = self._inner.complete(request)
        if reply.input_tokens is None or reply.output_tokens is None:
            cost = worst
        else:
            cost = self._spec.neurons(reply.input_tokens, reply.output_tokens)
        self._ledger.add(self._spec.model, cost)
        return reply
