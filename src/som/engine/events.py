"""The event log is the only way the town changes, and the only thing we store."""

import hashlib
import json
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from som.engine.actions import Resource

EventType = Literal[
    "genesis",
    "day_started",
    "claim_introduced",
    "plan_made",
    "belief_changed",
    "moved",
    "worked",
    "job_changed",
    "consumed",
    "rested",
    "offer_posted",
    "trade_settled",
    "offer_closed",
    "gave",
    "talked",
    "rejected",
    "night_fell",
]

SOURCE = "source"
"""Where new goods enter the town. It runs negative, so all accounts always sum to zero."""
SINK = "sink"
"""Where used-up goods end."""


class Transfer(BaseModel):
    model_config = ConfigDict(frozen=True)

    origin: str
    target: str
    resource: Resource
    quantity: int


class TrustChange(BaseModel):
    model_config = ConfigDict(frozen=True)

    who: str
    toward: str
    delta: int


class Draft(BaseModel):
    """Something the engine decided, not yet placed in the log."""

    model_config = ConfigDict(frozen=True)

    type: EventType
    agents: list[str] = []
    """Who took part, and therefore who may remember it."""
    transfers: list[Transfer] = []
    energy: dict[str, int] = {}
    trust: list[TrustChange] = []
    data: dict[str, Any] = {}


class Event(Draft):
    seq: int
    day: int
    phase: int


def canonical(value: BaseModel) -> str:
    return json.dumps(
        value.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def log_hash(header: BaseModel, events: Iterable[Event]) -> str:
    """Fingerprint of a whole run. Two runs are the same run if and only if this matches."""
    digest = hashlib.sha256(canonical(header).encode())
    for event in events:
        digest.update(b"\n" + canonical(event).encode())
    return digest.hexdigest()
