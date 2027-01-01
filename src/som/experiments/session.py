"""Starts, continues and repeats runs kept in a folder."""

import os
from dataclasses import dataclass

from som.agents.llm_policy import LanguageModelPolicy
from som.agents.policy import Policy
from som.agents.rule_based import RuleBasedPolicy
from som.engine.events import log_hash
from som.experiments.runner import RunHeader, Simulation
from som.llm.budget import Budgeted, Ledger
from som.llm.cassette import Cassette
from som.llm.models import ModelSpec
from som.llm.providers.fake import FakeProvider
from som.llm.providers.openai_compatible import OpenAICompatibleProvider
from som.llm.types import Provider
from som.storage.base import EventStore
from som.storage.jsonl import RunFolder
from som.storage.postgres import PostgresStore

RULES = "rules"
FAKE = "fake"


@dataclass(frozen=True)
class Spending:
    ledger: Ledger
    limit: float


def live_provider(header: RunHeader, spending: Spending) -> Provider:
    if header.model is None:
        return FakeProvider(header.seed)
    return paid_provider(header.model, spending)


def paid_provider(model: ModelSpec, spending: Spending) -> Provider:
    return Budgeted(OpenAICompatibleProvider(model), model, spending.ledger, spending.limit)


def identity(mind: str, model: ModelSpec | None) -> str:
    """What must stay the same for a recorded answer to still count as this model's answer."""
    return mind if model is None else f"{mind} {model.model_dump_json()}"


def _policy(header: RunHeader, folder: RunFolder, live: Provider | None) -> Policy:
    if header.mind == RULES:
        return RuleBasedPolicy(header.seed)
    return LanguageModelPolicy(Cassette(folder.calls, identity(header.mind, header.model), live))


def live_through(folder: RunFolder, live: Provider | None) -> Simulation:
    """Run from day one. Days already answered come from the recording and cost nothing."""
    header = folder.header()
    policy = _policy(header, folder, live)
    stores: list[EventStore] = [folder.store()]
    if url := os.environ.get("SOM_DATABASE_URL"):
        stores.append(PostgresStore(url, folder.path.name, header))
    simulation = Simulation(header, policy, stores)
    simulation.run()
    return simulation


def replay(folder: RunFolder) -> str:
    """Repeat a finished run from its recording alone and return the matching fingerprint."""
    header, events = folder.read()
    simulation = Simulation(header, _policy(header, folder, None))
    simulation.run()
    expected, actual = log_hash(header, events), log_hash(header, simulation.log)
    if actual != expected:
        raise ValueError(f"the replay differs: expected {expected}, got {actual}")
    return actual
