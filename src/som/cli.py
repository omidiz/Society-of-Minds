"""Command line: `som run` to live through a scenario, `som show` to read what happened."""

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError
from yaml import YAMLError

from som.agents.llm_policy import LanguageModelPolicy
from som.agents.policy import Policy
from som.agents.rule_based import RuleBasedPolicy
from som.engine.events import Event, log_hash
from som.experiments.runner import RunHeader, Simulation, rebuild
from som.experiments.scenario import load_scenario
from som.llm.providers.fake import FakeProvider
from som.storage.base import EventStore
from som.storage.jsonl import JsonlStore, read_run
from som.storage.postgres import PostgresStore
from som.story import tell


def main() -> None:
    parser = argparse.ArgumentParser(prog="som", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="live through a scenario")
    run.add_argument("scenario", type=Path)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--days", type=int, help="override the length of the scenario")
    run.add_argument(
        "--llm",
        choices=["none", "fake"],
        default="none",
        help="none: rule-based characters; fake: the model path with an offline stand-in",
    )
    run.add_argument("--personas", type=Path, default=Path("personas"))
    run.add_argument("--out", type=Path, default=Path("runs"))
    run.set_defaults(action=_run)

    show = commands.add_parser("show", help="check a finished run and tell its story")
    show.add_argument("run", type=Path)
    show.add_argument("--day", type=int, help="tell one day only")
    show.set_defaults(action=_show)

    arguments = parser.parse_args()
    try:
        arguments.action(arguments)
    except (ValueError, OSError, YAMLError) as error:  # ValidationError is a ValueError
        kind = "invalid input: " if isinstance(error, ValidationError) else ""
        sys.exit(f"som: {kind}{error}")


def _run(arguments: argparse.Namespace) -> None:
    scenario, personas = load_scenario(arguments.scenario, arguments.personas)
    if arguments.days is not None:
        if arguments.days < 1:
            raise ValueError("--days must be at least 1")
        scenario = scenario.model_copy(update={"days": arguments.days})

    seed: int = arguments.seed
    policy: Policy = RuleBasedPolicy(seed)
    if arguments.llm == "fake":
        policy = LanguageModelPolicy(FakeProvider(seed))
    mind = "rules" if arguments.llm == "none" else arguments.llm
    header = RunHeader(seed=seed, mind=mind, scenario=scenario, personas=personas)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    run_id = f"{scenario.name}-{mind}-s{seed}-{stamp}"
    path = arguments.out / f"{run_id}.jsonl"
    stores: list[EventStore] = [JsonlStore(path, header)]
    if url := os.environ.get("SOM_DATABASE_URL"):
        stores.append(PostgresStore(url, run_id, header))

    simulation = Simulation(header, policy, stores)
    simulation.run()
    _summary(header, simulation.log)
    print(f"log      {path}")


def _show(arguments: argparse.Namespace) -> None:
    header, events = read_run(arguments.run)
    for line in tell(header, events, arguments.day):
        print(line)
    if arguments.day is None:
        _summary(header, events)


def _summary(header: RunHeader, events: list[Event]) -> None:
    state = rebuild(header, events)
    print(f"\n{'':8}{'job':12}{'energy':>6}{'food':>6}{'meal':>6}{'wood':>6}{'tool':>6}")
    for persona in header.personas:
        me = state.agents[persona.id]
        goods = "".join(
            f"{state.held(persona.id, resource):6}" for resource in ("food", "meal", "wood", "tool")
        )
        print(f"{persona.id:8}{me.job:12}{me.energy:6}{goods}")

    counts = {kind: sum(e.type == kind for e in events) for kind in ("trade_settled", "talked")}
    calls = [e.data for e in events if e.type == "plan_made"]
    calls += [call for e in events if e.type == "talked" for call in e.data["calls"]]
    print(f"\ndays     {header.scenario.days}")
    print(f"trades   {counts['trade_settled']}")
    print(f"talks    {counts['talked']}")
    if header.mind != "rules":
        retried = sum(c["attempts"] > 1 for c in calls)
        failed = sum(c["origin"] == "fallback" for c in calls)
        print(f"calls    {sum(c['attempts'] for c in calls)}, {retried} retried, {failed} failed")
    for claim in header.scenario.claims:
        beliefs = [a.beliefs[claim.id] for a in state.agents.values() if claim.id in a.beliefs]
        believers = sum((b.confidence or 0) >= 50 for b in beliefs)
        print(f"claim    {claim.id}: heard by {len(beliefs)}, believed by {believers}")
    print(f"hash     {log_hash(header, events)}")
