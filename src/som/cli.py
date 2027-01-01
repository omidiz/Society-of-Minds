"""Command line.

som run     live through a scenario
som resume  continue a run that stopped, for example when the day's allowance ran out
som replay  repeat a finished run from its recording, without network or cost
som show    tell the story of a finished run
som bench   compare models on the same situations
som usage   what was spent today
"""

import argparse
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path

from pydantic import ValidationError
from yaml import YAMLError

from som.agents.llm_policy import LanguageModelPolicy
from som.engine.events import Event, log_hash
from som.experiments import bench
from som.experiments.runner import RunHeader, Simulation, rebuild
from som.experiments.scenario import load_scenario
from som.experiments.session import (
    FAKE,
    RULES,
    Spending,
    identity,
    live_provider,
    live_through,
    paid_provider,
    replay,
)
from som.llm.budget import DAILY_LIMIT, Ledger
from som.llm.cassette import Cassette, read_calls
from som.llm.models import load_models
from som.llm.providers.fake import FakeProvider
from som.llm.types import ModelStopped, ModelUnavailable, QuotaExhausted
from som.storage.jsonl import RunFolder
from som.story import tell


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="som", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--out", type=Path, default=Path("runs"), help="where runs are kept")
    shared.add_argument(
        "--limit", type=float, default=DAILY_LIMIT, help="most neurons to spend in a UTC day"
    )
    setup = argparse.ArgumentParser(add_help=False)
    setup.add_argument("--models", type=Path, default=Path("models.yaml"))
    setup.add_argument("--personas", type=Path, default=Path("personas"))

    run = commands.add_parser("run", parents=[shared, setup], help="live through a scenario")
    run.add_argument("scenario", type=Path)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--days", type=int, help="override the length of the scenario")
    run.add_argument(
        "--llm",
        default="none",
        help="none: rule-based characters; fake: an offline stand-in; or a name in models.yaml",
    )
    run.set_defaults(action=_run)

    resume = commands.add_parser("resume", parents=[shared], help="continue a stopped run")
    resume.add_argument("run", type=Path)
    resume.set_defaults(action=_resume)

    again = commands.add_parser("replay", help="repeat a finished run from its recording")
    again.add_argument("run", type=Path)
    again.set_defaults(action=_replay)

    show = commands.add_parser("show", help="check a finished run and tell its story")
    show.add_argument("run", type=Path)
    show.add_argument("--day", type=int, help="tell one day only")
    show.set_defaults(action=_show)

    compare = commands.add_parser("bench", parents=[shared, setup], help="compare models")
    compare.add_argument("names", nargs="*", help="names in models.yaml, or fake")
    compare.add_argument("--cases", type=Path, default=Path("benchmarks/cases.jsonl"))
    compare.add_argument("--first", type=int, help="only the first N situations of each kind")
    compare.add_argument("--name", default="bench", help="folder name; reuse it to continue")
    compare.add_argument(
        "--rebuild-cases", type=Path, metavar="SCENARIO", help="write the situations anew and stop"
    )
    compare.set_defaults(action=_bench)

    usage = commands.add_parser("usage", parents=[shared], help="what was spent today")
    usage.set_defaults(action=_usage)

    arguments = parser.parse_args()
    if isinstance(sys.stdout, TextIOWrapper):  # Persian must survive a redirect on Windows
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        arguments.action(arguments)
    except ModelStopped as stop:
        sys.exit(f"som: {stop}")
    except (ValueError, OSError, YAMLError) as error:  # ValidationError is a ValueError
        kind = "invalid input: " if isinstance(error, ValidationError) else ""
        sys.exit(f"som: {kind}{error}")


def _spending(arguments: argparse.Namespace) -> Spending:
    return Spending(Ledger(arguments.out / "usage.jsonl"), arguments.limit)


def _run(arguments: argparse.Namespace) -> None:
    scenario, personas = load_scenario(arguments.scenario, arguments.personas)
    if arguments.days is not None:
        if arguments.days < 1:
            raise ValueError("--days must be at least 1")
        scenario = scenario.model_copy(update={"days": arguments.days})

    mind, model = (RULES if arguments.llm == "none" else arguments.llm), None
    if mind not in (RULES, FAKE):
        models = load_models(arguments.models)
        if mind not in models:
            raise ValueError(f"unknown model {mind!r}; choose from {', '.join(models)}")
        model = models[mind]
    header = RunHeader(
        seed=arguments.seed, mind=mind, model=model, scenario=scenario, personas=personas
    )
    live = live_provider(header, _spending(arguments))  # fails early when a key is missing

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    folder = RunFolder(arguments.out / f"{scenario.name}-{mind}-s{arguments.seed}-{stamp}")
    folder.create(header)
    _finish(folder, lambda: live_through(folder, live))


def _resume(arguments: argparse.Namespace) -> None:
    folder = RunFolder(arguments.run)
    if folder.is_finished():
        raise ValueError(f"{folder.path} is already finished")
    live = live_provider(folder.header(), _spending(arguments))
    _finish(folder, lambda: live_through(folder, live))


def _finish(folder: RunFolder, work: Callable[[], Simulation]) -> None:
    try:
        simulation = work()
    except ModelStopped as stop:
        when = "after 00:00 UTC " if isinstance(stop, QuotaExhausted) else ""
        raise type(stop)(
            f"{stop}\nThe run is kept. Continue {when}with: som resume {folder.path}"
        ) from None
    _summary(simulation.header, simulation.log, folder)


def _replay(arguments: argparse.Namespace) -> None:
    print(f"identical, without asking any model\nhash     {replay(RunFolder(arguments.run))}")


def _show(arguments: argparse.Namespace) -> None:
    folder = RunFolder(arguments.run)
    header, events = folder.read()
    for line in tell(header, events, arguments.day):
        print(line)
    if arguments.day is None:
        _summary(header, events, folder)


def _usage(arguments: argparse.Namespace) -> None:
    spending = _spending(arguments)
    spent = spending.ledger.spent_today()
    print(f"{spent:,.0f} of {spending.limit:,.0f} neurons spent since 00:00 UTC on this machine")


def _bench(arguments: argparse.Namespace) -> None:
    if arguments.rebuild_cases:
        scenario, personas = load_scenario(arguments.rebuild_cases, arguments.personas)
        header = RunHeader(seed=1, mind=RULES, scenario=scenario, personas=personas)
        bench.write_cases(arguments.cases, bench.build_cases(header))
        print(f"wrote {arguments.cases}")
        return
    if not arguments.names:
        raise ValueError("name at least one model")

    cases = bench.read_cases(arguments.cases)
    if arguments.first is not None:
        cases = [
            case
            for task in ("plan", "speak")
            for case in [c for c in cases if c.task == task][: arguments.first]
        ]
    models = load_models(arguments.models)
    if unknown := set(arguments.names) - set(models) - {FAKE}:
        raise ValueError(f"unknown models: {', '.join(sorted(unknown))}")
    folder = arguments.out / arguments.name
    folder.mkdir(parents=True, exist_ok=True)

    summaries, answers = {}, {}
    for name in arguments.names:
        spec = models.get(name)
        live = FakeProvider(1) if spec is None else paid_provider(spec, _spending(arguments))
        calls = Cassette(folder / f"{name}.jsonl", identity(name, spec), live)
        mind = LanguageModelPolicy(calls)
        try:
            decisions = {case.id: bench.answer(case, mind) for case in cases}
        except ModelUnavailable as problem:
            print(f"skipped {name}: {problem}", file=sys.stderr)
            continue
        scores = [bench.score(case, decisions[case.id]) for case in cases]
        summaries[name] = bench.summarise(scores, calls, spec)
        answers[name] = {case: bench.readable(decision) for case, decision in decisions.items()}
    if not summaries:
        raise ModelUnavailable("no model could be compared")
    bench.write_report(folder, cases, summaries, answers)

    width = max(len(name) for name in summaries) + 2
    print(f"{'':24}" + "".join(f"{name:>{width}}" for name in summaries))
    for measure in next(iter(summaries.values())):
        row = "".join(f"{summary[measure]:>{width}}" for summary in summaries.values())
        print(f"{measure:24}{row}")
    print(f"\nanswers to judge without names: {folder / 'blind.md'}")


def _summary(header: RunHeader, events: list[Event], folder: RunFolder) -> None:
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
    if header.model:
        recorded = read_calls(folder.calls)
        inputs = sum(c.input_tokens or 0 for c in recorded)
        outputs = sum(c.output_tokens or 0 for c in recorded)
        print(f"tokens   {inputs:,} in, {outputs:,} out")
        print(f"neurons  {header.model.neurons(inputs, outputs):,.0f}")
    for claim in header.scenario.claims:
        beliefs = [a.beliefs[claim.id] for a in state.agents.values() if claim.id in a.beliefs]
        believers = sum((b.confidence or 0) >= 50 for b in beliefs)
        print(f"claim    {claim.id}: heard by {len(beliefs)}, believed by {believers}")
    print(f"hash     {log_hash(header, events)}")
    print(f"run      {folder.path}")
