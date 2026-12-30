from pathlib import Path

from som.agents.persona import Name, Persona, Traits
from som.agents.policy import Policy
from som.engine.actions import Job, Resource
from som.engine.events import Draft, Event
from som.engine.state import AgentState, TownState, apply
from som.experiments.runner import RunHeader, Simulation
from som.experiments.scenario import Rules, Scenario, load_scenario

ROOT = Path(__file__).parent.parent


def persona(who: str, job: Job = "farmer", **traits: int) -> Persona:
    values = {"sociability": 50, "generosity": 50, "ambition": 50, "skepticism": 50} | traits
    return Persona(
        id=who,
        name=Name(fa=who, en=who.title()),
        age=30,
        job=job,
        traits=Traits(**values),
        goal="-",
        background="-",
        likes="-",
        dislikes="-",
        speech="-",
    )


def small_town(**goods: dict[Resource, int]) -> TownState:
    """People standing in the square on day 1, holding the given goods."""
    return TownState(
        rules=Rules(),
        day=1,
        agents={
            who: AgentState(
                job="farmer",
                location="square",
                energy=50,
                trust={other: 50 for other in goods if other != who},
            )
            for who in goods
        },
        balances={who: dict(held) for who, held in goods.items()},
    )


def play(state: TownState, drafts: list[Draft], phase: int = 1) -> None:
    for draft in drafts:
        apply(state, Event(seq=0, day=state.day, phase=phase, **draft.model_dump()))


def town_header(name: str, seed: int = 7, days: int | None = None) -> RunHeader:
    scenario, personas = load_scenario(ROOT / "scenarios" / f"{name}.yaml", ROOT / "personas")
    if days is not None:
        scenario = Scenario(**(scenario.model_dump() | {"days": days}))
    return RunHeader(seed=seed, mind="test", scenario=scenario, personas=personas)


def simulate(header: RunHeader, policy: Policy) -> Simulation:
    simulation = Simulation(header, policy)
    simulation.run()
    return simulation
