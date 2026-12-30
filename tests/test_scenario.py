import pytest
from pydantic import ValidationError

from helpers import ROOT
from som.agents.persona import load_persona
from som.experiments.scenario import Scenario, load_scenario


def test_shipped_scenarios_and_characters_load():
    for path in sorted((ROOT / "scenarios").glob("*.yaml")):
        scenario, personas = load_scenario(path, ROOT / "personas")
        assert scenario.name == path.stem
        assert [p.id for p in personas] == scenario.characters
    assert len({load_persona(p).goal for p in (ROOT / "personas").glob("*.yaml")}) == 8


@pytest.mark.parametrize(
    "change",
    [
        {"characters": ["ali", "ali"]},
        {"days": 0},
        {"claims": [{"id": "x", "text": "-", "is_true": True, "day": 1, "told_to": ["ghost"]}]},
        {"rules": {"gravity": 9}},
    ],
)
def test_a_broken_scenario_is_refused(change):
    valid = {"name": "x", "days": 1, "characters": ["ali", "sara"]}
    Scenario(**valid)
    with pytest.raises(ValidationError):
        Scenario(**(valid | change))
