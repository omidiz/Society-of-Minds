import os
import uuid

import pytest

from helpers import town_header
from som.agents.rule_based import RuleBasedPolicy
from som.engine.events import log_hash
from som.experiments.runner import Simulation, rebuild
from som.storage import jsonl, postgres

DATABASE = os.environ.get("SOM_TEST_DATABASE_URL")


def test_a_run_file_round_trips(tmp_path):
    header = town_header("rumour", days=8)
    path = tmp_path / "run.jsonl"
    simulation = Simulation(header, RuleBasedPolicy(7), [jsonl.JsonlStore(path, header)])
    simulation.run()
    loaded_header, events = jsonl.read_run(path)
    assert loaded_header == header
    assert events == simulation.log
    assert rebuild(loaded_header, events) == simulation.state


def test_an_edited_or_unfinished_run_file_is_refused(tmp_path):
    header = town_header("baseline", days=2)
    path = tmp_path / "run.jsonl"
    Simulation(header, RuleBasedPolicy(7), [jsonl.JsonlStore(path, header)]).run()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

    path.write_text("".join([*lines[:5], *lines[6:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        jsonl.read_run(path)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a finished run"):
        jsonl.read_run(path)


@pytest.mark.skipif(DATABASE is None, reason="SOM_TEST_DATABASE_URL is not set")
def test_a_run_in_postgres_round_trips():
    assert DATABASE is not None
    header = town_header("rumour", days=8)
    run_id = f"test-{uuid.uuid4()}"
    store = postgres.PostgresStore(DATABASE, run_id, header)
    simulation = Simulation(header, RuleBasedPolicy(7), [store])
    simulation.run()
    loaded_header, events = postgres.read_run(DATABASE, run_id)
    assert log_hash(loaded_header, events) == log_hash(header, simulation.log)
