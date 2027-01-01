import os
import uuid

import pytest

from helpers import town_header
from som.agents.rule_based import RuleBasedPolicy
from som.engine.events import log_hash
from som.experiments.runner import Simulation, rebuild
from som.storage import postgres
from som.storage.jsonl import RunFolder

DATABASE = os.environ.get("SOM_TEST_DATABASE_URL")


def saved_run(path, name="baseline", days=2):
    folder = RunFolder(path / "run")
    header = town_header(name, days=days)
    folder.create(header)
    simulation = Simulation(header, RuleBasedPolicy(7), [folder.store()])
    simulation.run()
    return folder, simulation


def test_a_run_folder_round_trips(tmp_path):
    folder, simulation = saved_run(tmp_path, "rumour", days=8)
    header, events = folder.read()
    assert header == simulation.header == folder.header()
    assert events == simulation.log
    assert rebuild(header, events) == simulation.state


def test_an_edited_or_unfinished_run_is_refused(tmp_path):
    folder, _ = saved_run(tmp_path)
    log = folder.path / "log.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)

    log.write_text("".join([*lines[:5], *lines[6:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        folder.read()
    log.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a finished run"):
        folder.read()


@pytest.mark.skipif(DATABASE is None, reason="SOM_TEST_DATABASE_URL is not set")
def test_a_run_in_postgres_round_trips():
    assert DATABASE is not None
    header = town_header("rumour", days=8)
    run_id = f"test-{uuid.uuid4()}"
    for _ in range(2):  # a resumed run writes its days again
        store = postgres.PostgresStore(DATABASE, run_id, header)
        simulation = Simulation(header, RuleBasedPolicy(7), [store])
        simulation.run()
    loaded_header, events = postgres.read_run(DATABASE, run_id)
    assert log_hash(loaded_header, events) == log_hash(header, simulation.log)
