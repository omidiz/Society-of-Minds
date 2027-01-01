"""Runs in PostgreSQL, where they can be queried and compared."""

from importlib.resources import files

import psycopg

from som.engine.events import Event
from som.experiments.runner import RunHeader


class PostgresStore:
    def __init__(self, url: str, run_id: str, header: RunHeader) -> None:
        self._run_id = run_id
        self._pending: list[Event] = []
        self._connection = psycopg.connect(url)
        with self._connection.transaction():
            self._connection.execute((files("som.storage") / "schema.sql").read_bytes())
            self._connection.execute(
                "INSERT INTO runs (id, header) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                (run_id, header.model_dump_json()),
            )
            # A resumed run relives its first days, so it writes them again.
            self._connection.execute("DELETE FROM events WHERE run_id = %s", (run_id,))

    def append(self, event: Event) -> None:
        self._pending.append(event)

    def flush(self) -> None:
        rows = [
            (self._run_id, e.seq, e.day, e.phase, e.type, e.agents, e.model_dump_json())
            for e in self._pending
        ]
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO events (run_id, seq, day, phase, type, agents, body)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
        self._pending.clear()

    def finish(self, log_hash: str) -> None:
        self.flush()
        with self._connection.transaction():
            self._connection.execute(
                "UPDATE runs SET log_hash = %s, finished_at = now() WHERE id = %s",
                (log_hash, self._run_id),
            )
        self._connection.close()


def read_run(url: str, run_id: str) -> tuple[RunHeader, list[Event]]:
    with psycopg.connect(url) as connection:
        run = connection.execute("SELECT header FROM runs WHERE id = %s", (run_id,)).fetchone()
        if run is None:
            raise ValueError(f"no run named {run_id!r}")
        rows = connection.execute(
            "SELECT body FROM events WHERE run_id = %s ORDER BY seq", (run_id,)
        ).fetchall()
    return RunHeader.model_validate(run[0]), [Event.model_validate(body) for (body,) in rows]
