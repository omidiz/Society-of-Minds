"""One run in one text file: the header, then one event per line, then the fingerprint."""

import json
from pathlib import Path

from som.engine.events import Event, canonical, log_hash
from som.experiments.runner import RunHeader


class JsonlStore:
    def __init__(self, path: Path, header: RunHeader) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("x", encoding="utf-8", newline="\n")
        self._file.write(canonical(header) + "\n")

    def append(self, event: Event) -> None:
        self._file.write(canonical(event) + "\n")

    def flush(self) -> None:
        self._file.flush()

    def finish(self, log_hash: str) -> None:
        self._file.write(json.dumps({"log_hash": log_hash}) + "\n")
        self._file.close()


def read_run(path: Path) -> tuple[RunHeader, list[Event]]:
    """Load a finished run, refusing one that is unfinished or was edited afterwards."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        expected = json.loads(lines[-1])["log_hash"]
    except (IndexError, KeyError, json.JSONDecodeError):
        raise ValueError(f"{path} is not a finished run") from None
    header = RunHeader.model_validate_json(lines[0])
    events = [Event.model_validate_json(line) for line in lines[1:-1]]
    if log_hash(header, events) != expected:
        raise ValueError(f"{path} does not match its fingerprint; it was changed or is damaged")
    return header, events
