"""One run in one folder.

`header.json` says what was started, `calls.jsonl` holds every answer a model gave, and
`log.jsonl` is the log: the header, one event per line, and the fingerprint once finished.
"""

import json
from pathlib import Path

from som.engine.events import Event, canonical, log_hash
from som.experiments.runner import RunHeader


class RunFolder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls = path / "calls.jsonl"
        self._header = path / "header.json"
        self._log = path / "log.jsonl"

    def create(self, header: RunHeader) -> None:
        self.path.mkdir(parents=True)
        self._header.write_text(canonical(header) + "\n", encoding="utf-8", newline="\n")

    def header(self) -> RunHeader:
        return RunHeader.model_validate_json(self._header.read_text(encoding="utf-8"))

    def is_finished(self) -> bool:
        return self._log.exists() and self._fingerprint() is not None

    def store(self) -> "JsonlStore":
        """Write the log from the start. A resumed run relives its first days from the calls."""
        return JsonlStore(self._log, self.header())

    def read(self) -> tuple[RunHeader, list[Event]]:
        """Load a finished run, refusing one that is unfinished or was edited afterwards."""
        expected = self._fingerprint() if self._log.exists() else None
        if expected is None:
            raise ValueError(f"{self.path} is not a finished run")
        lines = self._lines()
        header = RunHeader.model_validate_json(lines[0])
        events = [Event.model_validate_json(line) for line in lines[1:-1]]
        if log_hash(header, events) != expected:
            raise ValueError(
                f"{self.path} does not match its fingerprint; it was changed or is damaged"
            )
        return header, events

    def _lines(self) -> list[str]:
        return self._log.read_text(encoding="utf-8").splitlines()

    def _fingerprint(self) -> str | None:
        try:
            return json.loads(self._lines()[-1])["log_hash"]
        except (IndexError, KeyError, json.JSONDecodeError):
            return None


class JsonlStore:
    def __init__(self, path: Path, header: RunHeader) -> None:
        self._file = path.open("w", encoding="utf-8", newline="\n")
        self._file.write(canonical(header) + "\n")

    def append(self, event: Event) -> None:
        self._file.write(canonical(event) + "\n")

    def flush(self) -> None:
        self._file.flush()

    def finish(self, log_hash: str) -> None:
        self._file.write(json.dumps({"log_hash": log_hash}) + "\n")
        self._file.close()
