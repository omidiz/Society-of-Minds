"""Where a run's log is kept."""

from typing import Protocol

from som.engine.events import Event


class EventStore(Protocol):
    def append(self, event: Event) -> None: ...

    def flush(self) -> None:
        """Make everything appended so far survive a crash. Called once per simulated day."""

    def finish(self, log_hash: str) -> None: ...
