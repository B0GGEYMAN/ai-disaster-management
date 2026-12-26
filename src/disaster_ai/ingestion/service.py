"""Connects the bus to storage: parse -> validate -> batch insert."""

import logging
import sqlite3

from .bus import Bus
from .readings import Reading, Validator


class IngestService:
    """Subscribes to ``sensors/#`` and writes accepted readings to a store."""

    MAX_WAITING = 100_000  # readings kept while the database cannot be written

    def __init__(self, bus: Bus, store, validator: Validator, batch: int = 2000):
        self.store, self.validator, self.batch = store, validator, batch
        self._buffer: list[Reading] = []
        bus.subscribe("sensors/#", self._on_message)

    def _on_message(self, topic: str, payload: str) -> None:
        try:
            reading = Reading.from_json(payload)
        except ValueError:
            self.validator.counts["malformed"] += 1
            return
        if topic != reading.topic:
            # A broker can limit an account to some topics, but it does not read the message.
            self.validator.counts["wrong_topic"] += 1
            return
        if self.validator.accept(reading):
            self._buffer.append(reading)
            if len(self._buffer) % self.batch == 0:  # after a failure: again with the next batch
                self._try_to_flush()

    def _try_to_flush(self) -> None:
        """An error must not reach the MQTT client, whose thread would end for good."""
        try:
            self.flush()
        except sqlite3.Error as exc:
            dropped = max(len(self._buffer) - self.MAX_WAITING, 0)
            del self._buffer[:dropped]
            logging.getLogger(__name__).error(
                "cannot store readings: %s; %d waiting, %d oldest dropped",
                exc, len(self._buffer), dropped)

    def flush(self) -> None:
        """Store all waiting readings. If that fails, they are kept and the error is raised."""
        self.store.insert(self._buffer)
        self._buffer = []

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.validator.counts)
