"""Connects the bus to storage: parse -> validate -> batch insert."""

from .bus import Bus
from .readings import Reading, Validator


class IngestService:
    """Subscribes to ``sensors/#`` and writes accepted readings to a store."""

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
            if len(self._buffer) >= self.batch:
                self.flush()

    def flush(self) -> None:
        self.store.insert(self._buffer)
        self._buffer = []

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.validator.counts)
