"""The common reading format and the checks applied before anything is stored."""

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable

# variable: (unit, min, max) -- physical plausibility limits
VARIABLES = {
    "stage_m": ("m", -2.0, 30.0),
    "rain_mm": ("mm/h", 0.0, 200.0),
    "rain_day_mm": ("mm/day", 0.0, 1000.0),
    "temp_c": ("degC", -60.0, 60.0),
    "rh_pct": ("%", 0.0, 100.0),
    "wind_kmh": ("km/h", 0.0, 300.0),
    "p_pick": ("STA/LTA", 0.0, 1e6),
    "p_delay": ("s", 0.0, 60.0),
    "pv1": ("um/s", 0.0, 1e7),
    "pv2": ("um/s", 0.0, 1e7),
    "pv3": ("um/s", 0.0, 1e7),
}


@dataclass(frozen=True)
class Reading:
    sensor: str
    variable: str
    time: float  # Unix seconds, UTC
    value: float

    @property
    def topic(self) -> str:
        return f"sensors/{self.sensor}/{self.variable}"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, payload: str | bytes) -> "Reading":
        """Parse a message; raises ValueError on anything malformed."""
        try:
            d = json.loads(payload)
            if isinstance(d["time"], bool) or isinstance(d["value"], bool):
                raise ValueError("true and false are not numbers")  # float() takes them for 1 and 0
            return cls(str(d["sensor"]), str(d["variable"]), float(d["time"]), float(d["value"]))
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ValueError(f"malformed reading: {exc}") from exc


class Validator:
    """Rejects unknown sensors, implausible values, bad clocks and exact duplicates.

    ``now`` returns the present time in Unix seconds; a live service passes ``time.time``.
    ``max_age_s`` is the length of the record: nothing reads what is older.
    """

    def __init__(self, stations: dict, now: Callable[[], float], max_age_s: float,
                 max_future_s: float = 300.0):
        self.stations, self.now = stations, now
        self.max_age_s, self.max_future_s = max_age_s, max_future_s
        self._seen: set[tuple] = set()
        self.counts: Counter = Counter()

    def reason(self, r: Reading) -> str | None:
        """Why ``r`` should be rejected, or None if it is acceptable."""
        station = self.stations.get(r.sensor)
        if station is None:
            return "unknown_sensor"
        if r.variable not in VARIABLES or r.variable not in station.variables:
            return "unexpected_variable"
        if not (math.isfinite(r.value) and math.isfinite(r.time)):
            return "not_finite"
        _, lo, hi = VARIABLES[r.variable]
        if not lo <= r.value <= hi:
            return "out_of_range"
        age = self.now() - r.time
        if age < -self.max_future_s:
            return "future_timestamp"
        if age > self.max_age_s:
            return "old_timestamp"
        if (r.sensor, r.variable, r.time) in self._seen:
            return "duplicate"
        return None

    def accept(self, r: Reading) -> bool:
        why = self.reason(r)
        self.counts[why or "accepted"] += 1
        if why is None:
            self._seen.add((r.sensor, r.variable, r.time))
        return why is None
