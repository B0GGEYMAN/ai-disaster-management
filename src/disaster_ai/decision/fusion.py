"""Turns per-hazard probabilities into per-town alert levels."""

import math
from dataclasses import dataclass, field

from ..config import LEVELS

# Lower probability limits for Advisory, Watch and Warning
THRESHOLDS = (0.05, 0.20, 0.50)
# Relative harm if the hazard reaches the town; a policy choice, not a measurement
SEVERITY = {"flood": 0.8, "wildfire": 0.9, "earthquake": 1.0}


def level_from_probability(p: float) -> int:
    """0 Normal, 1 Advisory, 2 Watch, 3 Warning. NaN (no data) is Advisory, never Normal."""
    if math.isnan(p):
        return 1
    return sum(p >= t for t in THRESHOLDS)


@dataclass
class TownRisk:
    town: str
    probabilities: dict[str, float]  # hazard -> probability of damaging impact, NaN if unknown
    notes: dict[str, str] = field(default_factory=dict)
    # hazard -> lowest level it may get, for a probability that rests on estimated readings
    at_least: dict[str, int] = field(default_factory=dict)

    @property
    def hazard_levels(self) -> dict[str, int]:
        return {h: max(level_from_probability(p), self.at_least.get(h, 0))
                for h, p in self.probabilities.items()}

    @property
    def score(self) -> float:
        """1 - prod(1 - p * severity) over the known hazards, treated as independent."""
        keep = 1.0
        for hazard, p in self.probabilities.items():
            if not math.isnan(p):
                keep *= 1 - p * SEVERITY[hazard]
        return 1 - keep

    @property
    def level(self) -> int:
        """Worst single hazard, one step higher if two hazards are both at Watch or above."""
        levels = sorted(self.hazard_levels.values(), reverse=True)
        top = levels[0] if levels else 0
        compound = len(levels) > 1 and levels[1] >= 2
        return min(3, top + compound)

    def as_dict(self) -> dict:
        return {"town": self.town, "level": self.level, "level_name": LEVELS[self.level],
                "score": round(self.score, 3),
                "probabilities": {h: None if math.isnan(p) else round(p, 3)
                                  for h, p in self.probabilities.items()},
                "hazard_levels": self.hazard_levels, "notes": self.notes}
