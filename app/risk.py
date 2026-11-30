from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiskThresholds:

    high: float = 60.0
    low: float = 80.0

    def __post_init__(self):

        if not 0 < self.high < self.low <= 100:
            raise ValueError(
                "Invalid academic risk thresholds."
            )


DEFAULT_THRESHOLDS = RiskThresholds()


def classify_risk(score, thresholds=DEFAULT_THRESHOLDS):
    """Classify a predicted examination score."""

    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(
            "Score must be between 0 and 100."
        )

    if score < thresholds.high:
        return "High"

    if score < thresholds.low:
        return "Moderate"

    return "Low"