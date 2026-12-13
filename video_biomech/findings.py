"""Finding = one measured metric compared with a coaching reference band, plus a cue and a drill."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

VIDEO_DISCLAIMER = ("Video-derived 2D estimate from a single camera. Angles change with camera position, and the "
                    "reference bands are approximate coaching ranges, not norms. Use the results to start a coaching "
                    "conversation. They are not a medical assessment.")


@dataclass
class Rule:
    metric: str
    label: str
    unit: str
    low: float | None
    high: float | None
    cue_low: str = ""
    cue_high: str = ""
    drill_low: str = ""
    drill_high: str = ""
    why: str = ""
    view: str = "side"  # camera view the metric needs: side / front / behind / any


@dataclass
class Finding:
    metric: str
    label: str
    value: float
    unit: str
    low: float | None
    high: float | None
    status: str  # within / below / above / info / not measured
    cue: str
    drill: str
    why: str
    confidence: float
    view: str
    event_frame: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def band(self) -> str:
        if self.low is None and self.high is None:
            return "report only"
        if self.low is None:
            return f"up to {self.high:g} {self.unit}"
        if self.high is None:
            return f"{self.low:g} {self.unit} or more"
        return f"{self.low:g} to {self.high:g} {self.unit}"

    @property
    def needs_work(self) -> bool:
        return self.status in ("below", "above")


def evaluate(rule: Rule, value: float, confidence: float, event_frame: int | None = None) -> Finding:
    if value is None or not np.isfinite(value):
        return Finding(rule.metric, rule.label, float("nan"), rule.unit, rule.low, rule.high, "not measured",
                       "The joints needed for this metric were not visible enough.", "", rule.why, confidence,
                       rule.view, event_frame)
    if rule.low is None and rule.high is None:
        status, cue, drill = "info", "", ""
    elif rule.low is not None and value < rule.low:
        status, cue, drill = "below", rule.cue_low, rule.drill_low
    elif rule.high is not None and value > rule.high:
        status, cue, drill = "above", rule.cue_high, rule.drill_high
    else:
        status, cue, drill = "within", "Within the reference band. Keep it consistent under fatigue.", ""
    return Finding(rule.metric, rule.label, float(value), rule.unit, rule.low, rule.high, status, cue, drill,
                   rule.why, confidence, rule.view, event_frame)


def confidence_label(c: float) -> str:
    return "high" if c >= 0.7 else ("medium" if c >= 0.45 else "low")


def to_frame(findings: list[Finding]) -> pd.DataFrame:
    rows = []
    for f in findings:
        d = asdict(f)
        d.pop("extra")
        d["band"] = f.band
        d["confidence_label"] = confidence_label(f.confidence)
        rows.append(d)
    return pd.DataFrame(rows)


def overall_score(findings: list[Finding]) -> float:
    """Share of banded metrics inside their band (0-100). Report-only and unmeasured metrics are ignored."""
    banded = [f for f in findings if f.status in ("within", "below", "above")]
    return float(100 * np.mean([f.status == "within" for f in banded])) if banded else float("nan")
