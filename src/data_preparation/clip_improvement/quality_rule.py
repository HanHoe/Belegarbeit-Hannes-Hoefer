"""Pure, conservative quality assessment for extracted clip features."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .audio_features import ClipAudioFeatures


@dataclass(frozen=True)
class RuleThresholds:
    max_primary_offset_seconds: float | None = None
    min_primary_peak_ratio: float | None = None
    max_secondary_peaks: int | None = None
    min_start_energy_ratio: float | None = None
    min_end_energy_ratio: float | None = None


@dataclass(frozen=True)
class QualityAssessment:
    accepted: bool
    reason: str
    score_or_margin: float | None
    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_quality(features: ClipAudioFeatures, thresholds: RuleThresholds) -> QualityAssessment:
    """Apply configured checks; unconfigured or missing evidence fails open."""
    values = {
        "peak_count": features.peak_count,
        "primary_peak_offset_seconds": features.primary_peak_offset,
        "primary_peak_ratio": features.primary_peak_ratio,
        "secondary_peak_count": features.secondary_peak_count,
        "start_energy_ratio": features.start_energy_ratio,
        "end_energy_ratio": features.end_energy_ratio,
    }
    checks: list[tuple[str, bool, float | None]] = []
    if thresholds.max_primary_offset_seconds is not None:
        if features.primary_peak_offset is None:
            return QualityAssessment(True, "uncertain_missing_primary_peak", None, values)
        margin = thresholds.max_primary_offset_seconds - abs(features.primary_peak_offset)
        checks.append(("primary_peak_offset_too_large", margin >= 0, margin))
    if thresholds.min_primary_peak_ratio is not None:
        if features.primary_peak_ratio is None:
            return QualityAssessment(True, "uncertain_missing_primary_ratio", None, values)
        margin = features.primary_peak_ratio - thresholds.min_primary_peak_ratio
        checks.append(("primary_peak_ratio_too_low", margin >= 0, margin))
    if thresholds.max_secondary_peaks is not None:
        margin = thresholds.max_secondary_peaks - features.secondary_peak_count
        checks.append(("too_many_secondary_peaks", margin >= 0, float(margin)))
    if thresholds.min_start_energy_ratio is not None and features.start_energy_ratio is not None:
        margin = features.start_energy_ratio - thresholds.min_start_energy_ratio
        checks.append(("start_energy_too_low", margin >= 0, margin))
    if thresholds.min_end_energy_ratio is not None and features.end_energy_ratio is not None:
        margin = features.end_energy_ratio - thresholds.min_end_energy_ratio
        checks.append(("end_energy_too_low", margin >= 0, margin))
    failures = [name for name, passed, _ in checks if not passed]
    if failures:
        margin = min(margin for name, passed, margin in checks if not passed)
        return QualityAssessment(False, failures[0], margin, values)
    if not checks:
        return QualityAssessment(True, "uncertain_no_configured_thresholds", None, values)
    return QualityAssessment(True, "accepted", min(margin for _, _, margin in checks), values)
