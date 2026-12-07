"""Opt-in cutter adapter for audio quality decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio_features import DetectorConfig, extract_audio, extract_clip_features
from .quality_rule import QualityAssessment, RuleThresholds, assess_quality


@dataclass(frozen=True)
class IntegrationConfig:
    enabled: bool = False
    strict: bool = False
    decision_only: bool = True
    detector: DetectorConfig = DetectorConfig()
    thresholds: RuleThresholds = RuleThresholds()


def assess_proposed_clip(
    video_path: str,
    hit_time: float,
    start: float,
    end: float,
    config: IntegrationConfig = IntegrationConfig(),
    audio: tuple[np.ndarray, int] | None = None,
) -> QualityAssessment:
    """Assess a cutter proposal; disabled/unavailable audio fails open."""
    if not config.enabled:
        return QualityAssessment(True, "disabled", None, {"enabled": False})
    try:
        signal, sample_rate = audio if audio is not None else extract_audio(video_path)
        features = extract_clip_features(
            signal, sample_rate, hit_time, window_start=start, window_end=end, config=config.detector
        )
        return assess_quality(features, config.thresholds)
    except Exception as error:
        if config.strict:
            raise
        return QualityAssessment(True, "audio_unavailable_fail_open", None, {"error": str(error)})
