"""Shared audio extraction and RMS peak features for clip-quality analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import tempfile
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
from moviepy.video.io.VideoFileClip import VideoFileClip
from scipy.signal import find_peaks


@dataclass(frozen=True)
class DetectorConfig:
    threshold_factor: float = 1.2
    min_seconds_between_hits: float = 0.3
    hop_length: int = 512
    min_rms: float = 0.0


@dataclass(frozen=True)
class PeakDetection:
    times: np.ndarray
    rms: np.ndarray
    indices: np.ndarray
    threshold: float
    median_rms: float
    sample_rate: int
    hop_length: int


@dataclass(frozen=True)
class PeakFeature:
    peak_index: int
    peak_time_seconds: float
    offset_from_proposed_hit_seconds: float
    rms_amplitude: float
    peak_to_median_ratio: float | None
    inside_clip_window: bool


@dataclass(frozen=True)
class ClipAudioFeatures:
    duration_seconds: float
    sample_rate: int
    hop_length: int
    threshold_factor: float
    min_seconds_between_hits: float
    rms_threshold: float
    median_rms: float
    peaks: tuple[PeakFeature, ...] = field(default_factory=tuple)
    primary_peak: PeakFeature | None = None
    secondary_peak_count: int = 0
    start_energy_ratio: float | None = None
    end_energy_ratio: float | None = None

    @property
    def peak_count(self) -> int:
        return len(self.peaks)

    @property
    def primary_peak_offset(self) -> float | None:
        return None if self.primary_peak is None else self.primary_peak.offset_from_proposed_hit_seconds

    @property
    def primary_peak_ratio(self) -> float | None:
        return None if self.primary_peak is None else self.primary_peak.peak_to_median_ratio


def extract_audio(video_path: str | Path) -> tuple[np.ndarray, int]:
    """Extract a video's audio as mono samples and native sample rate."""
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_file.close()
    try:
        with VideoFileClip(str(video_path)) as video:
            if video.audio is None:
                raise ValueError("The video has no audio track.")
            video.audio.write_audiofile(temp_file.name, logger=None)
        return librosa.load(temp_file.name, mono=True, sr=None)
    finally:
        if os.path.exists(temp_file.name):
            os.remove(temp_file.name)


def detect_peaks(
    signal: Sequence[float] | np.ndarray,
    sample_rate: int,
    config: DetectorConfig = DetectorConfig(),
) -> PeakDetection:
    """Compute RMS and detect peaks using the cutter's configurable convention."""
    if sample_rate <= 0 or config.hop_length <= 0:
        raise ValueError("sample_rate and hop_length must be positive")
    if config.threshold_factor <= 0 or config.min_seconds_between_hits <= 0:
        raise ValueError("threshold_factor and min_seconds_between_hits must be positive")
    if config.min_rms < 0:
        raise ValueError("min_rms must be non-negative")

    rms = librosa.feature.rms(
        y=np.asarray(signal, dtype=float), hop_length=config.hop_length
    )[0]
    times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sample_rate, hop_length=config.hop_length
    )
    median_rms = float(np.median(rms)) if len(rms) else 0.0
    threshold = max(median_rms * config.threshold_factor, config.min_rms)
    min_distance_frames = max(
        1, int(config.min_seconds_between_hits * sample_rate / config.hop_length)
    )
    peaks, _ = find_peaks(rms, height=threshold, distance=min_distance_frames)
    return PeakDetection(
        times=times,
        rms=rms,
        indices=peaks,
        threshold=float(threshold),
        median_rms=median_rms,
        sample_rate=sample_rate,
        hop_length=config.hop_length,
    )


def _ratio(value: float, median_rms: float) -> float | None:
    if median_rms <= np.finfo(float).eps:
        return None
    return float(value / median_rms)


def _mean_energy(rms: np.ndarray, start: int, end: int) -> float:
    if start >= end:
        return 0.0
    return float(np.mean(rms[start:end]))


def extract_clip_features(
    signal: Sequence[float] | np.ndarray,
    sample_rate: int,
    proposed_hit_time: float,
    *,
    window_start: float = 0.0,
    window_end: float | None = None,
    config: DetectorConfig = DetectorConfig(),
) -> ClipAudioFeatures:
    """Extract peaks and auditable clip-local features around a proposed hit."""
    detection = detect_peaks(signal, sample_rate, config)
    duration = len(signal) / sample_rate
    window_end = duration if window_end is None else window_end
    peaks = tuple(
        PeakFeature(
            peak_index=int(index),
            peak_time_seconds=float(detection.times[index]),
            offset_from_proposed_hit_seconds=float(detection.times[index] - proposed_hit_time),
            rms_amplitude=float(detection.rms[index]),
            peak_to_median_ratio=_ratio(float(detection.rms[index]), detection.median_rms),
            inside_clip_window=window_start <= detection.times[index] <= window_end,
        )
        for index in detection.indices
    )
    window_peaks = tuple(peak for peak in peaks if peak.inside_clip_window)
    primary = min(
        window_peaks,
        key=lambda peak: abs(peak.offset_from_proposed_hit_seconds),
        default=None,
    )
    secondary_count = max(0, len(window_peaks) - (1 if primary is not None else 0))
    baseline = detection.median_rms
    start_energy = _mean_energy(detection.rms, 0, max(1, len(detection.rms) // 10))
    end_energy = _mean_energy(detection.rms, max(0, len(detection.rms) * 9 // 10), len(detection.rms))
    return ClipAudioFeatures(
        duration_seconds=float(duration),
        sample_rate=sample_rate,
        hop_length=config.hop_length,
        threshold_factor=config.threshold_factor,
        min_seconds_between_hits=config.min_seconds_between_hits,
        rms_threshold=detection.threshold,
        median_rms=baseline,
        peaks=peaks,
        primary_peak=primary,
        secondary_peak_count=secondary_count,
        start_energy_ratio=None if baseline <= np.finfo(float).eps else start_energy / baseline,
        end_energy_ratio=None if baseline <= np.finfo(float).eps else end_energy / baseline,
    )
