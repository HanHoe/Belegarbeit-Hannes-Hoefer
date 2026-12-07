import numpy as np
import pytest

from src.data_preparation.clip_improvement.audio_features import (
    ClipAudioFeatures,
    DetectorConfig,
    PeakFeature,
    detect_peaks,
    extract_clip_features,
)
from src.data_preparation.clip_improvement.integration import IntegrationConfig, assess_proposed_clip
from src.data_preparation.clip_improvement.peak_dump import build_dump
from src.data_preparation.clip_improvement.quality_rule import RuleThresholds, assess_quality


def test_detect_peaks_is_deterministic_and_uses_configured_spacing():
    signal = np.full(16384, 0.001)
    signal[512:560] = 1.0
    signal[8192:8240] = 2.0
    config = DetectorConfig(threshold_factor=1.5, min_seconds_between_hits=0.2)

    first = detect_peaks(signal, 8000, config)
    second = detect_peaks(signal, 8000, config)

    np.testing.assert_array_equal(first.indices, second.indices)
    np.testing.assert_allclose(first.times, second.times)
    assert len(first.indices) == 2
    assert first.threshold > 0


def test_detect_peaks_applies_absolute_rms_floor():
    signal = np.full(16384, 0.001)
    signal[512:1024] = 0.12
    signal[8192:8704] = 0.08

    detection = detect_peaks(
        signal,
        8000,
        DetectorConfig(min_rms=0.05),
    )

    assert detection.threshold == 0.05
    assert len(detection.indices) == 1


def test_extract_clip_features_reports_offset_and_secondary_peak():
    signal = np.full(16384, 0.001)
    signal[512:560] = 1.0
    signal[8192:8240] = 2.0

    features = extract_clip_features(
        signal,
        8000,
        proposed_hit_time=128 / 1000,
        window_start=0.0,
        window_end=1.5,
        config=DetectorConfig(threshold_factor=1.5, min_seconds_between_hits=0.2),
    )

    assert features.primary_peak is not None
    assert abs(features.primary_peak_offset) < 0.01
    assert features.secondary_peak_count == 1
    assert features.primary_peak.inside_clip_window


def test_zero_median_has_explicit_none_ratio():
    features = extract_clip_features(
        np.zeros(2048),
        8000,
        proposed_hit_time=0.1,
    )

    assert features.peak_count == 0
    assert features.primary_peak is None
    assert features.primary_peak_ratio is None
    assert features.start_energy_ratio is None
    assert features.end_energy_ratio is None


def test_quality_rule_accepts_at_boundary_and_rejects_just_outside():
    boundary_peak = PeakFeature(1, 0.2, 0.2, 0.3, 3.0, True)
    features = ClipAudioFeatures(
        duration_seconds=1.0,
        sample_rate=8000,
        hop_length=512,
        threshold_factor=1.2,
        min_seconds_between_hits=0.3,
        rms_threshold=0.2,
        median_rms=0.1,
        peaks=(boundary_peak,),
        primary_peak=boundary_peak,
    )
    threshold = RuleThresholds(max_primary_offset_seconds=0.2)
    assert assess_quality(features, threshold).accepted
    outside_peak = PeakFeature(1, 0.201, 0.201, 0.3, 3.0, True)
    outside = ClipAudioFeatures(**{**features.__dict__, "primary_peak": outside_peak, "peaks": (outside_peak,)})
    assert not assess_quality(outside, threshold).accepted


def test_peak_dump_writes_required_schema_and_no_peak_summary(tmp_path, monkeypatch):
    bad_dir = tmp_path / "trash"
    good_dir = tmp_path / "BH_topspin"
    bad_dir.mkdir()
    good_dir.mkdir()
    (bad_dir / "bad.mp4").touch()
    (good_dir / "good.mp4").touch()

    def fake_extract_audio(path):
        return np.zeros(2048), 8000

    monkeypatch.setattr("src.data_preparation.clip_improvement.peak_dump.extract_audio", fake_extract_audio)
    build_dump(bad_dir, good_dir, tmp_path / "output", DetectorConfig())

    import csv
    with (tmp_path / "output" / "peak_dump.csv").open(newline="", encoding="utf-8") as handle:
        assert "clip_id" in next(csv.reader(handle))
    with (tmp_path / "output" / "clip_summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["label"] for row in rows} == {"bad", "good"}
    assert {row["source_group"] for row in rows} == {"trash", "BH_topspin"}
    assert all(row["extraction_status"] == "no_peak" for row in rows)


def test_integration_fails_open_and_strict_mode_raises(monkeypatch):
    def unavailable(_):
        raise RuntimeError("no audio")

    monkeypatch.setattr("src.data_preparation.clip_improvement.integration.extract_audio", unavailable)
    result = assess_proposed_clip("clip.mp4", 0.3, 0.0, 0.6, IntegrationConfig(enabled=True))
    assert result.accepted
    assert result.reason == "audio_unavailable_fail_open"
    with pytest.raises(RuntimeError):
        assess_proposed_clip("clip.mp4", 0.3, 0.0, 0.6, IntegrationConfig(enabled=True, strict=True))
