"""Build the historical labeled audio peak dump."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from .audio_features import DetectorConfig, extract_audio, extract_clip_features
from .distribution_analysis import plot_distributions, summarize_peaks

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
PEAK_FIELDS = [
    "clip_id", "clip_path", "label", "source_group", "peak_index",
    "peak_time_seconds", "offset_from_proposed_hit_seconds", "rms_amplitude",
    "rms_threshold", "peak_to_median_ratio", "inside_clip_window",
    "clip_duration_seconds", "sample_rate", "hop_length", "threshold_factor",
    "min_seconds_between_hits", "detector_version",
]
SUMMARY_FIELDS = [
    "clip_id", "clip_path", "label", "source_group", "clip_duration_seconds",
    "detected_peak_count", "primary_peak_offset_seconds", "primary_peak_amplitude",
    "primary_peak_ratio", "secondary_peak_count", "start_energy_ratio",
    "end_energy_ratio", "extraction_status", "error",
]
DETECTOR_VERSION = "clip-improvement-rms-v1"


def discover_clips(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)


def clip_id(path: Path, root: Path) -> str:
    return f"{root.name}__{path.relative_to(root).with_suffix('')}".replace("\\", "/").replace("/", "__")


def analyze_clip(path: Path, root: Path, label: str, source_group: str, config: DetectorConfig):
    identifier = clip_id(path, root)
    try:
        signal, sample_rate = extract_audio(path)
        duration = len(signal) / sample_rate
        proposed_hit = min(0.3, duration)
        features = extract_clip_features(
            signal, sample_rate, proposed_hit, window_start=0.0, window_end=duration, config=config
        )
        summary = {
            "clip_id": identifier, "clip_path": str(path), "label": label, "source_group": source_group,
            "clip_duration_seconds": features.duration_seconds, "detected_peak_count": features.peak_count,
            "primary_peak_offset_seconds": features.primary_peak_offset,
            "primary_peak_amplitude": None if features.primary_peak is None else features.primary_peak.rms_amplitude,
            "primary_peak_ratio": features.primary_peak_ratio, "secondary_peak_count": features.secondary_peak_count,
            "start_energy_ratio": features.start_energy_ratio, "end_energy_ratio": features.end_energy_ratio,
            "extraction_status": "ok" if features.peak_count else "no_peak", "error": "",
        }
        rows = [
            {
                "clip_id": identifier, "clip_path": str(path), "label": label, "source_group": source_group,
                "peak_index": peak.peak_index, "peak_time_seconds": peak.peak_time_seconds,
                "offset_from_proposed_hit_seconds": peak.offset_from_proposed_hit_seconds,
                "rms_amplitude": peak.rms_amplitude, "rms_threshold": features.rms_threshold,
                "peak_to_median_ratio": peak.peak_to_median_ratio, "inside_clip_window": peak.inside_clip_window,
                "clip_duration_seconds": features.duration_seconds, "sample_rate": features.sample_rate,
                "hop_length": features.hop_length, "threshold_factor": features.threshold_factor,
                "min_seconds_between_hits": features.min_seconds_between_hits, "detector_version": DETECTOR_VERSION,
            }
            for peak in features.peaks
        ]
        return rows, summary
    except Exception as error:
        return [], {
            "clip_id": identifier, "clip_path": str(path), "label": label, "source_group": source_group,
            "clip_duration_seconds": None, "detected_peak_count": 0, "primary_peak_offset_seconds": None,
            "primary_peak_amplitude": None, "primary_peak_ratio": None, "secondary_peak_count": 0,
            "start_energy_ratio": None, "end_energy_ratio": None, "extraction_status": "error", "error": str(error),
        }


def build_dump(bad_dir: Path, good_dir: Path, output_dir: Path, config: DetectorConfig, plots: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    peak_rows, summaries = [], []
    inputs = ((bad_dir, "bad", "trash"), (good_dir, "good", "BH_topspin"))
    for root, label, source_group in inputs:
        for path in discover_clips(root):
            rows, summary = analyze_clip(path, root, label, source_group, config)
            peak_rows.extend(rows)
            summaries.append(summary)
    with (output_dir / "peak_dump.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PEAK_FIELDS)
        writer.writeheader(); writer.writerows(peak_rows)
    with (output_dir / "clip_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader(); writer.writerows(summaries)
    (output_dir / "distribution_summary.json").write_text(json.dumps(summarize_peaks(peak_rows), indent=2), encoding="utf-8")
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bad_dir": str(bad_dir), "good_dir": str(good_dir), "output_dir": str(output_dir),
        "file_counts": {"bad": sum(1 for row in summaries if row["label"] == "bad"), "good": sum(1 for row in summaries if row["label"] == "good")},
        "peak_row_count": len(peak_rows), "no_peak_count": sum(row["extraction_status"] == "no_peak" for row in summaries),
        "error_count": sum(row["extraction_status"] == "error" for row in summaries),
        "detector_version": DETECTOR_VERSION, "detector": {"threshold_factor": config.threshold_factor, "min_seconds_between_hits": config.min_seconds_between_hits, "hop_length": config.hop_length},
        "proposed_hit_inference": "Historical clips use clip-local proposed_hit_time=min(0.3,duration); this cannot reproduce the original source-video hit timestamp.",
        "warning": "good and bad labels come from folders derived from the same source-video workflow and are source-video-confounded; do not claim cross-video generalization.",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if plots:
        plot_distributions(peak_rows, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bad-dir", type=Path, required=True)
    parser.add_argument("--good-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/clip_quality_audio_pilot"))
    parser.add_argument("--threshold-factor", type=float, default=1.2)
    parser.add_argument("--min-seconds-between-hits", type=float, default=0.3)
    parser.add_argument("--hop-length", type=int, default=512)
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dump(args.bad_dir, args.good_dir, args.output_dir, DetectorConfig(args.threshold_factor, args.min_seconds_between_hits, args.hop_length), args.plots)


if __name__ == "__main__":
    main()
