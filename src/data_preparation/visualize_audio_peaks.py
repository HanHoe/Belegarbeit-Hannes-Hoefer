"""Visualize a video's audio waveform and detected table-tennis hit peaks.

Example:
    python src/data_preparation/visualize_audio_peaks.py
    python src/data_preparation/visualize_audio_peaks.py data/raw/match.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from moviepy.video.io.VideoFileClip import VideoFileClip

from clip_improvement.audio_features import (
    DetectorConfig,
    detect_peaks as detect_audio_peaks,
    extract_audio as extract_audio_track,
)


DEFAULT_THRESHOLD_FACTOR = 1.5
DEFAULT_MIN_SECONDS_BETWEEN_HITS = 0.4
DEFAULT_HOP_LENGTH = 512
MAX_WAVEFORM_POINTS = 20_000
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEO_PATH = PROJECT_ROOT / "data" / "raw" / "VH_counter_unknown_player.mp4"


def extract_audio(video_path: Path) -> tuple[np.ndarray, int]:
    """Extract a video's audio track as a mono signal."""
    return extract_audio_track(video_path)


def detect_peaks(
    signal: np.ndarray,
    sample_rate: int,
    threshold_factor: float,
    min_seconds_between_hits: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return RMS times, RMS values, peak indices, and the adaptive threshold."""
    detection = detect_audio_peaks(
        signal,
        sample_rate,
        DetectorConfig(
            threshold_factor=threshold_factor,
            min_seconds_between_hits=min_seconds_between_hits,
            hop_length=DEFAULT_HOP_LENGTH,
        ),
    )
    return detection.times, detection.rms, detection.indices, detection.threshold


def plot_audio_peaks(
    signal: np.ndarray,
    sample_rate: int,
    rms_times: np.ndarray,
    rms: np.ndarray,
    peaks: np.ndarray,
    threshold: float,
    video_path: Path,
    output_path: Path,
) -> None:
    """Save waveform and RMS peak visualizations to a PNG file."""
    duration = len(signal) / sample_rate
    sample_indices = np.linspace(
        0, len(signal) - 1, min(len(signal), MAX_WAVEFORM_POINTS), dtype=int
    )
    waveform_times = sample_indices / sample_rate
    peak_times = rms_times[peaks]

    figure, (waveform_axis, energy_axis) = plt.subplots(
        2, 1, figsize=(16, 8), sharex=True, constrained_layout=True
    )
    figure.suptitle(f"Audio peak analysis: {video_path.name}")

    waveform_axis.plot(waveform_times, signal[sample_indices], color="#4C78A8", linewidth=0.4)
    waveform_axis.set_ylabel("Amplitude")
    waveform_axis.set_title("Audio waveform")
    waveform_axis.grid(alpha=0.25)

    energy_axis.plot(rms_times, rms, color="#F58518", linewidth=1.0, label="RMS energy")
    energy_axis.axhline(
        threshold,
        color="#E45756",
        linestyle="--",
        linewidth=1.0,
        label=f"Threshold ({threshold:.4f})",
    )
    energy_axis.scatter(
        peak_times,
        rms[peaks],
        color="#54A24B",
        s=24,
        zorder=3,
        label=f"Detected hits ({len(peaks)})",
    )
    for peak_time in peak_times:
        waveform_axis.axvline(peak_time, color="#54A24B", alpha=0.35, linewidth=0.8)
        energy_axis.axvline(peak_time, color="#54A24B", alpha=0.35, linewidth=0.8)

    energy_axis.set_xlim(0, duration)
    energy_axis.set_xlabel("Time (seconds)")
    energy_axis.set_ylabel("RMS energy")
    energy_axis.set_title("Hit detection")
    energy_axis.grid(alpha=0.25)
    energy_axis.legend(loc="upper right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a video's audio waveform and detected table-tennis hit peaks."
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=DEFAULT_VIDEO_PATH,
        help=f"Path to the input video file (default: {DEFAULT_VIDEO_PATH})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output PNG path (default: next to the video)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD_FACTOR,
        help=f"Peak threshold factor times median RMS (default: {DEFAULT_THRESHOLD_FACTOR})",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=DEFAULT_MIN_SECONDS_BETWEEN_HITS,
        help=(
            "Minimum seconds between detected peaks "
            f"(default: {DEFAULT_MIN_SECONDS_BETWEEN_HITS})"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Video file not found: {args.video}")
    if args.threshold <= 0:
        raise SystemExit("--threshold must be greater than zero.")
    if args.min_distance <= 0:
        raise SystemExit("--min-distance must be greater than zero.")

    output_path = args.output or args.video.with_name(f"{args.video.stem}_audio_peaks.png")
    print(f"Extracting audio from: {args.video}")
    signal, sample_rate = extract_audio(args.video)
    rms_times, rms, peaks, threshold = detect_peaks(
        signal, sample_rate, args.threshold, args.min_distance
    )
    plot_audio_peaks(
        signal,
        sample_rate,
        rms_times,
        rms,
        peaks,
        threshold,
        args.video,
        output_path,
    )
    peak_times = ", ".join(f"{time:.2f}s" for time in rms_times[peaks])
    print(f"Detected {len(peaks)} peak(s): {peak_times or 'none'}")
    print(f"Saved visualization: {output_path}")


if __name__ == "__main__":
    main()