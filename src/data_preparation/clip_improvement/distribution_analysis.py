"""Label-separated summaries for the clip-improvement pilot."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np


def _quantiles(values: Iterable[float]) -> dict[str, float | None]:
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return {"q25": None, "q50": None, "q75": None}
    q25, q50, q75 = np.quantile(data, [0.25, 0.5, 0.75])
    return {"q25": float(q25), "q50": float(q50), "q75": float(q75)}


def summarize_peaks(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Summarize supported numeric peak fields separately by label."""
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["label"])].append(row)

    summary: dict[str, object] = {"labels": {}}
    for label in ("good", "bad"):
        label_rows = grouped.get(label, [])
        label_summary = {"peak_rows": len(label_rows)}
        for field in (
            "offset_from_proposed_hit_seconds",
            "rms_amplitude",
            "peak_to_median_ratio",
        ):
            values = [float(row[field]) for row in label_rows if row.get(field) not in (None, "")]
            label_summary[field] = _quantiles(values)
        summary["labels"][label] = label_summary
    return summary


def plot_distributions(rows: Iterable[Mapping[str, object]], output_dir) -> None:
    """Write same-scale offset and amplitude histograms for both labels."""
    import matplotlib.pyplot as plt
    from pathlib import Path

    rows = list(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for field, filename, xlabel in (
        ("offset_from_proposed_hit_seconds", "offset_distribution.png", "Offset (seconds)"),
        ("rms_amplitude", "amplitude_distribution.png", "RMS amplitude"),
    ):
        values = {
            label: np.asarray(
                [float(row[field]) for row in rows if row["label"] == label and row.get(field) not in (None, "")]
            )
            for label in ("good", "bad")
        }
        combined = np.concatenate([value for value in values.values() if value.size], dtype=float) if any(value.size for value in values.values()) else np.array([])
        if combined.size == 0:
            continue
        bins = np.linspace(float(combined.min()), float(combined.max()), 21)
        if bins[0] == bins[-1]:
            bins = np.array([bins[0] - 0.5, bins[0] + 0.5])
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.hist(values["good"], bins=bins, alpha=0.6, label="good")
        axis.hist(values["bad"], bins=bins, alpha=0.6, label="bad")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Detected peaks")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)
