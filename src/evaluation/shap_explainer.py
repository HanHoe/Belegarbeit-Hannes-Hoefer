from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def aggregate_shap_values(
    shap_values: list[np.ndarray] | np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """Aggregate class-wise mean-absolute SHAP values for a deterministic summary."""
    array = np.asarray(shap_values, dtype=float)
    if array.ndim == 2:
        array = array[np.newaxis, :, :]
    if array.ndim != 3:
        raise ValueError("shap_values must have shape (n_classes, n_samples, n_features) or (n_samples, n_features)")
    if len(feature_names) != array.shape[-1]:
        raise ValueError("feature_names length must match the last dimension of shap_values")

    mean_abs = np.abs(array).mean(axis=1)
    class_names = [f"class_{index}" for index in range(mean_abs.shape[0])]

    ranking = []
    for class_index, vector in enumerate(mean_abs):
        for feature_index, value in enumerate(vector):
            ranking.append({
                "class_index": int(class_index),
                "class_name": class_names[class_index],
                "feature_name": feature_names[feature_index],
                "mean_abs_shap": float(value),
            })
    ranking.sort(key=lambda item: (-item["mean_abs_shap"], item["feature_name"]))

    summaries = {
        "feature_names": list(feature_names),
        "mean_abs_shap": [list(map(float, values)) for values in mean_abs],
        "top_features": ranking[: min(len(ranking), len(feature_names))],
    }
    return summaries


def summarize_top_features(
    shap_values: list[np.ndarray] | np.ndarray,
    feature_names: list[str],
    *,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Return a compact top-feature ranking using mean absolute SHAP values."""
    summary = aggregate_shap_values(shap_values, feature_names)
    return summary["top_features"][:top_n]


def write_shap_summary(summary: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
