from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve


def save_confusion_matrix(confusion_matrix: list[list[int]] | np.ndarray, labels: list[str], output_path: str | Path) -> Path:
    """Write a deterministic confusion-matrix heatmap to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(confusion_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    fig.colorbar(im, ax=ax)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, int(matrix[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_macro_f1_comparison(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write a deterministic macro-F1 comparison chart."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["model"]).replace("_", " ").title() for row in rows]
    values = [float(row.get("test_macro_f1") or row.get("val_macro_f1") or 0.0) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"][: len(rows)])
    ax.set_ylabel("Macro-F1")
    ax.set_title("Path A vs Path B Macro-F1")
    ax.set_ylim(0.0, 1.05)
    for index, value in enumerate(values):
        ax.text(index, value + 0.02, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_roc_curve(labels: list[str], probability_map: dict[str, dict[str, Any]], output_path: str | Path) -> Path:
    """Write macro one-vs-rest ROC curves for model prediction payloads.

    Each ``probability_map`` entry must provide:
    - ``y_true``: list[str] ground-truth labels per sample
    - ``y_score``: list[list[float]] class probabilities with shape
      ``(n_samples, n_classes)`` aligned to ``labels``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    base_fpr = np.linspace(0.0, 1.0, 101)
    for model_name in sorted(probability_map):
        payload = probability_map[model_name]
        y_true = np.asarray(payload["y_true"], dtype=str)
        y_score = np.asarray(payload["y_score"], dtype=float)
        if y_score.ndim != 2:
            raise ValueError(f"ROC y_score for '{model_name}' must be 2D")
        if y_score.shape[0] != len(y_true):
            raise ValueError(
                f"ROC y_true/y_score row mismatch for '{model_name}': "
                f"{len(y_true)} != {y_score.shape[0]}"
            )
        if y_score.shape[1] != len(labels):
            raise ValueError(
                f"ROC y_score class mismatch for '{model_name}': "
                f"{y_score.shape[1]} != {len(labels)}"
            )

        tprs: list[np.ndarray] = []
        aucs: list[float] = []
        for class_index, label in enumerate(labels):
            y_binary = (y_true == label).astype(int)
            # ROC is undefined without both positive and negative samples.
            if y_binary.min() == y_binary.max():
                continue
            fpr, tpr, _ = roc_curve(y_binary, y_score[:, class_index])
            interpolated = np.interp(base_fpr, fpr, tpr)
            interpolated[0] = 0.0
            interpolated[-1] = 1.0
            tprs.append(interpolated)
            aucs.append(float(auc(fpr, tpr)))

        if not aucs:
            continue

        macro_tpr = np.mean(np.vstack(tprs), axis=0)
        macro_auc = float(np.mean(aucs))
        ax.plot(base_fpr, macro_tpr, label=f"{model_name} (AUC={macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_shap_bar_plot(rankings: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write a compact mean-absolute-SHAP bar plot."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [str(item["feature_name"]) for item in rankings]
    values = [float(item["mean_abs_shap"]) for item in rankings]
    ax.barh(names[::-1], values[::-1])
    ax.set_xlabel("Mean absolute SHAP")
    ax.set_title("Top SHAP features")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
