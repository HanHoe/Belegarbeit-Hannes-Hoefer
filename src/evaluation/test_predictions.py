from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset.data_splitter import load_split_partitions
from src.dataset.stroke_dataset import StrokeTemporalDataset
from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
from src.models.tcn import build_tcn


def validate_prediction_records(
    records: Sequence[dict[str, Any]],
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate stable per-clip prediction records and return a normalized list."""
    ordered_labels = [str(label) for label in labels]
    if len(set(ordered_labels)) != len(ordered_labels):
        raise ValueError("labels must be unique")

    normalized: list[dict[str, Any]] = []
    for record in records:
        clip_id = str(record["clip_id"])
        y_true = str(record["y_true"])
        y_pred = str(record["y_pred"])
        if y_true not in ordered_labels:
            raise ValueError(f"Unknown y_true label for clip '{clip_id}': {y_true}")
        if y_pred not in ordered_labels:
            raise ValueError(f"Unknown y_pred label for clip '{clip_id}': {y_pred}")
        proba = {str(label): float(value) for label, value in record["proba"].items()}
        if set(proba) != set(ordered_labels):
            raise ValueError(f"Probability map for clip '{clip_id}' must span all labels")
        total = float(sum(proba.values()))
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Probability map for clip '{clip_id}' does not sum to 1.0")
        normalized.append(
            {
                "clip_id": clip_id,
                "y_true": y_true,
                "y_pred": y_pred,
                "proba": {label: proba[label] for label in ordered_labels},
            }
        )
    return normalized


def _resolve_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_test_ids(root: Path, split_path: str | Path = "data/metadata/splits.json") -> list[str]:
    return load_split_partitions(root / split_path)["test"]


def _feature_matrix(root: Path) -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(root / "data/processed/features_140.csv")
    feature_names = list(PoseFeaturePipeline().feature_names)
    return features, feature_names


def replay_svm_predictions(
    pipeline_path: str | Path,
    *,
    feature_names: Sequence[str] | None = None,
    split_path: str | Path = "data/metadata/splits.json",
    annotations_path: str | Path = "data/metadata/annotations.csv",
    features_path: str | Path = "data/processed/features_140.csv",
    labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Replay the saved SVM pipeline on the canonical test partition."""
    root = _resolve_root()
    pipeline = joblib.load(root / pipeline_path if not Path(pipeline_path).is_absolute() else Path(pipeline_path))
    feature_names = [str(name) for name in (feature_names or PoseFeaturePipeline().feature_names)]
    labels = list(labels or [str(name) for name in pipeline.classes_])

    annotations = pd.read_csv(root / annotations_path, dtype=str).fillna("")
    feature_frame = pd.read_csv(root / features_path)
    ordered_ids = load_split_partitions(root / split_path)["test"]

    joined = annotations[["clip_id", "stroke_type"]].merge(
        feature_frame[["clip_id", *feature_names]],
        on="clip_id",
        how="inner",
        validate="one_to_one",
    )
    subset = joined[joined["clip_id"].isin(ordered_ids)].copy()
    subset = subset.set_index("clip_id").loc[ordered_ids].reset_index()
    X_test = subset[feature_names]
    model_labels = [str(label) for label in pipeline.classes_]
    mapping = {label: index for index, label in enumerate(model_labels)}
    scores = pipeline.predict_proba(X_test)

    records: list[dict[str, Any]] = []
    for index, clip_id in enumerate(ordered_ids):
        proba_map = {
            label: float(scores[index, mapping[label]])
            for label in labels
            if label in mapping
        }
        if len(proba_map) != len(labels):
            raise ValueError(f"Probability map incomplete for clip '{clip_id}'")
        y_pred = max(proba_map, key=proba_map.get)
        records.append(
            {
                "clip_id": clip_id,
                "y_true": str(subset.iloc[index]["stroke_type"]),
                "y_pred": y_pred,
                "proba": {label: proba_map[label] for label in labels},
            }
        )
    return validate_prediction_records(records, labels)


def replay_tcn_predictions(
    checkpoint_path: str | Path,
    *,
    annotations_path: str | Path = "data/metadata/annotations.csv",
    split_path: str | Path = "data/metadata/splits.json",
    device: str = "cpu",
    labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Replay the saved TCN on the canonical test partition."""
    root = _resolve_root()
    checkpoint_path = root / checkpoint_path if not Path(checkpoint_path).is_absolute() else Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    labels = [str(label) for label in (labels or checkpoint["labels"])]
    config = checkpoint["config"]
    model = build_tcn(len(labels), config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ordered_ids = load_split_partitions(root / split_path)["test"]
    annotations = pd.read_csv(root / annotations_path, dtype=str).fillna("")
    annotations = annotations[annotations["clip_id"].isin(ordered_ids)].copy()
    annotations = annotations.set_index("clip_id").loc[ordered_ids].reset_index()

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for _, row in annotations.iterrows():
            clip_id = str(row["clip_id"])
            dataset = StrokeTemporalDataset(
                annotations[[column for column in ("clip_id", "stroke_type", "pose_path", "source_fps") if column in annotations.columns]],
                split_ids=[clip_id],
                label_to_idx={label: index for index, label in enumerate(labels)},
                sequence_config=config["sequence"],
            )
            loader = DataLoader(dataset, batch_size=1, shuffle=False)
            sequences, _ = next(iter(loader))
            logits = model(sequences.to(device))
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            proba_map = {label: float(probabilities[index]) for index, label in enumerate(labels)}
            records.append(
                {
                    "clip_id": clip_id,
                    "y_true": str(row["stroke_type"]),
                    "y_pred": max(proba_map, key=proba_map.get),
                    "proba": proba_map,
                }
            )
    return validate_prediction_records(records, labels)
