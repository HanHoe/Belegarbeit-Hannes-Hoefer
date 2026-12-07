"""Evaluate already-trained classical models on the unknown_player generalization holdout.

No retraining happens here: this loads the tuned pipelines from an existing
experiment directory and predicts on clips that were never part of
train/val/test (see tools/build_generalization_holdout.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.data_splitter import load_clip_id_list, load_split_partitions
from src.evaluation.metrics import classification_metrics
from src.models.random_forest_baseline import ACTIVE_LABELS
from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline

MODEL_NAMES = ("random_forest", "logistic_regression", "svm", "xgboost")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "results" / "epic5_real_run_xgboost_20260830")
    parser.add_argument("--holdout", type=Path, default=ROOT / "data" / "metadata" / "generalization_holdout.json")
    parser.add_argument("--eval-set", type=Path, help="JSON file containing an explicit clip-ID list")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "metadata" / "splits.json")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "metadata" / "annotations.csv")
    parser.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "features_140.csv")
    parser.add_argument("--output", "--output-dir", dest="output_dir", type=Path, default=ROOT / "results" / "generalization_holdout")
    args = parser.parse_args()

    if args.eval_set:
        holdout_ids = load_clip_id_list(args.eval_set)
    else:
        holdout = json.loads(args.holdout.read_text(encoding="utf-8"))
        holdout_ids = holdout["holdout"]
    partitions = load_split_partitions(args.splits)
    eval_set = set(holdout_ids)
    training_ids = set(partitions["train"]) | set(partitions.get("val", []))
    overlap = eval_set & training_ids
    if overlap:
        raise ValueError(f"eval-set IDs overlap train/validation: {sorted(overlap)}")

    feature_names = list(PoseFeaturePipeline().feature_names)
    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    features = pd.read_csv(args.features)
    selected_annotations = annotations[annotations["clip_id"].isin(holdout_ids)]
    selected_features = features[features["clip_id"].isin(holdout_ids)]
    subset = selected_annotations.merge(
        selected_features[["clip_id", *feature_names]],
        on="clip_id",
        how="inner",
        validate="one_to_one",
    )
    missing = set(holdout_ids) - set(subset["clip_id"])
    if missing:
        raise ValueError(f"holdout clip_id(s) missing extracted features: {sorted(missing)}")

    X = subset[feature_names]
    y_true = subset["stroke_type"].to_numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    classes_covered = sorted(subset["stroke_type"].astype(str).unique())
    classes_missing = sorted(set(ACTIVE_LABELS) - set(classes_covered))
    for model_name in MODEL_NAMES:
        pipeline_path = args.experiment_dir / f"{model_name}_nested_pipeline.joblib"
        if not pipeline_path.exists():
            pipeline_path = args.experiment_dir / f"{model_name}_tuned_pipeline.joblib"
        if not pipeline_path.exists():
            print(f"skip {model_name}: no pipeline at {pipeline_path}")
            continue
        pipeline = joblib.load(pipeline_path)
        y_pred = pipeline.predict(X)
        metrics = classification_metrics(y_true, y_pred, labels=ACTIVE_LABELS)
        report = {
            "model": model_name,
            "experiment_dir": args.experiment_dir.resolve().relative_to(ROOT).as_posix(),
            "n_holdout_clips": len(subset),
            "classes_covered": classes_covered,
            "classes_missing": classes_missing,
            "eval_set": str(args.eval_set or args.holdout),
            "metrics": metrics,
        }
        output_path = args.output_dir / f"{model_name}_report.json"
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{model_name}: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
