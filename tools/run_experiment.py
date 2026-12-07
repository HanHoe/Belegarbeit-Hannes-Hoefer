"""Run the complete real-data experiment.

Usage:
    python tools/run_experiment.py

The command performs train-only five-fold tuning, candidate selection, and one
guarded test evaluation for Random Forest, Logistic Regression, RBF-SVM, and
XGBoost. Legacy splits with a ``val`` partition use validation-based selection.
Fold files without ``val`` (for example ``A_fold{k}.json``) use nested blocked
CV: selection by mean inner-CV macro F1, then one evaluation on the outer test
fold. Results are written as JSON/Joblib artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.annotation_loader import AnnotationLoader
from src.dataset.data_splitter import blocked_index_folds, load_clip_id_list
from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
from src.models.cross_validation_tuning import (
    evaluate_selected_model_on_test,
    tune_models_with_cross_validation,
    tune_models_with_nested_cv,
)
from src.models.random_forest_baseline import ACTIVE_LABELS, EXPECTED_FEATURE_COUNT


DEFAULT_OUTPUT = ROOT / "results" / "epic5_real_run"
DEFAULT_ANNOTATIONS = ROOT / "data" / "metadata" / "annotations.csv"
DEFAULT_FEATURES = ROOT / "data" / "processed" / "features_140.csv"
DEFAULT_SPLITS = ROOT / "data" / "metadata" / "splits.json"
HOLDOUT_PREFIX = "data/processed/clips/unknown_player/"


def _load_config() -> dict[str, Any]:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded if isinstance(loaded, dict) else {}


def _ordered_frame(frame: pd.DataFrame, split_ids: list[str]) -> pd.DataFrame:
    subset = frame[frame["clip_id"].isin(split_ids)].copy()
    return subset.set_index("clip_id").loc[split_ids].reset_index()


def _partition(frame: pd.DataFrame, split_ids: list[str], feature_names: list[str]):
    subset = _ordered_frame(frame, split_ids)
    return subset[feature_names], subset["stroke_type"].to_numpy()


def _prepare_run_data(
    annotations: pd.DataFrame,
    features: pd.DataFrame,
    splits: dict[str, Any],
    eval_ids: list[str],
    feature_names: list[str],
) -> tuple[pd.DataFrame, dict[str, list[str]], set[str]]:
    required = {"train", "test"}
    if not required.issubset(splits):
        raise ValueError(f"splits must contain {sorted(required)}")
    split_names = [name for name in ("train", "val", "test") if name in splits]
    split_ids = {name: [str(clip_id) for clip_id in splits[name]] for name in split_names}
    assigned = [clip_id for name in split_ids for clip_id in split_ids[name]]
    if len(assigned) != len(set(assigned)):
        raise ValueError("split clip IDs must be unique across train/val/test")

    annotation_frame = annotations.copy()
    annotation_frame["clip_id"] = annotation_frame["clip_id"].astype(str)
    holdout_paths = (
        annotation_frame["video_path"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )
    holdout_ids = set(annotation_frame.loc[holdout_paths.str.startswith(HOLDOUT_PREFIX), "clip_id"])
    if holdout_ids & set(assigned):
        raise ValueError(f"Unknown-player holdout IDs appear in splits: {sorted(holdout_ids & set(assigned))}")

    eval_ids = [str(clip_id) for clip_id in eval_ids]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("eval-set clip IDs must be unique")
    if eval_ids and not set(eval_ids).issubset(split_ids["test"]):
        raise ValueError("eval-set IDs must be a subset of the test partition")
    selected_ids = set(assigned) | set(eval_ids)
    missing_annotations = sorted(selected_ids - set(annotation_frame["clip_id"]))
    if missing_annotations:
        raise ValueError(f"Split/eval clip IDs missing from annotations: {missing_annotations[:10]}")

    feature_frame = features.copy()
    feature_frame["clip_id"] = feature_frame["clip_id"].astype(str)
    missing_features = sorted(selected_ids - set(feature_frame["clip_id"]))
    if missing_features:
        raise ValueError(f"Split/eval clip IDs missing extracted features: {missing_features[:10]}")

    selected_annotations = annotation_frame[annotation_frame["clip_id"].isin(selected_ids)]
    selected_features = feature_frame.loc[
        feature_frame["clip_id"].isin(selected_ids), ["clip_id", *feature_names]
    ]
    joined = selected_annotations.merge(
        selected_features,
        on="clip_id",
        how="inner",
        validate="one_to_one",
    )
    return joined, split_ids, holdout_ids


def _validate_legacy_split_coverage(
    annotations: pd.DataFrame,
    split_ids: dict[str, list[str]],
) -> None:
    assigned = set().union(*(set(ids) for ids in split_ids.values()))
    if "angle" in annotations.columns:
        expected = set(
            annotations.loc[annotations["angle"] == "angle_1", "clip_id"].astype(str)
        )
    else:
        holdout_paths = (
            annotations["video_path"]
            .astype(str)
            .str.replace("\\", "/", regex=False)
            .str.casefold()
        )
        expected = set(
            annotations.loc[~holdout_paths.str.startswith(HOLDOUT_PREFIX), "clip_id"].astype(str)
        )
    if assigned != expected:
        raise ValueError(
            "Default legacy split must completely partition angle_1 clips; "
            f"missing={sorted(expected - assigned)}, extra={sorted(assigned - expected)}"
        )


def _write_run_metadata(
    output_dir: Path,
    split_path: Path,
    split_ids: dict[str, list[str]],
    seed: int,
) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
    payload = {
        "git_commit": commit,
        "seed": seed,
        "split_file": str(split_path),
        "split_file_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "id_counts": {name: len(split_ids[name]) for name in ("train", "val", "test") if name in split_ids},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--eval-set", type=Path, help="JSON file containing an explicit clip-ID list")
    parser.add_argument("--seed", type=int, help="Split rotation seed recorded in run metadata")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--mirror-augmentation", action="store_true", help="append a mirrored training copy while leaving validation and test data untouched")
    args = parser.parse_args()

    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new directory; test evaluation is intentionally single-use."
        )

    feature_names = list(PoseFeaturePipeline().feature_names)
    if len(feature_names) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_FEATURE_COUNT} features, got {len(feature_names)}")

    annotations = AnnotationLoader(
        args.annotations if args.annotations.is_absolute() else ROOT / args.annotations,
        project_root=ROOT,
        poses_dir=ROOT / "data" / "poses",
        active_labels=ACTIVE_LABELS,
    ).load()
    features_path = args.features if args.features.is_absolute() else ROOT / args.features
    splits_path = args.splits or DEFAULT_SPLITS
    splits_path = splits_path if splits_path.is_absolute() else ROOT / splits_path
    features = pd.read_csv(features_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    eval_ids = load_clip_id_list(args.eval_set) if args.eval_set else []
    joined, split_ids, holdout_ids = _prepare_run_data(
        annotations,
        features,
        splits,
        eval_ids,
        feature_names,
    )
    nested = "val" not in split_ids
    if args.splits is None and args.eval_set is None:
        _validate_legacy_split_coverage(annotations, split_ids)
    test_ids = eval_ids or split_ids["test"]
    run_split_ids = {name: list(ids) for name, ids in split_ids.items()}
    run_split_ids["test"] = test_ids
    seed_match = re.search(r"_seed(\d+)$", splits_path.stem)
    run_seed = args.seed if args.seed is not None else int(seed_match.group(1)) if seed_match else 42
    run_metadata = _write_run_metadata(output_dir, splits_path, run_split_ids, run_seed)

    print(f"Unknown-player test-only holdout: {len(holdout_ids)} clips excluded from training")
    print(f"Run metadata: seed={run_metadata['seed']} split_sha256={run_metadata['split_file_sha256']}")
    train_frame = _ordered_frame(joined, split_ids["train"])
    X_train = train_frame[feature_names]
    y_train = train_frame["stroke_type"].to_numpy()
    X_test, y_test = _partition(joined, test_ids, feature_names)

    print(f"Real dataset: {len(joined)} clips, {len(feature_names)} angle features")
    print(f"Classes: {dict(joined['stroke_type'].value_counts())}")
    if nested:
        print(f"Splits: train={len(X_train)}, test={len(X_test)} (nested blocked CV; no validation partition)")
        print(
            "Training Random Forest, Logistic Regression, RBF-SVM, and XGBoost "
            "with 5 blocked inner folds..."
        )
        result = tune_models_with_nested_cv(
            X_train,
            y_train,
            inner_folds=blocked_index_folds(train_frame),
            feature_names=feature_names,
            active_labels=ACTIVE_LABELS,
            split_ids=run_split_ids,
            config_snapshot=_load_config(),
            output_dir=output_dir,
            n_jobs=args.n_jobs,
            mirror_augmentation=args.mirror_augmentation,
        )
    else:
        X_val, y_val = _partition(joined, split_ids["val"], feature_names)
        print(f"Splits: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        print(
            "Training Random Forest, Logistic Regression, RBF-SVM, and XGBoost "
            "with 5-fold CV..."
        )
        result = tune_models_with_cross_validation(
            X_train,
            y_train,
            X_val,
            y_val,
            feature_names=feature_names,
            active_labels=ACTIVE_LABELS,
            split_ids=run_split_ids,
            config_snapshot=_load_config(),
            output_dir=output_dir,
            n_jobs=args.n_jobs,
            mirror_augmentation=args.mirror_augmentation,
        )

    for model_name, model_result in result["models"].items():
        if nested:
            print(f"{model_name}: inner CV macro-F1={model_result['cv_mean_macro_f1']:.4f}")
        else:
            print(
                f"{model_name}: CV macro-F1={model_result['best_score']:.4f}; "
                f"validation macro-F1={model_result['validation_macro_f1']:.4f}"
            )

    selection = result["selection"]
    candidate_name = selection["production_candidate"]
    candidate = result["models"][candidate_name]
    print(f"Selected production candidate: {candidate_name}")
    print("Evaluating the selected candidate once on the held-out test split...")
    test_result = evaluate_selected_model_on_test(
        candidate["pipeline"],
        X_test,
        y_test,
        selection_path=selection["selection_path"],
        active_labels=ACTIVE_LABELS,
        output_dir=output_dir,
    )
    print(f"Test macro-F1: {test_result['metrics']['macro_f1']:.4f}")
    print(f"Artifacts: {output_dir}")
    print(f"Candidate artifact: {selection['selection_path']}")
    print(f"Test artifact: {test_result['artifact_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
