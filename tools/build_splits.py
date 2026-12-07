"""Build leakage-checked angle-comparison blocked 5-fold splits and eval sets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.data_splitter import FOLD_COUNT, blocked_outer_folds

DEFAULT_ANNOTATIONS = ROOT / "data" / "metadata" / "annotations.csv"
DEFAULT_HOLDOUT = ROOT / "data" / "metadata" / "generalization_holdout.json"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "metadata" / "splits_5fold_cv"
ANGLES = ("angle_1", "angle_2")
UNKNOWN_PLAYER_PREFIX = "data/processed/clips/unknown_player/"


def build_blocked_splits(
    annotations: pd.DataFrame,
    holdout_ids: Sequence[str],
    output_dir: Path,
    *,
    n_folds: int = FOLD_COUNT,
    overwrite: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """Build and validate paired A/B blocked outer folds before writing any files.

    Model A uses angle_1 clips only; model B uses both angles. Both share the
    same fold membership for every angle_1 clip. U (unknown player) is never
    part of any fold.
    """
    required = {"clip_id", "stroke_type", "video_path", "angle"}
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"Annotations are missing required columns: {sorted(missing)}")
    if annotations["clip_id"].isna().any() or annotations["clip_id"].duplicated().any():
        raise ValueError("Annotations must have unique, non-empty clip_id values")

    holdout = [str(clip_id) for clip_id in holdout_ids]
    if len(holdout) != len(set(holdout)):
        raise ValueError("Holdout contains duplicate clip_id values")
    holdout_set = set(holdout)
    annotation_ids = set(annotations["clip_id"].astype(str))
    missing_holdout = sorted(holdout_set - annotation_ids)
    if missing_holdout:
        raise ValueError(f"Holdout IDs are missing from annotations: {missing_holdout}")

    holdout_rows = annotations[annotations["clip_id"].astype(str).isin(holdout_set)]
    holdout_paths = holdout_rows["video_path"].astype(str).str.replace("\\", "/", regex=False).str.casefold()
    invalid_holdout = sorted(
        holdout_rows.loc[~holdout_paths.str.startswith(UNKNOWN_PLAYER_PREFIX), "clip_id"].astype(str)
    )
    if invalid_holdout:
        raise ValueError(
            f"Holdout IDs are not under unknown_player: {invalid_holdout}"
        )

    known = annotations[annotations["angle"].isin(ANGLES)].copy()
    known_ids = set(known["clip_id"].astype(str))
    if known_ids & holdout_set:
        raise ValueError(f"Unknown-player holdout leaks into known angles: {sorted(known_ids & holdout_set)}")
    if set(known["angle"].astype(str)) != set(ANGLES):
        raise ValueError("Annotations must contain both angle_1 and angle_2 rows")

    angle_frames = {
        angle: known[known["angle"] == angle].reset_index(drop=True)
        for angle in ANGLES
    }
    angle_ids = {
        angle: set(frame["clip_id"].astype(str))
        for angle, frame in angle_frames.items()
    }
    if angle_ids["angle_1"] & angle_ids["angle_2"]:
        raise ValueError("A clip_id cannot belong to both camera angles")

    angle_folds = {
        angle: blocked_outer_folds(frame, n_folds=n_folds)
        for angle, frame in angle_frames.items()
    }
    model_folds: dict[str, list[dict[str, list[str]]]] = {"A": [], "B": []}
    for fold in range(n_folds):
        angle_1_fold = angle_folds["angle_1"][fold]
        angle_2_fold = angle_folds["angle_2"][fold]
        model_folds["A"].append({name: list(angle_1_fold[name]) for name in ("train", "test")})
        model_folds["B"].append(
            {
                name: sorted(angle_1_fold[name] + angle_2_fold[name])
                for name in ("train", "test")
            }
        )

    expected_labels = set(known["stroke_type"].astype(str))
    known_ids = angle_ids["angle_1"] | angle_ids["angle_2"]
    eval_list_files: dict[str, dict[str, list[str]]] = {}
    eval_sets: dict[str, Any] = {"T1": {}, "T2": {}, "U": sorted(holdout_set)}

    for fold in range(n_folds):
        a_fold = model_folds["A"][fold]
        b_fold = model_folds["B"][fold]
        for model_name, splits in (("A", a_fold), ("B", b_fold)):
            train_ids = set(splits["train"])
            test_ids = set(splits["test"])
            overlap = train_ids & test_ids
            if overlap:
                raise ValueError(
                    f"{model_name} fold{fold} has train/test overlap: {sorted(overlap)}"
                )
            leaked = holdout_set & (train_ids | test_ids)
            if leaked:
                raise ValueError(
                    f"Unknown-player holdout leaks into {model_name} fold{fold}: "
                    f"{sorted(leaked)}"
                )
            for name in ("train", "test"):
                assigned_labels = set(
                    known.loc[
                        known["clip_id"].astype(str).isin(splits[name]),
                        "stroke_type",
                    ].astype(str)
                )
                if assigned_labels != expected_labels:
                    raise ValueError(
                        f"{model_name} fold{fold} {name} misses class(es): "
                        f"{sorted(expected_labels - assigned_labels)}"
                    )

        for name in ("train", "test"):
            b_angle_1 = set(b_fold[name]) & angle_ids["angle_1"]
            if b_angle_1 != set(a_fold[name]):
                raise ValueError(f"A/B angle_1 {name} mismatch in fold{fold}")

        t1 = sorted(a_fold["test"])
        t2 = sorted(angle_folds["angle_2"][fold]["test"])
        if set(t1) & set(t2) or (set(t1) | set(t2)) & holdout_set:
            raise ValueError(f"Evaluation-set leakage detected in fold{fold}")
        eval_sets["T1"][f"fold{fold}"] = t1
        eval_sets["T2"][f"fold{fold}"] = t2
        eval_list_files[f"eval_sets/T1_fold{fold}.json"] = {"clip_ids": t1}
        eval_list_files[f"eval_sets/T2_fold{fold}.json"] = {"clip_ids": t2}

        print(
            f"fold{fold}: A train={len(a_fold['train'])} test={len(a_fold['test'])}; "
            f"B train={len(b_fold['train'])} test={len(b_fold['test'])}; "
            f"T1={len(t1)} T2={len(t2)}"
        )

    b_test_total = sum(len(model_folds["B"][fold]["test"]) for fold in range(n_folds))
    b_test_union = set().union(*(model_folds["B"][fold]["test"] for fold in range(n_folds)))
    if b_test_total != len(known_ids) or b_test_union != known_ids:
        raise ValueError("B fold test sets must partition every known-player clip exactly once")

    payloads: dict[str, dict[str, list[str]]] = {}
    for fold in range(n_folds):
        payloads[f"A_fold{fold}"] = model_folds["A"][fold]
        payloads[f"B_fold{fold}"] = model_folds["B"][fold]

    output_dir = Path(output_dir)
    files: dict[str, Any] = {
        f"{name}.json": payload for name, payload in payloads.items()
    }
    files.update(eval_list_files)
    files["eval_sets.json"] = eval_sets
    files["eval_sets/U.json"] = {"clip_ids": sorted(holdout_set)}
    targets = {name: output_dir / name for name in files}
    existing = sorted(str(path) for path in targets.values() if path.exists())
    if existing and not overwrite:
        raise FileExistsError(
            f"Split output already exists: {existing}; pass --force to replace"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in files.items():
        target = output_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(f"U: {len(holdout_set)} clips; wrote {len(files)} files to {output_dir}")
    return payloads


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-folds", type=int, default=FOLD_COUNT, help="Number of blocked outer folds")
    parser.add_argument("--force", action="store_true", help="Replace existing split files")
    args = parser.parse_args()

    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    holdout_data = json.loads(args.holdout.read_text(encoding="utf-8"))
    if not isinstance(holdout_data.get("holdout"), list):
        raise ValueError(f"Holdout ledger has no 'holdout' ID list: {args.holdout}")
    build_blocked_splits(
        annotations,
        holdout_data["holdout"],
        args.output_dir,
        n_folds=args.n_folds,
        overwrite=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())