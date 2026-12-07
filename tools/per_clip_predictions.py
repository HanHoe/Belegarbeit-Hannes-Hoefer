"""Export per-clip predictions of the saved run_1080p60 models and join pose-quality indicators.

Inference only: loads the per-fold selected classical pipeline and the refit TCN checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.data_splitter import load_clip_id_list
from src.dataset.stroke_dataset import StrokeTemporalDataset
from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
from src.models.tcn import BaselineTCN

FOLDS = range(5)
EVAL_SETS = ("T1", "T2", "U")
ARM_KEYPOINTS = slice(5, 11)  # COCO shoulders, elbows, wrists
CONF_THRESHOLD = 0.5


def pose_indicators(pose_path: Path) -> dict[str, float]:
    pose = np.load(pose_path)
    valid = pose[:, :, 2] >= CONF_THRESHOLD
    return {
        "arm_valid_ratio": float(valid[:, ARM_KEYPOINTS].mean()),
        "wrist_valid_ratio": float(valid[:, 9:11].mean()),
        "min_frame_valid_ratio": float(valid.mean(axis=1).min()),
    }


def classical_predictions(fold_dir: Path, ids: list[str], data: pd.DataFrame, feature_names: list[str]) -> tuple[str, list[str]]:
    candidate = json.loads((fold_dir / "classical" / "production_candidate.json").read_text(encoding="utf-8"))["production_candidate"]
    pipeline = joblib.load(fold_dir / "classical" / f"{candidate}_nested_pipeline.joblib")
    subset = data.set_index("clip_id").loc[ids]
    return candidate, [str(p) for p in pipeline.predict(subset[feature_names])]


def tcn_predictions(fold_dir: Path, ids: list[str], annotations: pd.DataFrame) -> tuple[list[str], list[str]]:
    checkpoint = torch.load(fold_dir / "tcn" / "checkpoints" / "refit_tcn.pt", map_location="cpu", weights_only=False)
    config, labels = checkpoint["config"], checkpoint["labels"]
    seq, mcfg = config["sequence"], config["model"]
    dataset = StrokeTemporalDataset(
        annotations,
        split_ids=ids,
        label_to_idx={label: i for i, label in enumerate(labels)},
        t_max=int(seq["t_max"]),
        sequence_config={**seq, "forward_fill_missing": True},
    )
    n_channels = int(mcfg.get("input_channels", seq["input_channels"]))
    model = BaselineTCN(
        n_classes=len(labels),
        input_channels=n_channels,
        channels=int(mcfg["channels"]),
        num_blocks=int(mcfg["num_blocks"]),
        kernel_size=int(mcfg["kernel_size"]),
        dropout=float(mcfg["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    preds: list[str] = []
    with torch.no_grad():
        for sequences, _ in DataLoader(dataset, batch_size=8, shuffle=False):
            # current loader appends a validity channel the baseline never saw
            preds.extend(labels[i] for i in model(sequences[:, :n_channels]).argmax(dim=1).tolist())
    return dataset.annotation_frame["clip_id"].astype(str).tolist(), preds


def stored_confusion_matrix(results_root: Path, condition: str, fold: int, eval_set: str, family: str, model: str) -> dict:
    d = results_root / condition / f"fold{fold}" / family
    if family == "classical":
        path = d / "test_evaluation.json" if eval_set == "T1" else d / "eval" / eval_set / f"{model}_report.json"
        return json.loads(path.read_text(encoding="utf-8"))["metrics"]
    if eval_set == "T1":
        return json.loads((d / "test_report.json").read_text(encoding="utf-8"))["test"]
    return json.loads((d / "eval" / eval_set / "tcn_report.json").read_text(encoding="utf-8"))["metrics"]


def verify(df: pd.DataFrame, results_root: Path) -> tuple[int, int]:
    matched = total = 0
    for (condition, fold, eval_set, family), g in df.groupby(["condition", "fold", "eval_set", "family"]):
        stored = stored_confusion_matrix(results_root, condition, int(fold), eval_set, family, g["model"].iloc[0])
        labels = stored["labels"]
        cm = [[int(((g["true"] == t) & (g["pred"] == p)).sum()) for p in labels] for t in labels]
        matched += cm == stored["confusion_matrix"]
        total += 1
    return matched, total


def md_table(frame: pd.DataFrame) -> str:
    frame = frame.reset_index()
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_report(df: pd.DataFrame, results_root: Path, csv_path: Path, report_path: Path) -> None:
    side = lambda label: label.split("_")[0]
    df = df.assign(outcome=np.where(df["correct"], "correct", np.where(df["true"].map(side) != df["pred"].map(side), "side error", "technique error")))
    cols = ["pose_quality", "arm_valid_ratio", "wrist_valid_ratio", "min_frame_valid_ratio", "n_frames"]
    df[cols] = df[cols].astype(float)

    keys = ["eval_set", "condition", "family", "outcome"]
    by_outcome = df.groupby(keys)[cols].mean().assign(n=df.groupby(keys).size())
    clips = df.drop_duplicates("clip_id")
    by_class = clips.groupby(["eval_set", "true"])[cols].mean().assign(n_clips=clips.groupby(["eval_set", "true"]).size())
    u_b = df[(df["eval_set"] == "U") & (df["condition"] == "B")]
    u_rows = []
    for (family, label), g in u_b.groupby(["family", "true"]):
        ok, bad = g[g["correct"]], g[~g["correct"]]
        u_rows.append(dict(family=family, true=label, recall=g["correct"].mean(),
                           quality_correct=ok["pose_quality"].mean(), quality_wrong=bad["pose_quality"].mean(),
                           wrist_correct=ok["wrist_valid_ratio"].mean(), wrist_wrong=bad["wrist_valid_ratio"].mean(),
                           n_correct=len(ok), n_wrong=len(bad)))
    u_table = pd.DataFrame(u_rows).set_index(["family", "true"])
    matched, total = verify(df, results_root)

    report_path.write_text(f"""# Per-clip predictions and pose quality (run_1080p60)

Generated by `tools/per_clip_predictions.py`. Regenerate this report without inference:
`python tools/per_clip_predictions.py --report-only`.

## What this is

- Per-clip predictions of the saved fold models of `results/run_1080p60` (inference only, no retraining):
  the per-fold selected classical learner (`production_candidate.json`) and the main TCN (`refit_tcn.pt`).
- The main TCN architecture is rebuilt in the script (`BaselineTCN`) because `src/models/tcn.py` now holds the masked variant v1b.
- Verification: {matched} of {total} confusion matrices (condition x fold x test set x family) match the stored evaluation reports exactly.
- Raw data: `{csv_path.name}` ({len(df)} rows: one per clip, fold model, and family; U counted once per fold).
- Paper: Section 6.6 (Table 6.10) and Section 7.2.2.

## Definitions

- `pose_quality`: share of all keypoints with confidence >= 0.5 over the clip (from the annotations, Section 4.5.2).
- `arm_valid_ratio` / `wrist_valid_ratio`: same share for shoulders, elbows, wrists / wrists only.
- `min_frame_valid_ratio`: lowest per-frame share of valid keypoints in the clip.
- `n_frames`: native frame count (60 FPS known player, 30 FPS unknown player).
- Side error: forehand <-> backhand confused. Technique error: counter <-> topspin of the same side.
- Values are descriptive means; no significance tests. Small groups (n < 20) are unstable.

## 1. Pose quality by outcome

Means over all predictions of the five fold models; `n` = number of predictions.

{md_table(by_outcome)}

## 2. Pose quality and clip length per test set and class

One row per clip (independent of the model).

{md_table(by_class)}

## 3. Unknown player U, condition B: correct vs. wrong per class

{md_table(u_table)}
""", encoding="utf-8")
    print(f"report -> {report_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "run_1080p60")
    parser.add_argument("--eval-sets", type=Path, default=ROOT / "data" / "metadata" / "splits_1080p60" / "eval_sets")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "metadata" / "annotations_1080p60.csv")
    parser.add_argument("--features", type=Path, default=ROOT / "data" / "processed" / "features_1080p60.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "run_1080p60" / "report" / "per_clip_predictions.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "run_1080p60" / "report" / "per_clip_README.md")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the existing CSV without inference")
    args = parser.parse_args()

    if args.report_only:
        write_report(pd.read_csv(args.output), args.results_root, args.output, args.report)
        return 0

    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    tcn_annotations = annotations.assign(pose_path=annotations["pose_path"].map(lambda v: str(ROOT / v)))
    feature_names = list(PoseFeaturePipeline().feature_names)
    data = annotations[["clip_id"]].merge(pd.read_csv(args.features)[["clip_id", *feature_names]], on="clip_id", validate="one_to_one")

    rows = []
    for condition in ("A", "B"):
        for fold in FOLDS:
            fold_dir = args.results_root / condition / f"fold{fold}"
            for eval_set in EVAL_SETS:
                name = "U.json" if eval_set == "U" else f"{eval_set}_fold{fold}.json"
                ids = [str(i) for i in load_clip_id_list(args.eval_sets / name)]
                learner, cls_pred = classical_predictions(fold_dir, ids, data, feature_names)
                rows += [dict(condition=condition, fold=fold, eval_set=eval_set, family="classical", model=learner, clip_id=c, pred=p) for c, p in zip(ids, cls_pred)]
                tcn_ids, tcn_pred = tcn_predictions(fold_dir, ids, tcn_annotations)
                rows += [dict(condition=condition, fold=fold, eval_set=eval_set, family="tcn", model="tcn", clip_id=c, pred=p) for c, p in zip(tcn_ids, tcn_pred)]
            print(f"{condition} fold{fold} done")

    out = pd.DataFrame(rows)
    meta = annotations[["clip_id", "stroke_type", "player", "angle", "n_frames", "pose_quality", "source_fps", "pose_path"]].copy()
    indicators = pd.DataFrame([pose_indicators(ROOT / p) for p in meta["pose_path"]])
    meta = pd.concat([meta.drop(columns="pose_path").reset_index(drop=True), indicators], axis=1)
    out = out.merge(meta, on="clip_id", how="left", validate="many_to_one").rename(columns={"stroke_type": "true"})
    out["correct"] = out["true"] == out["pred"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"{len(out)} rows -> {args.output}")
    write_report(out, args.results_root, args.output, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
