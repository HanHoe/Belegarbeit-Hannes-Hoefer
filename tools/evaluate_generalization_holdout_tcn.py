"""Evaluate the already-trained TCN on the unknown_player generalization holdout.

No retraining happens here: loads the checkpoint saved by tools/train_tcn.py
and predicts on clips that were never part of train/val/test (see
tools/build_generalization_holdout.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.data_splitter import load_clip_id_list, load_split_partitions
from src.dataset.stroke_dataset import StrokeTemporalDataset
from src.evaluation.metrics import classification_metrics
from src.models.tcn import build_tcn


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tcn_config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results" / "epic6_tcn" / "checkpoints" / "best_tcn.pt")
    parser.add_argument("--holdout", type=Path, default=ROOT / "data" / "metadata" / "generalization_holdout.json")
    parser.add_argument("--eval-set", type=Path, help="JSON file containing an explicit clip-ID list")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "metadata" / "splits.json")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "metadata" / "annotations.csv")
    parser.add_argument("--output", "--output-dir", dest="output_dir", type=Path, default=ROOT / "results" / "generalization_holdout")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sequence_config = config["sequence"]
    model_config = config["model"]

    if args.eval_set:
        holdout_ids = load_clip_id_list(args.eval_set)
    else:
        holdout = json.loads(args.holdout.read_text(encoding="utf-8"))
        holdout_ids = holdout["holdout"]
    partitions = load_split_partitions(args.splits)
    overlap = set(holdout_ids) & (set(partitions["train"]) | set(partitions.get("val", [])))
    if overlap:
        raise ValueError(f"eval-set IDs overlap train/validation: {sorted(overlap)}")

    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    annotations["pose_path"] = annotations["pose_path"].map(lambda value: str(ROOT / value))
    missing_ids = sorted(set(holdout_ids) - set(annotations["clip_id"].astype(str)))
    if missing_ids:
        raise ValueError(f"eval-set IDs missing from annotations: {missing_ids[:10]}")

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", config)
    sequence_config = dict(config["sequence"])
    model_config = config["model"]
    if "variant" not in model_config and int(model_config["input_channels"]) == 9:
        sequence_config.setdefault("include_validity_channel", False)  # checkpoints of the original main run
    labels = checkpoint["labels"]
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    dataset = StrokeTemporalDataset(
        annotations,
        split_ids=holdout_ids,
        label_to_idx=label_to_idx,
        t_max=int(sequence_config["t_max"]),
        sequence_config=sequence_config,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    model = build_tcn(len(labels), model_config, sequence_config["input_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: list[str] = []
    y_pred: list[str] = []
    with torch.no_grad():
        for sequences, targets in loader:
            predictions = model(sequences.to(device)).argmax(dim=1).cpu().tolist()
            y_pred.extend(labels[index] for index in predictions)
            y_true.extend(labels[index] for index in targets.tolist())

    metrics = classification_metrics(y_true, y_pred, labels=labels)
    report = {
        "model": "tcn",
        "checkpoint": args.checkpoint.as_posix(),
        "eval_set": str(args.eval_set or args.holdout),
        "n_holdout_clips": len(dataset),
        "classes_covered": sorted(set(y_true)),
        "classes_missing": sorted(set(labels) - set(y_true)),
        "metrics": metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "tcn_report.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"tcn: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
