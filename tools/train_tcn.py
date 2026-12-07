"""Train and evaluate the pose-angle TCN."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.data_splitter import blocked_index_folds, load_clip_id_list
from src.dataset.stroke_dataset import StrokeTemporalDataset
from src.evaluation.metrics import classification_metrics
from src.models.tcn import build_tcn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    return config


def resolve_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare_annotations(config: dict[str, Any], root: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    annotations_path = resolve_path(config["paths"]["annotations"], root)
    splits_path = resolve_path(config["paths"]["splits"], root)
    annotations = pd.read_csv(annotations_path, dtype=str).fillna("")
    with splits_path.open("r", encoding="utf-8") as handle:
        splits = json.load(handle)
    if not isinstance(splits, dict) or not {"train", "test"}.issubset(splits):
        raise ValueError("splits file must contain train and test partitions")
    split_names = [name for name in ("train", "val", "test") if name in splits]

    annotations["pose_path"] = annotations["pose_path"].map(
        lambda value: str(resolve_path(value, root))
    )
    split_ids = {name: [str(clip_id) for clip_id in splits[name]] for name in split_names}
    assigned = [clip_id for name in split_ids for clip_id in split_ids[name]]
    if len(assigned) != len(set(assigned)):
        raise ValueError("split clip IDs must be unique across train/val/test")
    known_ids = set(annotations["clip_id"].astype(str))
    missing_ids = sorted(set().union(*split_ids.values()) - known_ids)
    if missing_ids:
        raise ValueError(f"Split IDs missing from annotations: {missing_ids[:5]}")
    return annotations, split_ids


def evaluate(model: nn.Module, loader: DataLoader, labels: list[str], device: torch.device) -> dict[str, Any]:
    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []
    with torch.no_grad():
        for sequences, targets in loader:
            predictions = model(sequences.to(device)).argmax(dim=1).cpu().tolist()
            y_pred.extend(labels[index] for index in predictions)
            y_true.extend(labels[index] for index in targets.tolist())
    return classification_metrics(y_true, y_pred, labels=labels)


def _build_model(config: dict[str, Any], n_classes: int, device: torch.device) -> nn.Module:
    sequence_config = config["sequence"]
    model_config = config["model"]
    return build_tcn(n_classes, model_config, sequence_config["input_channels"]).to(device)


def _train_model(
    config: dict[str, Any],
    active_annotations: pd.DataFrame,
    label_to_idx: dict[str, int],
    *,
    train_ids: list[str],
    val_ids: list[str] | None,
    max_epochs: int,
    early_stopping: bool,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Train one model.

    With ``val_ids`` the best-validation epoch is kept (early stopping applies).
    Without them the final epoch is kept, which is used for the nested refit.
    """
    set_seed(int(config["project"].get("seed", 42)))
    sequence_config = config["sequence"]
    training_config = config["training"]
    device = torch.device(str(training_config.get("device", "cpu")))
    batch_size = int(training_config["batch_size"])
    t_max = int(sequence_config["t_max"])
    labels = [label for label, _ in sorted(label_to_idx.items(), key=lambda item: item[1])]

    train_loader = DataLoader(
        StrokeTemporalDataset(
            active_annotations,
            split_ids=train_ids,
            label_to_idx=label_to_idx,
            t_max=t_max,
            sequence_config=sequence_config,
            augmentation=config.get("augmentation"),
            seed=int(config["project"].get("seed", 42)),
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = None
    if val_ids is not None:
        val_loader = DataLoader(
            StrokeTemporalDataset(
                active_annotations,
                split_ids=val_ids,
                label_to_idx=label_to_idx,
                t_max=t_max,
                sequence_config=sequence_config,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

    model = _build_model(config, len(labels), device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )
    criterion = nn.CrossEntropyLoss()
    patience = int(training_config["patience"])

    best_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses: list[float] = []
        for sequences, targets in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(sequences.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        epoch_metrics: dict[str, float] = {"epoch": float(epoch), "train_loss": float(np.mean(losses))}
        if val_loader is None:
            history.append(epoch_metrics)
            print(json.dumps(epoch_metrics, sort_keys=True))
            continue

        val_metrics = evaluate(model, val_loader, labels, device)
        epoch_metrics["val_accuracy"] = float(val_metrics["accuracy"])
        epoch_metrics["val_macro_f1"] = float(val_metrics["macro_f1"])
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics, sort_keys=True))
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            if checkpoint_path is not None:
                torch.save({"model_state_dict": best_state, "labels": labels, "config": config}, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if early_stopping and epochs_without_improvement >= patience:
                break

    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
    elif checkpoint_path is not None:
        torch.save({"model_state_dict": model.state_dict(), "labels": labels, "config": config}, checkpoint_path)
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1 if val_loader is not None else None,
        "epochs_run": len(history),
    }


def _run_nested_fit(
    config: dict[str, Any],
    active_annotations: pd.DataFrame,
    train_ids: list[str],
    label_to_idx: dict[str, int],
    checkpoint_dir: Path,
) -> dict[str, Any]:
    """Choose the epoch budget by blocked inner 5-fold CV, then refit once on all outer-train clips.

    Inner folds are built from the outer training clips only. The test partition
    and U are never touched here.
    """
    training_config = config["training"]
    max_epochs = int(training_config["epochs"])
    early_stopping = bool(training_config.get("early_stopping", True))
    train_frame = active_annotations[active_annotations["clip_id"].isin(train_ids)].reset_index(drop=True)
    clip_ids = train_frame["clip_id"].astype(str).to_numpy()

    inner_reports: list[dict[str, Any]] = []
    for fold_index, (inner_train_idx, inner_val_idx) in enumerate(blocked_index_folds(train_frame)):
        fit = _train_model(
            config,
            active_annotations,
            label_to_idx,
            train_ids=clip_ids[inner_train_idx].tolist(),
            val_ids=clip_ids[inner_val_idx].tolist(),
            max_epochs=max_epochs,
            early_stopping=early_stopping,
        )
        inner_reports.append(
            {
                "fold": fold_index,
                "best_epoch": fit["best_epoch"],
                "best_val_macro_f1": fit["best_val_macro_f1"],
                "epochs_run": fit["epochs_run"],
                "history": fit["history"],
            }
        )

    best_epochs = [report["best_epoch"] for report in inner_reports]
    refit_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    checkpoint_path = checkpoint_dir / "refit_tcn.pt"
    refit = _train_model(
        config,
        active_annotations,
        label_to_idx,
        train_ids=train_ids,
        val_ids=None,
        max_epochs=refit_epochs,
        early_stopping=False,
        checkpoint_path=checkpoint_path,
    )
    return {
        "model": refit["model"],
        "history": refit["history"],
        "best_val_macro_f1": None,
        "checkpoint": str(checkpoint_path),
        "inner_cv": {
            "folds": inner_reports,
            "best_epochs": best_epochs,
            "mean_best_epoch": float(np.mean(best_epochs)),
            "refit_epochs": refit_epochs,
            "mean_inner_val_macro_f1": float(np.mean([report["best_val_macro_f1"] for report in inner_reports])),
        },
    }


def run_training(
    config: dict[str, Any],
    root: Path = PROJECT_ROOT,
    eval_ids: list[str] | None = None,
) -> dict[str, Any]:
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)
    sequence_config = config["sequence"]
    training_config = config["training"]
    annotations, split_ids = prepare_annotations(config, root)
    eval_ids = [str(clip_id) for clip_id in (eval_ids or [])]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("eval-set clip IDs must be unique")
    if eval_ids and not set(eval_ids).issubset(split_ids["test"]):
        raise ValueError("eval-set IDs must be a subset of the test partition")
    test_ids = eval_ids or split_ids["test"]
    nested = "val" not in split_ids
    active_ids = set(split_ids["train"]) | set(split_ids.get("val", [])) | set(test_ids)
    missing_eval_ids = sorted(set(eval_ids) - set(annotations["clip_id"].astype(str)))
    if missing_eval_ids:
        raise ValueError(f"Eval-set IDs missing from annotations: {missing_eval_ids[:10]}")
    active_annotations = annotations[annotations["clip_id"].isin(active_ids)].copy()
    training_annotations = annotations[annotations["clip_id"].isin(split_ids["train"])]
    labels = sorted(training_annotations["stroke_type"].astype(str).unique().tolist())
    label_to_idx = {label: index for index, label in enumerate(labels)}

    output_dir = resolve_path(config["paths"]["output_dir"], root)
    checkpoint_dir = resolve_path(config["paths"].get("checkpoint_dir", str(output_dir / "checkpoints")), root)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if nested:
        fit = _run_nested_fit(config, active_annotations, split_ids["train"], label_to_idx, checkpoint_dir)
    else:
        checkpoint_path = checkpoint_dir / "best_tcn.pt"
        fit = _train_model(
            config,
            active_annotations,
            label_to_idx,
            train_ids=split_ids["train"],
            val_ids=split_ids["val"],
            max_epochs=int(training_config["epochs"]),
            early_stopping=bool(training_config.get("early_stopping", True)),
            checkpoint_path=checkpoint_path,
        )
        fit["checkpoint"] = str(checkpoint_path)
    model = fit.pop("model")

    device = torch.device(str(training_config.get("device", "cpu")))
    test_loader = DataLoader(
        StrokeTemporalDataset(
            active_annotations,
            split_ids=test_ids,
            label_to_idx=label_to_idx,
            t_max=int(sequence_config["t_max"]),
            sequence_config=sequence_config,
        ),
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    test_metrics = evaluate(model, test_loader, labels, device)
    report = {"labels": labels, "seed": seed, "mode": "nested" if nested else "validation", **fit, "test": test_metrics}
    report["test_eval_ids"] = test_ids
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(test_metrics, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "tcn_config.yaml")
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-set", type=Path, help="JSON file containing an explicit clip-ID list")
    parser.add_argument("--seed", type=int, help="Override the training seed for this split rotation")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a config value, e.g. sequence.target_fps=30")
    args = parser.parse_args()
    config_path = resolve_path(str(args.config), PROJECT_ROOT)
    config = load_config(config_path)
    for override in args.set:
        dotted_key, _, raw_value = override.partition("=")
        *parents, leaf = dotted_key.split(".")
        target = config
        for part in parents:
            target = target.setdefault(part, {})
        target[leaf] = yaml.safe_load(raw_value)
    config["project"] = dict(config.get("project", {}))
    if args.seed is not None:
        config["project"]["seed"] = args.seed
    config["paths"] = dict(config.get("paths", {}))
    for argument, key in ((args.splits, "splits"), (args.annotations, "annotations")):
        if argument is not None:
            config["paths"][key] = str(resolve_path(str(argument), PROJECT_ROOT))
    if args.output is not None:
        output_dir = resolve_path(str(args.output), PROJECT_ROOT)
    else:
        base_output_dir = resolve_path(str(config["paths"]["output_dir"]), PROJECT_ROOT)
        seed = int(config["project"].get("seed", 42))
        output_dir = base_output_dir / "runs" / f"seed_{seed}"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_dir}")
    config["paths"]["output_dir"] = str(output_dir)
    config["paths"]["checkpoint_dir"] = str(output_dir / "checkpoints")
    eval_ids = load_clip_id_list(args.eval_set) if args.eval_set else None
    run_training(config, eval_ids=eval_ids)


if __name__ == "__main__":
    main()
