from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

import tools.train_tcn as train_tcn

FOLDERS = {"vh_counter": "VH_counter", "bh_counter": "BH_counter"}


def _ids(numbers: range) -> list[str]:
    return [f"{stroke}_{number:03d}" for stroke in FOLDERS for number in numbers]


def _annotation_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for stroke, folder in FOLDERS.items():
        for number in range(1, 13):
            rows.append(
                {
                    "clip_id": f"{stroke}_{number:03d}",
                    "stroke_type": stroke,
                    "video_path": (
                        f"data/processed/clips/angle_1/{folder}/BH_side/"
                        f"{folder}_schlag_{number:03d}_p1.mp4"
                    ),
                    "pose_path": f"poses/{stroke}_{number:03d}.npz",
                }
            )
    return rows


def _install_fake_dataset(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Replace pose loading with deterministic random sequences; record each split requested."""
    created: list[tuple[str, ...]] = []

    class FakeDataset(Dataset):
        def __init__(self, annotation_frame, *, split_ids=None, label_to_idx=None, t_max=32, loader=None, **_kwargs):
            ids = tuple(str(clip_id) for clip_id in (split_ids or []))
            created.append(ids)
            self.frame = annotation_frame[annotation_frame["clip_id"].astype(str).isin(ids)].reset_index(drop=True)
            self.label_to_idx = dict(label_to_idx or {})
            self.t_max = int(t_max)

        def __len__(self) -> int:
            return len(self.frame)

        def __getitem__(self, index: int):
            row = self.frame.iloc[index]
            seed = sum(ord(char) for char in str(row["clip_id"]))
            sequence = torch.randn(10, self.t_max, generator=torch.Generator().manual_seed(seed))
            sequence[-1] = 1.0
            return sequence, int(self.label_to_idx[str(row["stroke_type"])])

    monkeypatch.setattr(train_tcn, "StrokeTemporalDataset", FakeDataset)
    return created


def _write_inputs(tmp_path: Path, splits: dict[str, list[str]], epochs: int = 2) -> dict[str, object]:
    annotations_path = tmp_path / "annotations.csv"
    splits_path = tmp_path / "splits.json"
    pd.DataFrame(_annotation_rows()).to_csv(annotations_path, index=False)
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    return {
        "project": {"seed": 7},
        "sequence": {"t_max": 4, "input_channels": 10},
        "model": {"channels": 4, "num_blocks": 1, "kernel_size": 3, "dropout": 0.0},
        "training": {
            "batch_size": 4,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "epochs": epochs,
            "patience": 1,
            "device": "cpu",
            "early_stopping": True,
        },
        "paths": {
            "annotations": str(annotations_path),
            "splits": str(splits_path),
            "output_dir": str(tmp_path / "run"),
            "checkpoint_dir": str(tmp_path / "run" / "checkpoints"),
        },
    }


def test_nested_tcn_selects_epochs_on_inner_folds_and_refits_on_outer_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_dataset(monkeypatch)
    train_ids = _ids(range(1, 11))
    test_ids = _ids(range(12, 13))
    config = _write_inputs(tmp_path, {"train": train_ids, "test": test_ids})

    report = train_tcn.run_training(config, root=tmp_path)

    assert report["mode"] == "nested"
    assert report["test_eval_ids"] == test_ids
    assert report["best_val_macro_f1"] is None
    inner = report["inner_cv"]
    assert len(inner["folds"]) == 5
    assert 1 <= inner["refit_epochs"] <= 2
    assert len(report["history"]) == inner["refit_epochs"]
    assert Path(report["checkpoint"]).exists()
    assert "macro_f1" in report["test"]

    # Five inner (train, val) pairs, then one refit train set, then the test set.
    assert len(created) == 12
    for fold_index in range(5):
        inner_train, inner_val = created[2 * fold_index], created[2 * fold_index + 1]
        assert set(inner_train).isdisjoint(inner_val)
        assert set(inner_train) | set(inner_val) == set(train_ids)
        assert set(inner_train).isdisjoint(test_ids)
        assert set(inner_val).isdisjoint(test_ids)
    assert created[10] == tuple(train_ids)
    assert created[11] == tuple(test_ids)


def test_validation_mode_still_selects_epochs_on_val_partition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_dataset(monkeypatch)
    train_ids = _ids(range(1, 11))
    val_ids = _ids(range(11, 12))
    test_ids = _ids(range(12, 13))
    config = _write_inputs(tmp_path, {"train": train_ids, "val": val_ids, "test": test_ids})

    report = train_tcn.run_training(config, root=tmp_path)

    assert report["mode"] == "validation"
    assert "inner_cv" not in report
    assert isinstance(report["best_val_macro_f1"], float)
    assert created == [tuple(train_ids), tuple(val_ids), tuple(test_ids)]
    assert Path(report["checkpoint"]).exists()
    assert json.loads((tmp_path / "run" / "test_report.json").read_text(encoding="utf-8"))["mode"] == "validation"
