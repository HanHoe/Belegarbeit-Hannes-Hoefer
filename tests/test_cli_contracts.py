from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.dataset.data_splitter import load_clip_id_list
from tools.run_experiment import _prepare_run_data, _write_run_metadata
import tools.train_tcn as train_tcn


@pytest.mark.parametrize(
    "payload",
    [
        ["clip_a", "clip_b"],
        {"clip_ids": ["clip_a", "clip_b"]},
        {"holdout": ["clip_a", "clip_b"]},
    ],
)
def test_load_clip_id_list_accepts_supported_json_shapes(
    tmp_path: Path,
    payload: object,
) -> None:
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_clip_id_list(path) == ["clip_a", "clip_b"]


def test_load_clip_id_list_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "ids.json"
    path.write_text('["clip_a", "clip_a"]', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate IDs"):
        load_clip_id_list(path)


def test_classical_run_data_accepts_selected_test_ids_only() -> None:
    annotations = pd.DataFrame(
        [
            {"clip_id": clip_id, "stroke_type": "vh_counter", "video_path": video_path}
            for clip_id, video_path in (
                ("train_1", "data/processed/clips/angle_1/a_schlag_001_p1.mp4"),
                ("val_1", "data/processed/clips/angle_1/a_schlag_002_p1.mp4"),
                ("test_1", "data/processed/clips/angle_1/a_schlag_003_p1.mp4"),
                ("unused_1", "data/processed/clips/angle_2/a_schlag_005_p1.mp4"),
            )
        ]
    )
    features = pd.DataFrame({"clip_id": annotations["clip_id"], "angle_0": range(4)})

    joined, splits, holdout = _prepare_run_data(
        annotations,
        features,
        {"train": ["train_1"], "val": ["val_1"], "test": ["test_1"]},
        ["test_1"],
        ["angle_0"],
    )

    assert set(joined["clip_id"]) == {"train_1", "val_1", "test_1"}
    assert splits["train"] == ["train_1"]
    assert holdout == set()


def test_classical_run_data_rejects_eval_ids_outside_test() -> None:
    annotations = pd.DataFrame(
        [{"clip_id": "clip_1", "stroke_type": "vh_counter", "video_path": "a.mp4"}]
    )
    features = pd.DataFrame({"clip_id": ["clip_1"], "angle_0": [1.0]})

    with pytest.raises(ValueError, match="subset of the test partition"):
        _prepare_run_data(
            annotations,
            features,
            {"train": ["clip_1"], "val": [], "test": []},
            ["clip_1"],
            ["angle_0"],
        )


def test_classical_run_metadata_records_revision_split_hash_and_counts(
    tmp_path: Path,
) -> None:
    split_path = tmp_path / "A_fold2.json"
    splits = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
    split_path.write_text(json.dumps(splits), encoding="utf-8")

    metadata = _write_run_metadata(tmp_path / "run", split_path, splits, seed=2)

    assert metadata["git_commit"]
    assert metadata["seed"] == 2
    assert metadata["split_file_sha256"] == hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert metadata["id_counts"] == {"train": 2, "val": 1, "test": 1}


def test_tcn_cli_overrides_paths_without_rewriting_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "annotations": "old.csv",
                    "splits": "old.json",
                    "output_dir": "old-output",
                    "checkpoint_dir": "old-checkpoints",
                }
            }
        ),
        encoding="utf-8",
    )
    original_config = config_path.read_bytes()
    splits_path = tmp_path / "splits.json"
    annotations_path = tmp_path / "annotations.csv"
    eval_path = tmp_path / "eval.json"
    output_path = tmp_path / "run"
    splits_path.write_text("{}", encoding="utf-8")
    annotations_path.write_text("", encoding="utf-8")
    eval_path.write_text('["eval_1"]', encoding="utf-8")
    captured: dict[str, object] = {}

    def capture_training(config: dict[str, object], eval_ids: list[str] | None = None) -> None:
        captured["config"] = config
        captured["eval_ids"] = eval_ids

    monkeypatch.setattr(train_tcn, "run_training", capture_training)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_tcn.py",
            "--config",
            str(config_path),
            "--splits",
            str(splits_path),
            "--annotations",
            str(annotations_path),
            "--output",
            str(output_path),
            "--eval-set",
            str(eval_path),
            "--seed",
            "3",
        ],
    )

    train_tcn.main()

    captured_config = captured["config"]
    assert isinstance(captured_config, dict)
    paths = captured_config["paths"]
    assert isinstance(paths, dict)
    assert Path(paths["splits"]) == splits_path
    assert Path(paths["annotations"]) == annotations_path
    assert Path(paths["output_dir"]) == output_path
    assert Path(paths["checkpoint_dir"]) == output_path / "checkpoints"
    assert captured_config["project"]["seed"] == 3
    assert captured["eval_ids"] == ["eval_1"]
    assert config_path.read_bytes() == original_config


def test_tcn_default_output_uses_seed_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.yaml"
    base_output = tmp_path / "legacy-output"
    config = {
        "project": {"seed": 17},
        "paths": {
            "annotations": "annotations.csv",
            "splits": "splits.json",
            "output_dir": str(base_output),
            "checkpoint_dir": str(base_output / "checkpoints"),
        },
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    original_config = config_path.read_bytes()
    captured: dict[str, object] = {}

    def capture_training(config_arg: dict[str, object], eval_ids: list[str] | None = None) -> None:
        captured["config"] = config_arg
        captured["eval_ids"] = eval_ids

    monkeypatch.setattr(train_tcn, "run_training", capture_training)
    monkeypatch.setattr(sys, "argv", ["train_tcn.py", "--config", str(config_path)])

    train_tcn.main()

    captured_config = captured["config"]
    assert isinstance(captured_config, dict)
    paths = captured_config["paths"]
    assert isinstance(paths, dict)
    expected_output = base_output / "runs" / "seed_17"
    assert Path(paths["output_dir"]) == expected_output
    assert Path(paths["checkpoint_dir"]) == expected_output / "checkpoints"
    assert config_path.read_bytes() == original_config