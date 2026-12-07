from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.dataset.data_splitter import (
    blocked_fold_assignment,
    blocked_index_folds,
    blocked_outer_folds,
    blocked_split,
    load_clip_id_list,
    load_split_partitions,
)
from tools.build_splits import build_blocked_splits


def _folder_frame(numbers: range, *, angle: str = "angle_1") -> pd.DataFrame:
    prefix = "a2_" if angle == "angle_2" else ""
    return pd.DataFrame(
        [
            {
                "clip_id": f"{prefix}vh_counter_{number:03d}",
                "stroke_type": "vh_counter",
                "video_path": (
                    f"data/processed/clips/{angle}/VH_counter/BH_side/"
                    f"VH_counter_schlag_{number:03d}_p1.mp4"
                ),
            }
            for number in numbers
        ]
    )


def _numbers_by_id(frame: pd.DataFrame) -> dict[str, int]:
    return {
        row.clip_id: int(row.video_path.split("_schlag_")[1][:3])
        for row in frame.itertuples(index=False)
    }


@pytest.mark.parametrize("seed", range(5))
def test_blocked_split_is_deterministic_disjoint_and_respects_numeric_gap(
    seed: int,
) -> None:
    frame = _folder_frame(range(2, 37, 2))

    splits = blocked_split(frame, seed, gap=2)

    assert splits == blocked_split(frame, seed, gap=2)
    assert all(splits[name] for name in ("train", "val", "test"))
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    numbers = _numbers_by_id(frame)
    for first_name, second_name in (("train", "val"), ("train", "test"), ("val", "test")):
        assert min(
            abs(numbers[first_id] - numbers[second_id])
            for first_id in splits[first_name]
            for second_id in splits[second_name]
        ) >= 2


def test_seed_rotation_wraps_the_ordered_folder() -> None:
    frame = _folder_frame(range(2, 42, 2))

    splits = blocked_split(frame, seed=4)

    train_numbers = {_numbers_by_id(frame)[clip_id] for clip_id in splits["train"]}
    assert min(train_numbers) < 10
    assert max(train_numbers) > 30


def test_blocked_split_rejects_impossible_numeric_gap() -> None:
    frame = _folder_frame(range(1, 19))

    with pytest.raises(ValueError, match="cannot satisfy.*numeric gap=2"):
        blocked_split(frame, seed=4, gap=2)


def test_blocked_outer_folds_partition_each_folder_exactly_once() -> None:
    frame = _folder_frame(range(2, 42, 2))

    folds = blocked_outer_folds(frame)

    assert len(folds) == 5
    test_ids = [clip_id for fold in folds for clip_id in fold["test"]]
    assert len(test_ids) == len(set(test_ids)) == len(frame)
    assert set(test_ids) == set(frame["clip_id"])
    for fold in folds:
        assert set(fold["train"]).isdisjoint(fold["test"])
        assert set(fold["train"]) | set(fold["test"]) == set(frame["clip_id"])
        assert len(fold["test"]) == 4


def test_blocked_outer_folds_test_blocks_are_contiguous_by_clip_number() -> None:
    frame = _folder_frame(range(2, 22, 2))
    numbers = _numbers_by_id(frame)

    for fold in blocked_outer_folds(frame):
        test_numbers = sorted(numbers[clip_id] for clip_id in fold["test"])
        assert test_numbers == list(range(test_numbers[0], test_numbers[-1] + 1, 2))


def test_blocked_fold_assignment_handles_uneven_folder_sizes() -> None:
    frame = _folder_frame(range(1, 8))

    assignment = blocked_fold_assignment(frame)

    sizes = [sum(1 for value in assignment.values() if value == fold) for fold in range(5)]
    assert sum(sizes) == 7
    assert min(sizes) >= 1
    assert max(sizes) - min(sizes) <= 1


def test_blocked_fold_assignment_rejects_folder_smaller_than_fold_count() -> None:
    frame = _folder_frame(range(1, 5))

    with pytest.raises(ValueError, match="needs at least 5 clips"):
        blocked_fold_assignment(frame)


def test_blocked_fold_assignment_rejects_mixed_stroke_types_in_a_folder() -> None:
    frame = _folder_frame(range(1, 11))
    frame.loc[0, "stroke_type"] = "bh_konter"

    with pytest.raises(ValueError, match="one stroke_type"):
        blocked_fold_assignment(frame)


def test_blocked_index_folds_map_outer_blocks_to_row_positions() -> None:
    frame = _folder_frame(range(2, 42, 2)).sample(frac=1, random_state=0).reset_index(drop=True)
    ids = frame["clip_id"].tolist()

    pairs = blocked_index_folds(frame)
    outer = blocked_outer_folds(frame)

    assert len(pairs) == len(outer) == 5
    for (train_idx, test_idx), fold in zip(pairs, outer):
        assert set(train_idx.tolist()).isdisjoint(test_idx.tolist())
        assert {ids[index] for index in test_idx} == set(fold["test"])
        assert {ids[index] for index in train_idx} == set(fold["train"])


def _splits_fixture() -> tuple[pd.DataFrame, list[str]]:
    labels = ("vh_counter", "bh_konter", "vh_topspin", "bh_topspin")
    rows: list[dict[str, str]] = []
    for angle in ("angle_1", "angle_2"):
        prefix = "a2_" if angle == "angle_2" else ""
        for label in labels:
            for number in range(2, 42, 2):
                rows.append(
                    {
                        "clip_id": f"{prefix}{label}_{number:03d}",
                        "stroke_type": label,
                        "angle": angle,
                        "video_path": (
                            f"data/processed/clips/{angle}/{label}/BH_side/"
                            f"{label}_schlag_{number:03d}_p1.mp4"
                        ),
                    }
                )
    holdout_ids = []
    for label in labels:
        clip_id = f"unknown_{label}_001"
        holdout_ids.append(clip_id)
        rows.append(
            {
                "clip_id": clip_id,
                "stroke_type": label,
                "angle": "unknown",
                "video_path": (
                    f"data/processed/clips/unknown_player/{label}/BH_side/"
                    f"{label}_schlag_001_p1.mp4"
                ),
            }
        )
    return pd.DataFrame(rows), holdout_ids


def test_builder_writes_paired_fold_files_and_eval_sets(
    tmp_path: Path,
) -> None:
    annotations, holdout_ids = _splits_fixture()
    output_dir = tmp_path / "splits_5fold_cv"
    payloads = build_blocked_splits(annotations, holdout_ids, output_dir)
    eval_sets = json.loads((output_dir / "eval_sets.json").read_text(encoding="utf-8"))
    angle_1_ids = set(annotations.loc[annotations["angle"] == "angle_1", "clip_id"])
    angle_2_ids = set(annotations.loc[annotations["angle"] == "angle_2", "clip_id"])

    assert len(payloads) == 10
    assert len(list(output_dir.glob("*.json"))) == 11
    assert len(list((output_dir / "eval_sets").glob("*.json"))) == 11
    assert eval_sets["U"] == sorted(holdout_ids)
    assert load_clip_id_list(output_dir / "eval_sets" / "U.json") == sorted(holdout_ids)
    test_union: set[str] = set()
    for fold in range(5):
        angle_1_split = payloads[f"A_fold{fold}"]
        combined_split = payloads[f"B_fold{fold}"]
        assert json.loads((output_dir / f"A_fold{fold}.json").read_text(encoding="utf-8")) == angle_1_split
        assert set(combined_split["test"]) & angle_1_ids == set(angle_1_split["test"])
        assert eval_sets["T1"][f"fold{fold}"] == angle_1_split["test"]
        assert set(eval_sets["T2"][f"fold{fold}"]) == set(combined_split["test"]) & angle_2_ids
        assert load_clip_id_list(output_dir / "eval_sets" / f"T1_fold{fold}.json") == eval_sets["T1"][f"fold{fold}"]
        assert load_clip_id_list(output_dir / "eval_sets" / f"T2_fold{fold}.json") == eval_sets["T2"][f"fold{fold}"]
        for split_name in ("train", "test"):
            assert set(combined_split[split_name]).isdisjoint(holdout_ids)
        test_union |= set(combined_split["test"])
    assert test_union == angle_1_ids | angle_2_ids


def test_builder_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    annotations, holdout_ids = _splits_fixture()
    output_dir = tmp_path / "splits_5fold_cv"
    build_blocked_splits(annotations, holdout_ids, output_dir)

    with pytest.raises(FileExistsError, match="--force"):
        build_blocked_splits(annotations, holdout_ids, output_dir)

    build_blocked_splits(annotations, holdout_ids, output_dir, overwrite=True)


def test_load_split_partitions_accepts_fold_file_without_val(tmp_path: Path) -> None:
    path = tmp_path / "A_fold0.json"
    path.write_text(json.dumps({"train": ["a", "b"], "test": ["c"]}), encoding="utf-8")

    partitions = load_split_partitions(path)

    assert partitions == {"train": ["a", "b"], "test": ["c"]}


def test_load_split_partitions_keeps_legacy_val_partition(tmp_path: Path) -> None:
    path = tmp_path / "splits.json"
    path.write_text(
        json.dumps({"train": ["a"], "val": ["b"], "test": ["c"]}), encoding="utf-8"
    )

    assert set(load_split_partitions(path)) == {"train", "val", "test"}


def test_load_split_partitions_rejects_missing_test_partition(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": ["a"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing partition"):
        load_split_partitions(path)


def test_load_split_partitions_rejects_overlapping_partitions(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": ["a", "b"], "test": ["b"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="overlap"):
        load_split_partitions(path)