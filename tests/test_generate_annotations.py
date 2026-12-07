"""Tests for the annotations generation script."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_preparation.generate_annotations import (  # noqa: E402
    DEFAULT_OUTPUT_PATH,
    build_annotation_rows,
    extract_clip_id,
    generate_annotations,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"dummy")


def test_extract_clip_id_uses_expected_prefixes() -> None:
    bh_side_file = Path("data/processed/clips/angle_1/VH_counter/BH_side/vh_konter_schlag_086_p1.mp4")
    vh_side_file = Path("data/processed/clips/angle_1/VH_counter/VH_side/vh_konter_schlag_017_p1.mp4")
    vh_push_file = Path("data/processed/clips/VH_push/VH_BH_push_schlag_010.mp4")
    bh_konter_bh_file = Path("data/processed/clips/angle_1/BH_counter/BH_side/BH_konter_topspin_schlag_003_p1.mp4")
    bh_konter_vh_file = Path("data/processed/clips/angle_1/BH_counter/VH_side/BH_konter_topspin_schlag_080_p2.mp4")
    unknown_bh_counter_file = Path("data/processed/clips/unknown_player/BH_counter/BH_counter_schlag_025_p2.mp4")
    unknown_bh_topspin_file = Path("data/processed/clips/unknown_player/BH_topspin/BH_topspin_schlag_044_p1.mp4")

    assert extract_clip_id(bh_side_file, "vh_counter", "data/processed/clips/angle_1/VH_counter/BH_side") == "vh_counter_bh_086"
    assert extract_clip_id(vh_side_file, "vh_counter", "data/processed/clips/angle_1/VH_counter/VH_side") == "vh_counter_vh_017"
    assert extract_clip_id(vh_push_file, "vh_push", "data/processed/clips/VH_push") == "vh_push_010"
    assert extract_clip_id(bh_konter_bh_file, "bh_konter", "data/processed/clips/angle_1/BH_counter/BH_side") == "bh_konter_bh_003"
    assert extract_clip_id(bh_konter_vh_file, "bh_konter", "data/processed/clips/angle_1/BH_counter/VH_side") == "bh_konter_vh_080"
    assert extract_clip_id(unknown_bh_counter_file, "bh_konter", "data/processed/clips/unknown_player/BH_counter") == "bh_konter_025_p2"
    assert extract_clip_id(unknown_bh_topspin_file, "bh_topspin", "data/processed/clips/unknown_player/BH_topspin") == "bh_topspin_044_p1"


def test_angle_2_clip_ids_are_prefixed_without_changing_other_sources() -> None:
    angle_1_folder = "data/processed/clips/angle_1/VH_counter/BH_side"
    angle_2_folder = "data/processed/clips/angle_2/VH_counter/BH_side"
    unknown_folder = "data/processed/clips/unknown_player/VH_counter"
    clip = Path("vh_konter_schlag_003_p1.mp4")

    assert extract_clip_id(clip, "vh_counter", angle_1_folder) == "vh_counter_bh_003"
    assert extract_clip_id(clip, "vh_counter", angle_2_folder) == "a2_vh_counter_bh_003"
    assert extract_clip_id(clip, "vh_counter", unknown_folder) == "vh_counter_003"


def test_build_annotation_rows_derives_angle_and_keeps_ids_unique(tmp_path: Path) -> None:
    sources = {
        "data/processed/clips/angle_1/VH_counter/BH_side": "vh_counter",
        "data/processed/clips/angle_2/VH_counter/BH_side": "vh_counter",
        "data/processed/clips/unknown_player/VH_counter": "vh_counter",
    }
    paths = {
        "data/processed/clips/angle_1/VH_counter/BH_side": "vh_konter_schlag_003_p1.mp4",
        "data/processed/clips/angle_2/VH_counter/BH_side": "vh_konter_schlag_003_p1.mp4",
        "data/processed/clips/unknown_player/VH_counter": "vh_konter_schlag_005_p1.mp4",
    }
    for folder, filename in paths.items():
        _touch(tmp_path / folder / filename)

    rows, missing_folders = build_annotation_rows(sources, tmp_path)

    assert missing_folders == []
    assert len({row["clip_id"] for row in rows}) == 3
    assert {row["angle"] for row in rows} == {"angle_1", "angle_2", "unknown"}


def test_config_has_eight_angle_2_clip_sources() -> None:
    config = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    sources = config["data"]["clip_sources"]
    expected = {
        f"data/processed/clips/angle_2/{stroke}/{side}": label
        for stroke, label in (
            ("BH_counter", "bh_konter"),
            ("BH_topspin", "bh_topspin"),
            ("VH_counter", "vh_counter"),
            ("VH_topspin", "vh_topspin"),
        )
        for side in ("BH_side", "VH_side")
    }

    assert {path: label for path, label in sources.items() if "/angle_2/" in path} == expected


def test_build_annotation_rows_skips_missing_folders() -> None:
    project_root = Path("/repo")
    clip_sources = {
        "data/processed/clips/angle_1/VH_counter/BH_side": "vh_counter",
        "data/processed/clips/angle_1/BH_counter/BH_side": "bh_konter",
    }

    existing_files = [
        project_root / "data/processed/clips/angle_1/VH_counter/BH_side/vh_konter_schlag_086_p1.mp4",
        project_root / "data/processed/clips/angle_1/VH_counter/BH_side/vh_konter_schlag_088_p1.mp4",
    ]
    folder_existence = {
        "data/processed/clips/angle_1/VH_counter/BH_side": True,
        "data/processed/clips/angle_1/BH_counter/BH_side": False,
    }

    rows, missing_folders = build_annotation_rows(
        clip_sources=clip_sources,
        project_root=project_root,
        file_lister=lambda *_args, **_kwargs: existing_files,
        folder_exists=lambda folder_key: folder_existence[folder_key],
    )

    assert len(rows) == 2
    assert {row["stroke_type"] for row in rows} == {"vh_counter"}
    assert missing_folders == ["data/processed/clips/angle_1/BH_counter/BH_side"]


def test_generate_annotations_creates_csv_and_returns_dataframe(tmp_path: Path) -> None:
    project_root = tmp_path
    _touch(project_root / "data/processed/clips/angle_1/VH_counter/BH_side/vh_konter_schlag_086_p1.mp4")
    _touch(project_root / "data/processed/clips/angle_1/VH_counter/VH_side/vh_konter_schlag_017_p1.mp4")
    _touch(project_root / "data/processed/clips/VH_push/VH_BH_push_schlag_010.mp4")
    _touch(project_root / "data/processed/clips/angle_1/BH_counter/BH_side/BH_konter_topspin_schlag_003_p1.mp4")
    _touch(project_root / "data/processed/clips/angle_1/BH_counter/VH_side/BH_konter_topspin_schlag_080_p2.mp4")

    config_path = project_root / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "clip_sources": {
                        "data/processed/clips/angle_1/VH_counter/BH_side": "vh_counter",
                        "data/processed/clips/angle_1/VH_counter/VH_side": "vh_counter",
                        "data/processed/clips/VH_push": "vh_push",
                        "data/processed/clips/angle_1/BH_counter/BH_side": "bh_konter",
                        "data/processed/clips/angle_1/BH_counter/VH_side": "bh_konter",
                    },
                    "stroke_types": ["vh_counter", "vh_push", "bh_konter"],
                }
            }
        ),
        encoding="utf-8",
    )

    output_path = project_root / DEFAULT_OUTPUT_PATH
    df, missing_folders = generate_annotations(
        config_path=config_path,
        output_path=output_path,
        project_root=project_root,
    )

    assert output_path.exists()
    assert list(df.columns) == ["clip_id", "stroke_type", "player", "video_path", "clip_path", "status", "angle"]
    assert len(df) == 5
    assert df["clip_id"].is_unique
    assert set(df["stroke_type"]) == {"vh_counter", "vh_push", "bh_konter"}
    assert all(Path(project_root / video_path).exists() for video_path in df["video_path"])
    assert list(df["clip_path"]) == list(df["video_path"])
    assert missing_folders == []

    csv_df = pd.read_csv(output_path)
    assert csv_df.shape == (5, 7)


def test_generate_annotations_is_idempotent_and_preserves_existing_fields(tmp_path: Path) -> None:
    project_root = tmp_path
    clip_file = project_root / "data/processed/clips/VH_push/VH_BH_push_schlag_010.mp4"
    _touch(clip_file)

    config_path = project_root / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "clip_sources": {
                        "data/processed/clips/VH_push": "vh_push",
                    },
                    "stroke_types": ["vh_push"],
                }
            }
        ),
        encoding="utf-8",
    )

    output_path = project_root / DEFAULT_OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "clip_id": "vh_push_010",
                "stroke_type": "vh_push",
                "player": "unknown",
                "video_path": "data/processed/clips/VH_push/VH_BH_push_schlag_010.mp4",
                "status": "preprocessed",
                "preprocessed_path": "data/processed/clips_normalized/vh_push_010.mp4",
                "pose_path": "data/poses/vh_push_010.npy",
            },
            {
                "clip_id": "vh_push_010",
                "stroke_type": "vh_push",
                "player": "unknown",
                "video_path": "data/processed/clips/VH_push/VH_BH_push_schlag_010.mp4",
                "status": "preprocessed",
                "preprocessed_path": "data/processed/clips_normalized/vh_push_010.mp4",
                "pose_path": "data/poses/vh_push_010.npy",
            },
        ]
    ).to_csv(output_path, index=False)

    df, missing_folders = generate_annotations(
        config_path=config_path,
        output_path=output_path,
        project_root=project_root,
    )

    assert missing_folders == []
    assert len(df) == 1
    assert df["clip_id"].is_unique
    assert df.loc[0, "status"] == "preprocessed"
    assert df.loc[0, "preprocessed_path"] == "data/processed/clips_normalized/vh_push_010.mp4"
    assert df.loc[0, "pose_path"] == "data/poses/vh_push_010.npy"
