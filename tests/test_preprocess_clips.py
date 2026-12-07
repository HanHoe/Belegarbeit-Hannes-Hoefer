"""Tests for preprocess_clips — resize video clips to target resolution."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_preparation.preprocess_clips import (  # noqa: E402
    preprocess_clips,
    resize_clip,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_annotations_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _fake_video_frames(h: int = 480, w: int = 640, n: int = 5) -> list[np.ndarray]:
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(n)]


# ---------------------------------------------------------------------------
# Unit tests for resize_clip
# ---------------------------------------------------------------------------

class TestResizeClip:
    def test_returns_false_when_video_cannot_be_opened(self, tmp_path: Path) -> None:
        src = tmp_path / "missing.mp4"
        dst = tmp_path / "out.mp4"
        result = resize_clip(src, dst, width=320, height=240)
        assert result is False

    def test_creates_output_file_for_valid_video(self, tmp_path: Path) -> None:
        """Use a mock VideoCapture so we don't need a real video file."""
        src = tmp_path / "clip.mp4"
        src.write_bytes(b"dummy")
        dst = tmp_path / "out" / "clip.mp4"

        frames = _fake_video_frames(h=240, w=320, n=3)
        read_returns = [(True, f) for f in frames] + [(False, None)]

        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True
        cap_mock.get.return_value = 30.0
        cap_mock.read.side_effect = read_returns

        writer_mock = MagicMock()

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("cv2.VideoWriter", return_value=writer_mock):
                with patch("cv2.VideoWriter_fourcc", return_value=0x58564944):
                    result = resize_clip(src, dst, width=640, height=480)

        assert result is True
        assert dst.parent.exists()
        # Three frames were written
        assert writer_mock.write.call_count == 3

    def test_resizes_frames_to_target_dimensions(self, tmp_path: Path) -> None:
        src = tmp_path / "clip.mp4"
        src.write_bytes(b"dummy")
        dst = tmp_path / "out.mp4"

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True
        cap_mock.get.return_value = 60.0
        cap_mock.read.side_effect = [(True, frame), (False, None)]

        written_frames: list[np.ndarray] = []
        writer_mock = MagicMock()
        writer_mock.write.side_effect = lambda f: written_frames.append(f)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("cv2.VideoWriter", return_value=writer_mock):
                with patch("cv2.VideoWriter_fourcc", return_value=0):
                    resize_clip(src, dst, width=640, height=480)

        assert len(written_frames) == 1
        assert written_frames[0].shape == (480, 640, 3)

    def test_writes_target_fps(self, tmp_path: Path) -> None:
        src = tmp_path / "clip.mp4"
        src.write_bytes(b"dummy")
        dst = tmp_path / "out.mp4"

        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True
        cap_mock.get.return_value = 60.0  # original FPS
        cap_mock.read.side_effect = [(False, None)]

        writer_calls: list = []

        def fake_video_writer(path, fourcc, fps, size):
            writer_calls.append(fps)
            return MagicMock()

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("cv2.VideoWriter", side_effect=fake_video_writer):
                with patch("cv2.VideoWriter_fourcc", return_value=0):
                    resize_clip(src, dst, width=640, height=480, target_fps=30.0)

        assert writer_calls == [30.0]

    def test_subsamples_frames_to_target_fps(self, tmp_path: Path) -> None:
        src = tmp_path / "clip.mp4"
        src.write_bytes(b"dummy")
        dst = tmp_path / "out.mp4"

        frames = _fake_video_frames(h=240, w=320, n=6)
        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True
        cap_mock.get.return_value = 60.0
        cap_mock.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]

        writer_mock = MagicMock()

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("cv2.VideoWriter", return_value=writer_mock):
                with patch("cv2.VideoWriter_fourcc", return_value=0):
                    resize_clip(src, dst, width=640, height=480, target_fps=30.0)

        assert writer_mock.write.call_count == 3


# ---------------------------------------------------------------------------
# Integration tests for preprocess_clips
# ---------------------------------------------------------------------------

class TestPreprocessClips:
    def _make_config(self, tmp_path: Path) -> Path:
        cfg = {
            "data": {
                "video": {"target_width": 640, "target_height": 480, "codec": "mp4v"},
                "clip_sources": {},
                "stroke_types": [],
            }
        }
        p = tmp_path / "config.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return p

    def test_adds_preprocessed_path_column(self, tmp_path: Path) -> None:
        rows = [
            {"clip_id": "vh_counter_bh_086", "stroke_type": "vh_counter",
             "player": "unknown", "video_path": "data/clip1.mp4", "status": "raw"},
        ]
        ann_path = tmp_path / "annotations.csv"
        _make_annotations_csv(ann_path, rows)
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        (tmp_path / "data" / "clip1.mp4").write_bytes(b"dummy")

        output_dir = tmp_path / "normalized"

        with patch("src.data_preparation.preprocess_clips.resize_clip", return_value=True):
            df = preprocess_clips(
                annotations_path=ann_path,
                output_dir=output_dir,
                width=640,
                height=480,
                target_fps=30.0,
                project_root=tmp_path,
            )

        assert "preprocessed_path" in df.columns
        assert df.loc[0, "preprocessed_path"] != ""

    def test_skip_existing_does_not_reprocess(self, tmp_path: Path) -> None:
        rows = [
            {"clip_id": "vh_push_010", "stroke_type": "vh_push",
             "player": "unknown", "video_path": "data/clip1.mp4", "status": "raw"},
        ]
        ann_path = tmp_path / "annotations.csv"
        _make_annotations_csv(ann_path, rows)

        output_dir = tmp_path / "normalized"
        output_dir.mkdir(parents=True)
        existing = output_dir / "vh_push_010.mp4"
        existing.write_bytes(b"x")

        with patch("src.data_preparation.preprocess_clips.resize_clip") as mock_resize:
            preprocess_clips(
                annotations_path=ann_path,
                output_dir=output_dir,
                width=640,
                height=480,
                target_fps=30.0,
                skip_existing=True,
                project_root=tmp_path,
            )
            mock_resize.assert_not_called()

    def test_failed_clip_not_added_to_preprocessed_path(self, tmp_path: Path) -> None:
        rows = [
            {"clip_id": "bad_clip", "stroke_type": "vh_counter",
             "player": "unknown", "video_path": "data/bad.mp4", "status": "raw"},
        ]
        ann_path = tmp_path / "annotations.csv"
        _make_annotations_csv(ann_path, rows)

        with patch("src.data_preparation.preprocess_clips.resize_clip", return_value=False):
            df = preprocess_clips(
                annotations_path=ann_path,
                output_dir=tmp_path / "out",
                width=640,
                height=480,
                target_fps=30.0,
                project_root=tmp_path,
            )

        assert df.loc[0, "preprocessed_path"] == ""

    def test_failed_clip_row_marked_preprocess_failed(self, tmp_path: Path) -> None:
        rows = [
            {"clip_id": "bad_clip", "stroke_type": "vh_counter",
             "player": "unknown", "video_path": "data/bad.mp4", "status": "raw"},
        ]
        ann_path = tmp_path / "annotations.csv"
        _make_annotations_csv(ann_path, rows)

        with patch("src.data_preparation.preprocess_clips.resize_clip", return_value=False):
            preprocess_clips(
                annotations_path=ann_path,
                output_dir=tmp_path / "out",
                width=640,
                height=480,
                target_fps=30.0,
                project_root=tmp_path,
            )

        reloaded = pd.read_csv(ann_path)
        assert reloaded.loc[0, "status"] == "preprocess_failed"

    def test_csv_is_updated_on_disk(self, tmp_path: Path) -> None:
        rows = [
            {"clip_id": "vh_counter_vh_017", "stroke_type": "vh_counter",
             "player": "unknown", "video_path": "v.mp4", "status": "raw"},
        ]
        ann_path = tmp_path / "annotations.csv"
        _make_annotations_csv(ann_path, rows)

        with patch("src.data_preparation.preprocess_clips.resize_clip", return_value=True):
            preprocess_clips(
                annotations_path=ann_path,
                output_dir=tmp_path / "out",
                width=640,
                height=480,
                target_fps=30.0,
                project_root=tmp_path,
            )

        reloaded = pd.read_csv(ann_path)
        assert "preprocessed_path" in reloaded.columns
        assert reloaded.loc[0, "preprocessed_path"] != ""
