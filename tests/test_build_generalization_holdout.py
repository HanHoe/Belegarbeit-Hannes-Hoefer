from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from tools.build_generalization_holdout import main


def test_holdout_checks_every_split_file_in_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    annotations_path = tmp_path / "annotations.csv"
    pd.DataFrame(
        [
            {
                "clip_id": "unknown_001",
                "stroke_type": "vh_counter",
                "video_path": "data/processed/clips/unknown_player/vh_counter/clip.mp4",
            }
        ]
    ).to_csv(annotations_path, index=False)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "A_seed0.json").write_text(
        json.dumps({"train": ["known_001"], "val": [], "test": []}),
        encoding="utf-8",
    )
    (splits_dir / "B_seed0.json").write_text(
        json.dumps({"train": [], "val": ["unknown_001"], "test": []}),
        encoding="utf-8",
    )
    output_path = tmp_path / "holdout.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_generalization_holdout.py",
            "--annotations",
            str(annotations_path),
            "--splits",
            str(splits_dir),
            "--output",
            str(output_path),
        ],
    )

    with pytest.raises(ValueError, match="B_seed0.json"):
        main()

    assert not output_path.exists()