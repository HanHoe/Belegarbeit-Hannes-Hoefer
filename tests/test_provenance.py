"""Tests for explicit source-group provenance handling."""

from __future__ import annotations

import pandas as pd
import pytest

from src.dataset.provenance import add_source_group, derive_source_group, summarize_source_groups


def test_derive_source_group_is_stable_and_explicit() -> None:
    assert derive_source_group("data\\processed\\clips\\angle_1\\VH_counter\\BH_side\\clip.mp4") == (
        "source_folder:data/processed/clips/angle_1/VH_counter/BH_side"
    )


def test_source_group_summary_detects_class_confounded_folders() -> None:
    annotations = pd.DataFrame(
        {
            "clip_id": ["a", "b", "c", "d"],
            "stroke_type": ["vh_counter", "vh_counter", "bh_konter", "bh_konter"],
            "video_path": [
                "data/processed/clips/angle_1/VH_counter/BH_side/a.mp4",
                "data/processed/clips/angle_1/VH_counter/BH_side/b.mp4",
                "data/processed/clips/angle_1/BH_counter/BH_side/c.mp4",
                "data/processed/clips/angle_1/BH_counter/BH_side/d.mp4",
            ],
        }
    )

    enriched = add_source_group(annotations)
    report = summarize_source_groups(enriched)

    assert report["n_groups"] == 2
    assert report["grouped_split_eligible"] is False
    assert len(report["class_confounded_groups"]) == 2
    assert report["session_generalisation_claim_allowed"] is False
    assert "source/domain-shift" in report["warning"]


def test_source_group_derivation_rejects_missing_paths() -> None:
    annotations = pd.DataFrame(
        {"clip_id": ["a"], "stroke_type": ["vh_counter"], "video_path": [""]}
    )

    with pytest.raises(ValueError, match="without video_path"):
        add_source_group(annotations)
