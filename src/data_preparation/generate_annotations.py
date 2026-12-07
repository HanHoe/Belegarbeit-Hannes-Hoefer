"""Generate dataset annotations from configured clip source folders."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_OUTPUT_PATH = Path("data/metadata/annotations.csv")
ANNOTATION_COLUMNS = ["clip_id", "stroke_type", "player", "video_path", "clip_path", "status", "angle"]


def extract_clip_id(filepath: Path, label: str, folder_key: str) -> str:
    """Build a deterministic clip ID from filename and source folder."""
    numbers = re.findall(r"\d+", filepath.stem)
    schlag_num = numbers[0].zfill(3) if numbers else "000"

    normalized_folder = folder_key.replace("\\", "/").lower()
    if "/angle_2/" in f"/{normalized_folder.strip('/')}/":
        angle_1_folder = normalized_folder.replace("/angle_2/", "/angle_1/", 1)
        return "a2_" + extract_clip_id(filepath, label, angle_1_folder)
    if normalized_folder.endswith("vh_counter/bh_side"):
        return f"vh_counter_bh_{schlag_num}"
    if normalized_folder.endswith("vh_counter/vh_side"):
        return f"vh_counter_vh_{schlag_num}"
    if normalized_folder.endswith("bh_counter/bh_side"):
        return f"bh_konter_bh_{schlag_num}"
    if normalized_folder.endswith("bh_counter/vh_side"):
        return f"bh_konter_vh_{schlag_num}"
    if normalized_folder.endswith("vh_topspin/bh_side"):
        return f"vh_topspin_bh_{schlag_num}"
    if normalized_folder.endswith("vh_topspin/vh_side"):
        return f"vh_topspin_vh_{schlag_num}"
    if normalized_folder.endswith("bh_topspin/bh_side"):
        return f"bh_topspin_bh_{schlag_num}"
    if normalized_folder.endswith("bh_topspin/vh_side"):
        return f"bh_topspin_vh_{schlag_num}"
    if normalized_folder.endswith(("/unknown_player/bh_counter", "/unknown_player/bh_topspin")):
        player_match = re.search(r"_p(\d+)$", filepath.stem, re.IGNORECASE)
        player_suffix = f"_p{player_match.group(1)}" if player_match else ""
        return f"{label}_{schlag_num}{player_suffix}"
    return f"{label}_{schlag_num}"


def _angle_from_video_path(video_path: str) -> str:
    normalized_path = "/" + video_path.replace("\\", "/").strip("/").lower() + "/"
    for angle in ("angle_1", "angle_2"):
        if f"/{angle}/" in normalized_path:
            return angle
    return "unknown"


def build_annotation_rows(
    clip_sources: dict[str, str],
    project_root: Path,
    file_lister: Callable[..., Iterable[Path]] | None = None,
    folder_exists: Callable[[str], bool] | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Collect annotation rows from all configured clip source folders."""
    rows: list[dict[str, str]] = []
    missing_folders: list[str] = []

    def _default_file_lister(folder_path: Path) -> Iterable[Path]:
        return sorted(folder_path.glob("*.mp4"), key=lambda path: path.name)

    def _default_folder_exists(folder_key: str) -> bool:
        return (project_root / folder_key).is_dir()

    file_lister = file_lister or _default_file_lister
    folder_exists = folder_exists or _default_folder_exists

    for folder_key, label in clip_sources.items():
        folder_path = project_root / folder_key
        if not folder_exists(folder_key):
            print(f"WARNING: Missing folder '{folder_key}' - skipping.")
            missing_folders.append(folder_key)
            continue

        for clip_file in file_lister(folder_path):
            if clip_file.suffix.lower() != ".mp4":
                continue
            clip_rel_path = clip_file.relative_to(project_root).as_posix()
            rows.append(
                {
                    "clip_id": extract_clip_id(clip_file, label, folder_key),
                    "stroke_type": label,
                    "player": "unknown",
                    "video_path": clip_rel_path,
                    "clip_path": clip_rel_path,
                    "status": "raw",
                    "angle": _angle_from_video_path(clip_rel_path),
                }
            )

    return rows, missing_folders


def _load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    return config


def _resolve_path(path_value: Path | str, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def _merge_with_existing_annotations(generated_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Merge generated rows with existing annotations while preserving progress fields."""
    if generated_df.empty:
        return generated_df

    if not output_path.exists():
        return generated_df

    existing_df = pd.read_csv(output_path, dtype=str).fillna("")
    if existing_df.empty or "clip_id" not in existing_df.columns:
        return generated_df

    if "clip_path" not in existing_df.columns and "video_path" in existing_df.columns:
        existing_df["clip_path"] = existing_df["video_path"]
    if "video_path" not in existing_df.columns and "clip_path" in existing_df.columns:
        existing_df["video_path"] = existing_df["clip_path"]

    existing_df = existing_df.drop_duplicates(subset=["clip_id"], keep="first")
    existing_df = existing_df.set_index("clip_id", drop=False)
    generated_df = generated_df.set_index("clip_id", drop=False)

    merged = generated_df.copy()

    # Keep manually curated/player progress values if available.
    if "player" in existing_df.columns:
        old_player = existing_df.loc[merged.index.intersection(existing_df.index), "player"]
        for clip_id, player in old_player.items():
            if player:
                merged.at[clip_id, "player"] = player

    # Preserve lifecycle status and additional generated artifacts.
    for column in ("status", "preprocessed_path", "pose_path", "n_frames", "pose_quality"):
        if column not in existing_df.columns:
            continue
        old_values = existing_df.loc[merged.index.intersection(existing_df.index), column]
        if column not in merged.columns:
            merged[column] = ""
        for clip_id, value in old_values.items():
            if value:
                merged.at[clip_id, column] = value

    # Carry forward any extra columns that are not part of the base schema.
    known_columns = set(ANNOTATION_COLUMNS) | {"preprocessed_path", "pose_path", "n_frames", "pose_quality"}
    for column in existing_df.columns:
        if column in known_columns:
            continue
        if column not in merged.columns:
            merged[column] = ""
        old_values = existing_df.loc[merged.index.intersection(existing_df.index), column]
        for clip_id, value in old_values.items():
            if value:
                merged.at[clip_id, column] = value

    return merged.reset_index(drop=True)


def generate_annotations(
    config_path: Path,
    output_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, list[str]]:
    """Generate annotations CSV and return dataframe plus missing folders."""
    config = _load_config(config_path)

    clip_sources = config.get("data", {}).get("clip_sources")
    if not isinstance(clip_sources, dict) or not clip_sources:
        raise ValueError("config.yaml must contain data.clip_sources with at least one folder mapping")

    stroke_types = config.get("data", {}).get("stroke_types") or []
    if not isinstance(stroke_types, list):
        stroke_types = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"INFO: Regenerating existing annotations file at {output_path}")

    rows, missing_folders = build_annotation_rows(clip_sources=clip_sources, project_root=project_root)
    df = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    if not df.empty:
        df = _merge_with_existing_annotations(df, output_path)
        df = df.sort_values(["stroke_type", "clip_id"]).drop_duplicates(subset=["clip_id"], keep="first")
        df = df.reset_index(drop=True)

    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"INFO: Wrote {len(df)} rows to {output_path}")
    print("Class distribution:")
    if stroke_types:
        for stroke_type in stroke_types:
            count = int((df["stroke_type"] == stroke_type).sum()) if not df.empty else 0
            print(f"  {stroke_type}: {count}")
    elif not df.empty:
        counts = df.groupby("stroke_type").size().sort_index()
        for stroke_type, count in counts.items():
            print(f"  {stroke_type}: {int(count)}")
    else:
        print("  (no clips found)")

    return df, missing_folders


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate annotations.csv from configured clip folders")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV path (default: data/metadata/annotations.csv)",
    )
    args = parser.parse_args()

    config_path = _resolve_path(args.config, PROJECT_ROOT)
    output_path = _resolve_path(args.output, PROJECT_ROOT)

    generate_annotations(config_path=config_path, output_path=output_path, project_root=PROJECT_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
