"""Build a test-only holdout ledger for the unknown_player generalization clips.

These clips come from a different player and must never be merged into
data/metadata/splits.json — re-running data_splitter.py on the full annotations
without excluding them would risk leaking them into train/val.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.provenance import add_source_group

HOLDOUT_PREFIX = "data/processed/clips/unknown_player/"
ALL_ACTIVE_LABELS = ("vh_counter", "bh_konter", "vh_topspin", "bh_topspin")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "metadata" / "annotations.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "metadata" / "splits.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "metadata" / "generalization_holdout.json")
    args = parser.parse_args()

    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    annotations = add_source_group(annotations)
    holdout = annotations[annotations["video_path"].str.startswith(HOLDOUT_PREFIX)]
    if holdout.empty:
        raise ValueError(f"No annotations found under {HOLDOUT_PREFIX}")

    split_paths = (
        sorted(args.splits.glob("*.json"))
        if args.splits.is_dir()
        else [args.splits]
    )
    if not split_paths:
        raise FileNotFoundError(f"No split JSON files found in {args.splits}")

    holdout_ids = set(holdout["clip_id"].astype(str))
    for split_path in split_paths:
        splits = json.loads(split_path.read_text(encoding="utf-8"))
        missing = {"train", "val", "test"} - set(splits)
        if missing:
            raise ValueError(f"{split_path} is missing split partition(s): {sorted(missing)}")
        assigned = {str(cid) for name in ("train", "val", "test") for cid in splits[name]}
        leaked = sorted(holdout_ids & assigned)
        if leaked:
            raise ValueError(f"Holdout clip_id(s) already present in {split_path}: {leaked}")

    classes_covered = sorted(holdout["stroke_type"].unique())
    classes_missing = sorted(set(ALL_ACTIVE_LABELS) - set(classes_covered))
    payload = {
        "holdout": sorted(holdout["clip_id"].tolist()),
        "classes_covered": classes_covered,
        "classes_missing": classes_missing,
        "source_group": sorted(holdout["source_group"].unique().tolist()),
        "split_files_checked": [str(path) for path in split_paths],
        "note": (
            "Test-only generalization set from a different player; "
            "do not train on these clips."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['holdout'])} holdout clip_ids to {args.output}")
    print(f"Classes covered: {classes_covered}; missing: {classes_missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
