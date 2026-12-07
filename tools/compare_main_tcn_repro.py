"""Compare retrained baseline TCN runs with the original main TCN run (results/run_1080p60)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results" / "run_1080p60"
REPRO = ROOT / "results" / "tcn_variants" / "baseline_repro"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _same(original: Path, repro: Path, keys: tuple[str, ...] | None = None) -> bool:
    if not original.exists() or not repro.exists():
        return False
    a, b = _load(original), _load(repro)
    if keys is None:
        return a == b
    return all(a.get(key) == b.get(key) for key in keys)


def _t1_metrics(original: Path, repro: Path) -> bool:
    """T1 is the original test report; the retrained model is scored on the same clips via eval/T1."""
    scored = repro / "eval" / "T1" / "tcn_report.json"
    if not scored.exists():
        return False
    return _load(original / "test_report.json")["test"] == _load(scored)["metrics"]


def main() -> int:
    failures = 0
    print("fold    T1(training run + T1 metrics)  T2   U")
    for family in ("A", "B"):
        for fold in range(5):
            o = ORIGINAL / family / f"fold{fold}" / "tcn"
            r = REPRO / family / f"fold{fold}" / "tcn"
            train = _same(o / "test_report.json", r / "test_report.json", ("inner_cv", "history"))
            t1 = train and _t1_metrics(o, r)
            t2 = _same(o / "eval" / "T2" / "tcn_report.json", r / "eval" / "T2" / "tcn_report.json", ("metrics",))
            u = _same(o / "eval" / "U" / "tcn_report.json", r / "eval" / "U" / "tcn_report.json", ("metrics",))
            failures += not (t1 and t2 and u)
            print(f"{family}{fold}      {'OK' if t1 else 'DIFF'}   {'OK' if t2 else 'DIFF'}   {'OK' if u else 'DIFF'}")
    print("all identical" if not failures else f"{failures} fold(s) differ or are missing")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
