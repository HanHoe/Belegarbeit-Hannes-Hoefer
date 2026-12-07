"""Command-line entry point for validating a graph JSON directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .graph import validate_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an Epic 8 claim graph")
    parser.add_argument("graph_dir", type=Path)
    args = parser.parse_args()
    graph_dir = args.graph_dir
    claims = json.loads((graph_dir / "claims.json").read_text(encoding="utf-8"))
    edges = json.loads((graph_dir / "edges.json").read_text(encoding="utf-8"))
    sources = json.loads((graph_dir / "sources.json").read_text(encoding="utf-8"))
    validate_graph(claims, edges, sources)
    print(f"valid: {graph_dir}")


if __name__ == "__main__":
    main()