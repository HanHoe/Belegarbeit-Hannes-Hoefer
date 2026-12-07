"""Build the first curated claim-graph pilot from the selected source PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

from .graph import build_graph, format_apa_citation
from .render import render_graph

PILOT_SOURCE = {
    "id": "kulkarni_shenoy_2021",
    "title": "Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation",
    "authors": ["Kulkarni", "Shenoy"],
    "year": 2021,
    "doi": "10.1109/cvprw53098.2021.00515",
    "url": "https://doi.org/10.1109/CVPRW53098.2021.00515",
}

PILOT_CLAIMS = [
    {
        "statement": "The study uses a dataset of 22,111 videos covering 11 basic table-tennis strokes from 14 professional players.",
        "topics": ["dataset", "table-tennis", "stroke-recognition"],
    },
    {
        "statement": "The method represents players using two-dimensional human-pose estimation.",
        "topics": ["pose-estimation", "representation"],
    },
    {
        "statement": "A temporal convolutional neural network is used for multiclass stroke classification.",
        "topics": ["temporal-modeling", "classification"],
    },
    {
        "statement": "The reported validation accuracy is 99.37%.",
        "topics": ["evaluation", "classification"],
    },
    {
        "statement": "The best reported accuracy for a player excluded from training and validation is 98.72%.",
        "topics": ["evaluation", "generalization"],
    },
    {
        "statement": "Because no suitable public dataset was available, the study collected a new dataset.",
        "topics": ["dataset", "limitation"],
    },
]


def _edge(source_claim_id: int, target_claim_id: int, relation_type: str) -> dict[str, object]:
    location = "p. 1"
    return {
        "source_claim_id": source_claim_id,
        "target_claim_id": target_claim_id,
        "source_id": PILOT_SOURCE["id"],
        "relation_type": relation_type,
        "citation": format_apa_citation(PILOT_SOURCE, location=location),
        "location": location,
    }


def build_pilot(source_pdf: str | Path, output_root: str | Path, *, created_at: str | None = None) -> Path:
    """Build the curated pilot after confirming its evidence source is present."""
    source_path = Path(source_pdf)
    if not source_path.is_file():
        raise FileNotFoundError(f"pilot source PDF not found: {source_path}")
    if source_path.suffix.lower() != ".pdf":
        raise ValueError("pilot source must be a PDF")

    edges = [
        _edge(2, 3, "supports"),
        _edge(3, 4, "supports"),
        _edge(3, 5, "supports"),
        _edge(6, 1, "nuances"),
    ]
    graph_path = build_graph("pilot_graph", PILOT_CLAIMS, edges, [PILOT_SOURCE], output_root, created_at=created_at)
    render_graph(graph_path)
    return graph_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the curated knowledge-layer pilot")
    parser.add_argument("source_pdf", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    graph_path = build_pilot(args.source_pdf, args.output_root)
    print(f"built: {graph_path}")


if __name__ == "__main__":
    main()
