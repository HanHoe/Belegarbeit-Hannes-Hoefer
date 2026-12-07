from __future__ import annotations

import json
from pathlib import Path

import pytest

from knowledge_layer import build_graph, build_pilot, extend_graph, extract_pages, format_apa_citation, update_registry

TIMESTAMP = "2026-09-08T12:00:00Z"
PILOT_PDF = Path("docs/paper/section_1/sources/10.1109_cvprw53098.2021.00515-2.pdf")


@pytest.mark.skipif(not PILOT_PDF.exists(), reason="pilot source PDF not present")
def test_extract_pages_reads_every_page_in_order():
    pages = extract_pages(PILOT_PDF)
    assert [page["page"] for page in pages] == list(range(1, len(pages) + 1))
    assert all(page["text"].strip() for page in pages)
    assert "Table Tennis Stroke Recognition" in pages[0]["text"]


def _source(source_id: str = "s1") -> dict:
    return {"id": source_id, "title": "A Study", "authors": ["Smith", "Jones"], "year": 2024, "doi": "10.0000/example", "url": "https://example.test"}


def test_build_replaces_section_and_reports_coverage(tmp_path):
    root = tmp_path / "sections"
    claims = [{"statement": "Pose features can classify strokes.", "topics": ["classification"]}, {"text": "The result needs validation.", "tags": ["validation"]}]
    edges = [{"source_claim_id": 1, "target_claim_id": 1, "source_id": "s1", "relation_type": "supports", "citation": "(Smith & Jones, 2024, p. 4)", "location": "p. 4"}]
    graph = build_graph("section_1", claims, edges, [_source()], root, created_at=TIMESTAMP)
    (graph / "stale.json").write_text("stale", encoding="utf-8")
    build_graph("section_1", claims[:1], [], [_source()], root, created_at=TIMESTAMP)
    assert not (graph / "stale.json").exists()
    report = json.loads((root / "section_1" / "coverage-report.json").read_text(encoding="utf-8"))
    assert report["zero_edge_claims"] == [1]
    assert report["sparse_topics"] == ["classification"]
    registry = json.loads((tmp_path / "graph-registry.json").read_text(encoding="utf-8"))
    assert registry["graphs"]["section_1"]["files"]["claims"]


def test_outgoing_edge_counts_as_coverage(tmp_path):
    graph = build_graph("section_1", [{"statement": "a", "topics": ["t"]}, {"statement": "b", "topics": ["t"]}], [{"source_claim_id": 1, "target_claim_id": 2, "source_id": "s1", "relation_type": "supports", "citation": "(Smith & Jones, 2024, p. 4)", "location": "p. 4"}], [_source()], tmp_path, created_at=TIMESTAMP)
    report = json.loads((graph / "coverage-report.json").read_text(encoding="utf-8"))
    assert report["zero_edge_claims"] == []
    assert report["sparse_topics"] == ["t"]


def test_extend_graph_preserves_claims_and_allows_cross_source_edges(tmp_path):
    root = tmp_path / "graphs"
    build_graph("source_cluster", [{"statement": "a", "topics": ["t"]}], [], [_source()], root, created_at=TIMESTAMP)
    graph = extend_graph("source_cluster", [{"statement": "b", "topics": ["t"]}], [{"source_claim_id": 1, "target_claim_id": 2, "source_id": "s2", "relation_type": "extends", "citation": "(Smith & Jones, 2024, p. 8)", "location": "p. 8"}], [_source("s2")], root, created_at=TIMESTAMP)
    claims = json.loads((graph / "claims.json").read_text(encoding="utf-8"))
    assert [claim["id"] for claim in claims] == [1, 2]
    assert json.loads((graph / "sources.json").read_text(encoding="utf-8"))[1]["id"] == "s2"
    with pytest.raises(ValueError, match="existing source_id"):
        extend_graph("source_cluster", [], [], [_source("s2")], root, created_at=TIMESTAMP)


def test_registry_preserves_other_graphs(tmp_path):
    path = tmp_path / "graph-registry.json"
    update_registry(path, "section_2", "sections/section_2", 3, created_at=TIMESTAMP)
    update_registry(path, "section_1", "sections/section_1", 1, created_at=TIMESTAMP)
    value = json.loads(path.read_text(encoding="utf-8"))
    assert list(value["graphs"]) == ["section_1", "section_2"]
    assert value["graphs"]["section_2"]["source_count"] == 3


def test_apa_citation_and_edge_validation(tmp_path):
    assert format_apa_citation(_source(), page=4) == "(Smith & Jones, 2024, p. 4)"
    with pytest.raises(ValueError, match="human-readable location"):
        build_graph("section_1", [{"statement": "x", "topics": ["t"]}], [{"source_claim_id": 1, "target_claim_id": 1, "source_id": "s1", "relation_type": "supports", "citation": "x", "location": ""}], [_source()], tmp_path, created_at=TIMESTAMP)
    with pytest.raises(ValueError, match="does not match source"):
        build_graph("section_1", [{"statement": "x", "topics": ["t"]}], [{"source_claim_id": 1, "target_claim_id": 1, "source_id": "s1", "relation_type": "supports", "citation": "(Wrong, 2024, p. 4)", "location": "p. 4"}], [_source()], tmp_path, created_at=TIMESTAMP)


def test_build_pilot_requires_pdf_and_writes_graph(tmp_path):
    source_pdf = tmp_path / "pilot.pdf"
    source_pdf.write_bytes(b"%PDF-test")

    graph = build_pilot(source_pdf, tmp_path / "graphs", created_at=TIMESTAMP)

    claims = json.loads((graph / "claims.json").read_text(encoding="utf-8"))
    edges = json.loads((graph / "edges.json").read_text(encoding="utf-8"))
    assert graph.name == "pilot_graph"
    assert len(claims) == 6
    assert len(edges) == 4
    assert all(edge["location"] == "p. 1" for edge in edges)
    assert json.loads((graph / "sources.json").read_text(encoding="utf-8"))[0]["doi"] == "10.1109/cvprw53098.2021.00515"
    assert (graph / "index.html").exists()
    assert "Table Tennis Stroke Recognition" in (graph / "index.html").read_text(encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="pilot source PDF not found"):
        build_pilot(tmp_path / "missing.pdf", tmp_path / "other-graphs")