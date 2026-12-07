"""Build and validate the flat-JSON claim graph."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

RELATION_TYPES = frozenset({"supports", "contradicts", "extends", "nuances"})


def _timestamp(value: str | None = None) -> str:
    if value is not None:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return value
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def _authors(value: str | Iterable[str]) -> list[str]:
    return [value] if isinstance(value, str) else [str(author) for author in value]


def format_apa_citation(source: Mapping[str, Any], *, page: int | str | None = None, pages: tuple[int | str, int | str] | None = None, location: str | None = None) -> str:
    """Return an APA 7 in-text citation with a human-readable location."""
    authors = _authors(source.get("authors", []))
    if not authors or not source.get("year"):
        raise ValueError("citation source requires authors and year")
    if len(authors) == 1:
        author_text = authors[0]
    elif len(authors) == 2:
        author_text = f"{authors[0]} & {authors[1]}"
    else:
        author_text = f"{authors[0]} et al."
    if pages is not None:
        location_text = f"pp. {pages[0]}-{pages[1]}"
    elif page is not None:
        location_text = f"p. {page}"
    elif location:
        location_text = location
    else:
        raise ValueError("citation requires page, pages, or location")
    return f"({author_text}, {source['year']}, {location_text})"


def _normalise_claims(claims: Iterable[Mapping[str, Any]], created_at: str) -> list[dict[str, Any]]:
    result = []
    for claim_id, claim in enumerate(claims, start=1):
        statement = claim.get("statement", claim.get("text"))
        topics = claim.get("topics", claim.get("tags"))
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError(f"claim {claim_id} requires non-empty statement")
        if not isinstance(topics, list) or not all(isinstance(topic, str) and topic for topic in topics):
            raise ValueError(f"claim {claim_id} requires a list of topic tags")
        claim_timestamp = claim.get("created_at", created_at)
        _timestamp(claim_timestamp)
        result.append({"id": claim_id, "statement": statement, "topics": topics, "created_at": claim_timestamp})
    return result


def _claim_endpoint(edge: Mapping[str, Any], primary: str, fallback: str) -> int:
    value = edge.get(primary, edge.get(fallback))
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"edge requires integer {primary}")
    return value


def _normalise_edges(edges: Iterable[Mapping[str, Any]], claim_ids: set[int], sources: Mapping[str, Mapping[str, Any]], created_at: str) -> list[dict[str, Any]]:
    result = []
    for edge in edges:
        source_claim = _claim_endpoint(edge, "source_claim_id", "from_claim_id")
        target_claim = _claim_endpoint(edge, "target_claim_id", "to_claim_id")
        relation = edge.get("relation_type")
        source_id = edge.get("source_id")
        citation = edge.get("citation")
        location = edge.get("location")
        if source_claim not in claim_ids or target_claim not in claim_ids:
            raise ValueError("edge references a claim ID that does not exist")
        if relation not in RELATION_TYPES:
            raise ValueError(f"edge relation_type must be one of {sorted(RELATION_TYPES)}")
        if not isinstance(source_id, str) or source_id not in sources:
            raise ValueError(f"edge references unknown source_id {source_id!r}")
        if not isinstance(citation, str) or not citation.strip():
            raise ValueError("edge requires a pre-formatted citation")
        if not isinstance(location, str) or not location.strip():
            raise ValueError("edge requires a human-readable location")
        expected_citation = format_apa_citation(sources[source_id], location=location)
        if citation != expected_citation:
            raise ValueError(f"edge citation does not match source {source_id!r} and location {location!r}")
        item = {"source_claim_id": source_claim, "target_claim_id": target_claim, "source_id": source_id, "relation_type": relation, "citation": citation, "location": location, "created_at": created_at}
        if "strength" in edge or "confidence" in edge:
            strength = edge.get("strength", edge.get("confidence"))
            if strength is not None:
                item["strength"] = strength
        result.append(item)
    return result


def analyze_coverage(claims: Iterable[Mapping[str, Any]], edges: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return deterministic zero-edge claims and topics with fewer than two edges."""
    claims_list = list(claims)
    edges_list = list(edges)
    edge_counts = {int(claim["id"]): 0 for claim in claims_list}
    topic_counts: dict[str, int] = {}
    topics_by_id = {int(claim["id"]): claim.get("topics", claim.get("tags", [])) for claim in claims_list}
    for topics in topics_by_id.values():
        for topic in topics:
            topic_counts.setdefault(topic, 0)
    for edge in edges_list:
        edge_topics: set[str] = set()
        for claim_id in (int(edge["source_claim_id"]), int(edge["target_claim_id"])):
            edge_counts[claim_id] = edge_counts.get(claim_id, 0) + 1
            edge_topics.update(topics_by_id.get(claim_id, []))
        for topic in edge_topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
    return {"zero_edge_claims": sorted(claim_id for claim_id, count in edge_counts.items() if count == 0), "sparse_topics": sorted(topic for topic, count in topic_counts.items() if count < 2), "edge_count": len(edges_list), "claim_count": len(claims_list)}


def validate_graph(claims: list[Mapping[str, Any]], edges: list[Mapping[str, Any]], sources: list[Mapping[str, Any]]) -> None:
    """Validate graph references and the data contract."""
    claim_ids = [claim.get("id") for claim in claims]
    if claim_ids != list(range(1, len(claims) + 1)):
        raise ValueError("claim IDs must be sequential integers starting at 1")
    source_ids = [source.get("id") for source in sources]
    if len(source_ids) != len(set(source_ids)) or any(not isinstance(value, str) for value in source_ids):
        raise ValueError("sources require unique string IDs")
    if any(not all(source.get(field) for field in ("title", "authors", "year", "doi", "url")) for source in sources):
        raise ValueError("each source requires title, authors, year, doi, and url")
    _normalise_edges(edges, set(claim_ids), {source["id"]: source for source in sources}, "")


def build_graph(graph_id: str, claims: Iterable[Mapping[str, Any]], edges: Iterable[Mapping[str, Any]], sources: Iterable[Mapping[str, Any]], output_root: str | Path, *, created_at: str | None = None) -> Path:
    """Fully rebuild one graph and return its directory."""
    if not graph_id or Path(graph_id).name != graph_id:
        raise ValueError("graph_id must be a non-empty directory name")
    timestamp = _timestamp(created_at)
    source_list = [dict(source) for source in sources]
    for source in source_list:
        if not all(source.get(field) for field in ("id", "title", "authors", "year", "doi", "url")):
            raise ValueError("each source requires id, title, authors, year, doi, and url")
    claim_list = _normalise_claims(claims, timestamp)
    for source in source_list:
        source.setdefault("created_at", timestamp)
    edge_list = _normalise_edges(edges, {claim["id"] for claim in claim_list}, {source["id"]: source for source in source_list}, timestamp)
    validate_graph(claim_list, edge_list, source_list)
    coverage = analyze_coverage(claim_list, edge_list)
    coverage["created_at"] = timestamp
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{graph_id}-", dir=root))
    try:
        for filename, value in (("claims.json", claim_list), ("edges.json", edge_list), ("sources.json", source_list), ("coverage-report.json", coverage)):
            _write_json(temporary / filename, value)
        target = root / graph_id
        backup = root / f".{graph_id}.backup"
        if backup.exists():
            shutil.rmtree(backup)
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(temporary, target)
        except Exception:
            if backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        update_registry(root.parent / "graph-registry.json", graph_id, root / graph_id, len(source_list), created_at=timestamp)
        return target
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def extend_graph(graph_id: str, claims: Iterable[Mapping[str, Any]], edges: Iterable[Mapping[str, Any]], sources: Iterable[Mapping[str, Any]], output_root: str | Path, *, created_at: str | None = None) -> Path:
    """Append sources, claims, and edges to an existing graph."""
    root = Path(output_root)
    graph_path = root / graph_id
    if not graph_path.exists():
        return build_graph(graph_id, claims, edges, sources, root, created_at=created_at)
    existing_claims = json.loads((graph_path / "claims.json").read_text(encoding="utf-8"))
    existing_edges = json.loads((graph_path / "edges.json").read_text(encoding="utf-8"))
    existing_sources = json.loads((graph_path / "sources.json").read_text(encoding="utf-8"))
    new_sources = [dict(source) for source in sources]
    existing_source_ids = {source["id"] for source in existing_sources}
    if any(source.get("id") in existing_source_ids for source in new_sources):
        raise ValueError("cannot extend graph with an existing source_id")
    next_claim_id = len(existing_claims) + 1
    new_claims = [dict(claim, id=next_claim_id + index) for index, claim in enumerate(claims)]
    return build_graph(graph_id, [*existing_claims, *new_claims], [*existing_edges, *edges], [*existing_sources, *new_sources], root, created_at=created_at)


def update_registry(registry_path: str | Path, graph_id: str, graph_path: str | Path, source_count: int, *, created_at: str | None = None) -> Path:
    """Add or replace one graph while preserving other registry entries."""
    path = Path(registry_path)
    registry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"graphs": {}}
    if "graphs" not in registry and isinstance(registry.get("sections"), dict):
        registry["graphs"] = registry.pop("sections")
    if not isinstance(registry, dict) or not isinstance(registry.get("graphs", {}), dict):
        raise ValueError("graph registry must contain a graphs object")
    graphs = registry.setdefault("graphs", {})
    graph = Path(graph_path)
    graph_files = {filename[:-5]: str((graph / filename).as_posix()) for filename in ("claims.json", "edges.json", "sources.json", "coverage-report.json")}
    graphs[graph_id] = {"graph_path": str(graph.as_posix()), "files": graph_files, "created_at": _timestamp(created_at), "source_count": source_count}
    registry["graphs"] = dict(sorted(graphs.items()))
    _write_json(path, registry)
    return path