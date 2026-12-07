"""Render a flat-JSON claim graph as a standalone HTML view."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _read_graph(graph_dir: Path) -> dict[str, Any]:
    return {
        "claims": json.loads((graph_dir / "claims.json").read_text(encoding="utf-8")),
        "edges": json.loads((graph_dir / "edges.json").read_text(encoding="utf-8")),
        "sources": json.loads((graph_dir / "sources.json").read_text(encoding="utf-8")),
        "coverage": json.loads((graph_dir / "coverage-report.json").read_text(encoding="utf-8")),
    }


def render_graph(graph_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Write a self-contained HTML visualization for one graph directory."""
    graph_path = Path(graph_dir)
    data = _read_graph(graph_path)
    target = Path(output_path) if output_path is not None else graph_path / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    target.write_text(_HTML.replace("__GRAPH_DATA__", payload), encoding="utf-8", newline="\n")
    return target


_HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Claim graph</title>
  <style>
    :root {
      --ink: #172126;
      --muted: #667277;
      --paper: #f5f1e9;
      --panel: #fffdf8;
      --line: #d8d0c2;
      --teal: #167c80;
      --teal-soft: #d9efeb;
      --amber: #b46a2d;
      --amber-soft: #f7e4cd;
      --coral: #c75948;
      --shadow: 0 16px 38px rgba(34, 42, 40, .08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background: radial-gradient(circle at 12% 0%, #fffdf7 0, var(--paper) 42%, #e9e4da 100%);
      font-family: Georgia, 'Times New Roman', serif;
    }
    .shell { max-width: 1440px; margin: 0 auto; padding: 42px 32px 56px; }
    .eyebrow { color: var(--teal); font: 700 12px/1.2 'Trebuchet MS', sans-serif; letter-spacing: .12em; text-transform: uppercase; }
    h1 { max-width: 900px; margin: 10px 0 12px; font-size: clamp(32px, 5vw, 66px); line-height: .98; font-weight: 400; letter-spacing: 0; }
    .subtitle { max-width: 760px; margin: 0 0 28px; color: var(--muted); font: 16px/1.55 'Trebuchet MS', sans-serif; }
    .stats { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 28px; }
    .stat { min-width: 128px; padding: 13px 16px; border: 1px solid var(--line); background: rgba(255,253,248,.8); }
    .stat strong { display: block; font-size: 28px; font-weight: 400; }
    .stat span { color: var(--muted); font: 11px/1.2 'Trebuchet MS', sans-serif; text-transform: uppercase; letter-spacing: .08em; }
    .layout { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 22px; align-items: start; }
    .panel { min-width: 0; border: 1px solid var(--line); background: rgba(255,253,248,.78); box-shadow: var(--shadow); }
    .panel-head { display: flex; justify-content: space-between; gap: 16px; padding: 18px 20px; border-bottom: 1px solid var(--line); }
    .panel-head h2 { margin: 0; font-size: 21px; font-weight: 400; }
    .legend { display: flex; gap: 12px; color: var(--muted); font: 11px 'Trebuchet MS', sans-serif; align-items: center; }
    .legend i { display: inline-block; width: 26px; height: 3px; margin-right: 5px; vertical-align: middle; }
    .legend .supports { background: var(--teal); }
    .legend .nuances { background: var(--amber); }
    .stage-scroll { min-width: 0; overflow-x: auto; }
    .stage { position: relative; min-width: 980px; height: 650px; background: linear-gradient(90deg, rgba(22,124,128,.035) 1px, transparent 1px), linear-gradient(rgba(22,124,128,.035) 1px, transparent 1px); background-size: 32px 32px; }
    .stage svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
    .edge { fill: none; stroke-width: 2.5; opacity: .85; }
    .edge.supports { stroke: var(--teal); }
    .edge.nuances { stroke: var(--amber); stroke-dasharray: 7 5; }
    .node { position: absolute; width: 230px; min-height: 124px; padding: 14px 15px 13px; border: 1px solid var(--line); border-top: 4px solid var(--teal); background: var(--panel); box-shadow: 0 10px 22px rgba(34,42,40,.09); }
    .node.nuance { border-top-color: var(--amber); }
    .node-id { color: var(--teal); font: 700 11px 'Trebuchet MS', sans-serif; letter-spacing: .08em; }
    .node.nuance .node-id { color: var(--amber); }
    .node p { margin: 9px 0 11px; font-size: 16px; line-height: 1.28; }
    .tags { display: flex; flex-wrap: wrap; gap: 5px; }
    .tag { padding: 4px 6px; background: var(--teal-soft); color: #176568; font: 10px 'Trebuchet MS', sans-serif; }
    .side { display: grid; gap: 22px; }
    .side-section { padding: 19px 20px 21px; }
    .side h2 { margin: 0 0 13px; font-size: 21px; font-weight: 400; }
    .source-title { margin: 0 0 12px; font-size: 18px; line-height: 1.25; }
    .meta { color: var(--muted); font: 13px/1.55 'Trebuchet MS', sans-serif; }
    .meta a { color: var(--teal); }
    .coverage-list { display: flex; flex-wrap: wrap; gap: 6px; margin: 0; padding: 0; list-style: none; }
    .coverage-list li { padding: 6px 8px; background: var(--amber-soft); color: #8a4e20; font: 11px 'Trebuchet MS', sans-serif; }
    .clear { color: var(--teal); font: 14px 'Trebuchet MS', sans-serif; }
    footer { margin-top: 22px; color: var(--muted); font: 12px/1.5 'Trebuchet MS', sans-serif; }
    @media (max-width: 900px) {
      .shell { padding: 28px 16px 42px; }
      .layout { grid-template-columns: 1fr; }
      .side { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 580px) {
      h1 { font-size: 38px; }
      .side { grid-template-columns: 1fr; }
      .legend { display: none; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <div class="eyebrow">Knowledge layer</div>
    <h1 id="title">Claim graph</h1>
    <p class="subtitle">A page-located evidence map connecting the study's method, dataset, results, and limitations.</p>
    <section class="stats" id="stats" aria-label="Graph summary"></section>
    <div class="layout">
      <section class="panel">
        <div class="panel-head"><h2>Evidence map</h2><div class="legend"><span><i class="supports"></i>supports</span><span><i class="nuances"></i>nuances</span></div></div>
        <div class="stage-scroll"><div class="stage" id="stage"><svg id="edges" viewBox="0 0 980 650" preserveAspectRatio="none" aria-hidden="true"></svg></div></div>
      </section>
      <aside class="side">
        <section class="panel side-section" id="source"></section>
        <section class="panel side-section" id="coverage"></section>
      </aside>
    </div>
    <footer>Generated from the validated flat-JSON graph. Citations point to the page locations recorded in each edge.</footer>
  </main>
  <script>
    const graph = __GRAPH_DATA__;
    const stage = document.getElementById('stage');
    const claims = new Map(graph.claims.map(claim => [claim.id, claim]));
    const source = graph.sources[0];
    const positions = {
      1: [34, 420], 2: [275, 55], 3: [520, 258],
      4: [760, 90], 5: [760, 365], 6: [34, 120]
    };
    document.getElementById('title').textContent = source.title;
    document.getElementById('stats').innerHTML = [
      [graph.coverage.claim_count, 'claims'],
      [graph.coverage.edge_count, 'relations'],
      [graph.coverage.zero_edge_claims.length, 'unsupported claims']
    ].map(([value, label]) => `<div class="stat"><strong>${value}</strong><span>${label}</span></div>`).join('');
    stage.insertAdjacentHTML('beforeend', graph.claims.map(claim => {
      const [left, top] = positions[claim.id] || [20, 20];
      const nuance = graph.edges.some(edge => edge.relation_type === 'nuances' && edge.source_claim_id === claim.id) ? ' nuance' : '';
      return `<article class="node${nuance}" data-id="${claim.id}" style="left:${left}px;top:${top}px"><div class="node-id">CLAIM ${String(claim.id).padStart(2, '0')}</div><p>${escapeHtml(claim.statement)}</p><div class="tags">${claim.topics.map(topic => `<span class="tag">${escapeHtml(topic)}</span>`).join('')}</div></article>`;
    }).join(''));
    function escapeHtml(value) { return value.replace(/[&<>"']/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[character])); }
    function drawEdges() {
      const svg = document.getElementById('edges');
      const rect = stage.getBoundingClientRect();
      svg.innerHTML = graph.edges.map((edge, index) => {
        const from = stage.querySelector(`[data-id="${edge.source_claim_id}"]`).getBoundingClientRect();
        const to = stage.querySelector(`[data-id="${edge.target_claim_id}"]`).getBoundingClientRect();
        const x1 = from.right - rect.left;
        const y1 = from.top - rect.top + from.height / 2;
        const x2 = to.left - rect.left;
        const y2 = to.top - rect.top + to.height / 2;
        const bend = Math.max(28, (x2 - x1) / 2);
        return `<path class="edge ${edge.relation_type}" d="M ${x1} ${y1} C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}" marker-end="url(#arrow-${edge.relation_type})"><title>${escapeHtml(edge.relation_type)}: ${escapeHtml(edge.citation)}</title></path>`;
      }).join('') + `<defs><marker id="arrow-supports" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#167c80"/></marker><marker id="arrow-nuances" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#b46a2d"/></marker></defs>`;
    }
    document.getElementById('source').innerHTML = `<h2>Source</h2><p class="source-title">${escapeHtml(source.title)}</p><div class="meta">${escapeHtml(source.authors.join(' & '))} (${source.year})<br>DOI: <a href="${escapeHtml(source.url)}">${escapeHtml(source.doi)}</a></div>`;
    const sparse = graph.coverage.sparse_topics;
    document.getElementById('coverage').innerHTML = `<h2>Coverage</h2>${graph.coverage.zero_edge_claims.length ? `<p class="meta">Claims without edges: ${graph.coverage.zero_edge_claims.join(', ')}</p>` : '<p class="clear">Every claim has at least one relation.</p>'}${sparse.length ? `<p class="meta">Sparse topics</p><ul class="coverage-list">${sparse.map(topic => `<li>${escapeHtml(topic)}</li>`).join('')}</ul>` : ''}`;
    drawEdges();
    window.addEventListener('resize', drawEdges);
  </script>
</body>
</html>
'''
