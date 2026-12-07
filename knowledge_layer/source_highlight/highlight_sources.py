"""Locate quoted passages in source PDFs, highlight them, and write a report.

Run from the repository root:
    python knowledge_layer/source_highlight/highlight_sources.py <anchors.json>
Exit code is 1 if any anchor is not found on its expected page.
"""
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pymupdf

TOKEN_RE = re.compile(r"[^\W_]+")


def normalize_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return TOKEN_RE.findall(text)


def page_tokens(page):
    """Tokenize page words; a word ending in '-' is joined with the next word (line-end hyphenation)."""
    words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, wordno)
    tokens, owners = [], []
    i = 0
    while i < len(words):
        text = words[i][4]
        members = [i]
        if text.endswith("-") and i + 1 < len(words):
            text = text[:-1] + words[i + 1][4]
            members.append(i + 1)
            i += 1
        for token in normalize_tokens(text):
            tokens.append(token)
            owners.append(members)
        i += 1
    return words, tokens, owners


def locate(doc, anchor):
    """Return (status, page_index, matched_words) for a quote, preferring the expected page."""
    query = normalize_tokens(anchor["quote"])
    expected = anchor["page"] - 1
    order = [expected] + [i for i in range(len(doc)) if i != expected]
    for page_index in order:
        if not 0 <= page_index < len(doc):
            continue
        words, tokens, owners = page_tokens(doc[page_index])
        n = len(query)
        for start in range(len(tokens) - n + 1):
            if tokens[start:start + n] == query:
                matched = sorted({m for group in owners[start:start + n] for m in group})
                status = "ok" if page_index == expected else "moved"
                return status, page_index, [words[i] for i in matched]
    return "missing", None, []


def highlight(page, words, claim):
    """Add one highlight annotation per text line covered by the matched words."""
    lines = defaultdict(lambda: None)
    for word in words:
        key = (word[5], word[6])
        rect = pymupdf.Rect(word[:4])
        lines[key] = rect if lines[key] is None else lines[key] | rect
    for rect in lines.values():
        annot = page.add_highlight_annot(rect)
        annot.set_info(title="source-validation", content=claim)
        annot.update()
    return len(lines)


def main():
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    source_dir = Path(cfg["source_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    by_pdf = defaultdict(list)
    for anchor in cfg["anchors"]:
        by_pdf[anchor["pdf"]].append(anchor)

    report = []
    for pdf_name, anchors in by_pdf.items():
        doc = pymupdf.open(source_dir / pdf_name)
        for anchor in anchors:
            status, found_index, words = locate(doc, anchor)
            lines = 0
            if status in ("ok", "moved"):
                lines = highlight(doc[found_index], words, anchor["claim"])
            report.append({
                "id": anchor["id"],
                "pdf": pdf_name,
                "status": status,
                "expected_page": anchor["page"],
                "found_page": found_index + 1 if found_index is not None else None,
                "highlighted_lines": lines,
            })
            print(f"[{status:7}] {anchor['id']}: expected p.{anchor['page']}, found p.{report[-1]['found_page']}")
        out_path = output_dir / f"{Path(pdf_name).stem}_highlighted.pdf"
        doc.save(out_path)
        doc.close()

    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = all(r["status"] == "ok" for r in report)
    print(f"\n{sum(r['status'] == 'ok' for r in report)}/{len(report)} ok -> {output_dir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
