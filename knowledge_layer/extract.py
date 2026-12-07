"""Page-anchored text extraction from source PDFs, column-aware for two-column layouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pdfplumber


def extract_pages(pdf_path: str | Path) -> list[dict[str, object]]:
    """Return one entry per page: {"page": 1-based page number, "text": str}.

    Splits each page into left/right columns by word x-position when a two-column
    layout is detected, reading left column top-to-bottom then right column,
    so text order matches how a person would read it (not the PDF's internal order).
    """
    pages: list[dict[str, object]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            words = page.extract_words()
            pages.append({"page": index, "text": _reading_order_text(words, page.width)})
    return pages


def _reading_order_text(words: list[dict[str, object]], page_width: float) -> str:
    if not words:
        return ""
    midpoint = page_width / 2
    left = [w for w in words if w["x0"] < midpoint]
    right = [w for w in words if w["x0"] >= midpoint]
    # A real two-column layout has words on both sides throughout the page;
    # a single-column page with an indented line would only pass this check briefly,
    # so require both sides to carry a meaningful share of the words.
    if len(left) >= len(words) * 0.2 and len(right) >= len(words) * 0.2:
        columns = [left, right]
    else:
        columns = [words]
    lines = []
    for column in columns:
        column_sorted = sorted(column, key=lambda w: (round(w["top"]), w["x0"]))
        line: list[dict[str, object]] = []
        last_top = None
        for word in column_sorted:
            top = round(word["top"])
            if last_top is not None and top != last_top:
                lines.append(" ".join(w["text"] for w in line))
                line = []
            line.append(word)
            last_top = top
        if line:
            lines.append(" ".join(w["text"] for w in line))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract page-anchored text from a source PDF")
    parser.add_argument("pdf_path", type=Path)
    args = parser.parse_args()
    for page in extract_pages(args.pdf_path):
        print(f"--- page {page['page']} ---")
        print(page["text"])


if __name__ == "__main__":
    main()
