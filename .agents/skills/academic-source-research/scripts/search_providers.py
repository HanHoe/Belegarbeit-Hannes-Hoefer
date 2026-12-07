#!/usr/bin/env python3
"""Query OpenAlex, Semantic Scholar, and Crossref for scholarly sources.

Uses only the Python standard library (urllib) so no extra dependencies are
required. Prints normalized JSON records to stdout, one list per provider.

Usage:
    python search_providers.py "human pose estimation" --limit 10 --from-year 2018
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "academic-source-research-skill/1.0 (mailto:research@example.local)"
TIMEOUT = 15
MAX_PDF_BYTES = 50 * 1024 * 1024


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pdf_url_from_links(links: list[dict] | None) -> str | None:
    for link in links or []:
        if link.get("content-type") == "application/pdf" and link.get("URL"):
            return link["URL"]
    return None


def _safe_filename(record: dict, destination: Path) -> Path:
    identifier = record.get("doi") or record.get("title") or record.get("provider", "source")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", identifier).strip("._")[:120] or "source"
    target = destination / f"{stem}.pdf"
    suffix = 2
    while target.exists():
        target = destination / f"{stem}-{suffix}.pdf"
        suffix += 1
    return target


def download_pdf(record: dict, destination: Path, max_bytes: int) -> dict:
    pdf_url = record.get("pdf_url")
    result = {
        "title": record.get("title"),
        "doi": record.get("doi"),
        "provider": record.get("provider"),
        "source_url": pdf_url,
        "status": "skipped",
    }
    if not pdf_url:
        result["error"] = "No direct PDF URL supplied by provider."
        return result

    request = urllib.request.Request(
        pdf_url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf"},
    )
    temporary_name = None
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            content_type = response.headers.get_content_type().lower()
            content_length = response.headers.get("Content-Length")
            if content_type != "application/pdf":
                raise ValueError(f"Expected application/pdf, received {content_type or 'unknown content type'}.")
            if content_length and int(content_length) > max_bytes:
                raise ValueError(f"PDF exceeds maximum size of {max_bytes} bytes.")

            target = _safe_filename(record, destination)
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=destination, suffix=".part") as temporary:
                temporary_name = temporary.name
                first_chunk = response.read(min(8192, max_bytes + 1))
                if not first_chunk.startswith(b"%PDF-"):
                    raise ValueError("Response does not have a PDF file signature.")
                temporary.write(first_chunk)
                bytes_written = len(first_chunk)
                while chunk := response.read(min(8192, max_bytes - bytes_written + 1)):
                    bytes_written += len(chunk)
                    if bytes_written > max_bytes:
                        raise ValueError(f"PDF exceeds maximum size of {max_bytes} bytes.")
                    temporary.write(chunk)
            os.replace(temporary_name, target)
            temporary_name = None
            result.update({
                "status": "downloaded",
                "file": target.name,
                "bytes": bytes_written,
                "final_url": response.geturl(),
            })
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        result.update({"status": "failed", "error": str(exc)})
    finally:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
    return result


def download_pdfs(records: list[dict], destination: Path, max_bytes: int) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    results = [download_pdf(record, destination, max_bytes) for record in records]
    manifest = {
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "max_pdf_bytes": max_bytes,
        "downloads": results,
    }
    (destination / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def search_openalex(query: str, limit: int, from_year: int | None) -> list[dict]:
    params = {"search": query, "per_page": str(limit)}
    if from_year:
        params["filter"] = f"from_publication_date:{from_year}-01-01"
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    try:
        data = _get_json(url)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return [{"provider": "openalex", "error": str(exc)}]

    results = []
    for work in data.get("results", []):
        abstract = None
        inv_idx = work.get("abstract_inverted_index")
        if inv_idx:
            positions: dict[int, str] = {}
            for word, idxs in inv_idx.items():
                for i in idxs:
                    positions[i] = word
            abstract = " ".join(positions[i] for i in sorted(positions))
        results.append({
            "provider": "openalex",
            "title": work.get("title"),
            "abstract": abstract,
            "authors": [a.get("author", {}).get("display_name") for a in work.get("authorships", [])],
            "year": work.get("publication_year"),
            "source_type": work.get("type"),
            "venue": ((work.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "doi": work.get("doi"),
            "access_url": work.get("doi") or (work.get("primary_location") or {}).get("landing_page_url"),
            "pdf_url": ((work.get("best_oa_location") or {}).get("pdf_url")),
        })
    return results


def search_semantic_scholar(query: str, limit: int, from_year: int | None) -> list[dict]:
    params = {
        "query": query,
        "limit": str(limit),
        "fields": "title,abstract,authors,year,venue,externalIds,publicationTypes,openAccessPdf,url",
    }
    if from_year:
        params["year"] = f"{from_year}-"
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    try:
        data = _get_json(url)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return [{"provider": "semantic_scholar", "error": str(exc)}]

    results = []
    for paper in data.get("data", []):
        doi = (paper.get("externalIds") or {}).get("DOI")
        results.append({
            "provider": "semantic_scholar",
            "title": paper.get("title"),
            "abstract": paper.get("abstract"),
            "authors": [a.get("name") for a in paper.get("authors", [])],
            "year": paper.get("year"),
            "source_type": ",".join(paper.get("publicationTypes") or []) or None,
            "venue": paper.get("venue"),
            "doi": doi,
            "access_url": (f"https://doi.org/{doi}" if doi else paper.get("url")),
            "pdf_url": (paper.get("openAccessPdf") or {}).get("url"),
        })
    return results


def search_crossref(query: str, limit: int, from_year: int | None) -> list[dict]:
    params = {"query": query, "rows": str(limit)}
    if from_year:
        params["filter"] = f"from-pub-date:{from_year}-01-01"
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    try:
        data = _get_json(url)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return [{"provider": "crossref", "error": str(exc)}]

    results = []
    for item in data.get("message", {}).get("items", []):
        title = (item.get("title") or [None])[0]
        year = None
        date_parts = (item.get("issued") or {}).get("date-parts")
        if date_parts and date_parts[0]:
            year = date_parts[0][0]
        doi = item.get("DOI")
        results.append({
            "provider": "crossref",
            "title": title,
            "abstract": item.get("abstract"),
            "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in item.get("author", [])] if item.get("author") else [],
            "year": year,
            "source_type": item.get("type"),
            "venue": (item.get("container-title") or [None])[0],
            "doi": doi,
            "access_url": f"https://doi.org/{doi}" if doi else item.get("URL"),
            "pdf_url": _pdf_url_from_links(item.get("link")),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Search query (2-4 core concepts, not a full sentence)")
    parser.add_argument("--limit", type=int, default=10, help="Max results per provider")
    parser.add_argument("--from-year", type=int, default=None, help="Only include sources published from this year onward")
    parser.add_argument(
        "--providers",
        default="openalex,semantic_scholar,crossref",
        help="Comma-separated subset of providers to query",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        help="Opt-in destination for provider-supplied direct PDFs; writes download_manifest.json",
    )
    parser.add_argument(
        "--max-pdf-mb",
        type=int,
        default=MAX_PDF_BYTES // (1024 * 1024),
        help="Maximum PDF download size in MiB (default: 50)",
    )
    args = parser.parse_args()
    if args.max_pdf_mb <= 0:
        parser.error("--max-pdf-mb must be greater than zero")

    providers = {p.strip() for p in args.providers.split(",")}
    output: dict[str, list[dict]] = {}
    if "openalex" in providers:
        output["openalex"] = search_openalex(args.query, args.limit, args.from_year)
    if "semantic_scholar" in providers:
        output["semantic_scholar"] = search_semantic_scholar(args.query, args.limit, args.from_year)
    if "crossref" in providers:
        output["crossref"] = search_crossref(args.query, args.limit, args.from_year)

    if args.download_dir:
        records = [record for provider_records in output.values() for record in provider_records if "error" not in record]
        output["downloads"] = download_pdfs(records, args.download_dir, args.max_pdf_mb * 1024 * 1024)

    sys.stdout.reconfigure(encoding="utf-8")
    json.dump(output, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
