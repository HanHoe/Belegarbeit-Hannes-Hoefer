# Output Schema

Each selected source becomes one research entry. Use this YAML shape internally before rendering with the [research-entry template](../templates/research-entry.md).

```yaml
title: "..."
abstract: "..."
abstract_status: available | unavailable
authors: []
year: 2024
source_type: journal_article | conference_paper | book | chapter | thesis | report | preprint | other
venue: "..."
doi: "..."               # omit or null if none exists
access_url: "..."
pdf_url: "..."           # optional provider-supplied direct PDF URL
local_pdf_path: "..."    # optional path relative to the download destination
download_status: downloaded | failed | skipped  # omit if no download was requested
download_manifest: "..." # optional path to download_manifest.json
apa7_reference: "..."
selection_notes: "Why this source fits the query and what remains uncertain."
metadata_provenance: []  # e.g., ["openalex", "crossref"] — which providers supplied/confirmed the data
```

## Field rules

- `abstract_status` must be `unavailable` (not a blank string) when no abstract was returned by any provider.
- `doi` — omit the field or set to `null` rather than fabricating one. Never guess a DOI.
- `apa7_reference` — build from verified fields only. If a required field (author, year, venue) is missing, write the reference with `[missing: field]` inline rather than inventing a placeholder value.
- `metadata_provenance` — list every provider that contributed to this entry after deduplication/merging, so the user can trace where each fact came from.
- `access_url` — prefer a DOI resolver URL (`https://doi.org/...`) when a DOI exists; otherwise the publisher/repository page returned by the provider.
- `pdf_url` — only store a provider-supplied direct PDF URL. It is supplementary and must not replace `access_url`.
- `local_pdf_path` and `download_status` — populate only when PDF downloading was requested. Use `download_manifest.json` as the authoritative record for failures, final response URLs, and byte counts.

## APA 7 quick reference

- Journal article: `Author, A. A. (Year). Title of article. *Journal Name*, *Volume*(Issue), pages. https://doi.org/xxxx`
- Conference paper: `Author, A. A. (Year). Title of paper. In *Proceedings of Conference Name* (pp. pages). Publisher. https://doi.org/xxxx`
- Book: `Author, A. A. (Year). *Title of book* (Edition). Publisher.`
- Thesis: `Author, A. A. (Year). *Title of thesis* [Doctoral dissertation/Master's thesis, Institution]. Repository. URL`
