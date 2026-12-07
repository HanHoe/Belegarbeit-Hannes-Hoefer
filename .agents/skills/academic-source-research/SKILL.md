---
name: academic-source-research
description: 'Find and evaluate academic sources (journal articles, conference papers, books, theses, reports) for a research question via OpenAlex, Semantic Scholar, and Crossref. Produces citable APA 7 overviews with abstracts, DOIs, access links, and optional downloads of provider-supplied direct PDFs. Use when the user asks to "find sources", "search literature", "find academic papers", "research question", "literature search", or needs citable evidence for a thesis/paper section. Does NOT read or synthesize full-text PDFs — that is a separate knowledge-layer task.'
argument-hint: 'Research question, plus optional constraints (date range, source types, language)'
---

# Academic Source Research

## When to Use
- The user needs citable academic sources for a research question or paper section.
- The user wants a literature search across OpenAlex, Semantic Scholar, and Crossref.
- The user needs APA 7-ready reference overviews (title, abstract, authors, DOI, access link) — not full-text extraction.

Not for: reading or synthesizing a specific PDF's full content (that belongs to a separate knowledge-layer skill, not yet built), or general web search unrelated to scholarly sources.

## Workflow

1. **Clarify the question.** If the research question, date range, language, or desired source types (journal article, conference paper, book, thesis, report...) are ambiguous, ask before searching. Capture constraints explicitly — do not guess.
2. **Build a search strategy.** See [search-strategy](./references/search-strategy.md) for query construction and provider selection rules.
3. **Query the providers.** Run [scripts/search_providers.py](./scripts/search_providers.py) with the constructed query against OpenAlex, Semantic Scholar, and Crossref. It returns normalized JSON records (title, abstract, authors, year, venue, DOI, source type, access URL) per provider.
4. **Deduplicate.** Merge records that share a DOI; for records without a DOI, merge on close title + year matches. Keep the record with the most complete metadata when merging.
5. **Evaluate suitability.** Apply the rubric in [source-evaluation](./references/source-evaluation.md) to filter and rank candidates. Record the reason each source was kept or dropped.
6. **Generate entries.** For each selected source, fill the schema in [output-schema](./references/output-schema.md) and render it with the [research-entry template](./templates/research-entry.md). Never invent an abstract, DOI, author, or venue — mark missing fields explicitly as unavailable.
7. **Optionally download PDFs.** Only when the user explicitly requests it, run `scripts/search_providers.py` with `--download-dir "C:\develop\Belegarbeit\knowledge_layer\vault\inbox"` by default. Use another destination only when the user explicitly specifies one. The script downloads every provider-supplied direct PDF URL, validates that the HTTP response is `application/pdf` and begins with `%PDF-`, and writes `download_manifest.json` in the destination. Never download from a DOI resolver or landing-page URL.
8. **Report download attempts as a table.** Whenever downloads were requested (step 7), always render the results using the [download-attempts-table template](./templates/download-attempts-table.md) — one row per source in download scope, including sources skipped for lacking a direct PDF link. This table is mandatory output for any download request, in chat and in the saved file.
9. **Present and save.** Show the ranked entries in chat, ordered by relevance. Ask the user for a topic slug, then write the entries (and the download-attempts table, if produced) to `docs/paper/research/<topic-slug>.md` (create the folder if needed). If the user only wants the file, still present a short summary in chat.

## Output boundaries
- This skill returns source overviews and links, not full extracted knowledge from the source.
- PDF downloading is opt-in, defaults to `C:\develop\Belegarbeit\knowledge_layer\vault\inbox\`, uses only provider-supplied direct URLs that publicly return a PDF, and does not authenticate, bypass paywalls, or scrape publisher pages. Always report successful and failed attempts from `download_manifest.json` using the [download-attempts-table template](./templates/download-attempts-table.md) in the saved research overview when downloads were requested.
- If the user asks to synthesize or extract the full argument of a specific source, tell them this belongs to a future "knowledge layer" skill and offer to fetch the source's abstract/metadata only.
