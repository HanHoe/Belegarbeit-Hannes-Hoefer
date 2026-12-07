# Source Evaluation Rubric

Evaluate every candidate before including it in the output. Record the rationale as `selection_notes` in the schema — do not silently drop or accept sources.

## Criteria

1. **Relevance** — Does the title/abstract directly address the research question's core concepts? Reject tangential matches even if well-cited.
2. **Scholarly status** — Is it published in a peer-reviewed journal, reviewed conference proceedings, an academic book/chapter, an examined thesis, or an official/institutional report? Preprints (e.g., arXiv without later publication) should be labeled explicitly as preprints, not silently treated as peer-reviewed.
3. **Authority** — Reputable publisher, venue, or institution (recognizable publisher, university repository, established conference). Note when authority cannot be verified from metadata alone.
4. **Date fit** — Matches the requested time range. If no range was given, prefer recent sources unless the topic requires foundational/historical works — note when an older source is included deliberately.
5. **Metadata completeness** — Are title, authors, year, venue, and identifier present? Flag any missing field rather than inventing it.
6. **Persistent identifier / access** — Prefer sources with a DOI or stable repository link. If none exists, provide the best available stable link (publisher page, catalogue record) and note the limitation.

## Ranking

1. Rank candidates by relevance first, then by scholarly status/authority, then by recency.
2. Deduplicate before ranking (see workflow step 4 in [SKILL.md](../SKILL.md)).
3. Present the top candidates that meet the user's requested count (or a reasonable default of 5-10 if unspecified), plus any borderline sources with a note on why they're borderline.

## What to reject silently vs. flag

- Reject silently: exact duplicates, sources with no discoverable metadata beyond a bare title.
- Flag instead of rejecting: sources missing an abstract, sources without a DOI, preprints, sources slightly outside the date range but highly relevant. Let the user make the final call on borderline cases.
