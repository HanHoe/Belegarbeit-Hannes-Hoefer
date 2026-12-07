# Search Strategy

## Translating the research question into queries

1. Extract the core concepts from the research question (2-4 key terms). Avoid full sentences as search queries.
2. Generate 2-3 query variants combining synonyms/related terms (e.g., "pose estimation" and "human pose estimation").
3. Apply constraints supplied or clarified with the user:
   - Date range (e.g., published after 2018)
   - Language
   - Source type preference (journal article, conference paper, book, thesis, report)
   - Field/venue preference, if any

## Provider selection

Query all three providers per search unless the user restricts scope:

- **OpenAlex** — broadest coverage, strong metadata (open access status, concepts, citation counts). Good default first pass.
- **Semantic Scholar** — strong in CS/ML venues, provides TL;DR summaries and influential citation counts. Useful for technical/CS-adjacent topics.
- **Crossref** — authoritative DOI metadata, good for confirming/filling gaps (venue, publisher, license) once candidates are identified.

## Iteration

- If a query returns too few relevant hits (<3 usable candidates), broaden terms or drop a constraint (e.g., widen date range) and note the change to the user.
- If a query returns too many hits, tighten with an additional concept term or restrict by source type/date.
- Stop iterating once there are enough suitable candidates to satisfy the request, or after 3 query variants — ask the user whether to keep searching rather than looping indefinitely.

## Rate limits and etiquette

- These are free public APIs with no key required. Keep request volume reasonable (a handful of queries per task, not automated bulk scraping).
- Set a descriptive `User-Agent` on requests (see [search_providers.py](../scripts/search_providers.py)) per each provider's usage policy.
