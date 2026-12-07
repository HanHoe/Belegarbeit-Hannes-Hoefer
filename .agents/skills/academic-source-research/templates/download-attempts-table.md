# Download Attempts

Render one Markdown table whenever PDF downloads were requested, covering every source that was in scope for downloading (including sources with no direct PDF link). Do not omit rows for failures.

| Source | DOI / metadata | Attempted download link | Result |
| --- | --- | --- | --- |
| {title} | {doi}; {first_author} et al.; {year}; {venue} | [{pdf_url}]({pdf_url}) or "No provider-supplied direct PDF URL" | {result} |

## Column rules

- **Source** — the paper title only (no formatting/link).
- **DOI / metadata** — `{doi}; {author(s)}; {year}; {venue}`, semicolon-separated, using the same verified fields as `apa7_reference`. If there is no DOI, omit that segment rather than inventing one.
- **Attempted download link** — the exact `pdf_url` that was requested, rendered as a Markdown link. If no provider supplied a direct PDF URL, write "No provider-supplied direct PDF URL" (plain text, no link).
- **Result** — one short, factual outcome drawn from `download_manifest.json` or the request itself:
  - `Downloaded` (plus local path) when the file passed the `application/pdf` + `%PDF-` validation.
  - `HTTP <status> <reason>` when the server returned a non-2xx response (e.g., `HTTP 403 Forbidden`).
  - `Returned HTML instead of a PDF` when the response was 200 but failed the `application/pdf`/`%PDF-` validation.
  - `Skipped: no direct PDF link` when `pdf_url` was never available, so no request was made.
  - Any other concrete failure reason reported by the manifest (timeout, connection error, etc.) — never invent a reason not backed by the manifest or request outcome.
