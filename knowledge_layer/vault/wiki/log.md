---
type: meta
title: Wiki Log
status: evergreen
created: 2026-09-18
updated: 2026-12-04
tags:
  - meta
  - log
---

# Wiki Log

Newest completed operations appear first.

## 2026-12-04 - ingest-joint-angles-20261204

- Ingested one staged PDF, `.raw/captured/section_4/2406.17443v1.pdf` (Schlegel, Jiang, and Ni, arXiv:2406.17443v1; SHA-256 09898a31463d...), and recorded its identity in the source ledger and legacy manifest.
- Created one source summary and four claims. Viewpoint/distance invariance and similar-pose performance are provisional; position-in-image invariance and table-tennis applicability are unsupported.
- Updated the index, hot cache, source and claim ledgers, and log.
- No raw payloads changed; no network requests were made.

## 2026-11-25 - ingest-chung-tennis-20261125

- Updated the existing source page with the Penn Action tennis forehand and serve rankings (Table 7). No new source page, raw payload, or ledger record.
- Not registered: inbox PDF `Comparative Analysis Pose Estimation_260828_112454.pdf` (SHA-256 90e4cf...) differs byte-wise from the captured copy (7cbb98...); its text matches. Registering it needs a separate capture.
- No network requests.

## 2026-11-03 - ingest-section4-20261103

- Read and reviewed six staged section_4 PDFs (107 pages; 29,859,831 bytes) and recorded their SHA-256 identities.
- Created six source summaries and five evidence claims; updated the pose-validation synthesis, TCN entity, source and claim ledgers, legacy source manifest, index, hot cache, and log.
- Preserved benchmark-dependent pose-estimator rankings and scoped generic optimizer/classifier/model claims to their source settings.
- No raw payloads or extraction files changed; no network requests were made.

## 2026-10-09 - ingest-section3-20261009

- Reviewed 11 staged PDFs (26,202,497 bytes; 150 pages); 9 were new distinct sources (18,413,892 bytes; 121 pages). Two byte-identical captures were linked to existing sources, not registered twice.
- Created 9 source summaries and evidence claims; refreshed both ledgers, legacy source manifest, index, and hot cache. Updated temporal-classification, pose-validation, and augmentation synthesis.
- Rekeyed three source-ledger identities after verifying their unchanged hashes at relocated `.raw/captured/section_1/` paths; updated source-note IDs and claim references.
- Preserved conflicting action-recognition accuracy figures, the five-participant sports-validation boundary, historical-only MediaEval 2020 use terms, and the malformed-table caveat for the 2021 review.
- Existing PDFs and text extractions were not modified. No network requests.

## 2026-10-09 - ingest-section3-pdf-markdown-20261009

- Created 11 Markdown text-extraction sidecars for 11 PDFs (26,202,497 source bytes; 150 pages) in `.raw/captured/section_3/`.
- Preserved page markers and source PDF SHA-256; linked 2 byte-identical files to existing source IDs without registering duplicate evidence.
- PDFs, canonical source notes, source and claim ledgers, and source manifest were unchanged. Text extraction only; no OCR or network requests.

## 2026-10-08 - ingest-section2-pdf-markdown-20261008

- Created 9 Markdown text-extraction sidecars for 9 PDFs (21,459,601 source bytes; 134 pages) in `.raw/captured/section_2/`.
- Preserved page markers and linked each extraction to its existing source ID and PDF SHA-256; one byte-identical workshop-paper copy was converted without registering duplicate evidence.
- PDFs, canonical source notes, source and claim ledgers, and source manifest were unchanged. Text extraction only; no OCR or network requests.

## 2026-10-08 - ingest-section2-doi-correction-20261008

- Corrected the PoseAug DOI in its source note and source-ledger independence key to match the supplied local download manifest.
- Source identity, PDF bytes, claims, and evidence were unchanged; no network requests or raw payload writes.

## 2026-10-08 - ingest-section2-20261008

- Reviewed 9 staged PDFs (134 pages total); 8 were new, distinct sources totaling 125 pages. The ninth PDF is byte-identical to an already-ledgered source and was not registered twice.
- Created 8 source summaries and 1 cross-source concept; updated the source and claim ledgers, source manifest, index, and hot cache.
- Read the complete text extraction for all 8 new papers. No raw payload was written or modified; no network requests were made.
- Preserved the tutor study's one-player and split-description limitations, the multi-label study's held-out-player performance gap, and the historical-only status of MediaEval dataset terms.
- One manifest entry had no supplied PDF and was not processed.

## 2026-09-18 - ingest-20260918-staged-pdfs

- Processed 5 staged PDFs, consolidating 2 byte-identical duplicate pairs into 3 unique sources.
- Read complete local text extractions: 12, 9, and 26 PDF pages.
- Created 3 immutable raw captures, 3 source pages, 3 concept pages, 2 entity pages, provenance ledgers, index, overview, and hot cache.
- No network requests.
- Unsupported: classifier confidence as biomechanical quality; gait accuracy as proof of fast table-tennis accuracy.
- Preserved: within-dataset versus unseen-player performance tension in the stroke-classification source.
