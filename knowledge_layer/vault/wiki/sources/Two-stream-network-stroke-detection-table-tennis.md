---
address: c-000018
type: source
title: "Two Stream Network for Stroke Detection in Table Tennis"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-f60e1be6e1085675b1c4
doi: "10.48550/arXiv.2112.12073"
authors: "Anam Zahra; Pierre-Etienne Martin"
source_kind: "empirical workshop paper"
year: 2021
tags:
  - source
  - table-tennis
  - stroke-detection
  - temporal-model
---

# Two Stream Network for Stroke Detection in Table Tennis

## Source
Zahra and Martin combine RGB and optical flow in a two-stream CNN for stroke/non-stroke detection in the MediaEval 2021 task. The complete local extraction is three pages; see the [arXiv paper](https://arxiv.org/abs/2112.12073).

## Findings
- Detection reached mAP 0.00124 and global IoU 0.0700, below the supplied baseline values of 0.0173 and 0.144.
- With stroke boundaries supplied, classification reached 86.4% validation accuracy after 60 epochs; this is not end-to-end detection performance.
- The system uses non-overlapping 75-frame windows and merges adjacent positive segments; the authors identify post-processing as a likely error source.

## Limitations and transfer boundary
Stroke rates differed across train, validation, and test sets, and post-processing could produce extremely long detections. Classification with known boundaries must not be conflated with event localization.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Sports-video-classification-table-tennis-MediaEval2020]]

## Evidence anchors
- Abstract and Results and Analysis: detection metrics and baseline comparison.
- Approach and Results: windowing, post-processing, and classification with known boundaries.
