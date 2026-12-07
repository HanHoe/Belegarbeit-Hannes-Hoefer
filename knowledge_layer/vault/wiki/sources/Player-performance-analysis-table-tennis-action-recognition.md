---
address: c-000019
type: source
title: "Player Performance Analysis in Table Tennis Through Human Action Recognition"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-26c99aa2122174447d16
doi: "10.3390/computers13120332"
authors: "Kangnan Dong; Wei Qi Yan"
source_kind: "empirical study"
year: 2024
tags:
  - source
  - table-tennis
  - classification
  - pose-estimation
---

# Player Performance Analysis in Table Tennis Through Human Action Recognition

## Source
Dong and Yan combine MediaPipe pose estimation, MobileNetV2 frame features, and a Transformer for action recognition and boundary detection. Their dataset contains approximately 36,000 frames from two players; the complete local extraction is 13 pages. See the [publisher article](https://doi.org/10.3390/computers13120332).

## Findings
- The abstract reports 99.85% average accuracy, while the introduction/results report 96%; the paper's accuracy claims conflict internally.
- The dataset combines coach/author recordings and online training videos and includes six named stroke actions plus a no-action class.
- The authors report 18.3 ms per frame on an NVIDIA RTX 3070; this is a result for their setup.

## Limitations and contradictions
Retain the conflicting scores rather than selecting a headline number. The small two-player dataset does not establish broad player generalization, pose-coordinate accuracy, or biomechanical quality.

## Related concepts
- [[Temporal-stroke-classification]]
- [[2D-pose-estimation-validation]]

## Evidence anchors
- Abstract: 99.85% claim.
- Sections 3-4: data, participant description, 96% result, and processing time.
