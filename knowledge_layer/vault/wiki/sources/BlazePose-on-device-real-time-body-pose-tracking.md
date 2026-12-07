---
address: c-000012
type: source
title: BlazePose: On-device Real-time Body Pose tracking
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-e46626751a83bd9d7247
doi: 10.48550/arXiv.2006.10204
authors: Bazarevsky, Grishchenko, Raveendran, Zhu, Zhang, Grundmann
source_kind: system and benchmark paper
tags:
  - source
  - pose-estimation
---

# BlazePose: On-device Real-time Body Pose tracking

## Source
Bazarevsky et al. describe a lightweight, single-person pose-tracking pipeline designed for mobile inference. The captured 4-page paper is available via [its DOI](https://doi.org/10.48550/arXiv.2006.10204) and [arXiv](https://arxiv.org/abs/2006.10204).

## Findings
- The model estimates 33 body keypoints and combines a person detector with a tracker that reuses the previous frame's pose and region of interest.
- Training uses heatmap supervision, while the heatmap output layers are removed for inference; a regression head predicts joint coordinates.
- The paper reports more than 30 FPS on a Pixel 2 and compares full and lite models on two manually annotated 1,000-image sets using PCK@0.2.
- The authors report 84.1/84.5 PCK@0.2 for BlazePose Full and 79.6/77.6 for Lite on the AR and yoga/fitness sets, respectively.

## Limitations and transfer boundary
The evaluation is single-person and focused on general and yoga/fitness poses. It does not validate fast table-tennis movement, occlusion around the racket, or the project's configured pose estimator. Reported speed and accuracy are specific to the paper's hardware and datasets.

## Related concepts
- [[2D-pose-estimation-validation]]
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Sections 2.1-2.6: detector-tracker pipeline, topology, and network design.
- Section 3 and Table 1: evaluation datasets, metrics, and results.
