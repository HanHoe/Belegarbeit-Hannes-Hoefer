---
address: c-000006
type: concept
title: 2D pose estimation validation
created: 2026-09-18
updated: 2026-11-03
status: developing
tags:
  - pose-estimation
  - validation
  - measurement
---

# 2D pose estimation validation

The OpenPose gait study provides a validation pattern: compare synchronized estimates against a reference, report per-event and participant-aggregate errors, and test the effects of camera geometry and recording conditions.

## Boundary
Gait evidence does not establish accuracy for table-tennis strokes. Fast movement, occlusion, perspective, racket events, clothing, and camera placement may change errors. A table-tennis system must validate its own pose features and downstream measures.

## Sports validation evidence
The [[Sports-pose-estimation-validation-study]] compares OpenPose-derived angles with VICON in five male participants and reports mean errors near nine degrees, with elbow angles generally most erroneous. Its tennis movements were simulated without balls, so it is not direct table-tennis validation. The [[Deep-learning-human-pose-estimation-in-sport-review-2025]] and [[Camera-based-pose-estimation-sport-review-2021]] describe broader limits in live validation, public data, and reproducibility.

## Comparative library evidence
[[Comparative-analysis-pose-estimation-mobile-devices]] reports PoseNet with the highest average accuracy and MoveNet Lightning with the fastest timing in its grouped-image comparison. [[Comparative-analysis-skeleton-based-human-pose-estimation]] reports the highest overall average video PDJ for MoveNet, while MediaPipe Pose leads on seven of fourteen individual actions. These rankings come from different datasets, metrics, and protocols; they are benchmark-specific, not a universal model ordering or table-tennis validation.

## Related evidence
- [[OpenPose]]
- [[Table-tennis-biomechanics]]
- [[Temporal-stroke-classification]]
- [[Two-dimensional-video-based-gait-analysis]]
