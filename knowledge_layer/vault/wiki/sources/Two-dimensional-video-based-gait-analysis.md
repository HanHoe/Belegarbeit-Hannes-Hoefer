---
address: c-000003
type: source
title: Two-dimensional video-based analysis of human gait using pose estimation
created: 2026-09-18
updated: 2026-10-09
status: active
source_id: src-6145fc661c37f7542aa0
doi: 10.1371/journal.pcbi.1008935
authors: Stenum, Rossi, Roemmich
source_kind: empirical validation study
tags:
  - source
---

# Two-dimensional video-based analysis of human gait using pose estimation

## Source
Stenum, Rossi, and Roemmich compare OpenPose-derived gait parameters with simultaneously recorded 3D motion capture in overground walking by 32 healthy adults. The staged PDF is a complete 26-page extraction. This is not a table-tennis study; it is methodological evidence about validating 2D video pose measurements.

The initial captured PDF record is retained at [[journal.pcbi.1008935]].

## Findings
- Across individual steps, mean absolute error was 0.02 s for temporal gait parameters and 0.049 m for step length.
- When parameters were averaged per participant, mean absolute error improved to 0.01 s for temporal parameters and 0.018 m for step length.
- Spatial estimates were affected by participant position relative to the camera and required video scaling to known dimensions.
- The authors identify frame rate, shutter speed, lighting, clothing, footwear, camera perspective, keypoint definitions, and faster movement as possible error sources.

## Limitations and transfer boundary
The study uses healthy walking, sagittal-plane analysis, and OpenPose; it does not validate table-tennis strokes, fast racket motion, or the project's pose estimator. The paper explicitly did not compare OpenPose with other markerless approaches. Its strongest reusable contribution is the validation workflow and the warning that aggregate errors can hide individual-step errors.

## Linked concepts and entities
- [[2D-pose-estimation-validation]]
- [[OpenPose]]
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Abstract and Methods: synchronized 2D video and 3D motion-capture comparison.
- Results: temporal and spatial error comparisons.
- Suggestions and limitations: recording, scaling, camera, network, and error sources.
- Conclusions: accuracy boundary for healthy gait parameters.
