---
address: c-000023
type: source
title: "The Potential of Human Pose Estimation for Motion Capture in Sports: A Validation Study"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-2b5f9b9954969a896003
doi: "10.1007/s12283-024-00460-w"
authors: "Takashi Fukushima; Patrick Blauberger; Tiago Guedes Russomanno; Martin Lames"
source_kind: "empirical validation study"
year: 2024
tags:
  - source
  - pose-estimation
  - validation
  - sports-science
---

# The Potential of Human Pose Estimation for Motion Capture in Sports: A Validation Study

## Source
Fukushima and colleagues compare OpenPose-derived multi-view joint angles with VICON for athletic and sports movements. Five men performed eight athletic and nine sports movements; the complete local extraction is 14 pages. See the [publisher article](https://doi.org/10.1007/s12283-024-00460-w).

## Findings
- Mean angular errors were 9.7 +/- 4.7 degrees for athletic movements and 9.0 +/- 3.3 degrees for sports movements.
- Elbow angles were generally the most erroneous measurements.
- Tennis motions were simulated without balls; the study did not test table tennis.

## Limitations and transfer boundary
The sample comprised five men in a controlled multi-camera setup. It does not establish accuracy for fast table-tennis movement, single-camera video, or this project's estimator.

## Related concepts
- [[2D-pose-estimation-validation]]
- [[OpenPose]]
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Abstract and Methods: participants, movements, capture setup, and comparison.
- Results and Discussion: mean errors, elbow error, and occlusion.
