---
address: c-000029
type: source
title: "Comparative Analysis of OpenPose, PoseNet, and MoveNet Models for Pose Estimation in Mobile Devices"
created: 2026-11-03
updated: 2026-11-03
status: active
source_id: src-67135a5baee184a18ca5
year: 2022
venue: "Traitement du Signal, 39(1), 119-124"
authors: "BeomJun Jo; SeongKi Kim"
source_kind: "empirical study"
doi: "10.18280/ts.390111"
tags:
  - source
---

# Comparative Analysis of OpenPose, PoseNet, and MoveNet Models for Pose Estimation in Mobile Devices

## Source
Jo and Kim compare OpenPose, PoseNet, MoveNet Lightning, and MoveNet Thunder using pre-classified images. *Traitement du Signal*, 39(1), 119-124. DOI: [10.18280/ts.390111](https://doi.org/10.18280/ts.390111). Local source PDF: `.raw/captured/section_4/39.01_11.pdf`.

## Findings
- The abstract reports mean pose-estimation accuracies of 86.2% for OpenPose, 97.6% for PoseNet, 75.1% for MoveNet Lightning, and 80.6% for MoveNet Thunder.
- In the reported timing comparison, MoveNet Lightning was fastest and OpenPose slowest; the paper also notes that OpenPose supports multi-person estimation while the tested mobile PoseNet and MoveNet variants are single-person.

## Limitations
The comparison uses grouped images rather than continuous table-tennis video. The accuracy and timing results are specific to the authors' models, image groups, and measurement setup; they are not a direct validation of this project's pose pipeline.

## Linked concepts
- [[2D-pose-estimation-validation]]

## Evidence anchors
- Abstract: reported accuracy and relative speed.
- Sections 3-4 and Tables 2-4: image groups, timings, and accuracy results.
