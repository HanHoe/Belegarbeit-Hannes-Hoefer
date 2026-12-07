---
address: c-000033
type: source
title: "Using joint angles based on the international biomechanical standards for human action recognition and related tasks"
created: 2026-12-04
updated: 2026-12-04
status: active
source_id: src-5999d4babfe156fbaad9
year: 2024
venue: "arXiv:2406.17443v1 (preprint)"
authors: "Kevin Schlegel; Lei Jiang; Hao Ni"
source_kind: "empirical study"
doi: "10.48550/arxiv.2406.17443"
tags:
  - source
---

# Using joint angles based on the international biomechanical standards for human action recognition and related tasks

## Source
Schlegel, Jiang, and Ni define joint angles following the International Society of Biomechanics (ISB) standards and evaluate them for human action recognition. arXiv preprint, 2024. arXiv: [2406.17443](https://arxiv.org/abs/2406.17443). Local source PDF: `.raw/captured/section_4/2406.17443v1.pdf`.

## Findings
- The authors state that joint angles are independent of the camera viewpoint, both in rotation and in distance, and of the performing subject (Section 4).
- In the rotation test on NTU RGB+D (Table 2), keypoint accuracy falls from 0.8293 to 0.4730 under random rotations of up to ±0.8 rad, while the joint-angle model's reported accuracy stays at 0.7059.
- On the harder Skeletics-152 subset, the authors report that joint-angle models perform better when different actions have very similar poses (Section 4.2). On low-quality NTU RGB+D data, they report angle models as inferior (Appendix B).

## Limitations
The paper defines invariance to rotation, camera viewpoint and distance, and subject; it does not test translation of the player within the image or the player's scale in the image. The datasets are Berkeley MHAD, Skeletics-152, and NTU RGB+D; none is table-tennis footage. Keypoint data for the scapula and spine are missing, which the authors name as a limitation.

## Linked concepts
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Abstract and Section 1: ISB-based joint-angle definition and viewpoint/subject independence.
- Section 3: per-joint local coordinate systems and independence from other joints and global body orientation.
- Section 4 and Table 2: viewpoint and rotation experiments.
- Section 4.2 and Appendix B: comparison with keypoint models and low-quality data.
