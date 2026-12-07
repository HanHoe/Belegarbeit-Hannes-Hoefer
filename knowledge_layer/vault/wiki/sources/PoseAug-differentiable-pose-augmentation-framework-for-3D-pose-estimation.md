---
address: c-000009
type: source
title: PoseAug: A Differentiable Pose Augmentation Framework for 3D Human Pose Estimation
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-14824ad4f3564a82d190
doi: 10.1109/CVPR46437.2021.00847
authors: Gong, Zhang, Feng
source_kind: empirical method paper
tags:
  - source
  - pose-estimation
---

# PoseAug: A Differentiable Pose Augmentation Framework for 3D Human Pose Estimation

## Source
Gong, Zhang, and Feng propose an online, differentiable pose-augmentation framework for training 3D human-pose estimators. The paper combines a learnable augmentor, pose estimator, and discriminators that constrain augmented poses to remain plausible. The captured 10-page paper is available via [its CVPR DOI](https://doi.org/10.1109/CVPR46437.2021.00847) and [arXiv](https://arxiv.org/abs/2105.02465).

## Findings
- The augmentor changes joint angles, bone lengths, viewpoint, and position while using estimator error as feedback to generate harder training examples.
- A part-aware kinematic-chain discriminator is used to encourage local plausibility without requiring an augmented pose to match the full training-pose distribution.
- Across four tested 3D estimators, the authors report improvements on Human3.6M and cross-scenario MPI-INF-3DHP; their VPose result on 3DHP changes from 86.6 to 73.0 MPJPE. The paper also reports a 3DPW PA-MPJPE reduction from 94.6 to 81.6 for VPose.
- On MPI-INF-3DHP, the reported PCK is 88.6 for PoseAug and 89.2 when extra in-the-wild 2D poses are added to the discriminator.

## Limitations and transfer boundary
These are 3D pose-estimation experiments on Human3.6M, MPI-INF-3DHP, and 3DPW, not table-tennis action-classification results. The paper supports learnable, plausibility-constrained augmentation as a method worth evaluating; it does not establish that its transformations preserve the labels or improve this project's held-out-player performance.

## Related concepts
- [[Data-augmentation-and-domain-generalization]]
- [[2D-pose-estimation-validation]]

## Evidence anchors
- Sections 3.2-3.4: augmentor, plausibility discriminators, and joint training.
- Sections 4.2-4.3 and Tables 2-7: benchmark results and component analyses.
