---
address: c-000017
type: concept
title: Data augmentation and domain generalization
created: 2026-10-08
updated: 2026-10-09
status: developing
tags:
  - data-augmentation
  - generalization
  - machine-learning
---

# Data augmentation and domain generalization

## Synthesis
Augmentation can expose a model to plausible variation, but it is not a substitute for representative training data or held-out evaluation. [[A-survey-on-image-data-augmentation-for-deep-learning]] emphasizes label preservation and that augmentation cannot invent absent classes. [[PoseAug-differentiable-pose-augmentation-framework-for-3D-pose-estimation]] demonstrates learned, plausibility-constrained augmentation for 3D pose estimation, not table-tennis classification.

The [[Skeleton-action-recognition-data-augmentation-study]] finds that 3D skeleton augmentation effects vary by dataset, model, and action; some transformations reduce performance. Test transformations on the target representation and labels rather than assuming a spatial or temporal transform is beneficial.

Transfer also depends on source/target task similarity. [[How-transferable-are-features-in-deep-neural-networks]] distinguishes layer specialization from optimization difficulty caused by co-adapted features. Neither transfer nor augmentation alone proves generalization.

## Project implications
- Keep player/source-group holdouts separate from training and augmentation.
- Apply transforms only within training splits and verify that stroke labels remain valid.
- Report held-out-player results separately from within-player validation; classifier scores do not establish biomechanical quality or accurate joint measurements.

## Related concepts
- [[Temporal-stroke-classification]]
- [[2D-pose-estimation-validation]]
- [[Table-tennis-biomechanics]]
