---
address: c-000014
type: source
title: A survey on Image Data Augmentation for Deep Learning
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-728998f00826b920aeb4
doi: 10.1186/s40537-019-0197-0
authors: Shorten, Khoshgoftaar
source_kind: survey
tags:
  - source
  - data-augmentation
---

# A survey on Image Data Augmentation for Deep Learning

## Source
Shorten and Khoshgoftaar survey image-space, feature-space, adversarial, generative, and learned augmentation methods and practical design choices. The captured 48-page article is available [through the publisher](https://doi.org/10.1186/s40537-019-0197-0).

## Findings
- The survey groups approaches broadly into data warping and oversampling and reviews transformations from geometric changes and erasing to GANs and meta-learned policies.
- Augmentations must be checked for label preservation in the target task; the safety of a transform depends on both the task and its magnitude.
- The authors emphasize that augmentation cannot create a class absent from the original data and cannot reliably repair a severe train-test distribution mismatch.
- Online versus offline generation, final dataset size, compute cost, and test-time latency are separate design decisions; the review does not identify one universally best policy.

## Limitations and transfer boundary
This is a 2019 survey centered on image data, not a controlled evaluation of table-tennis pose sequences. Its taxonomy is useful for framing experiments, but individual methods and reported metrics should be checked against their original papers before implementation.

## Related concepts
- [[Data-augmentation-and-domain-generalization]]
- [[Temporal-stroke-classification]]

## Evidence anchors
- Image Data Augmentation Techniques: transformation families and label-preservation cautions.
- Design Considerations: test-time augmentation, curriculum, resolution, and dataset size.
- Discussion and Conclusion: augmentation limits under missing classes and distribution mismatch.
