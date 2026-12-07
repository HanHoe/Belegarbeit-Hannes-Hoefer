---
address: c-000011
type: source
title: How transferable are features in deep neural networks?
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-5c3965aefa2f70be322b
doi: 10.48550/arXiv.1411.1792
authors: Yosinski, Clune, Bengio, Lipson
source_kind: empirical study
tags:
  - source
  - transfer-learning
---

# How transferable are features in deep neural networks?

## Source
Yosinski, Clune, Bengio, and Lipson study feature transfer between ImageNet classification tasks using an eight-layer convolutional network. The captured 14-page paper includes supplementary material and is available via [its DOI](https://doi.org/10.48550/arXiv.1411.1792) and [arXiv](https://arxiv.org/abs/1411.1792).

## Findings
- Transferability depends on similarity between the base and target tasks and generally decreases for more dissimilar tasks, especially for higher layers.
- Freezing transferred middle layers can cause an additional performance drop from fragile co-adaptation between neighboring layers, distinct from feature specialization.
- Fine-tuning transferred features can retain a generalization benefit in the paper's ImageNet experiments, even when the target task has substantial data.
- The paper distinguishes representation mismatch from optimization difficulty; a transfer result should not be attributed to domain distance alone.

## Limitations and transfer boundary
These findings come from controlled ImageNet class splits and an AlexNet-style model. They motivate layer- and domain-aware evaluation, but do not directly measure transfer between this project's pose-estimation and table-tennis datasets.

## Related concepts
- [[Data-augmentation-and-domain-generalization]]
- [[Temporal-stroke-classification]]

## Evidence anchors
- Sections 2-3: transferability definition and experimental design.
- Sections 4.1-4.2: co-adaptation and task-similarity findings.
- Conclusion and supplementary material: fine-tuning and training details.
