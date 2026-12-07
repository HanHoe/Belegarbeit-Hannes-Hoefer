---
address: c-000021
type: source
title: "Enhancing Human Action Recognition with 3D Skeleton Data: A Comprehensive Study of Deep Learning and Data Augmentation"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-f222cf877b3aabe27cf1
doi: "10.3390/electronics13040747"
authors: "Chu Xin; Seokhwan Kim; Yongjoo Cho; Kyoung Shin Park"
source_kind: "comparative empirical study"
year: 2024
tags:
  - source
  - data-augmentation
  - skeleton
  - generalization
---

# Enhancing Human Action Recognition with 3D Skeleton Data: A Comprehensive Study of Deep Learning and Data Augmentation

## Source
Xin and colleagues compare spatial and temporal augmentation for 3D skeleton action recognition using CNN, LSTM, and CNNLSTM models. They study MSR Action 3D, NTU RGB+D60, and a proprietary exergame dataset; the complete local extraction is 24 pages. See the [publisher article](https://doi.org/10.3390/electronics13040747).

## Findings
- The comparison includes coordinate transforms/noise and temporal operations such as reversal, interpolation, slicing, and scaling.
- Effects vary by dataset, model, and action; some transformations reduce performance.
- The authors recommend tailoring augmentation to dataset characteristics and action semantics.

## Limitations and transfer boundary
These are 3D skeleton experiments, not table-tennis pose sequences. They motivate controlled, label-aware tests but establish no best policy for this project.

## Related concepts
- [[Data-augmentation-and-domain-generalization]]
- [[Temporal-stroke-classification]]

## Evidence anchors
- Sections 3-4: datasets, models, augmentations, and results.
- Discussion and Conclusion: dataset- and action-dependent findings.
