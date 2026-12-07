---
address: c-000010
type: source
title: Long-Term Temporal Convolutions for Action Recognition
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-d7fae439171d00585519
doi: 10.1109/TPAMI.2017.2712608
authors: Varol, Laptev, Schmid
source_kind: empirical study
tags:
  - source
  - temporal-model
---

# Long-Term Temporal Convolutions for Action Recognition

## Source
Varol, Laptev, and Schmid evaluate 3D convolutional networks with longer temporal inputs for action recognition. The 8-page paper studies 20- to 100-frame windows and is available via [its IEEE DOI](https://doi.org/10.1109/TPAMI.2017.2712608) and [arXiv](https://arxiv.org/abs/1604.04494).

## Findings
- In UCF101 and HMDB51 experiments, longer temporal inputs generally improve on the compared 16-frame network, though gains vary by action and training setup.
- The authors find motion-based optical-flow inputs outperform raw RGB in their experiments, and higher-quality optical flow improves results.
- Their best reported 92.7% UCF101 and 67.2% HMDB51 results combine long-term temporal convolution with RGB, flow, and improved dense trajectories; these are fused-system results, not standalone LTC scores.
- The paper notes that temporal extent interacts with action duration: many, but not all, classes benefit from longer windows.

## Limitations and transfer boundary
The benchmarks are general action-recognition datasets, not table-tennis strokes. The experiments motivate testing temporal coverage, but do not establish an ideal sequence length for the project's clips or show that temporal context alone addresses player-level distribution shift.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Temporal-Convolutional-Network]]

## Evidence anchors
- Sections 3-4: architectures, input modalities, and benchmark experiments.
- Section 4.2, Tables 2-3: comparisons of temporal extents.
- Sections 4.3-5: fused benchmark results and conclusions.
