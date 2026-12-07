---
address: c-000028
type: source
title: "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling"
created: 2026-11-03
updated: 2026-11-03
status: active
source_id: src-96a89b862ed75443bba6
year: 2018
venue: "arXiv:1803.01271v2"
authors: "Shaojie Bai; J. Zico Kolter; Vladlen Koltun"
source_kind: "empirical study"
tags:
  - source
---

# An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling

## Source
Bai, Kolter, and Koltun evaluate generic temporal convolutional networks (TCNs) against recurrent networks for sequence modeling. Local source PDF: `.raw/captured/section_4/1803.01271v2.pdf`. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

## Findings
- The proposed TCN uses causal 1D convolutions, dilations that expand the receptive field, and residual blocks.
- Across the paper's diverse sequence-modeling benchmarks, the authors report that this TCN outperformed canonical LSTM and GRU baselines and exhibited longer effective memory.

## Limitations
The benchmark tasks are not table-tennis stroke classification. These results motivate TCNs as a sequence-modeling option but do not establish that a TCN is superior for this project's data or evaluation split.

## Linked concepts
- [[Temporal-Convolutional-Network]]
- [[Temporal-stroke-classification]]

## Evidence anchors
- Abstract and Sections 3-4: architecture and benchmark design.
- Sections 5-6: memory analysis and results.
