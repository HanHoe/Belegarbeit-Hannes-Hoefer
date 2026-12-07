---
address: l-000008
type: entity
title: Temporal Convolutional Network
created: 2026-09-18
updated: 2026-11-03
status: developing
entity_kind: model
tags:
  - entity
---

# Temporal Convolutional Network

A temporal convolutional network (TCN) is the sequence model used in [[Table-tennis-stroke-recognition-using-2D-pose]]. The paper reports lower parameter count and faster inference than its compared recurrent alternatives in that experiment, alongside high validation accuracy.

The reported unseen-player results show that architecture choice does not remove subject-specific distribution shift.

## Foundational formulation

[[Generic-convolutional-recurrent-sequence-modeling-TCN]] describes the generic TCN formulation using causal, dilated convolutions and residual blocks, and reports longer effective memory and stronger results than LSTM/GRU baselines across its sequence benchmarks. Those benchmarks do not establish performance on table-tennis data.
