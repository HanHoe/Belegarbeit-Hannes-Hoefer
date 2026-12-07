---
address: c-000005
type: concept
title: Temporal stroke classification
created: 2026-09-18
updated: 2026-10-09
status: developing
tags:
  - machine-learning
  - temporal-model
  - table-tennis
---

# Temporal stroke classification

[[Table-tennis-stroke-recognition-using-2D-pose]] demonstrates that a TCN can classify 11 table-tennis stroke classes from 2D pose sequences. Its high within-dataset validation score must be read alongside the different results reported for unseen players.

## Reusable distinction
Stroke identity classification answers which class a sequence resembles. It does not establish biomechanical efficiency, medical safety, or technical quality; those outcomes need their own labels, phase annotations, and reference measures.

## Additional evidence
The [[ConvLSTM-table-tennis-stroke-classification]] reports high training and validation accuracy but weaker global test performance and explicitly notes poor generalization. The [[Player-performance-analysis-table-tennis-action-recognition]] contains conflicting 99.85% and 96% accuracy claims. These paper-specific results are not a common benchmark.

The [[Pose-estimation-table-tennis-stroke-classification-MediaEval2020]] reports an improvement using PoseNet features but did not reserve validation data. The [[Two-stream-network-stroke-detection-table-tennis]] reports weak end-to-end detection despite stronger classification when boundaries are supplied. The [[Sports-video-classification-table-tennis-MediaEval2020]] defines a separate 20-class classification task with supplied boundaries.

## Related evidence
- [[Table-tennis-biomechanics]]
- [[2D-pose-estimation-validation]]
- [[Temporal-Convolutional-Network]]
