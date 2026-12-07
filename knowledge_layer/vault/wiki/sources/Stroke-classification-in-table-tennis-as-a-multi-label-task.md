---
address: c-000016
type: source
title: Stroke Classification in Table Tennis as a Multi-Label Classification Task with Two Labels Per Stroke
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-300def5d3c2790629843
doi: 10.3390/s25030834
authors: Fujihara, Shimada, Kong, Tanaka, Nishikawa, Tomiyama
source_kind: empirical study
tags:
  - source
  - table-tennis
  - classification
---

# Stroke Classification in Table Tennis as a Multi-Label Classification Task with Two Labels Per Stroke

## Source
Fujihara et al. factor stroke classification into player posture (forehand/backhand) and ball rotation/velocity (topspin, push, block, flick), then combine the two outputs. The captured 20-page article is available [through the publisher](https://doi.org/10.3390/s25030834).

## Findings
- The study uses 792 strokes from OpenTTGames, with 24 players. Its test split contains 166 strokes from 8 players not used in training or validation; 626 strokes from 16 players form the training/validation pool.
- Multi-labeling improves the reported ST-GCN 3D-joint-coordinate accuracy from 85.6% to 87.7% on validation and from 51.2% to 69.3% on the player-held-out test set.
- Across the tested backbones, 3D joint coordinates outperform raw video on the reported best validation and test accuracies (87.7%/69.3% versus 70.6%/63.9%).
- The paper still reports a substantial validation-to-test drop and identifies class imbalance and unknown-player variation as open problems.

## Limitations and contradictions
The study evaluates stroke identity, not technique quality or pose-coordinate measurement error. Its 8 represented classes are imbalanced, the source dataset has 792 strokes, and test results vary across model/input combinations. The 3D coordinates are classifier inputs; high stroke-classification accuracy does not establish that the coordinates themselves are biomechanically accurate.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Table-tennis-biomechanics]]
- [[2D-pose-estimation-validation]]

## Evidence anchors
- Sections 3.1-3.3: dataset, input preparation, and label factorization.
- Sections 4.3-4.4 and Tables 5-8: validation/test results and modality comparisons.
- Section 5: limitations and future work.
