---
address: c-000020
type: source
title: "ConvLSTM for Table Tennis Stroke Classification"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-fb25e506267f3d8e5bfc
authors: "Jansi Rani Sella Veluswami; Ananth Narayanan; Bhuvan S; Shobith Kumar R"
source_kind: "empirical workshop paper"
year: 2024
tags:
  - source
  - table-tennis
  - classification
  - temporal-model
---

# ConvLSTM for Table Tennis Stroke Classification

## Source
Veluswami and colleagues evaluate a CNN/ConvLSTM video classifier on TTStroke-21 for MediaEval 2023. The complete local extraction is four pages; see the [CEUR paper](https://ceur-ws.org/Vol-3658/paper10.pdf).

## Findings
- The paper reports peak training accuracy of 97%, validation accuracy up to 98.8%, and highest global accuracy of 81.4% across five runs.
- The authors state that test performance did not generalize effectively despite the high training and validation results.
- They identify class imbalance and player variation, including handedness and experience, as possible contributors.

## Limitations and transfer boundary
These are task-specific results, not a controlled player-independent evaluation of this project. Read the validation result separately from the weaker global test result.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Temporal-Convolutional-Network]]

## Evidence anchors
- Results and Analysis: training, validation, and global accuracy.
- Discussion and Outlook: the stated generalization issue.
