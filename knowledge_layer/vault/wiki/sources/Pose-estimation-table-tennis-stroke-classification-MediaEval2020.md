---
address: c-000022
type: source
title: "Leveraging Human Pose Estimation Model for Stroke Classification in Table Tennis"
created: 2026-10-09
updated: 2026-10-09
status: active
source_id: src-2ac11660d571ab380078
authors: "Soichiro Sato; Masaki Aono"
source_kind: "empirical workshop paper"
year: 2020
tags:
  - source
  - table-tennis
  - classification
  - pose-estimation
---

# Leveraging Human Pose Estimation Model for Stroke Classification in Table Tennis

## Source
Sato and Aono use PoseNet-derived 17-joint time series with RGB and optical-flow inputs for MediaEval 2020 stroke classification. The complete local extraction is three pages; see the [CEUR paper](https://ceur-ws.org/Vol-2882/paper17.pdf).

## Findings
- The authors report up to a 4.8 percentage-point improvement over the baseline.
- The training set contained 755 actions and the test set 354; no validation set was reserved.
- The paper notes remaining confusion among fine-grained classes and suggests further data and preprocessing work.

## Limitations and transfer boundary
This comparison is specific to MediaEval 2020 and had no validation split. It does not validate joint-coordinate accuracy or establish generalization to new players.

## Related concepts
- [[Temporal-stroke-classification]]
- [[2D-pose-estimation-validation]]
- [[Sports-video-classification-table-tennis-MediaEval2020]]

## Evidence anchors
- Abstract and Discussion: reported baseline improvement.
- Training and Submission Runs: sample counts and absence of validation data.
