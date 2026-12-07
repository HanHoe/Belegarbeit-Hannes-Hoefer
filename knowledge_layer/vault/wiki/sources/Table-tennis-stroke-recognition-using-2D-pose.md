---
address: c-000002
type: source
title: Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation
created: 2026-09-18
updated: 2026-10-09
status: active
source_id: src-d32638ffc45fab2cc115
doi: 10.1109/CVPRW53098.2021.00515
authors: Kulkarni, Shenoy
source_kind: empirical study
tags:
  - source
---

# Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation

## Source
Kulkarni and Shenoy describe a dataset and neural classifiers for 11 table-tennis stroke classes. The paper reports 22,111 videos from 14 professional players, 2D pose features from wrist, elbow, and shoulder joints, and a temporal convolutional network (TCN). The staged PDF is a complete 9-page extraction; the duplicate `-2` file has identical bytes and is not independent evidence.

## Findings
- The TCN reached 99.37% validation accuracy on a 95/5 training-validation split.
- A player excluded from training reached 98.72% overall accuracy, while a second unseen player reached 88.81%; after two additional training epochs on that player, accuracy reached 99.22%.
- Savitzky-Golay filtering improved the reported validation accuracy from 97.74% without filtering to the filtered-model result.
- HRNet pose estimation trained on COCO paired with the TCN outperformed the MPII variant in this experiment, 99.37% versus 82.36% validation accuracy.
- The authors argue that temporal information is important for stroke analysis and propose stage-level event detection and quality assessment as future work.

## Limitations and contradictions
The validation split is within the collected dataset and the reported unseen-player results vary substantially by player and stroke style. The paper therefore supports feasibility, not universal generalization. Its fixed pose sequence and classification task do not establish that the same features measure stroke quality or biomechanics.

## Linked concepts and entities
- [[Temporal-stroke-classification]]
- [[2D-pose-estimation-validation]]
- [[Temporal-Convolutional-Network]]
- [[OpenPose]]

## Evidence anchors
- Abstract and Sections 3-4: collection, pose features, and baseline models.
- Sections 4.5-5.3: TCN, COCO/MPII comparison, unseen-player tests, and filtering.
- Sections 6-7: results, limitations, and proposed future analysis.
