---
address: c-000013
type: source
title: Sports Video: Fine-Grained Action Detection and Classification of Table Tennis Strokes from Videos for MediaEval 2021
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-b97abd4a9df28843a1c2
doi: 10.48550/arXiv.2112.11384
authors: Martin, Calandre, Mansencal, Benois-Pineau, Peteri, Mascarilla, Morlier
source_kind: benchmark and task paper
tags:
  - source
  - table-tennis
  - dataset
---

# Sports Video: Fine-Grained Action Detection and Classification of Table Tennis Strokes from Videos for MediaEval 2021

## Source
Martin et al. describe the MediaEval 2021 Sports Video benchmark and its TTStroke-21 data. The captured 3-page paper is available via [its DOI](https://doi.org/10.48550/arXiv.2112.11384) and [arXiv](https://arxiv.org/abs/2112.11384).

## Findings
- The task separates stroke detection in untrimmed video from classification of supplied stroke segments.
- The paper describes 20 stroke classes and natural-condition recordings; classification uses 22 videos and 1,017 strokes, while the detection test includes six unannotated videos.
- For the classification task, strokes are randomly divided across train, validation, and test; players can appear across splits, so this protocol is not a player-held-out evaluation.
- The paper reports prior-year results and discusses multi-modal, spatiotemporal, and cascade methods, but does not report a new model experiment in this task-description paper.

## Limitations and terms
The article says faces were blurred but some players could remain identifiable, and describes special dataset-use conditions including obscuring faces in publications and destroying data by 2022-10-01. This is a historical statement from the 2021 paper, not confirmation of current access terms. Do not infer permission to obtain or reuse the dataset from this note.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Sections 2-3: subtasks, dataset size, and split protocols.
- Section 4: special terms of use as reported in the paper.
- Section 5: discussion of the benchmark.
