---
address: c-000015
type: source
title: Table Tennis Tutor: Forehand Strokes Classification Based on Multimodal Data and Neural Networks
created: 2026-10-08
updated: 2026-10-08
status: active
source_id: src-df8203dbf82df178c7ce
doi: 10.3390/s21093121
authors: Mat Sanusi, Di Mitri, Limbu, Klemke
source_kind: pilot empirical study
tags:
  - source
  - table-tennis
  - multimodal-sensing
---

# Table Tennis Tutor: Forehand Strokes Classification Based on Multimodal Data and Neural Networks

## Source
Mat Sanusi et al. evaluate a smartphone-plus-Kinect prototype for distinguishing correct short forehands from mimicked long-stroke mistakes. The captured 18-page article is available [through the publisher](https://doi.org/10.3390/s21093121).

## Findings
- The dataset contains 510 strokes from one experienced player: 260 short strokes labeled correct and 250 long strokes labeled incorrect. Inputs include six smartphone accelerometer/gyroscope attributes and 40 upper-body Kinect attributes, resampled to 51 time bins.
- The authors report 10-fold cross-validation results: smartphone-only accuracy 51.0%, Kinect-only 63.9%, and combined sensors 62.1%; the combined setup has higher reported precision (72.9%) than Kinect alone (54.6%).
- A single coach interview favored feedback that is not triggered after every mistake; the suggested example was an alert after more than five mistakes in ten strokes.
- The authors state that the small, one-player sample and limited recording setup prevent generalization; the dataset was not released because recorded video could identify the participant.

## Limitations and contradictions
This is a pilot for one binary forehand mistake, not a broad stroke-classification or biomechanical-quality validation study. The methods describe an 85/15 random split, while the results discuss 10-fold cross-validation; the reported table is therefore anchored to the cross-validation results, and the split description remains a reporting ambiguity. Smartphone placement was selected by visual inspection, Kinect coverage was upper-body only, and only one player and one coach participated.

## Related concepts
- [[Temporal-stroke-classification]]
- [[Table-tennis-biomechanics]]

## Evidence anchors
- Sections 3.1-3.7: participants, sensors, data, labels, and model setup.
- Sections 4.1 and 5.1: cross-validation results and interpretation.
- Sections 7-8: limitations and proposed follow-up.
