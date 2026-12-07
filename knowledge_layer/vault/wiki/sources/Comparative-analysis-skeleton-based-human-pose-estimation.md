---
address: c-000032
type: source
title: "Comparative Analysis of Skeleton-Based Human Pose Estimation"
created: 2026-11-03
updated: 2026-11-25
status: active
source_id: src-2268333468b669d4aec9
year: 2022
venue: "Future Internet, 14(12), 380"
authors: "Jen-Li Chung; Lee-Yeng Ong; Meng-Chew Leow"
source_kind: "empirical study"
doi: "10.3390/fi14120380"
tags:
  - source
---

# Comparative Analysis of Skeleton-Based Human Pose Estimation

## Source
Chung, Ong, and Leow compare OpenPose, PoseNet, MoveNet, and MediaPipe Pose for 2D single-person pose estimation. *Future Internet*, 14(12), 380. DOI: [10.3390/fi14120380](https://doi.org/10.3390/fi14120380). Local source PDF: `.raw/captured/section_4/futureinternet-14-00380-v2.pdf`.

## Findings
- The study evaluates filtered COCO images and Penn Action videos using percentage of detected joints (PDJ); the video analysis covers 14 actions and 12 common keypoints.
- MoveNet has the highest reported overall average video PDJ (69.85%), followed by MediaPipe Pose (68.47%), PoseNet (65.95%), and OpenPose (37.18%). MediaPipe Pose has the highest PDJ in 7 of the 14 actions, illustrating that action-level rankings vary.
- On Penn Action video, MediaPipe Pose ranks first on Action 13 (tennis forehand) and Action 14 (tennis serve) in the per-action ranking (Table 7). These are 2D single-person clips, not table-tennis footage.
- The authors report reduced keypoint performance under self-occlusion and camera-position challenges, and do not compare inference time or memory use.

## Limitations
The study is limited to 2D single-person HPE and its COCO/Penn Action setup. PDJ rankings do not establish a universal model ranking, speed advantage, or validity for fast table-tennis strokes.

## Linked concepts
- [[2D-pose-estimation-validation]]

## Evidence anchors
- Sections 3-4: datasets, preprocessing, PDJ definition, and results.
- Sections 5-6: discussion and study limitations.
