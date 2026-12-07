---
type: meta
title: Hot Cache
status: developing
created: 2026-09-18
updated: 2026-12-04
tags:
  - meta
  - hot-cache
---

# Recent Context

## Last Updated

2026-12-04 after the Schlegel et al. joint-angle source ingest.

## Key Recent Facts

- Schlegel et al. (2024) report joint-angle features as independent of camera viewpoint (rotation and distance) and subject. This is the vault's only source on that point; it does not test player position in the image or player scale, so those claims stay unsupported.
- Section 4 adds six sources on optimization, generic sequence models, pose-estimator comparisons, random forests, and support-vector networks.
- Bai et al. report TCN advantages over LSTM/GRU baselines on generic sequence benchmarks; this does not establish a winner for table-tennis data.
- Pose-estimator rankings depend on benchmark and metric: Jo and Kim report PoseNet's highest accuracy and MoveNet Lightning's fastest timing, while Chung et al. report MoveNet's highest average PDJ in their evaluation.
- Chung et al. rank MediaPipe Pose first on Penn Action tennis forehand and serve clips (Table 7); these are 2D single-person clips, not table-tennis footage.
- Chung et al. find action-level variation in PDJ and report camera-position and self-occlusion effects. Their 2D single-person results do not validate this project's fast table-tennis footage.
- Adam uses bias-corrected first- and second-moment estimates; Breiman relates forest error bounds to tree strength and correlation; Cortes and Vapnik extend support-vector networks to non-separable data.

## Recent Changes

- Added the Schlegel et al. (2024) joint-angle source with four scoped claims (two provisional, two unsupported).
- Added tennis forehand/serve rankings to the Chung et al. source page.
- Added six source summaries and five claims with source and legacy-manifest provenance records from `.raw/captured/section_4/`.
- Updated the pose-validation synthesis and TCN entity page with benchmark-scoped evidence; refreshed the index, log, and hot cache.
- No raw PDFs or extraction files were changed; no network requests were made.

## Active Threads

- Validate pose coordinates and derived measures against references during fast table-tennis movement.
- Keep player/source-group holdouts independent from training and augmentation.
- Define quality labels separately from stroke-class labels; evaluate temporal detection separately from classification with supplied boundaries.
- Report estimator benchmark datasets, metrics, and protocol rather than transferring rankings across studies.
