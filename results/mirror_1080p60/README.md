# Mirroring experiment (1080p60)

Experiment E5, mirroring part (paper Section 5.6.2). Same splits, folds, seed (42), and evaluation sets as `results/run_1080p60`. The only change is a mirrored copy of every training clip.

## Transformation

- The left and right joint angles (elbow, shoulder, hip, knee) are swapped. Torso tilt and the stroke label are kept.
- Classical: swaps the corresponding blocks of the 45-value feature vector (`src/feature_extraction/mirror_augmentation.py`). The mirrored rows are appended to the outer training set. In the inner CV, only the inner training folds are mirrored, so inner validation uses original clips only (`tune_models_with_nested_cv(..., mirror_augmentation=True)`).
- TCN: swaps the corresponding angle channels and keeps the validity channel (`mirror_sequence` in `src/dataset/sequence_augmentation.py`). The training dataset is doubled. Validation and test data stay unchanged.
- All test sets (T1, T2, U) are unchanged.

## Commands per fold

```
python tools/run_experiment.py --splits data/metadata/splits_1080p60/{A,B}_fold{k}.json --annotations data/metadata/annotations_1080p60.csv --features data/processed/features_1080p60.csv --eval-set data/metadata/splits_1080p60/eval_sets/T1_fold{k}.json --n-jobs 4 --mirror-augmentation --output results/mirror_1080p60/{A,B}/fold{k}/classical
python tools/evaluate_generalization_holdout.py --experiment-dir .../classical --eval-set <T1|T2|U json> --splits ... --annotations ... --features ... --output .../classical/eval/{T1,T2,U}
python tools/train_tcn.py --config configs/tcn_config_1080p60.yaml --splits ... --annotations ... --eval-set .../T1_fold{k}.json --set augmentation.enabled=true --set augmentation.mirror=true --output results/mirror_1080p60/{A,B}/fold{k}/tcn
python tools/evaluate_generalization_holdout_tcn.py --checkpoint .../tcn/checkpoints/refit_tcn.pt --eval-set <T2|U json> --splits ... --annotations ... --output .../tcn/eval/{T2,U}
```

Reports:

- `report/report.md`, `metrics.csv`, `paired_differences.csv`: from `tools/report_results.py`, same format as the main run.
- `report/comparison.md`, `comparison.csv`: from `tools/compare_mirror_results.py`. These give paired per-fold differences, mirror minus reference.

## References for comparison

- Classical: `results/run_1080p60`, both for the selected model and for each learner.
- TCN: `results/tcn_variants/v1b_maskedbn`. The TCN here is the masked v1b code. The run_1080p60 TCN is unmasked and cannot be retrained with the current code, so it is not a valid reference.

## Reading the results

- Folds are not independent. The differences are descriptive only.
- No left-handed player exists in the data, so the intended use case (handedness transfer) is not tested.
- In condition A, the mirrored copies may partly act as a proxy for the other camera side. U (angle 2) improves, while T2 stays near chance. This needs interpretation in the discussion, not a claim of cause.
