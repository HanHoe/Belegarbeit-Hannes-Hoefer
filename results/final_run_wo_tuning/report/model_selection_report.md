# Model Selection and Final Model Report

This report covers Model A (trained on angle_1 only) and Model B (trained on angle_1 and angle_2), each with 5 block-rotation seeds (0-4). It extends [report.md](report.md) with per-learner results, per-seed selection, per-seed differences, and the final model with its hyperparameters.

## Data and rules

- Eval sets: T1 = 32 clips (angle_1 test, identical for A and B), T2 = 29 clips (angle_2 test), U = 147 clips (unknown player, angle_2).
- Selection: validation macro-F1 only. Ties are broken by the fixed model order in [cross_validation_tuning.py](../../../src/models/cross_validation_tuning.py) (logistic regression, random forest, SVM, XGBoost; earlier model wins).
- Test sets T1, T2 and U were not used for any selection.
- Non-selected learners were re-evaluated on T1, T2 and U with the same procedure as the saved reports. The T2 and U macro-F1 values reproduce the saved `eval/T2` and `eval/U` reports exactly (0 mismatches). All 120 rows (2 models x 5 seeds x 4 learners x 3 eval sets) are in [all_learners_per_seed.csv](all_learners_per_seed.csv).
- Values are macro-F1 unless marked as accuracy. Mean +/- SD over 5 seeds.

## Model A (angle_1 only)

### Validation macro-F1 per learner

| Learner | Mean | SD |
|---|---|---|
| Logistic regression | 0.952 | 0.019 |
| Random forest | 0.972 | 0.015 |
| SVM | 0.973 | 0.044 |
| XGBoost | 0.954 | 0.044 |

### Per-seed selection

| Seed | Selected | Selected validation macro-F1 | Notes |
|---|---|---|---|
| 0 | Random forest | 1.000 | Tied with SVM and XGBoost at 1.000; random forest wins the tie-break |
| 1 | SVM | 1.000 | |
| 2 | SVM | 1.000 | |
| 3 | Random forest | 0.966 | |
| 4 | XGBoost | 1.000 | |

### Test results, all learners

| Learner | T1 macro-F1 | T2 macro-F1 | U macro-F1 | T1 acc | T2 acc | U acc |
|---|---|---|---|---|---|---|
| Logistic regression | 0.955 +/- 0.048 | 0.151 +/- 0.049 | 0.096 +/- 0.040 | 0.956 | 0.200 | 0.171 |
| Random forest | 0.973 +/- 0.042 | 0.109 +/- 0.044 | 0.189 +/- 0.032 | 0.975 | 0.131 | 0.208 |
| SVM | 0.955 +/- 0.029 | 0.153 +/- 0.035 | 0.183 +/- 0.015 | 0.956 | 0.248 | 0.503 |
| XGBoost | 0.949 +/- 0.049 | 0.145 +/- 0.073 | 0.109 +/- 0.058 | 0.950 | 0.179 | 0.105 |
| TCN | 0.957 +/- 0.052 | 0.049 +/- 0.033 | 0.103 +/- 0.101 | 0.956 | 0.090 | 0.178 |

## Model B (angle_1 + angle_2)

### Validation macro-F1 per learner

| Learner | Mean | SD |
|---|---|---|
| Logistic regression | 0.928 | 0.028 |
| Random forest | 0.977 | 0.028 |
| SVM | 0.974 | 0.025 |
| XGBoost | 0.958 | 0.029 |

### Per-seed selection

| Seed | Selected | Selected validation macro-F1 | Notes |
|---|---|---|---|
| 0 | Random forest | 1.000 | |
| 1 | SVM | 1.000 | |
| 2 | Random forest | 0.934 | Tied with SVM at 0.934; random forest wins the tie-break |
| 3 | Random forest | 1.000 | |
| 4 | SVM | 0.984 | Tied with XGBoost at 0.984; SVM wins the tie-break |

### Test results, all learners

| Learner | T1 macro-F1 | T2 macro-F1 | U macro-F1 | T1 acc | T2 acc | U acc |
|---|---|---|---|---|---|---|
| Logistic regression | 0.892 +/- 0.063 | 0.941 +/- 0.031 | 0.513 +/- 0.117 | 0.894 | 0.945 | 0.702 |
| Random forest | 0.980 +/- 0.029 | 0.986 +/- 0.032 | 0.666 +/- 0.144 | 0.981 | 0.986 | 0.729 |
| SVM | 0.962 +/- 0.051 | 0.978 +/- 0.020 | 0.705 +/- 0.112 | 0.962 | 0.979 | 0.822 |
| XGBoost | 0.948 +/- 0.046 | 0.971 +/- 0.065 | 0.723 +/- 0.109 | 0.950 | 0.972 | 0.724 |
| TCN | 0.898 +/- 0.132 | 0.860 +/- 0.081 | 0.336 +/- 0.072 | 0.900 | 0.869 | 0.567 |

## Best ML model per condition (by validation)

- Model A: SVM has the highest mean validation macro-F1 (0.973). Random forest is at 0.972, so the two are effectively tied.
- Model B: random forest has the highest mean validation macro-F1 (0.977). SVM is at 0.974.

## Per-seed differences, B minus A (macro-F1)

The same learner is compared in both conditions for each seed. Positive values mean B is better.

| Learner | Seed | T1 | T2 | U |
|---|---|---|---|---|
| Logistic regression | 0 | -0.148 | +0.810 | +0.539 |
| Logistic regression | 1 | -0.036 | +0.803 | +0.543 |
| Logistic regression | 2 | -0.070 | +0.817 | +0.322 |
| Logistic regression | 3 | +0.003 | +0.818 | +0.299 |
| Logistic regression | 4 | -0.064 | +0.703 | +0.380 |
| Random forest | 0 | -0.034 | +0.868 | +0.593 |
| Random forest | 1 | +0.000 | +0.853 | +0.353 |
| Random forest | 2 | +0.000 | +0.950 | +0.367 |
| Random forest | 3 | +0.033 | +0.867 | +0.469 |
| Random forest | 4 | +0.036 | +0.846 | +0.600 |
| SVM | 0 | +0.033 | +0.842 | +0.689 |
| SVM | 1 | +0.000 | +0.825 | +0.458 |
| SVM | 2 | -0.032 | +0.849 | +0.493 |
| SVM | 3 | -0.030 | +0.857 | +0.372 |
| SVM | 4 | +0.067 | +0.752 | +0.597 |
| XGBoost | 0 | -0.034 | +0.853 | +0.656 |
| XGBoost | 1 | -0.002 | +0.687 | +0.391 |
| XGBoost | 2 | +0.058 | +0.980 | +0.654 |
| XGBoost | 3 | -0.058 | +0.794 | +0.749 |
| XGBoost | 4 | +0.031 | +0.816 | +0.618 |
| TCN | 0 | -0.031 | +0.703 | +0.191 |
| TCN | 1 | +0.031 | +0.772 | +0.347 |
| TCN | 2 | -0.207 | +0.765 | +0.228 |
| TCN | 3 | -0.089 | +0.851 | +0.119 |
| TCN | 4 | +0.000 | +0.964 | +0.277 |

Mean B minus A on T2 is +0.877 for random forest, +0.825 for SVM, +0.790 for logistic regression, +0.826 for XGBoost, and +0.811 for TCN. On T1 the means are within about +/-0.06. Five seeds are not enough for a significance claim; these values are descriptive only.

## Final chosen model

### Choice rule

No final model is defined in the project plan, so this report applies the following rule. Please confirm or change it:

- Condition: Model B, because it is the condition that adds angle_2 training data.
- Learner: random forest, because it has the highest mean validation macro-F1 across the five B seeds (0.977). It was also the validation-selected model in 3 of 5 B seeds.
- Test sets were not used in this choice. The margin over SVM (0.977 vs 0.974) is small and within seed noise.

### Pipeline and hyperparameters

Pipeline: `MedianImputer` (fixed 45 angle features) -> `RandomForestClassifier`.

Values below are the saved `selected_hyperparameters` of the Model B random forest in each seed's `random_forest_tuned_artifact.json`. Seed 0 is shown; all other seeds have the same values except `n_estimators`.

| Hyperparameter | Value | Tuned? |
|---|---|---|
| `n_estimators` | 200 (seeds 0, 1) or 100 (seeds 2, 3, 4) | Yes |
| `max_depth` | None | Yes (None selected in all five B seeds) |
| `min_samples_split` | 2 | Fixed in grid |
| `criterion` | gini | No |
| `max_features` | sqrt | No |
| `min_samples_leaf` | 1 | No |
| `bootstrap` | True | No |
| `class_weight` | None | No |
| `max_samples` | None | No |
| `max_leaf_nodes` | None | No |
| `min_impurity_decrease` | 0.0 | No |
| `ccp_alpha` | 0.0 | No |
| `oob_score` | False | No |
| `n_jobs` | 1 | No |
| `random_state` | 42 | Fixed |

Tuning: `GridSearchCV` with stratified 5-fold CV (shuffled, `random_state` 42) on the training partition, scoring `f1_macro`. Candidates observed in the artifacts are `n_estimators` {100, 200} x `max_depth` {None, 10}, with `min_samples_split` 2. Seed 0 best CV macro-F1 was 0.969.

### Performance across all tests

| Seed | T1 acc | T1 macro-F1 | T2 acc | T2 macro-F1 | U acc | U macro-F1 |
|---|---|---|---|---|---|---|
| 0 | 0.969 | 0.966 | 1.000 | 1.000 | 0.871 | 0.807 |
| 1 | 1.000 | 1.000 | 0.931 | 0.929 | 0.667 | 0.523 |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.490 | 0.511 |
| 3 | 0.938 | 0.936 | 1.000 | 1.000 | 0.810 | 0.687 |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.810 | 0.801 |
| **Mean +/- SD** | **0.981** | **0.980 +/- 0.029** | **0.986** | **0.986 +/- 0.032** | **0.729** | **0.666 +/- 0.144** |

Per-class recall and confusion matrices for the selected seeds are in [metrics.csv](metrics.csv) (`record_type` = `seed`, `selected_model` = `random_forest`, Model B seeds 0, 2 and 3).

## Limitations

- Five seeds, block rotations rather than independent samples. No significance test.
- T1 has 32 clips and T2 has 29, so single-clip changes move accuracy by about 3 percentage points.
- U is one angle with 147 clips. Its results mainly reflect the cross-player shift.
- The final model was not refit on train+val. Results are the per-seed tuned pipelines as saved.
- Random forest and SVM are tied within noise on validation, so the final-model choice could reasonably go either way.

## Known issues in existing documents

- [epic11-angle-comparison.md](../../../docs/guides/epic11-angle-comparison.md) line 44 says all ten classical runs selected Random Forest. Selection varies by seed (see the per-seed tables above), so this statement is outdated.
- [epic-11-angle-comparison.md](../../../_bmad-output/planning-artifacts/epic-11-angle-comparison.md) Dev Agent Record (lines 214-216) reports 9 T1 clips, 8 T2 clips, and RF-only selection. Current evaluation sets have 32 (T1) and 29 (T2) clips, and selection varies by seed.
- The `cv_mean_macro_f1` values of 0.0 in `production_candidate.json` come from [select_production_candidate](../../../src/models/cross_validation_tuning.py#L370). It reads `cv_mean_macro_f1` from the in-memory model result, but that dict only holds `best_score` (the `cv_mean_macro_f1` key is written only to the artifact file). The `.get(..., 0.0)` fallback then writes 0.0. The real CV value is in the artifacts (for example 0.969 for B seed 0 random forest).
