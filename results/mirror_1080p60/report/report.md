# Angle Comparison Results

Classical model selection used the inner blocked 5-fold macro-F1 on each outer training set only, separately for each outer fold; the selected model was refit on that outer training set and evaluated once on T1, T2, and U. TCN epochs were selected by inner blocked early stopping on each outer training set. Test metrics were not used for selection. The selected models are listed per fold below. The classical learner is therefore the nested procedure "choose among logistic regression, random forest, SVM and XGBoost by inner CV, then refit", not one fixed model. Picking the single model with the best mean over the five outer folds would need outer-test scores, or inner scores that already contain other folds' test clips, so it was not done.

Means and sample standard deviations are over the five blocked outer folds. Per-fold confusion matrices are serialized in `metrics.csv`; `confusion_labels` records their row/column order. `paired_differences.csv` contains B-minus-A differences for accuracy, macro-F1, and each class recall.

## Results by evaluation set

| Training data | Learner | Eval set | Clips/fold | Accuracy, mean +/- SD | Macro-F1, mean +/- SD | Recall bh_konter, mean +/- SD | Recall bh_topspin, mean +/- SD | Recall vh_counter, mean +/- SD | Recall vh_topspin, mean +/- SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Classical (selected per fold) | T1 | 38-45 | 0.958 +/- 0.039 | 0.957 +/- 0.037 | 0.926 +/- 0.124 | 0.928 +/- 0.066 | 1.000 +/- 0.000 | 0.982 +/- 0.041 |
| A | Classical (selected per fold) | T2 | 40-45 | 0.170 +/- 0.057 | 0.111 +/- 0.047 | 0.208 +/- 0.302 | 0.473 +/- 0.093 | 0.020 +/- 0.045 | 0.000 +/- 0.000 |
| A | Classical (selected per fold) | U | 106 | 0.460 +/- 0.044 | 0.367 +/- 0.043 | 0.945 +/- 0.020 | 0.847 +/- 0.159 | 0.000 +/- 0.000 | 0.074 +/- 0.033 |
| A | TCN | T1 | 38-45 | 0.729 +/- 0.117 | 0.732 +/- 0.123 | 0.621 +/- 0.255 | 0.642 +/- 0.182 | 0.845 +/- 0.146 | 0.832 +/- 0.173 |
| A | TCN | T2 | 40-45 | 0.247 +/- 0.023 | 0.127 +/- 0.028 | 0.922 +/- 0.130 | 0.020 +/- 0.045 | 0.040 +/- 0.089 | 0.031 +/- 0.069 |
| A | TCN | U | 106 | 0.532 +/- 0.104 | 0.459 +/- 0.098 | 0.591 +/- 0.466 | 0.953 +/- 0.045 | 0.379 +/- 0.496 | 0.217 +/- 0.243 |
| B | Classical (selected per fold) | T1 | 38-45 | 0.933 +/- 0.018 | 0.929 +/- 0.019 | 0.940 +/- 0.094 | 0.878 +/- 0.089 | 0.940 +/- 0.056 | 0.964 +/- 0.081 |
| B | Classical (selected per fold) | T2 | 40-45 | 0.990 +/- 0.013 | 0.990 +/- 0.014 | 1.000 +/- 0.000 | 0.960 +/- 0.055 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| B | Classical (selected per fold) | U | 106 | 0.792 +/- 0.021 | 0.782 +/- 0.023 | 0.918 +/- 0.059 | 0.587 +/- 0.248 | 0.768 +/- 0.225 | 0.903 +/- 0.033 |
| B | TCN | T1 | 38-45 | 0.704 +/- 0.113 | 0.663 +/- 0.138 | 0.784 +/- 0.127 | 0.481 +/- 0.423 | 0.565 +/- 0.287 | 0.923 +/- 0.078 |
| B | TCN | T2 | 40-45 | 0.692 +/- 0.064 | 0.637 +/- 0.096 | 0.638 +/- 0.460 | 0.660 +/- 0.410 | 0.500 +/- 0.324 | 0.945 +/- 0.081 |
| B | TCN | U | 106 | 0.598 +/- 0.011 | 0.439 +/- 0.032 | 0.036 +/- 0.050 | 0.967 +/- 0.033 | 0.084 +/- 0.080 | 0.914 +/- 0.067 |

## Classical models selected per fold

| Training data | fold0 | fold1 | fold2 | fold3 | fold4 |
|---|---|---|---|---|---|
| A | random_forest | random_forest | random_forest | random_forest | random_forest |
| B | svm | random_forest | random_forest | random_forest | random_forest |

## Paired B-minus-A differences

Positive values favor B. Sign counts are positive/negative/zero across five folds.

| Learner | Eval set | Accuracy differences by fold | Mean +/- SD | Signs | Macro-F1 differences by fold | Mean +/- SD | Signs |
|---|---|---|---:|---:|---|---:|---:|
| Selected classical | T1 | +0.022, -0.048, -0.025, -0.024, -0.053 | -0.025 +/- 0.030 | 1/4/0 | +0.022, -0.052, -0.027, -0.024, -0.057 | -0.027 +/- 0.031 | 1/4/0 |
| Selected classical | T2 | +0.733, +0.854, +0.837, +0.829, +0.850 | 0.821 +/- 0.050 | 5/0/0 | +0.821, +0.912, +0.905, +0.884, +0.870 | 0.879 +/- 0.036 | 5/0/0 |
| TCN | T1 | +0.067, -0.214, -0.100, +0.119, +0.000 | -0.026 +/- 0.133 | 2/2/1 | +0.005, -0.281, -0.096, +0.100, -0.070 | -0.069 +/- 0.141 | 2/3/0 |
| TCN | T2 | +0.400, +0.415, +0.372, +0.463, +0.575 | 0.445 +/- 0.080 | 5/0/0 | +0.427, +0.450, +0.452, +0.515, +0.706 | 0.510 +/- 0.114 | 5/0/0 |

## Angle and player effects

Angle effect is B minus A on T2. Player effect is U minus T2 within the same training condition; negative values indicate a drop on U.

| Effect | Learner | Contrast | Macro-F1 difference by fold | Mean +/- SD |
|---|---|---|---|---:|
| Angle | Selected classical | B - A on T2 | +0.821, +0.912, +0.905, +0.884, +0.870 | 0.879 +/- 0.036 |
| Player | Selected classical | A: U - T2 | +0.175, +0.366, +0.246, +0.232, +0.257 | 0.255 +/- 0.069 |
| Player | Selected classical | B: U - T2 | -0.224, -0.221, -0.199, -0.182, -0.214 | -0.208 +/- 0.018 |
| Angle | TCN | B - A on T2 | +0.427, +0.450, +0.452, +0.515, +0.706 | 0.510 +/- 0.114 |
| Player | TCN | A: U - T2 | +0.368, +0.431, +0.354, +0.267, +0.238 | 0.332 +/- 0.078 |
| Player | TCN | B: U - T2 | -0.105, -0.205, -0.109, -0.210, -0.358 | -0.197 +/- 0.103 |

## Limitations

- T1 has 38-45 clips and T2 has 40-45 clips per fold, so their metrics are highly sensitive to individual clips.
- U contains 106 clips from the unknown player (angle recorded as unknown); the same U clips are evaluated by all five fold-trained models.
- Inner-CV macro-F1 of the top classical models is nearly tied within most folds, so the per-fold choice is largely interchangeable; the margins are tabulated on the model-selection backup slide.
- The classical side selects among four model families with tuned hyperparameters, while the TCN only selects epochs; this favors the classical learner in the ML-vs-TCN comparison.
- Mirroring (left/right joint-angle swap, label kept) was applied to training data only; inner validation used original clips only.
- The TCN in this run is the masked variant (v1b code); compare it with results/tcn_variants/v1b_maskedbn, not with the run_1080p60 TCN.
- The 16 known-player source folders are few. The five outer folds partition the same known-player recordings, so fold estimates are not independent samples. No significance claim is made.
- Exact angle_1 feature parity against the prior feature CSV remains unverified because that untracked baseline file was unavailable.
