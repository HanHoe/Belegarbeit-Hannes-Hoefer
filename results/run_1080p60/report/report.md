# Angle Comparison Results

Classical model selection used the inner blocked 5-fold macro-F1 on each outer training set only, separately for each outer fold; the selected model was refit on that outer training set and evaluated once on T1, T2, and U. TCN epochs were selected by inner blocked early stopping on each outer training set. Test metrics were not used for selection. The selected models are listed per fold below. The classical learner is therefore the nested procedure "choose among logistic regression, random forest, SVM and XGBoost by inner CV, then refit", not one fixed model. Picking the single model with the best mean over the five outer folds would need outer-test scores, or inner scores that already contain other folds' test clips, so it was not done.

Means and sample standard deviations are over the five blocked outer folds. Per-fold confusion matrices are serialized in `metrics.csv`; `confusion_labels` records their row/column order. `paired_differences.csv` contains B-minus-A differences for accuracy, macro-F1, and each class recall.

## Results by evaluation set

| Training data | Learner | Eval set | Clips/fold | Accuracy, mean +/- SD | Macro-F1, mean +/- SD | Recall bh_konter, mean +/- SD | Recall bh_topspin, mean +/- SD | Recall vh_counter, mean +/- SD | Recall vh_topspin, mean +/- SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Classical (selected per fold) | T1 | 38-45 | 0.937 +/- 0.028 | 0.936 +/- 0.028 | 0.938 +/- 0.062 | 0.906 +/- 0.053 | 0.980 +/- 0.045 | 0.923 +/- 0.120 |
| A | Classical (selected per fold) | T2 | 40-45 | 0.121 +/- 0.144 | 0.082 +/- 0.101 | 0.044 +/- 0.099 | 0.000 +/- 0.000 | 0.240 +/- 0.207 | 0.200 +/- 0.447 |
| A | Classical (selected per fold) | U | 106 | 0.264 +/- 0.084 | 0.223 +/- 0.046 | 0.636 +/- 0.369 | 0.220 +/- 0.233 | 0.021 +/- 0.047 | 0.200 +/- 0.447 |
| A | TCN | T1 | 38-45 | 0.845 +/- 0.106 | 0.834 +/- 0.118 | 0.838 +/- 0.232 | 0.975 +/- 0.056 | 0.864 +/- 0.218 | 0.745 +/- 0.377 |
| A | TCN | T2 | 40-45 | 0.192 +/- 0.069 | 0.080 +/- 0.024 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.800 +/- 0.274 | 0.000 +/- 0.000 |
| A | TCN | U | 106 | 0.379 +/- 0.082 | 0.298 +/- 0.055 | 0.100 +/- 0.224 | 0.033 +/- 0.024 | 0.400 +/- 0.457 | 0.840 +/- 0.278 |
| B | Classical (selected per fold) | T1 | 38-45 | 0.944 +/- 0.045 | 0.943 +/- 0.044 | 0.940 +/- 0.094 | 0.950 +/- 0.068 | 0.944 +/- 0.082 | 0.941 +/- 0.054 |
| B | Classical (selected per fold) | T2 | 40-45 | 0.981 +/- 0.026 | 0.981 +/- 0.026 | 1.000 +/- 0.000 | 0.962 +/- 0.052 | 0.980 +/- 0.045 | 0.985 +/- 0.034 |
| B | Classical (selected per fold) | U | 106 | 0.836 +/- 0.076 | 0.825 +/- 0.074 | 0.900 +/- 0.050 | 0.807 +/- 0.043 | 0.737 +/- 0.144 | 0.874 +/- 0.151 |
| B | TCN | T1 | 38-45 | 0.858 +/- 0.155 | 0.856 +/- 0.161 | 0.708 +/- 0.318 | 0.933 +/- 0.149 | 0.882 +/- 0.165 | 0.964 +/- 0.081 |
| B | TCN | T2 | 40-45 | 0.767 +/- 0.132 | 0.739 +/- 0.173 | 0.527 +/- 0.491 | 0.805 +/- 0.209 | 0.900 +/- 0.141 | 0.826 +/- 0.155 |
| B | TCN | U | 106 | 0.674 +/- 0.066 | 0.539 +/- 0.082 | 0.536 +/- 0.401 | 0.920 +/- 0.069 | 0.000 +/- 0.000 | 0.914 +/- 0.083 |

## A vs B comparison by evaluation set

Cells show A → B, with the B minus A difference in parentheses, computed from the means above. Differences use rounded means, so TCN T2 accuracy is +0.575 here and +0.576 in the paired differences section.

| Learner | Eval set | Accuracy | Macro-F1 | Recall bh_konter | Recall bh_topspin | Recall vh_counter | Recall vh_topspin |
|---|---|---:|---:|---:|---:|---:|---:|
| Classical (selected per fold) | T1 | 0.937 → 0.944 (+0.007) | 0.936 → 0.943 (+0.007) | 0.938 → 0.940 (+0.002) | 0.906 → 0.950 (+0.044) | 0.980 → 0.944 (-0.036) | 0.923 → 0.941 (+0.018) |
| Classical (selected per fold) | T2 | 0.121 → 0.981 (+0.860) | 0.082 → 0.981 (+0.899) | 0.044 → 1.000 (+0.956) | 0.000 → 0.962 (+0.962) | 0.240 → 0.980 (+0.740) | 0.200 → 0.985 (+0.785) |
| Classical (selected per fold) | U | 0.264 → 0.836 (+0.572) | 0.223 → 0.825 (+0.602) | 0.636 → 0.900 (+0.264) | 0.220 → 0.807 (+0.587) | 0.021 → 0.737 (+0.716) | 0.200 → 0.874 (+0.674) |
| TCN | T1 | 0.845 → 0.858 (+0.013) | 0.834 → 0.856 (+0.022) | 0.838 → 0.708 (-0.130) | 0.975 → 0.933 (-0.042) | 0.864 → 0.882 (+0.018) | 0.745 → 0.964 (+0.219) |
| TCN | T2 | 0.192 → 0.767 (+0.575) | 0.080 → 0.739 (+0.659) | 0.000 → 0.527 (+0.527) | 0.000 → 0.805 (+0.805) | 0.800 → 0.900 (+0.100) | 0.000 → 0.826 (+0.826) |
| TCN | U | 0.379 → 0.674 (+0.295) | 0.298 → 0.539 (+0.241) | 0.100 → 0.536 (+0.436) | 0.033 → 0.920 (+0.887) | 0.400 → 0.000 (-0.400) | 0.840 → 0.914 (+0.074) |

## Classical models selected per fold

| Training data | fold0 | fold1 | fold2 | fold3 | fold4 |
|---|---|---|---|---|---|
| A | random_forest | random_forest | svm | random_forest | random_forest |
| B | xgboost | random_forest | svm | svm | svm |

## Paired B-minus-A differences

Positive values favor B. Sign counts are positive/negative/zero across five folds.

| Learner | Eval set | Accuracy differences by fold | Mean +/- SD | Signs | Macro-F1 differences by fold | Mean +/- SD | Signs |
|---|---|---|---:|---:|---|---:|---:|
| Selected classical | T1 | -0.067, +0.024, +0.050, +0.000, +0.026 | 0.007 +/- 0.045 | 3/1/1 | -0.065, +0.024, +0.052, +0.000, +0.025 | 0.007 +/- 0.044 | 3/1/1 |
| Selected classical | T2 | +0.844, +0.902, +0.628, +0.976, +0.950 | 0.860 +/- 0.139 | 5/0/0 | +0.890, +0.922, +0.739, +0.986, +0.957 | 0.899 +/- 0.096 | 5/0/0 |
| TCN | T1 | +0.067, -0.286, +0.125, +0.238, -0.079 | 0.013 +/- 0.202 | 3/2/0 | +0.065, -0.300, +0.138, +0.285, -0.077 | 0.022 +/- 0.223 | 3/2/0 |
| TCN | T2 | +0.800, +0.415, +0.581, +0.732, +0.350 | 0.576 +/- 0.195 | 5/0/0 | +0.857, +0.477, +0.729, +0.801, +0.431 | 0.659 +/- 0.193 | 5/0/0 |

## Angle and player effects

Angle effect is B minus A on T2. Player effect is U minus T2 within the same training condition; negative values indicate a drop on U.

| Effect | Learner | Contrast | Macro-F1 difference by fold | Mean +/- SD |
|---|---|---|---|---:|
| Angle | Selected classical | B - A on T2 | +0.890, +0.922, +0.739, +0.986, +0.957 | 0.899 +/- 0.096 |
| Player | Selected classical | A: U - T2 | +0.211, +0.178, -0.074, +0.163, +0.223 | 0.140 +/- 0.122 |
| Player | Selected classical | B: U - T2 | -0.132, -0.063, -0.301, -0.137, -0.147 | -0.156 +/- 0.088 |
| Angle | TCN | B - A on T2 | +0.857, +0.477, +0.729, +0.801, +0.431 | 0.659 +/- 0.193 |
| Player | TCN | A: U - T2 | +0.181, +0.171, +0.268, +0.222, +0.246 | 0.218 +/- 0.042 |
| Player | TCN | B: U - T2 | -0.352, -0.108, -0.196, -0.256, -0.091 | -0.200 +/- 0.108 |

## Sensitivity: fixed classical learners vs per-fold selection vs TCN

Each classical learner was refit per outer fold and evaluated on T1 (new run), T2 and U. Cells show macro-F1 mean +/- SD over five folds (`tools/sensitivity_fixed_models.py`, output `sensitivity_fixed_models.csv`). Selection was not used for these rows.

| Training data | Eval set | LogReg fixed | RF fixed | SVM fixed | XGBoost fixed | Selected per fold | TCN | Fixed learners above TCN (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | T1 | 0.943 +/- 0.036 | 0.947 +/- 0.018 | 0.946 +/- 0.032 | 0.935 +/- 0.075 | 0.936 +/- 0.028 | 0.834 +/- 0.118 | 4/4 |
| A | T2 | 0.170 +/- 0.056 | 0.030 +/- 0.026 | 0.208 +/- 0.044 | 0.227 +/- 0.071 | 0.082 +/- 0.101 | 0.080 +/- 0.024 | 3/4 |
| A | U | 0.113 +/- 0.010 | 0.221 +/- 0.048 | 0.154 +/- 0.021 | 0.387 +/- 0.100 | 0.223 +/- 0.046 | 0.298 +/- 0.055 | 1/4 |
| B | T1 | 0.903 +/- 0.048 | 0.962 +/- 0.019 | 0.957 +/- 0.017 | 0.944 +/- 0.051 | 0.943 +/- 0.044 | 0.856 +/- 0.161 | 4/4 |
| B | T2 | 0.956 +/- 0.031 | 0.985 +/- 0.022 | 0.995 +/- 0.011 | 0.981 +/- 0.026 | 0.981 +/- 0.026 | 0.739 +/- 0.173 | 4/4 |
| B | U | 0.698 +/- 0.096 | 0.887 +/- 0.015 | 0.775 +/- 0.090 | 0.835 +/- 0.020 | 0.825 +/- 0.074 | 0.539 +/- 0.082 | 4/4 |

Per-fold selected macro-F1 lies inside the range of the four fixed learners in all six cells. The selection procedure therefore does not produce a result outside the fixed-model spread. The A/U row is learner-dependent: only XGBoost exceeds the TCN there. XGBoost was identified after seeing these test results, so it is a post-hoc observation and not a validated choice. A/T2 is near chance for all models (four classes, chance macro-F1 about 0.25), so "above TCN" is not meaningful there. With five folds and 38-45 clips per fold, the paired differences are not significant.

## Limitations

- T1 has 38-45 clips and T2 has 40-45 clips per fold, so their metrics are highly sensitive to individual clips.
- U contains 106 clips from the unknown player (angle recorded as unknown); the same U clips are evaluated by all five fold-trained models.
- U clips are 1920x1080 at 30 fps, while known-player clips are 1920x1080 at 60 fps. U results mix player and frame-rate effects and must not be read as pure player generalization.
- Clip a2_bh_konter_bh_031 has no source file and is excluded, so the run uses 523 rows (417 known, 106 unknown).
- Inner-CV macro-F1 of the top classical models is nearly tied within most folds, so the per-fold choice is largely interchangeable; the margins are tabulated on the model-selection backup slide.
- The classical side selects among four model families with tuned hyperparameters, while the TCN only selects epochs; this favors the classical learner in the ML-vs-TCN comparison.
- The 16 known-player source folders are few. The five outer folds partition the same known-player recordings, so fold estimates are not independent samples. No significance claim is made.
- Exact angle_1 feature parity against the prior feature CSV remains unverified because that untracked baseline file was unavailable.
- On A/U the ML-over-TCN direction depends on the classical learner (see the sensitivity section). Only one of four fixed learners exceeds the TCN there, and the per-fold selection does not.


## findings

- predictive performance is generally better using ML models over the TCN, which is probably caused by the small data set
- using a second camera angle did increase predictive performance across all experimental setups, with highest increase in T2 setup, followed by U and T1
- initial expactation: Using more training data from a different camera angle should actually decraeseperformance on T1 setip, however results stay almost unchanged with an increase in performance of around +0.7% - +2.2% (not fully significant due to small evaluation data set)
