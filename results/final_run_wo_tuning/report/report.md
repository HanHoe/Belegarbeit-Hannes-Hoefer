# Angle Comparison Results

Classical model selection used validation macro-F1 only, separately for each seed; the model selected for that seed was then evaluated on T1, T2, and U. The selected models are listed per seed below. TCN checkpoints were selected by validation early stopping. Test metrics were not used for selection.

Means and sample standard deviations are over five block-rotation seeds. Per-seed confusion matrices are serialized in `metrics.csv`; `confusion_labels` records their row/column order. `paired_differences.csv` contains B-minus-A differences for accuracy, macro-F1, and each class recall.

## Results by evaluation set

| Training data | Learner | Eval set | Clips/seed | Accuracy, mean +/- SD | Macro-F1, mean +/- SD | Recall bh_konter, mean +/- SD | Recall bh_topspin, mean +/- SD | Recall vh_counter, mean +/- SD | Recall vh_topspin, mean +/- SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Classical (selected per seed) | T1 | 32 | 0.963 +/- 0.041 | 0.962 +/- 0.042 | 0.960 +/- 0.055 | 0.971 +/- 0.064 | 1.000 +/- 0.000 | 0.925 +/- 0.112 |
| A | Classical (selected per seed) | T2 | 29 | 0.207 +/- 0.055 | 0.148 +/- 0.022 | 0.114 +/- 0.120 | 0.143 +/- 0.247 | 0.200 +/- 0.183 | 0.333 +/- 0.369 |
| A | Classical (selected per seed) | U | 147 | 0.333 +/- 0.169 | 0.190 +/- 0.024 | 0.436 +/- 0.400 | 0.307 +/- 0.391 | 0.011 +/- 0.024 | 0.395 +/- 0.541 |
| A | TCN | T1 | 32 | 0.956 +/- 0.052 | 0.957 +/- 0.052 | 0.900 +/- 0.122 | 1.000 +/- 0.000 | 0.971 +/- 0.064 | 0.975 +/- 0.056 |
| A | TCN | T2 | 29 | 0.090 +/- 0.063 | 0.049 +/- 0.033 | 0.086 +/- 0.192 | 0.000 +/- 0.000 | 0.267 +/- 0.346 | 0.044 +/- 0.099 |
| A | TCN | U | 147 | 0.178 +/- 0.208 | 0.103 +/- 0.101 | 0.336 +/- 0.441 | 0.033 +/- 0.000 | 0.000 +/- 0.000 | 0.234 +/- 0.423 |
| B | Classical (selected per seed) | T1 | 32 | 0.981 +/- 0.028 | 0.980 +/- 0.029 | 0.980 +/- 0.045 | 1.000 +/- 0.000 | 0.943 +/- 0.078 | 1.000 +/- 0.000 |
| B | Classical (selected per seed) | T2 | 29 | 0.986 +/- 0.019 | 0.986 +/- 0.020 | 0.971 +/- 0.064 | 0.971 +/- 0.064 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| B | Classical (selected per seed) | U | 147 | 0.767 +/- 0.158 | 0.682 +/- 0.116 | 0.845 +/- 0.061 | 0.920 +/- 0.051 | 0.253 +/- 0.180 | 0.813 +/- 0.278 |
| B | TCN | T1 | 32 | 0.900 +/- 0.124 | 0.898 +/- 0.132 | 0.880 +/- 0.084 | 0.886 +/- 0.256 | 0.886 +/- 0.186 | 0.950 +/- 0.068 |
| B | TCN | T2 | 29 | 0.869 +/- 0.075 | 0.860 +/- 0.081 | 0.857 +/- 0.175 | 0.743 +/- 0.212 | 0.900 +/- 0.149 | 0.956 +/- 0.061 |
| B | TCN | U | 147 | 0.567 +/- 0.127 | 0.336 +/- 0.072 | 0.018 +/- 0.025 | 0.933 +/- 0.000 | 0.000 +/- 0.000 | 0.724 +/- 0.244 |

## Classical models selected per seed

| Training data | seed0 | seed1 | seed2 | seed3 | seed4 |
|---|---|---|---|---|---|
| A | random_forest | svm | svm | random_forest | xgboost |
| B | random_forest | svm | random_forest | random_forest | svm |

## Paired B-minus-A differences

Positive values favor B. Sign counts are positive/negative/zero across five seeds.

| Learner | Eval set | Accuracy differences by seed | Mean +/- SD | Signs | Macro-F1 differences by seed | Mean +/- SD | Signs |
|---|---|---|---:|---:|---|---:|---:|
| Selected classical | T1 | -0.031, +0.000, +0.062, +0.031, +0.031 | 0.019 +/- 0.036 | 3/1/1 | -0.034, +0.000, +0.063, +0.033, +0.031 | 0.019 +/- 0.037 | 3/1/1 |
| Selected classical | T2 | +0.862, +0.724, +0.724, +0.828, +0.759 | 0.779 +/- 0.063 | 5/0/0 | +0.868, +0.825, +0.849, +0.867, +0.780 | 0.838 +/- 0.037 | 5/0/0 |
| TCN | T1 | -0.031, +0.031, -0.188, -0.094, +0.000 | -0.056 +/- 0.087 | 1/3/1 | -0.031, +0.031, -0.207, -0.089, +0.000 | -0.059 +/- 0.094 | 1/3/1 |
| TCN | T2 | +0.621, +0.759, +0.724, +0.828, +0.966 | 0.779 +/- 0.128 | 5/0/0 | +0.703, +0.772, +0.765, +0.851, +0.964 | 0.811 +/- 0.101 | 5/0/0 |

## Angle and player effects

Angle effect is B minus A on T2. Player effect is U minus T2 within the same training condition; negative values indicate a drop on U.

| Effect | Learner | Contrast | Macro-F1 difference by seed | Mean +/- SD |
|---|---|---|---|---:|
| Angle | Selected classical | B - A on T2 | +0.868, +0.825, +0.849, +0.867, +0.780 | 0.838 +/- 0.037 |
| Player | Selected classical | A: U - T2 | +0.082, +0.042, +0.028, +0.084, -0.024 | 0.043 +/- 0.045 |
| Player | Selected classical | B: U - T2 | -0.193, -0.325, -0.489, -0.313, -0.196 | -0.303 +/- 0.121 |
| Angle | TCN | B - A on T2 | +0.703, +0.772, +0.765, +0.851, +0.964 | 0.811 +/- 0.101 |
| Player | TCN | A: U - T2 | -0.064, -0.030, +0.084, +0.179, +0.100 | 0.054 +/- 0.099 |
| Player | TCN | B: U - T2 | -0.575, -0.455, -0.453, -0.553, -0.587 | -0.525 +/- 0.066 |

## Limitations

- T1 has 32 clips and T2 has 29 clips per seed, so their metrics are highly sensitive to individual clips.
- U contains 147 clips from the unknown player but only from angle_2; the same U clips are evaluated by all five seed-trained models.
- The 16 known-player source folders are few, and the five seeds are block rotations of the same recordings, not independent samples. No significance claim is made.
- Exact angle_1 feature parity against the prior feature CSV remains unverified because that untracked baseline file was unavailable.

## Findings

- classical ML models were in every experiment superior to the TCN
- both ML/DL models were more prone to vary in prediction accuracy on T2 data set based on different seeds
- indication of a less stable model in different camera angles?
