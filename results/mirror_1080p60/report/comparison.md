# Mirroring vs. no mirroring (macro-F1, mean ± SD over five folds)

References: classical = `results/run_1080p60`; TCN = `results/tcn_variants/v1b_maskedbn` (masked TCN, same code without mirroring).
Diff = mirror minus reference, paired per fold. Descriptive only; folds are not independent.

| Family | Config | Set | Reference | Mirror | Diff | Folds improved |
|---|---|---|---:|---:|---:|---:|
| A | classical_selected | T1 | 0.936 ± 0.028 | 0.957 ± 0.037 | +0.021 | 3/5 |
| A | classical_selected | T2 | 0.082 ± 0.101 | 0.111 ± 0.047 | +0.029 | 4/5 |
| A | classical_selected | U | 0.223 ± 0.046 | 0.367 ± 0.043 | +0.144 | 5/5 |
| A | classical_logistic_regression | T1 | 0.942 ± 0.036 | 0.923 ± 0.038 | -0.020 | 1/5 |
| A | classical_logistic_regression | T2 | 0.170 ± 0.056 | 0.154 ± 0.036 | -0.016 | 2/5 |
| A | classical_logistic_regression | U | 0.113 ± 0.010 | 0.315 ± 0.026 | +0.201 | 5/5 |
| A | classical_random_forest | T1 | 0.947 ± 0.018 | 0.957 ± 0.037 | +0.010 | 3/5 |
| A | classical_random_forest | T2 | 0.030 ± 0.026 | 0.111 ± 0.047 | +0.081 | 5/5 |
| A | classical_random_forest | U | 0.221 ± 0.048 | 0.367 ± 0.043 | +0.146 | 5/5 |
| A | classical_svm | T1 | 0.946 ± 0.032 | 0.953 ± 0.037 | +0.007 | 1/5 |
| A | classical_svm | T2 | 0.208 ± 0.044 | 0.115 ± 0.037 | -0.093 | 0/5 |
| A | classical_svm | U | 0.154 ± 0.021 | 0.483 ± 0.109 | +0.329 | 5/5 |
| A | classical_xgboost | T1 | 0.935 ± 0.075 | 0.904 ± 0.046 | -0.032 | 1/5 |
| A | classical_xgboost | T2 | 0.227 ± 0.071 | 0.121 ± 0.034 | -0.106 | 0/5 |
| A | classical_xgboost | U | 0.387 ± 0.099 | 0.404 ± 0.035 | +0.017 | 3/5 |
| A | tcn | T1 | 0.891 ± 0.090 | 0.732 ± 0.123 | -0.159 | 1/5 |
| A | tcn | T2 | 0.085 ± 0.042 | 0.127 ± 0.028 | +0.042 | 4/5 |
| A | tcn | U | 0.265 ± 0.060 | 0.459 ± 0.098 | +0.193 | 5/5 |
| B | classical_selected | T1 | 0.943 ± 0.044 | 0.929 ± 0.019 | -0.014 | 1/5 |
| B | classical_selected | T2 | 0.981 ± 0.026 | 0.990 ± 0.014 | +0.009 | 2/5 |
| B | classical_selected | U | 0.825 ± 0.074 | 0.782 ± 0.023 | -0.043 | 1/5 |
| B | classical_logistic_regression | T1 | 0.903 ± 0.048 | 0.831 ± 0.032 | -0.072 | 1/5 |
| B | classical_logistic_regression | T2 | 0.956 ± 0.031 | 0.819 ± 0.057 | -0.137 | 0/5 |
| B | classical_logistic_regression | U | 0.698 ± 0.096 | 0.261 ± 0.114 | -0.437 | 0/5 |
| B | classical_random_forest | T1 | 0.961 ± 0.019 | 0.938 ± 0.019 | -0.023 | 1/5 |
| B | classical_random_forest | T2 | 0.985 ± 0.022 | 0.985 ± 0.013 | -0.000 | 1/5 |
| B | classical_random_forest | U | 0.887 ± 0.015 | 0.803 ± 0.050 | -0.084 | 0/5 |
| B | classical_svm | T1 | 0.957 ± 0.017 | 0.948 ± 0.039 | -0.009 | 1/5 |
| B | classical_svm | T2 | 0.995 ± 0.011 | 0.990 ± 0.022 | -0.005 | 0/5 |
| B | classical_svm | U | 0.775 ± 0.090 | 0.803 ± 0.040 | +0.028 | 2/5 |
| B | classical_xgboost | T1 | 0.944 ± 0.051 | 0.910 ± 0.025 | -0.033 | 1/5 |
| B | classical_xgboost | T2 | 0.981 ± 0.026 | 0.965 ± 0.041 | -0.016 | 0/5 |
| B | classical_xgboost | U | 0.835 ± 0.020 | 0.714 ± 0.086 | -0.121 | 0/5 |
| B | tcn | T1 | 0.748 ± 0.131 | 0.663 ± 0.138 | -0.085 | 1/5 |
| B | tcn | T2 | 0.699 ± 0.177 | 0.637 ± 0.096 | -0.062 | 2/5 |
| B | tcn | U | 0.400 ± 0.165 | 0.439 ± 0.032 | +0.040 | 4/5 |

## Selected classical model per fold

| Family | Reference | Mirror |
|---|---|---|
| A | random_forest, random_forest, svm, random_forest, random_forest | random_forest, random_forest, random_forest, random_forest, random_forest |
| B | xgboost, random_forest, svm, svm, svm | svm, random_forest, random_forest, random_forest, random_forest |
