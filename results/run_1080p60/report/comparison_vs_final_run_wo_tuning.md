# Comparison: run_1080p60 vs final_run_wo_tuning

Difference = run_1080p60 minus final_run_wo_tuning. T1 and T2 rows use the legacy report in final_run_wo_tuning (report lines 7-22). U rows use the 106-clip re-score in final_run_wo_tuning_u106. Positive values mean run_1080p60 is higher. SDs are not subtracted.

| Training data | Learner | Eval set | Accuracy Δ | Macro-F1 Δ | Recall bh_konter Δ | Recall bh_topspin Δ | Recall vh_counter Δ | Recall vh_topspin Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | Classical | T1 | -0.026 | -0.026 | -0.022 | -0.065 | -0.020 | -0.002 |
| A | Classical | T2 | -0.086 | -0.066 | -0.070 | -0.143 | +0.040 | -0.133 |
| A | Classical | U | -0.047 | +0.021 | +0.200 | -0.087 | +0.010 | -0.200 |
| A | TCN | T1 | -0.111 | -0.123 | -0.062 | -0.025 | -0.107 | -0.230 |
| A | TCN | T2 | +0.102 | +0.031 | -0.086 | 0.000 | +0.533 | -0.044 |
| A | TCN | U | +0.219 | +0.181 | -0.236 | 0.000 | +0.400 | +0.594 |
| B | Classical | T1 | -0.037 | -0.037 | -0.040 | -0.050 | +0.001 | -0.059 |
| B | Classical | T2 | -0.005 | -0.005 | +0.029 | -0.009 | -0.020 | -0.015 |
| B | Classical | U | +0.108 | +0.152 | +0.055 | -0.113 | +0.484 | +0.125 |
| B | TCN | T1 | -0.042 | -0.042 | -0.172 | +0.047 | -0.004 | +0.014 |
| B | TCN | T2 | -0.102 | -0.121 | -0.330 | +0.062 | 0.000 | -0.130 |
| B | TCN | U | +0.170 | +0.197 | +0.518 | -0.013 | 0.000 | +0.200 |

## Caveats

- Not like-for-like. final_run_wo_tuning uses 70/15/15 seed splits with validation-based selection (about 32 T1 and 29 T2 test clips per seed). run_1080p60 uses blocked 5-fold nested CV (38-45 T1 and 40-45 T2 test clips per fold). Differences mix frame rate, protocol, split and test clips.
- The legacy U rows are re-scored on the same 106 U clips with the legacy seed models, without retraining. The original 147-clip U numbers came from an earlier U.json and are not used.
- Legacy TCN is unstable across seeds (A TCN U accuracy ranges from 0.019 to 0.340), so its U means have large SDs.
- U mixes player and frame-rate effects (U clips at 30 fps, known-player clips at 60 fps).

## Legacy vs legacy: final_run_wo_tuning_u106 (106 U) minus final_run_wo_tuning (147 U)

Only U can be compared, because the re-scored folder has no T1 or T2 reports. Mean over 5 seeds.

| Training data | Learner | Accuracy Δ | Macro-F1 Δ | Recall bh_konter Δ | Recall bh_topspin Δ | Recall vh_counter Δ | Recall vh_topspin Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Classical | -0.022 | +0.012 | 0.000 | 0.000 | 0.000 | +0.005 |
| A | TCN | -0.018 | +0.014 | 0.000 | 0.000 | 0.000 | +0.012 |
| B | Classical | -0.039 | -0.010 | 0.000 | 0.000 | 0.000 | -0.065 |
| B | TCN | -0.064 | +0.006 | 0.000 | 0.000 | 0.000 | -0.009 |

- The change is exactly 41 vh_topspin clips. For all 20 model-seed combinations, the confusion matrices are identical except the vh_topspin row, which loses 41 predictions. This is consistent with the 106-clip set being the 147-clip set minus 41 vh_topspin clips.
- The old 147-clip set has 76 vh_topspin clips; the current U.json has 35. The 41 removed clips cannot be identified from the current files.
- The re-score reproduces the legacy predictions on the remaining 106 clips, so the other recall deltas are exactly 0.000.

## findings
In the following paragraph are findings presented based on the comparison between runs using different resolution and frames per second:
Model A: usage of 640x480@30fps, for T1, T2 and U
Model B: usage of 1080p@60fps, for both T1 and T2, while U remained at 640x480@30fps (due to preprocessing issue)

- TCN architecture generally increased predicted accuracy for the unknown player (especially model B with +51% recall on BH topspin, and +20% on VH topspin) - Theory: Since the player in the U dataset steps back when engaging in the topspin strokes (a broadly seen pattern in warm-up), the overall pixels the player is shown in reduces slightly. Through higher resolution and fps movement patterns can be ovserved more accurately.

- Classical ML models often in general perform worse after using increased resolution: Why???
