# TCN variant experiments

This folder holds the TCN ablation runs for the 1080p60 dataset. Each subfolder is one variant, run on the same five outer folds and two camera families as the baseline. The baseline itself lives in `results/run_1080p60`.

## Shared setup

- Splits: `data/metadata/splits_1080p60/{A,B}_fold{0..4}.json`. The baseline used the same files.
- Evaluation sets: T1 is each fold's test partition. T2 and U come from `eval_sets/` in the same split folder.
- Training: `tools/train_tcn.py`, nested blocked CV. Each run does five inner fits to choose the epoch count, then one refit on the whole outer training set. Each run takes about six minutes.
- T2 and U are scored from the saved `refit_tcn.pt` by `tools/evaluate_generalization_holdout_tcn.py`. No retraining happens there.
- Layout per variant: `{A,B}/fold{k}/tcn/` holds `test_report.json` (T1) and `checkpoints/`. `eval/T2` and `eval/U` hold the other sets. `logs/` holds the stdout of each run.

## Variants

### baseline (`results/run_1080p60`)

- 9 joint-angle channels, no validity channel.
- Missing keypoints are forward-filled.
- Every clip is zero-padded at the end to `t_max` 64. Padded angles are 0.
- Global average pooling over all 64 positions, including padding.
- Plain `BatchNorm1d`.
- Native frame rate: 60 fps for known players, 30 fps for the unknown player.
- The original training code was never committed. It is re-implemented as `model.variant: baseline` (`configs/tcn_config_1080p60_baseline.yaml`); retraining reproduces all ten folds exactly (T1, T2, U). Check with `python tools/compare_main_tcn_repro.py`; the retrained runs are in `baseline_repro/`.

### v1_mask

- Adds a 10th input channel that marks valid frames (1) and padding (0).
- Masked mean pooling over valid frames only.
- Still uses plain `BatchNorm1d`, so batch statistics include padded frames.
- Conv outputs at padded positions are not zeroed, so padding can leak into valid frames.
- Native frame rate, forward-fill kept, `t_max` 64.
- Historical. The current code cannot reproduce it, because batch norm is now masked.

### v1b_maskedbn

- Same as v1, plus `MaskedBatchNorm1d`. Batch statistics use only valid positions.
- Padded positions are zeroed after every convolution inside each block.
- Test-covered: outputs do not change when values at padded frames change, in eval and training mode.
- This is the current code contract and the base for all later variants.

### v2b_30hz (complete)

- Built on v1b.
- Overrides: `--set sequence.target_fps=30 --set sequence.t_max=32`. The overrides are stored in each checkpoint's config, so evaluation reads the same settings.
- Known clips (60 fps) are reduced by block averaging, a box-filter anti-aliasing step. Unknown clips (30 fps) are unchanged.
- `t_max` 32 at 30 Hz covers the longest clip without truncation.
- Confound: at 30 Hz the loader uses the validity route. A frame with any missing keypoint is masked instead of forward-filled. Results from this variant therefore reflect the rate change and the change in missing-keypoint handling together.

### v2c_30hz_forwardfill (complete)

- Built on v1b, with `--set sequence.target_fps=30 --set sequence.t_max=32 --set sequence.forward_fill_missing=true`.
- Missing angles are forward-filled before block averaging, preserving the native-rate missing-keypoint handling while changing only the temporal rate.
- This setting is opt-in; v2b retains its validity-mask behavior.

| Family | Variant | T1 | T2 | U | Inner CV |
|---|---|---:|---:|---:|---:|
| A | v1b | 0.891 | 0.085 | 0.265 | 0.927 |
| A | v2b | 0.651 | 0.220 | 0.369 | 0.692 |
| A | v2c | 0.893 | 0.086 | 0.176 | 0.936 |
| B | v1b | 0.748 | 0.699 | 0.400 | 0.871 |
| B | v2b | 0.630 | 0.572 | 0.456 | 0.677 |
| B | v2c | 0.800 | 0.736 | 0.466 | 0.921 |

Values are mean macro-F1 over five folds. Family-balanced U is 0.333 for v1b, 0.413 for v2b, and 0.321 for v2c. V2c therefore does not support a frame-rate-only U improvement; V3 uses v1b to preserve the stronger pooled U baseline while testing augmentation.

### v3 augmentation (complete)

- All four train-only, seeded variants use v1b at native rate: angle noise 2.5 degrees, shift up to 2 frames, dropout probability 0.05 with segments up to 3 frames, and the combined setting.
- Output folders: `v3_v1b_{noise,shift,dropout,combined}`.

| Family | Variant | T1 | T2 | U | Inner CV |
|---|---|---:|---:|---:|---:|
| A | v1b | 0.891 | 0.085 | 0.265 | 0.927 |
| A | noise | 0.869 | 0.090 | 0.220 | 0.929 |
| A | shift | 0.862 | 0.090 | 0.280 | 0.929 |
| A | dropout | 0.810 | 0.068 | 0.200 | 0.924 |
| A | combined | 0.903 | 0.102 | 0.236 | 0.915 |
| B | v1b | 0.748 | 0.699 | 0.400 | 0.871 |
| B | noise | 0.818 | 0.811 | 0.474 | 0.871 |
| B | shift | 0.820 | 0.823 | 0.502 | 0.885 |
| B | dropout | 0.801 | 0.818 | 0.505 | 0.896 |
| B | combined | 0.807 | 0.859 | 0.440 | 0.885 |

Means over five folds. Family-balanced U is 0.347 for noise, 0.391 for shift, 0.353 for dropout, and 0.338 for combined. Shift is the strongest V3 variant on pooled U, but remains below v2b's 0.413; effects differ sharply by family, so treat this as exploratory.

## Planned, not run

- **v2a_gaps:** v1b plus `--set sequence.max_gap_ms=100` at the native rate. Interpolates gaps up to 100 ms and masks longer ones. Intended to separate the gap effect from the rate effect in v2b.

## How the variants differ

| Variant | Channels | Pooling | Batch norm | Frame rate | `t_max` | Missing keypoints |
|---|---|---|---|---|---|---|
| baseline | 9 | global average (incl. padding) | `BatchNorm1d` | native | 64 | forward-fill |
| v1_mask | 10 | masked mean | `BatchNorm1d` | native | 64 | forward-fill |
| v1b_maskedbn | 10 | masked mean | masked | native | 64 | forward-fill |
| v2b_30hz | 10 | masked mean | masked | 30 Hz | 32 | validity (masked) |
| v2c_30hz_forwardfill | 10 | masked mean | masked | 30 Hz | 32 | forward-fill |
| v2a_gaps (planned) | 10 | masked mean | masked | native | 64 | gaps up to 100 ms interpolated |
| v3_v1b_noise | 10 | masked mean | masked | native | 64 | forward-fill, noise |
| v3_v1b_shift | 10 | masked mean | masked | native | 64 | forward-fill, shift |
| v3_v1b_dropout | 10 | masked mean | masked | native | 64 | forward-fill, dropout |
| v3_v1b_combined | 10 | masked mean | masked | native | 64 | forward-fill, combined |

## Reading the results

- Compare each variant to its predecessor, not to the baseline alone. Only v1b and later use the current code.
- Fold-to-fold spread is large, and the folds are not independent. Read paired per-fold differences, and avoid significance claims.
- The T2 and U sets use different players and, for U, a different frame rate. Treat differences there with extra care.
