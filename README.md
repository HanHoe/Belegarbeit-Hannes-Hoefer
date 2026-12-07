# Table Tennis Stroke Classification

Pose-based classification of table-tennis strokes from video. The project compares classical machine learning on engineered angle features with a Temporal Convolutional Network (TCN) on angle sequences, and studies how camera angle and player affect generalization.

Deutschsprachige Orientierung für die Begutachtung: [README_PRUEFER.md](README_PRUEFER.md).

## Task and data

- Four stroke classes: `vh_counter`, `bh_konter`, `vh_topspin`, `bh_topspin`.
- Two camera angles (`angle_1`, `angle_2`) for the known player, plus clips of an unknown player.
- Training conditions: **A** (trained on angle 1 only) and **B** (angle 1 + angle 2).
- Evaluation sets: **T1** (same angle, known player), **T2** (other angle, known player), **U** (unknown player).
- Clip counts per class: [data/README.md](data/README.md). Raw videos and poses are not tracked in git.

## Pipeline

```text
video clips -> preprocessing -> pose estimation (MediaPipe, 17 COCO keypoints)
  -> 9 angles (8 joint angles + torso tilt), smoothed
  -> classical models: 45 aggregated features   |   TCN: angle sequences
  -> nested blocked 5-fold cross-validation (conditions A and B)
  -> evaluation on T1, T2, U -> report
```

| Stage | Code |
| --- | --- |
| Clip cutting, preprocessing, annotation, pose extraction | `src/data_preparation/`, `src/pose_estimation/` |
| Angles and features | `src/feature_extraction/`, `tools/build_features.py` |
| Splits and evaluation sets | `tools/build_splits.py`, `tools/build_generalization_holdout.py`, `src/dataset/` |
| Classical models (Logistic Regression, Random Forest, SVM, XGBoost) | `tools/run_experiment.py`, `src/models/` |
| TCN | `tools/train_tcn.py`, `src/models/tcn.py`, `configs/tcn_config*.yaml` |
| Evaluation on T2 and U | `tools/evaluate_generalization_holdout.py`, `tools/evaluate_generalization_holdout_tcn.py` |
| Reporting | `tools/report_results.py`, `tools/sensitivity_fixed_models.py`, `tools/per_clip_predictions.py`, `tools/compare_mirror_results.py` |

Pose-feature extraction details: [docs/guides/data-preprocessing-dataflow.md](docs/guides/data-preprocessing-dataflow.md). Script overview: [tools/README.md](tools/README.md).

Optional features: `src/feature_extraction/velocity_calculator.py` and `trajectory_analyzer.py` add angular-velocity and wrist-trajectory features (140 features in total). They are disabled in the final pipeline (`PoseFeaturePipeline.extract_features_from_clip(..., include_velocity=False, include_trajectory=False)` by default), so all reported results use the 45 angle features. Both are covered by tests.

## Setup

Tested with Python 3.12.3.

```bash
python -m venv .venv_312
source .venv_312/Scripts/activate   # Windows (bash); Linux/macOS: .venv_312/bin/activate
pip install -r requirements.txt
```

Alternative pose backends (YOLOv8, MMPose) and SHAP are optional and were not used for the reported results: `pip install -r requirements-optional.txt`.

Do not upgrade the pinned packages if you want to reproduce numbers exactly; newer versions can change results.

## Tests

```bash
pytest
```

`pytest.ini` restricts collection to `tests/`.

## Results

| Folder | Content |
| --- | --- |
| `results/run_1080p60/` | Main nested-CV run (5 folds x conditions A and B), classical models and TCN, with `report/` |
| `results/mirror_1080p60/` | Mirror-augmentation experiment on the same folds |
| `results/tcn_variants/` | TCN ablations; `baseline_repro/` re-runs the main TCN with the current code |
| `results/final_run_wo_tuning/`, `results/final_run_wo_tuning_u106/` | Earlier 5-seed run and its re-score on the 106-clip U set |

Layout, commands, and how to load models: [results/README.md](results/README.md). TCN variants: [results/tcn_variants/README.md](results/tcn_variants/README.md).

## Repository layout

```text
src/        library code (tested)
tools/      command-line entry points of the pipeline
configs/    TCN and pose configuration
config.yaml project configuration read by tools/run_experiment.py
data/       annotations, metadata, features (raw videos and poses not tracked)
models/     pretrained pose models (see models/README.md)
results/    experiment outputs
tests/      pytest suite
notebooks/  read-only notebooks: data overview, pipeline walkthrough, results analysis
docs/       process notes, presentation figures
knowledge_layer/   research tooling used for the paper (not part of the ML pipeline)
.agents/skills/    own AI skills used for literature research and writing
```

## Use of AI tools

AI assistants were used for coding, tests, documentation, and the paper. Details: [docs/process/AI_USAGE.md](docs/process/AI_USAGE.md).
