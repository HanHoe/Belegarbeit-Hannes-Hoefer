# Tools

Command-line entry points of the pipeline. The reusable implementation lives in `src/`. Run from the repository root with the project virtual environment active; every script has `--help`.

| File | Purpose | Main output |
| --- | --- | --- |
| `build_features.py` | Builds the angle-feature CSV from pose arrays and annotations. | Feature CSV under `data/processed/` |
| `build_splits.py` | Builds leakage-checked blocked 5-fold splits and eval sets. | Split and eval-set JSON files |
| `build_generalization_holdout.py` | Builds the test-only ledger for the unknown-player clips. | Holdout JSON under `data/metadata/` |
| `run_experiment.py` | Tunes and evaluates Random Forest, Logistic Regression, RBF-SVM, and XGBoost. | Model pipelines, metrics, artifacts |
| `train_tcn.py` | Trains and evaluates the TCN on pose-angle sequences (settings: `configs/tcn_config*.yaml`). | Checkpoints and reports |
| `evaluate_generalization_holdout.py` | Scores trained classical models on T2/U without retraining. | Report JSON per model |
| `evaluate_generalization_holdout_tcn.py` | Scores a saved TCN checkpoint on T2/U without retraining. | Report JSON |
| `report_results.py` | Aggregates metrics across folds and computes paired differences. | `report/` folder with `report.md`, CSVs |
| `sensitivity_fixed_models.py` | Compares each fixed classical learner with per-fold selection and the TCN. | `sensitivity_fixed_models.csv` |
| `per_clip_predictions.py` | Inference-only per-clip predictions of the saved `run_1080p60` models, joined with pose-quality indicators. | `per_clip_predictions.csv` |
| `compare_mirror_results.py` | Paired comparison of mirror-augmented runs against their reference. | `comparison.md`, `comparison.csv` |
| `compare_main_tcn_repro.py` | Compares retrained baseline TCN runs with the original main TCN run in `results/run_1080p60`. | Comparison of per-fold metrics |

The order of the main run is in [results/README.md](../results/README.md#reproducing-the-main-run); the 1080p60 commands are in [results/mirror_1080p60/README.md](../results/mirror_1080p60/README.md).
