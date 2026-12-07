# Results

## Model families

| Folder | Family | Training data (known player) |
| --- | --- | --- |
| `A/` | Model A | angle_1 only |
| `B/` | Model B | angle_1 + angle_2 |

Model family A and B both contain the same base models (Logistic Regression, Random forest, XG Boost, SVM, TCN). Model family A was trained on the data from the known player from camera angle 1. Model family B was trained on the data from the known player from camera angle 1 as well as camera angle 2.

Each family has 5 seeds (`seed0`..`seed4`). A seed is a different block rotation of the 70/15/15 split, not an independent sample. Split files: `data/metadata/splits/{A,B}_seed{n}.json`.

## Layout per run: `final_run_wo_tuning/{A,B}/seed{n}/`

```text
classical/                                   Random Forest, Logistic Regression, SVM, XGBoost
  <model>_tuned_pipeline.joblib              trained sklearn pipeline (load this to predict)
  <model>_tuned_artifact.json                hyperparameters, CV scores, split ids
  production_candidate.json                  model selected on validation (Random Forest in all 10 runs)
  test_evaluation.json                       one-time T1 test metrics of the selected model
  run_metadata.json                          git commit, seed, split file hash, id counts
  eval/T2/<model>_report.json                metrics on angle_2 test clips
  eval/U/<model>_report.json                 metrics on unknown player
tcn/
  checkpoints/best_tcn.pt                    TCN weights (best validation epoch)
  test_report.json                           T1 test metrics
  eval/T2/tcn_report.json, eval/U/tcn_report.json
```

Eval sets: T1 = angle_1 test, T2 = angle_2 test, U = unknown player (never in any split).

## `final_run_wo_tuning/report/`

- `report.md`: means/std over seeds, paired B-minus-A differences, angle vs. player effect.
- `metrics.csv`, `paired_differences.csv`: per-seed numbers.

## Reproducing the main run

Run from the repo root with `.venv_312` active. Split and eval-set files already exist under `data/metadata/splits/`. Steps 1-3 only need re-running to regenerate them. Flags not shown use the defaults of each script (`--help`).

```bash
# 1. Features (45 angle columns) -> data/processed/features_140.csv
python tools/build_features.py

# 2. Unknown-player holdout ledger -> data/metadata/generalization_holdout.json
python tools/build_generalization_holdout.py

# 3. Splits and eval sets -> data/metadata/splits/{A,B}_seed{n}.json, eval_sets/{T1_seed{n},T2_seed{n},U}.json
#    (the 5-seed block-rotation files; build_splits.py itself writes the blocked 5-fold variant)

# 4. Per family F in {A,B} and seed n in 0..4
python tools/run_experiment.py --splits data/metadata/splits/F_seedn.json --seed n \
    --eval-set data/metadata/splits/eval_sets/T1_seedn.json \
    --output results/final_run_wo_tuning/F/seedn/classical
python tools/train_tcn.py --splits data/metadata/splits/F_seedn.json --seed n \
    --eval-set data/metadata/splits/eval_sets/T1_seedn.json \
    --output results/final_run_wo_tuning/F/seedn/tcn

# 5. Eval on T2 and U (X = T2_seedn or U)
python tools/evaluate_generalization_holdout.py \
    --experiment-dir results/final_run_wo_tuning/F/seedn/classical \
    --eval-set data/metadata/splits/eval_sets/X.json --splits data/metadata/splits/F_seedn.json \
    --output results/final_run_wo_tuning/F/seedn/classical/eval/{T2,U}
python tools/evaluate_generalization_holdout_tcn.py \
    --checkpoint results/final_run_wo_tuning/F/seedn/tcn/checkpoints/best_tcn.pt \
    --eval-set data/metadata/splits/eval_sets/X.json --splits data/metadata/splits/F_seedn.json \
    --output results/final_run_wo_tuning/F/seedn/tcn/eval/{T2,U}

# 6. Aggregate -> results/final_run_wo_tuning/report/
python tools/report_results.py --results-root results/final_run_wo_tuning \
    --output-dir results/final_run_wo_tuning/report
```

The exact command lines of the original run were not logged, and steps 1-3 and 6 were not re-run. The flags above are inferred from the script help and the folder layout. The git commit and split hash of each run are in its `run_metadata.json`. The 1080p60 runs list their commands in `results/mirror_1080p60/README.md`.

## Loading models manually

Run from the repo root.

Classical (input: the 45 angle feature columns, order from `PoseFeaturePipeline().feature_names`):

```python
import joblib, pandas as pd
from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline

pipe = joblib.load("results/final_run_wo_tuning/B/seed0/classical/random_forest_tuned_pipeline.joblib")
cols = list(PoseFeaturePipeline().feature_names)
X = pd.read_csv("data/processed/features_140.csv")[cols]
print(pipe.predict(X))
```

TCN: the checkpoint holds `model_state_dict`, `labels` and `config`. See `tools/evaluate_generalization_holdout_tcn.py`
for how to build `StrokeClassifierTCN` and load it. To re-evaluate:

```bash
python tools/evaluate_generalization_holdout_tcn.py --help
```

## Other folders

- `final_run_wo_tuning_u106/`: reports only. Re-score of the same models on the 106-clip unknown-player set (the main run uses 147 clips). Used for the `run_1080p60` comparison; no models.
- `run_1080p60/`, `mirror_1080p60/`: nested blocked 5-fold CV runs on the 1080p60 data (U has 106 clips), so their numbers are not directly comparable to the 5-seed run. Layout: `{A,B}/fold{k}/{classical,tcn}/` with `eval/{T1,T2,U}` reports, and `report/` for the aggregates. There are no seeds here; folds replace them.
- `tcn_variants/`: TCN ablations on the same folds; see its README. `baseline_repro/` re-runs the main TCN with the current code (`configs/tcn_config_1080p60_baseline.yaml`) and is compared to `run_1080p60` with `tools/compare_main_tcn_repro.py`.
