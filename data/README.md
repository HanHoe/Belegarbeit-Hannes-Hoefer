# Table Tennis Stroke Dataset

## General description
This dataset contains short table-tennis stroke video clips used for automatic stroke-type classification from pose and motion features. Each row in `data/metadata/annotations.csv` represents one clip with a stroke label, a perspective tag (`VH` or `BH`), and processing metadata. The project focuses on learning to separate different shot classes from short video sequences with realistic match-like motion and camera variation.

## Dataset scope
The actively used labels in this repository are:

- `vh_counter`: forehand counter / attacking return clips
- `bh_konter`: backhand counter / backhand counterattack clips
- `bh_topspin`: backhand topspin clips
- `vh_topspin`: forehand topspin clips

These labels are stored in the annotation metadata and are the classes used in the training pipeline.

Note on file names: `data/processed/features_140.csv` contains 45 angle features (plus `clip_id` and `angle`) despite its name; the name dates from the planned 140-feature set. The 1080p60 experiments use `features_1080p60.csv`, which has the same 45 features.

## Sample counts per stroke type
Counts below are derived from the current annotation file `data/metadata/annotations.csv` (524 unique clip IDs).

| Stroke type | `angle_1` | `angle_2` | `unknown` | Total |
| --- | ---: | ---: | ---: | ---: |
| `bh_konter` | 64 | 52 | 22 | 138 |
| `bh_topspin` | 42 | 51 | 30 | 123 |
| `vh_counter` | 50 | 50 | 19 | 119 |
| `vh_topspin` | 51 | 58 | 35 | 144 |
| **Total** | **207** | **211** | **106** | **524** |

`VH` and `BH` refer to the camera/view perspective of the clip, not the player hand used for the stroke. The same stroke category can therefore appear in both perspectives and should be treated as separate samples in the dataset.

## Folder and label structure
The raw and processed data are organized by clip category and perspective. A representative structure looks like this:

```text
data/
├─ metadata/
│  └─ annotations.csv
├─ processed/
│  └─ clips/
│     ├─ angle_1/            # original camera angle, known player
│     │  ├─ VH_counter/ (BH_side/, VH_side/)
│     │  ├─ BH_counter/ (BH_side/, VH_side/)
│     │  ├─ VH_topspin/ (BH_side/, VH_side/)
│     │  └─ BH_topspin/ (BH_side/, VH_side/)
│     ├─ angle_2/            # second camera angle, same known player
│     │  ├─ VH_counter/ (BH_side/, VH_side/)
│     │  ├─ BH_counter/ (BH_side/, VH_side/)
│     │  ├─ VH_topspin/ (BH_side/, VH_side/)
│     │  └─ BH_topspin/ (BH_side/, VH_side/)
│     ├─ unknown_player/     # test-only generalization holdout
│     └─ trash/
├─ poses/
├─ raw/
└─ README.md
```

## Metadata schema
The annotation table contains the following essential fields:

- `clip_id`: unique clip identifier
- `stroke_type`: one of the four active class labels
- `angle`: source view (`angle_1`, `angle_2`, or `unknown`)
- `player`: player label or placeholder value
- `video_path`: path to the original clip
- `status`: processing state in the pipeline

## Angle comparison

Model A trains on the known player's `angle_1` clips. Model B trains on the same `angle_1` clips plus `angle_2`. Angle 2 clip IDs use the `a2_` prefix; existing angle 1 and unknown-player IDs are unchanged. IDs are globally unique.

Unknown-player clips are angle_2 only and are held out from every training split. The split generator writes five paired A/B blocked rotations under `data/metadata/splits/`: 70/15/15 contiguous train/validation/test blocks are formed per angle, class, and side folder, with deterministic boundary gaps up to two clips to maintain numeric separation while keeping every partition nonempty. T1 is the shared angle_1 test set, T2 is angle_2 test, and U is the fixed unknown-player set. Validation alone selects classical models and TCN checkpoints; T1, T2, and U are evaluation-only.

For the reproducible commands and evaluation procedure, see [results/README.md](../results/README.md).

## Processing status
The dataset follows the standard status flow:

`raw` -> `extracted` -> `validated` -> `ready`

This status chain indicates whether a clip has been discovered, pose-extracted, quality-validated, and finally prepared for model training.

## Notes
- The repository uses the annotation CSV as the authoritative dataset source.
- The counts above reflect the current dataset state and may change when new clips are added.
- `vh_topspin` is part of the current active label set in the dataset, but it may still require additional verification depending on the experiment configuration.
