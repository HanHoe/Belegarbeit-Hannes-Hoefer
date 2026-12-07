---
id: SPEC-clip-improvement
companions:
  - implementation-contract.md
sources:
  - src/data_preparation/tischtennis_clips_v2.py
  - src/data_preparation/visualize_audio_peaks.py
  - docs/evidence/epic-5-source-group-stress-test.md
---

# Audio-Based Stroke Clip Improvement

## Why

The current cutter proposes stroke clips from audio RMS peaks, but some proposed clips are only partially captured or otherwise invalid. A manually curated binary dataset already exists: clips in `data/processed/clips/trash/` are bad and clips in `data/processed/clips/BH_topspin/` are good. A reusable diagnostic and conservative quality check can make the cutting workflow measurable and eventually reduce manual cleanup.

## Capabilities

- **CAP-1**
  - **intent:** An operator can generate one labeled, per-peak audio dataset from the historical good and bad clip folders.
  - **success:** The tool writes a readable CSV with one row per detected RMS peak, stable clip identity, good/bad label, peak timing relative to the proposed stroke, and peak amplitude/features; counts and skipped inputs are reported.

- **CAP-2**
  - **intent:** An operator can compare the distributions of audio peaks around proposed stroke timing for good and bad clips.
  - **success:** A repeatable analysis produces per-label distribution summaries and visualizations or tabular equivalents for peak offset, amplitude, peak count, and edge/truncation indicators without requiring model training.

- **CAP-3**
  - **intent:** The clip cutter can optionally assess a proposed clip with a conservative audio-quality rule before writing it.
  - **success:** With the feature disabled, existing cutter behavior is unchanged; with it enabled, each rejected proposal records a deterministic reason and accepted clips retain the existing naming and boundary behavior.

- **CAP-4**
  - **intent:** The workflow can evaluate whether the historical rule would reject manually labeled bad clips while preserving manually labeled good clips.
  - **success:** Validation reports confusion counts and precision/recall for the binary historical labels and makes the source-video limitation explicit.

## Constraints

- Use only `data/processed/clips/trash/` as `bad` and `data/processed/clips/BH_topspin/**` as `good` for the initial diagnostic; these sets share a source video.
- Do not use the other stroke folders as positive examples in the initial analysis because their different source videos create a video-identity confound.
- Reuse the existing librosa RMS and scipy peak-detection conventions from `tischtennis_clips_v2.py` / `visualize_audio_peaks.py`.
- Store implementation code and tests under `src/data_preparation/clip_improvement/` and keep the existing cutter integration opt-in, defaulting to disabled.
- Favor precision over recall for automatic rejection until more manually labeled examples from independent source videos exist.
- Preserve the existing clip boundary algorithm and output naming unless a later, explicitly validated change requires otherwise.

## Non-goals

- No claim of cross-video, session, player, or camera generalization from this dataset.
- No pose-based classifier or full 45-feature ML model in the first implementation.
- No automatic deletion or movement of source clips into `trash/`.
- No automatic production activation before historical validation demonstrates acceptable false-rejection behavior.

## Success signal

A reproducible command creates a trustworthy good/bad peak dump, shows whether peak timing or amplitude distributions contain a useful same-source signal, and—only when explicitly enabled—lets the cutter reject high-confidence partial proposals while preserving existing behavior by default.

## Assumptions

- Binary labels are the only reliable historical ground truth: `trash` means bad and `BH_topspin` means good.
- The proposed stroke timing is represented by the detected hit peak that would drive `CLIP_BEFORE_HIT` and `CLIP_AFTER_HIT`.
- ffmpeg and the project audio dependencies are available when analyzing video files.

## Open Questions

- Which distribution-derived rule and thresholds are sufficiently precise for automatic rejection?
- Should the peak dump include only peaks inside each clip or a configurable context window outside the clip as well?
- Which additional independent source videos will supply future good/bad labels for generalization testing?
