# Implementation Contract

## Target layout

All new implementation code, focused tests, and generated local configuration belong below:

`src/data_preparation/clip_improvement/`

Recommended modules:

- `audio_features.py`: audio extraction, RMS envelope, peak detection, and per-clip feature/peak records.
- `peak_dump.py`: discover labeled clips, build the tidy dump, and write CSV plus run metadata.
- `distribution_analysis.py`: summarize and plot label-separated offset/amplitude distributions.
- `quality_rule.py`: pure heuristic assessment returning `accepted`, `reason`, and diagnostic values.
- `integration.py`: small adapter used by the cutter; it must not duplicate peak detection logic.
- `__init__.py`: public exports only.
- `test_*.py`: unit tests may live here or in the repository `tests/` directory according to existing test conventions.

Do not modify the historical clips during analysis. Generated reports should go under a caller-selected results directory, with the default `results/clip_quality_audio_pilot/`.

## Existing code to reuse

The current cutter is `src/data_preparation/tischtennis_clips_v2.py`:

- `detect_hits(video_path)` extracts mono audio, computes librosa RMS with `hop_length=512`, uses median RMS times `PEAK_THRESHOLD_FACTOR`, and detects peaks with scipy `find_peaks` and `MIN_SECONDS_BETWEEN_HITS`.
- `CLIP_BEFORE_HIT` and `CLIP_AFTER_HIT` define the nominal proposal around a detected hit.
- `_adaptive_end()` preserves the existing next-hit midpoint boundary rule.

`src/data_preparation/visualize_audio_peaks.py` provides a cleaner reference split between `extract_audio()` and `detect_peaks()`. Prefer extracting shared logic into this package only when the resulting API can be adopted by both callers without changing existing defaults.

## Peak-dump schema

The primary artifact is a tidy CSV: one row per detected peak, not one wide row per clip. Required columns:

- `clip_id`: stable path-derived identifier; must be unique at clip level.
- `clip_path`: source clip path.
- `label`: exactly `good` or `bad` for the pilot.
- `source_group`: `trash` or `BH_topspin` for explicit provenance.
- `peak_index`: deterministic order within the clip.
- `peak_time_seconds`: peak time relative to the clip file.
- `offset_from_proposed_hit_seconds`: peak time relative to the proposed stroke timing; zero is the proposed hit.
- `rms_amplitude`: RMS value at the peak.
- `rms_threshold`: threshold used for detection.
- `peak_to_median_ratio`: RMS amplitude divided by the clip's median RMS, with an explicit zero-median handling policy.
- `inside_clip_window`: whether the peak is within the nominal analyzed window.

Recommended clip-level companion fields repeated on every row:

- `clip_duration_seconds`
- `sample_rate`
- `hop_length`
- `threshold_factor`
- `min_seconds_between_hits`
- `detector_version`

The output must also record clips with no detected peak in a separate clip-level CSV or metadata section; a peak-only CSV cannot represent this important bad-quality case by itself.

## Diagnostic analysis

The analysis command should accept explicit paths, rather than relying only on hard-coded folders:

```text
python -m src.data_preparation.clip_improvement.peak_dump \
  --bad-dir data/processed/clips/trash \
  --good-dir data/processed/clips/BH_topspin \
  --output-dir results/clip_quality_audio_pilot
```

Required outputs:

- `peak_dump.csv`: tidy per-peak data.
- `clip_summary.csv`: one row per input clip, including detected peak count, primary-peak offset/amplitude, secondary-peak count, edge energy indicators, and extraction status/error.
- `distribution_summary.json`: counts, quantiles, and label-separated summaries for each feature.
- Optional PNGs: offset and amplitude histograms with identical bins/scales for good and bad labels.
- `run_metadata.json`: detector parameters, input roots, file counts, skipped files, and a warning that the labels are source-video-confounded.

The proposed hit timing must be explicit. For historical clips, define and document how it is inferred from the clip-local audio. For clips generated directly by the cutter, pass the known absolute hit time/window into the feature extractor instead of trying to rediscover it.

## Heuristic contract

Expose a pure function with no filesystem or video dependency, for example:

```python
assess_quality(features, thresholds) -> QualityAssessment
```

`QualityAssessment` must contain:

- `accepted: bool`
- `reason: str`
- `score_or_margin: float | None`
- the evaluated feature values needed for auditability

The first rule should use only features supported by the distribution analysis. Candidate signals include primary peak offset, missing primary peak, number of secondary peaks, peak-to-median ratio, and energy loss at the clip start/end. Do not choose thresholds before inspecting the dump. If uncertainty is high, accept the clip and record `uncertain` rather than silently rejecting it.

## Cutter integration

Add a small opt-in hook at the point where `tischtennis_clips_v2.py` has calculated `start`, `end`, `hit_t`, and `next_hit_t`, before writing the video file. The hook must:

1. Be disabled by default.
2. Reuse the same detector/feature code as the diagnostic command.
3. Never move or delete a rejected source video.
4. Log clip index, proposed boundaries, decision, reason, and evaluated values.
5. Preserve existing behavior when disabled or when audio is unavailable, unless a strict mode is explicitly requested.
6. Make the output action explicit: skip writing, write to a review directory, or emit a decision-only report. The initial implementation should default to decision-only or skip only when the user opts in.

Configuration should be local to the package or an explicit `config.yaml` section and include detector parameters, context-window size, rule thresholds, and `enabled: false`.

## Validation requirements

Unit tests must cover:

- deterministic RMS peak extraction on synthetic signals;
- stable offset calculation around a known proposed hit;
- multiple peaks and no-peak clips;
- zero/near-zero median RMS handling;
- labels and required CSV schema;
- quality rule decisions at threshold boundaries;
- default-off integration preserving cutter behavior;
- fail-open behavior for unavailable audio unless strict mode is enabled.

The pilot validation must report:

- number of good and bad clips processed;
- number of clips with no peaks or extraction failures;
- per-label peak-count and offset/amplitude quantiles;
- confusion matrix for the chosen heuristic;
- precision, recall, and false-rejection rate on historical labels;
- the exact detector and threshold parameters.

Recommended commands:

```text
pytest tests/test_clip_improvement.py -v
python -m src.data_preparation.clip_improvement.peak_dump
pytest tests/
```

The full repository test command is a regression check, not a substitute for the focused tests. Existing repository notes document unrelated collection issues outside the focused test scope.

## Promotion gate

Do not enable automatic rejection based solely on this pilot. Promotion requires:

1. A clear distribution signal in the generated artifacts.
2. Focused tests passing.
3. Historical validation with an agreed precision/false-rejection threshold.
4. A manually reviewed sample of accepted and rejected clips.
5. New labels from at least one independent source video before making any cross-video claim.

If the heuristic fails this gate, keep the dump and analysis as an evidence tool and consider an ML model only after collecting independent-source labels. The first ML fallback should use audio-derived features and a simple baseline, not pose features.
