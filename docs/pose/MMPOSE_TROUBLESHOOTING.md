# MMPose Integration: Troubleshooting Guide

**Last Updated:** 2026-05-29  
**Relates To:** Stories 1-1 through 1-4

This guide is organised by symptom. Follow the steps in order until the problem is resolved.

---

## Symptom: Video file not loading

**Error message:**
```
[ERROR] Could not load video: Video file not found: <path>
```

**Steps:**
1. Verify the file exists: `dir data\processed\clips\BH_push\`
2. Check the path is correct relative to the project root (where you run the script):
   ```
   python src/pose_estimation/test_video.py --video data/processed/clips/BH_push/VH_BH_push_schlag_039.mp4
   ```
3. Verify the file is a valid MP4: try opening it in a media player.
4. If corrupted, re-copy the original clip from the raw data folder:
   `data/raw/` → re-run the clip extraction script.
5. Check that OpenCV can read the codec: `pip install opencv-contrib-python` may add extra codecs.

---

## Symptom: `ModuleNotFoundError: No module named 'mmcv'`

**Cause:** MMPose's C-extension dependency `mmcv` does not provide binary wheels for
Python 3.14. This affects the `mmpose` backend only.

**Solutions (choose one):**

**Option A – Downgrade Python (recommended for full MMPose support):**
```bash
# Create a new venv with Python 3.11 or 3.12
py -3.12 -m venv .venv312
.venv312\Scripts\pip install -e external/mmpose/
```

**Option B – Use the MediaPipe backend (works on Python 3.14):**
```bash
python src/pose_estimation/test_video.py --backend mediapipe
```
The MediaPipe backend provides 17 COCO keypoints and 10+ FPS on CPU with no mmcv dependency.

**Option C – Install mmcv from OpenMMLab (when a 3.14 wheel is released):**
```bash
pip install mmcv -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.x/index.html
```

---

## Symptom: `ImportError: No module named 'mmpose'` (or mmpose not found)

**Steps:**
1. Ensure `external/mmpose/` was cloned: `ls external/mmpose/mmpose/`
2. Install in editable mode: `pip install -e external/mmpose/`
3. Verify: `pip show mmpose`
4. Add to PYTHONPATH as a fallback:
   ```bash
   set PYTHONPATH=%PYTHONPATH%;C:\develop\Belegarbeit\external\mmpose
   ```

---

## Symptom: Slow performance (< 5 FPS)

**Diagnosis steps:**
1. Check which device is being used:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```
2. Try the MediaPipe backend (faster on CPU):
   ```bash
   python src/pose_estimation/test_video.py --backend mediapipe
   ```
3. Reduce input resolution – downscale before inference:
   ```python
   small = cv2.resize(frame, (960, 540))
   result = estimator.estimate(small)
   # Scale keypoint coordinates back: kp[:, 0] *= 2; kp[:, 1] *= 2
   ```
4. For MMPose on GPU:
   ```bash
   python src/pose_estimation/test_video.py --backend mmpose --device cuda:0
   ```
   Expected speedup: 5–8 FPS (CPU) → 15–30 FPS (RTX-class GPU).
5. Process every 2nd frame and interpolate keypoints for 2× effective display FPS.

**Expected FPS by configuration:**

| Backend | Device | Approx. FPS |
|---|---|---|
| MediaPipe Lite | CPU (XNNPACK) | 10–15 |
| MMPose HRNet-W48 | CPU | 5–8 |
| MMPose HRNet-W48 | RTX 2080 GPU | 20–35 |
| MMPose HRNet-W32 | CPU | 8–12 |
| MMPose MobileNetV2 | CPU | 15–25 |

---

## Symptom: Keypoints look wrong (joints connected incorrectly)

**Steps:**
1. Verify the input frame is in BGR format (OpenCV default). MediaPipe internally converts
   BGR→RGB; if you pre-convert, double-conversion produces wrong colours.
2. Check the confidence threshold – low-confidence keypoints may appear at (0, 0):
   ```python
   visualizer = PoseVisualizer()
   # Increase threshold to filter unreliable points:
   frame = visualizer.render_keypoints(frame, keypoints, threshold=0.5)
   ```
3. Check that `keypoints` has shape `(17, 3)` (COCO format):
   ```python
   print(keypoints.shape)  # should be (17, 3)
   ```
4. Verify skeleton pairs in `PoseVisualizer.COCO_SKELETON_PAIRS` match your keypoint
   numbering. MediaPipe BlazePose-33 indices are remapped to COCO-17 in `mediapipe_impl.py`.

---

## Symptom: Visual artifacts (overlapping text, clipping, distorted colours)

**Steps:**
1. **Text clipping at frame edges** – add a border or reduce font size in `_draw_overlay_text`.
2. **Colour distortion** – ensure the frame is `uint8` and not float32 before passing to
   OpenCV drawing functions: `frame = frame.astype(np.uint8)`.
3. **Skeleton connects wrong joints** – check `COCO_SKELETON_PAIRS` indices; pairs `(15,59)`
   and `(16,60)` are MediaPipe Holistic foot landmarks that are absent in 17-KP models and
   will be silently skipped (index out of range → no line drawn).
4. **All keypoints same colour** – confidence values may all be near 1.0 (or 0.0).
   Print `keypoints[:, 2]` to inspect. Adjust the confidence colour gradient thresholds in
   `render_confidence()`.

---

## Symptom: Model download fails (MMPose)

**Steps:**
1. Check disk space: `dir C:\` (need at least 500 MB for HRNet-W48 checkpoint).
2. Check internet access: `ping storage.googleapis.com` or `ping download.openmmlab.com`.
3. Clear the MMPose model cache and retry:
   ```bash
   rmdir /s /q %USERPROFILE%\.cache\torch\hub
   ```
4. Download the checkpoint manually from the OpenMMLab model zoo and provide the path:
   ```bash
   python src/pose_estimation/test_video.py \
     --backend mmpose \
     --model hrnet \
     --checkpoint checkpoints/hrnet_w48_coco_256x192.pth
   ```

---

## Symptom: MediaPipe model file not found

**Error message:**
```
FileNotFoundError: MediaPipe model not found: models/pose_landmarker_lite.task
```

**Steps:**
1. Download the model (one-time, ~3 MB):
   ```python
   import urllib.request
   urllib.request.urlretrieve(
       "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
       "models/pose_landmarker_lite.task"
   )
   ```
2. Alternatively, use the heavier model for better accuracy (~25 MB):
   ```python
   import urllib.request
   urllib.request.urlretrieve(
       "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
       "models/pose_landmarker_heavy.task"
   )
   # Then pass: create_pose_estimator(backend='mediapipe',
   #             model_path='models/pose_landmarker_heavy.task')
   ```

---

## Symptom: `AttributeError: module 'mediapipe' has no attribute 'solutions'`

**Cause:** MediaPipe 0.10.x removed the legacy `solutions` API. Use the Tasks API instead.

**Fix:** The `mediapipe_impl.py` already uses the Tasks API (`mp.tasks.vision.PoseLandmarker`).
If you have custom code using `mp.solutions.pose`, migrate as follows:

```python
# Old (legacy, removed in 0.10.x):
# mp.solutions.pose.Pose()

# New (Tasks API):
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python import BaseOptions
```

---

## Symptom: All regression tests fail after adding new backend

**Steps:**
1. Run tests in isolation to identify the failing test:
   ```bash
   pytest tests/test_pose_estimator.py -v
   ```
2. Check that `create_pose_estimator(backend='invalid')` still raises `ValueError` –
   the factory error message changed; update the test assertion if needed.
3. Check that `run_pipeline()` signature is backward-compatible (all new parameters have
   defaults).
4. If `test_invalid_backend_raises_value_error` fails, update the test to check for the
   new error message: `"Supported backends: 'mmpose', 'mediapipe'"`.

---

## Symptom: `landmark_projection_calculator.cc:81` warning in logs

```
W0000 landmark_projection_calculator.cc:81] Using NORM_RECT without IMAGE_DIMENSIONS is 
only supported for the square ROI.
```

**Cause:** This is a MediaPipe internal informational warning about non-square image input
(1920×1080 is not square). It does **not** affect output accuracy or correctness.

**Suppression (optional):**
```python
import os
os.environ["GLOG_minloglevel"] = "2"  # suppress INFO/WARNING logs from MediaPipe C++ layer
import mediapipe  # import after setting env var
```

---

## Quick Diagnostic Checklist

Run this in sequence to identify any environment issue:

```bash
# 1. Python version
python --version                   # Should be 3.8+

# 2. MediaPipe
python -c "import mediapipe; print(mediapipe.__version__)"

# 3. MediaPipe model
dir models\pose_landmarker_lite.task

# 4. Video file
dir data\processed\clips\BH_push\VH_BH_push_schlag_039.mp4

# 5. Regression suite
python -m pytest tests/ -v --tb=short

# 7. Headless benchmark run
python src/pose_estimation/test_video.py --backend mediapipe --no-display
```

All steps should complete without errors. If any fail, consult the relevant symptom section above.
