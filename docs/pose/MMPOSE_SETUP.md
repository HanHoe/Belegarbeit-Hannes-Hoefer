# MMPose Integration: Quick Setup Guide

**Last Updated:** May 18, 2026  
**Status:** Ready to use  

## What's Installed

- ✅ MMPose repository cloned to `external/mmpose/`
- 📁 Full source code available (no pip install yet)
- 🔧 Ready for adapter implementation

## Quick Start

### 1. Verify Installation
```bash
cd external/mmpose
ls mmpose/  # Should show core library
``` 

### 2. Install Dependencies (Optional)
Only needed if you want to use MMPose immediately:

```bash
# Option A: Install in development mode (recommended for research)
cd external/mmpose
pip install -e .

# Option B: Install specific minimal requirements
pip install -r external/mmpose/requirements/runtime.txt
```

### 3. Choose Backend in Code

#### MediaPipe (Current Default)
```python
from src.pose_estimation.factory import create_pose_estimator

estimator = create_pose_estimator(backend='mediapipe')
result = estimator.estimate(frame)
```

#### MMPose (Once adapter is ready)
```python
estimator = create_pose_estimator(
    backend='mmpose',
    config='external/mmpose/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py'
)
result = estimator.estimate(frame)
```

## MMPose Model Options

### Lightweight (Fast, Mobile-friendly)
- `MobileNetV2` (~50ms per frame on CPU)
- 17 keypoints (COCO format)

### Balanced (Default)
- `HRNet-W32` (~100ms on CPU, 10ms on GPU)
- 17 keypoints (COCO format)

### High-Accuracy (Slower)
- `HRNet-W48` (~200ms on CPU, 20ms on GPU)
- 133 keypoints (OpenPose format)

## Troubleshooting

### Issue: `ImportError: No module named 'mmpose'`
**Solution:** Add to PYTHONPATH
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/external/mmpose"
```

### Issue: PyTorch/CUDA version mismatch
**Solution:** Install specific PyTorch version MMPose expects
```bash
pip install torch==2.0.0 torchvision==0.15.0
```

### Issue: Model download fails
**Solution:** Download manually and point to local checkpoint
```python
# Manual download from MMPose model zoo
# https://github.com/open-mmlab/mmpose/blob/main/docs/en/model_zoo/body_2d_keypoint.md

estimator = create_pose_estimator(
    backend='mmpose',
    checkpoint='/path/to/downloaded/model.pth'
)
```

## Next: Adapter Implementation

See `ARCHITECTURE_MMPOSE_INTEGRATION.md` Phase 1 for:
1. Creating `PoseEstimator` abstract interface
2. Refactoring MediaPipe into adapter
3. Implementing MMPose wrapper

## Key Files

- **Architecture:** `_bmad-output/planning-artifacts/ARCHITECTURE_MMPOSE_INTEGRATION.md`
- **Source code:** `external/mmpose/mmpose/` (core library)
- **Model configs:** `external/mmpose/configs/`
- **Tests:** `external/mmpose/tests/`

## References

- [MMPose Documentation](https://github.com/open-mmlab/mmpose)
- [Model Zoo](https://github.com/open-mmlab/mmpose/blob/main/docs/en/model_zoo/body_2d_keypoint.md)
- [Installation Guide](https://github.com/open-mmlab/mmpose/blob/main/docs/en/get_started.md)
