# Slide Extractor: Elegant Detection + Quality Enhancement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add ML-based webcam detection, dynamic bottom-bar detection, and slide quality enhancement to `extract_slides.py`, A/B test against the current frequency/fixed-crop baseline on the two target videos, and lock the superior combination as the default.

**Architecture:** Refactor `extract_slides.py` into a thin orchestrator that delegates masking/enhancement to focused modules under `detectors/` and `enhancement/`. Each detector implements a small callable interface; the main script selects strategies via CLI flags and can run an A/B matrix across them.

**Tech Stack:** Python 3.12+, OpenCV (DNN YuNet/res10), optional MediaPipe, Pillow, NumPy, pytesseract, yt-dlp, ffmpeg.

---

## File Structure

Create/modify the following files:

- `src/youtube_slide_extractor/__init__.py` — package marker (new package root).
- `src/youtube_slide_extractor/detectors/__init__.py` — exports detector callables.
- `src/youtube_slide_extractor/detectors/webcam_frequency.py` — extracted current frequency-diff logic.
- `src/youtube_slide_extractor/detectors/webcam_dnn_face.py` — OpenCV DNN YuNet face detector.
- `src/youtube_slide_extractor/detectors/webcam_mediapipe.py` — MediaPipe face detector.
- `src/youtube_slide_extractor/detectors/webcam_ensemble.py` — combines detectors with fallback.
- `src/youtube_slide_extractor/detectors/bottom_fixed.py` — extracted fixed-percent crop.
- `src/youtube_slide_extractor/detectors/bottom_temporal.py` — dynamic temporal-consistency bottom bar detector.
- `src/youtube_slide_extractor/enhancement/__init__.py` — exports enhancement pipeline.
- `src/youtube_slide_extractor/enhancement/quality.py` — CLAHE + unsharp mask.
- `src/youtube_slide_extractor/ab_test.py` — A/B harness, scoring, report generation.
- `src/youtube_slide_extractor/extract_slides.py` — refactored main script.
- `tests/test_detectors.py` — unit tests for detectors and enhancement.
- `pyproject.toml` — add `mediapipe` dependency.

The existing top-level `extract_slides.py` will be replaced by a shim that imports from `src/youtube_slide_extractor/extract_slides.py` so current usage still works.

---

## Task 1: Create Package Skeleton

**Files:**
- Create: `src/youtube_slide_extractor/__init__.py`
- Create: `src/youtube_slide_extractor/detectors/__init__.py`
- Create: `src/youtube_slide_extractor/enhancement/__init__.py`

- [ ] **Step 1.1: Create package marker files**

```bash
mkdir -p src/youtube_slide_extractor/detectors src/youtube_slide_extractor/enhancement
```

```python
# src/youtube_slide_extractor/__init__.py
"""YouTube Slide Extractor package."""
__version__ = "0.2.0"
```

```python
# src/youtube_slide_extractor/detectors/__init__.py
from .webcam_frequency import find_webcam_mask as frequency_webcam
from .webcam_dnn_face import find_webcam_mask as dnn_face_webcam
from .webcam_mediapipe import find_webcam_mask as mediapipe_webcam
from .webcam_ensemble import find_webcam_mask as ensemble_webcam
from .bottom_fixed import get_bottom_bar_mask as fixed_bottom
from .bottom_temporal import get_bottom_bar_mask as temporal_bottom
```

```python
# src/youtube_slide_extractor/enhancement/__init__.py
from .quality import enhance_slide
```

- [ ] **Step 1.2: Verify package imports**

Run:
```bash
uv run python -c "from src.youtube_slide_extractor import detectors, enhancement; print('ok')"
```

Expected: `ok`

- [ ] **Step 1.3: Commit**

```bash
git add src/
git commit -m "chore: create package skeleton for detectors and enhancement"
```

---

## Task 2: Extract Frequency Webcam Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/webcam_frequency.py`
- Modify: `extract_slides.py` to import it

- [ ] **Step 2.1: Move current `find_webcam_mask` into its own module**

```python
# src/youtube_slide_extractor/detectors/webcam_frequency.py
import os
import glob
import math
import cv2
import numpy as np


def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Frequency-based webcam detection (current baseline)."""
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    step = max(1, len(frame_files) // 100)
    sampled_files = frame_files[::step]
    if len(sampled_files) < 2:
        return None

    first_frame = cv2.imread(sampled_files[0], cv2.IMREAD_GRAYSCALE)
    if first_frame is None:
        return None

    change_counts = np.zeros_like(first_frame, dtype=np.int32)
    prev_frame = first_frame

    for f in sampled_files[1:]:
        curr_frame = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if curr_frame is None:
            continue
        diff = cv2.absdiff(curr_frame, prev_frame)
        _, bin_diff = cv2.threshold(diff, 20, 1, cv2.THRESH_BINARY)
        change_counts += bin_diff
        prev_frame = curr_frame

    threshold_count = int(len(sampled_files) * 0.3)
    thresh = (change_counts > threshold_count).astype(np.uint8) * 255

    kernel = np.ones((15, 15), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    h, w = first_frame.shape
    max_area = w * h * 0.25
    min_area = w * h * 0.001

    for cnt in contours[:20]:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            margin_x = w * 0.35
            margin_y = h * 0.35

            is_left = x < margin_x
            is_right = (x + bw) > (w - margin_x)
            is_top = y < margin_y
            is_bottom = (y + bh) > (h - margin_y)

            if is_left or is_right or is_top or is_bottom:
                mask = np.zeros_like(first_frame)
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                circle_area = math.pi * (radius ** 2)

                if circle_area > 0 and (hull_area / circle_area) > 0.75:
                    cv2.circle(mask, (int(cx), int(cy)), int(radius * 1.15), 255, -1)
                    print(f"Frequency: circular webcam at {cx:.0f},{cy:.0f} r={radius*1.15:.0f}")
                else:
                    pad_x, pad_y = int(bw * 0.1), int(bh * 0.1)
                    cv2.rectangle(
                        mask,
                        (max(0, x - pad_x), max(0, y - pad_y)),
                        (min(w, x + bw + pad_x), min(h, y + bh + pad_y)),
                        255,
                        -1,
                    )
                    print(f"Frequency: rectangular webcam at {x},{y} {bw}x{bh}")
                return mask

    print("Frequency: no corner webcam detected.")
    return None
```

- [ ] **Step 2.2: Update top-level `extract_slides.py` to import the new module**

Replace the inline `find_webcam_mask` function with:

```python
from src.youtube_slide_extractor.detectors.webcam_frequency import find_webcam_mask
```

- [ ] **Step 2.3: Run a quick smoke test**

```bash
uv run python -c "from src.youtube_slide_extractor.detectors.webcam_frequency import find_webcam_mask; print('ok')"
```

Expected: `ok`

- [ ] **Step 2.4: Commit**

```bash
git add src/youtube_slide_extractor/detectors/webcam_frequency.py extract_slides.py
git commit -m "refactor: extract frequency webcam detector"
```

---

## Task 3: Implement OpenCV DNN Face Webcam Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/webcam_dnn_face.py`

- [ ] **Step 3.1: Add YuNet model download helper and detector**

```python
# src/youtube_slide_extractor/detectors/webcam_dnn_face.py
import os
import glob
import urllib.request
import cv2
import numpy as np

_MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_MODEL_NAME = "face_detection_yunet_2023mar.onnx"


def _model_path():
    cache_dir = os.path.expanduser("~/.cache/youtube-slide-extractor")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, _MODEL_NAME)
    if not os.path.exists(path):
        print(f"Downloading YuNet model to {path}...")
        urllib.request.urlretrieve(_MODEL_URL, path)
    return path


def find_webcam_mask(frames_dir: str, conf_threshold: float = 0.6) -> np.ndarray | None:
    """Detect persistent speaker/webcam region using OpenCV DNN YuNet face detector."""
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    step = max(1, len(frame_files) // 60)
    sampled_files = frame_files[::step][:60]
    if not sampled_files:
        return None

    first_frame = cv2.imread(sampled_files[0])
    if first_frame is None:
        return None
    h, w = first_frame.shape[:2]

    model = _model_path()
    detector = cv2.FaceDetectorYN.create(model, "", (w, h), conf_threshold)

    boxes = []
    for f in sampled_files:
        img = cv2.imread(f)
        if img is None:
            continue
        detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = detector.detect(img)
        if faces is not None:
            for face in faces:
                x, y, bw, bh = face[:4].astype(int)
                conf = face[14]
                if conf >= conf_threshold and bw > 10 and bh > 10:
                    boxes.append((x, y, bw, bh, conf))

    if len(boxes) < 3:
        print("DNN face: too few face detections.")
        return None

    boxes = np.array(boxes)
    # Aggregate: median center and 90th-percentile width/height over detections
    cx = boxes[:, 0] + boxes[:, 2] / 2
    cy = boxes[:, 1] + boxes[:, 3] / 2
    med_cx, med_cy = int(np.median(cx)), int(np.median(cy))
    bw = int(np.percentile(boxes[:, 2], 90))
    bh = int(np.percentile(boxes[:, 3], 90))

    # Require location near a corner or edge (webcams are rarely centered)
    margin_x = w * 0.40
    margin_y = h * 0.40
    x0, y0 = med_cx - bw // 2, med_cy - bh // 2
    x1, y1 = x0 + bw, y0 + bh
    near_left = x0 < margin_x
    near_right = x1 > w - margin_x
    near_top = y0 < margin_y
    near_bottom = y1 > h - margin_y
    if not (near_left or near_right or near_top or near_bottom):
        print("DNN face: detected face not near edges, ignoring.")
        return None

    pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    print(f"DNN face: webcam mask at {x0},{y0} {x1-x0}x{y1-y0}")
    return mask
```

- [ ] **Step 3.2: Smoke test**

```bash
uv run python -c "from src.youtube_slide_extractor.detectors.webcam_dnn_face import find_webcam_mask; print('ok')"
```

Expected: `ok`

- [ ] **Step 3.3: Commit**

```bash
git add src/youtube_slide_extractor/detectors/webcam_dnn_face.py
git commit -m "feat: add OpenCV DNN YuNet webcam detector"
```

---

## Task 4: Implement MediaPipe Face Webcam Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/webcam_mediapipe.py`
- Modify: `pyproject.toml`

- [ ] **Step 4.1: Add dependency**

In `pyproject.toml` dependencies list add:
```toml
"mediapipe>=0.10.18",
```

- [ ] **Step 4.2: Implement detector**

```python
# src/youtube_slide_extractor/detectors/webcam_mediapipe.py
import os
import glob
import cv2
import numpy as np


def find_webcam_mask(frames_dir: str, min_detection_confidence: float = 0.5) -> np.ndarray | None:
    """Detect persistent speaker/webcam region using MediaPipe face detection."""
    try:
        import mediapipe as mp
    except ImportError:
        print("MediaPipe not installed; skipping.")
        return None

    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    step = max(1, len(frame_files) // 60)
    sampled_files = frame_files[::step][:60]
    if not sampled_files:
        return None

    first_frame = cv2.imread(sampled_files[0])
    if first_frame is None:
        return None
    h, w = first_frame.shape[:2]

    mp_face = mp.solutions.face_detection
    boxes = []
    with mp_face.FaceDetection(min_detection_confidence=min_detection_confidence, model_selection=0) as detector:
        for f in sampled_files:
            img = cv2.imread(f)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)
            if results and results.detections:
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    if det.score[0] >= min_detection_confidence and bw > 10 and bh > 10:
                        boxes.append((x, y, bw, bh, det.score[0]))

    if len(boxes) < 3:
        print("MediaPipe: too few face detections.")
        return None

    boxes = np.array(boxes)
    cx = boxes[:, 0] + boxes[:, 2] / 2
    cy = boxes[:, 1] + boxes[:, 3] / 2
    med_cx, med_cy = int(np.median(cx)), int(np.median(cy))
    bw = int(np.percentile(boxes[:, 2], 90))
    bh = int(np.percentile(boxes[:, 3], 90))

    margin_x = w * 0.40
    margin_y = h * 0.40
    x0, y0 = med_cx - bw // 2, med_cy - bh // 2
    x1, y1 = x0 + bw, y0 + bh
    near_left = x0 < margin_x
    near_right = x1 > w - margin_x
    near_top = y0 < margin_y
    near_bottom = y1 > h - margin_y
    if not (near_left or near_right or near_top or near_bottom):
        print("MediaPipe: detected face not near edges, ignoring.")
        return None

    pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    print(f"MediaPipe: webcam mask at {x0},{y0} {x1-x0}x{y1-y0}")
    return mask
```

- [ ] **Step 4.3: Lock dependencies**

```bash
uv lock
```

Expected: `uv.lock` updated without errors.

- [ ] **Step 4.4: Commit**

```bash
git add pyproject.toml uv.lock src/youtube_slide_extractor/detectors/webcam_mediapipe.py
git commit -m "feat: add MediaPipe webcam detector"
```

---

## Task 5: Implement Webcam Ensemble Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/webcam_ensemble.py`

- [ ] **Step 5.1: Implement ensemble with fallback**

```python
# src/youtube_slide_extractor/detectors/webcam_ensemble.py
import numpy as np

from .webcam_frequency import find_webcam_mask as frequency_mask
from .webcam_dnn_face import find_webcam_mask as dnn_mask
from .webcam_mediapipe import find_webcam_mask as mediapipe_mask


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.logical_and(a == 255, b == 255).sum()
    union = np.logical_or(a == 255, b == 255).sum()
    return intersection / union if union else 0.0


def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Run all webcam detectors and choose the best mask.

    Priority:
    1. If DNN face and MediaPipe agree (IoU > 0.3), prefer the tighter mask.
    2. If only one ML detector fires, use it.
    3. If ML detectors disagree strongly, use frequency as tie-breaker.
    4. If all ML fail, fall back to frequency.
    """
    masks = {
        "dnn": dnn_mask(frames_dir),
        "mediapipe": mediapipe_mask(frames_dir),
        "frequency": frequency_mask(frames_dir),
    }
    ml_names = ["dnn", "mediapipe"]
    ml_masks = {k: v for k, v in masks.items() if k in ml_names and v is not None}

    if len(ml_masks) == 2:
        iou = _iou(ml_masks["dnn"], ml_masks["mediapipe"])
        if iou > 0.3:
            # Prefer tighter mask
            dnn_area = (ml_masks["dnn"] == 255).sum()
            mp_area = (ml_masks["mediapipe"] == 255).sum()
            chosen = "dnn" if dnn_area <= mp_area else "mediapipe"
            print(f"Ensemble: ML detectors agree (IoU={iou:.2f}), using {chosen}")
            return ml_masks[chosen]
        else:
            # Disagreement: pick the one closer to frequency if frequency exists
            if masks["frequency"] is not None:
                iou_dnn = _iou(ml_masks["dnn"], masks["frequency"])
                iou_mp = _iou(ml_masks["mediapipe"], masks["frequency"])
                chosen = "dnn" if iou_dnn >= iou_mp else "mediapipe"
                print(f"Ensemble: ML disagreement, using {chosen} (closer to frequency)")
                return ml_masks[chosen]
            # No frequency, prefer dnn as more deterministic
            print("Ensemble: ML disagreement, defaulting to dnn")
            return ml_masks["dnn"]

    if len(ml_masks) == 1:
        name, mask = next(iter(ml_masks.items()))
        print(f"Ensemble: only {name} fired, using it")
        return mask

    if masks["frequency"] is not None:
        print("Ensemble: ML detectors failed, falling back to frequency")
        return masks["frequency"]

    print("Ensemble: no webcam detected")
    return None
```

- [ ] **Step 5.2: Smoke test**

```bash
uv run python -c "from src.youtube_slide_extractor.detectors.webcam_ensemble import find_webcam_mask; print('ok')"
```

Expected: `ok`

- [ ] **Step 5.3: Commit**

```bash
git add src/youtube_slide_extractor/detectors/webcam_ensemble.py
git commit -m "feat: add webcam ensemble detector with fallback"
```

---

## Task 6: Extract Fixed Bottom-Bar Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/bottom_fixed.py`

- [ ] **Step 6.1: Move current bottom-bar logic**

```python
# src/youtube_slide_extractor/detectors/bottom_fixed.py
import numpy as np


def get_bottom_bar_mask(first_frame: np.ndarray, ratio: float = 0.11) -> np.ndarray:
    """Fixed bottom-bar crop (baseline)."""
    h, w = first_frame.shape[:2]
    bottom_h = int(h * ratio)
    mask = np.zeros_like(first_frame)
    mask[h - bottom_h:, :] = 255
    print(f"Fixed bottom: masking bottom {ratio:.0%} (y>={h - bottom_h})")
    return mask
```

- [ ] **Step 6.2: Update top-level `extract_slides.py` to import it**

Replace inline `get_bottom_bar_mask` with:
```python
from src.youtube_slide_extractor.detectors.bottom_fixed import get_bottom_bar_mask
```

- [ ] **Step 6.3: Smoke test + commit**

```bash
uv run python -c "from src.youtube_slide_extractor.detectors.bottom_fixed import get_bottom_bar_mask; print('ok')"
git add src/youtube_slide_extractor/detectors/bottom_fixed.py extract_slides.py
git commit -m "refactor: extract fixed bottom-bar detector"
```

---

## Task 7: Implement Dynamic Temporal Bottom-Bar Detector

**Files:**
- Create: `src/youtube_slide_extractor/detectors/bottom_temporal.py`

- [ ] **Step 7.1: Implement temporal-consistency detector**

```python
# src/youtube_slide_extractor/detectors/bottom_temporal.py
import os
import glob
import cv2
import numpy as np


def get_bottom_bar_mask(frames_dir: str, max_ratio: float = 0.15, change_ratio: float = 0.25) -> np.ndarray:
    """Detect bottom UI bar by temporal consistency.

    Pixels that are transient (large deviation from the temporal median) in the
    bottom band are considered UI overlay. Never mask more than max_ratio of the
    frame height to protect real slide content.
    """
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    step = max(1, len(frame_files) // 40)
    sampled_files = frame_files[::step][:40]

    first_frame = cv2.imread(sampled_files[0])
    if first_frame is None:
        return None
    h, w = first_frame.shape[:2]
    max_h = int(h * max_ratio)
    bottom_band_h = int(h * 0.25)  # analyze slightly larger band

    # Build temporal median of bottom band
    stack = []
    for f in sampled_files:
        img = cv2.imread(f)
        if img is None:
            continue
        bottom = img[h - bottom_band_h:h, :, :]
        stack.append(bottom.astype(np.float32))

    if len(stack) < 3:
        return None

    median = np.median(np.stack(stack), axis=0)

    # Count how often each pixel deviates from median by more than 20 gray levels
    change_counts = np.zeros((bottom_band_h, w, 3), dtype=np.int32)
    for bottom in stack:
        diff = np.abs(bottom - median)
        change_counts += (diff > 20).astype(np.int32)

    # Pixels that changed in at least change_ratio of frames are UI
    ui_mask = (change_counts > len(stack) * change_ratio).astype(np.uint8) * 255

    # Reduce across color channels and smooth horizontally
    ui_gray = np.max(ui_mask, axis=2)
    kernel = np.ones((5, 25), np.uint8)
    ui_gray = cv2.morphologyEx(ui_gray, cv2.MORPH_CLOSE, kernel, iterations=2)
    ui_gray = cv2.morphologyEx(ui_gray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    # Find the highest row in the bottom band that contains UI pixels
    row_counts = ui_gray.sum(axis=1)
    threshold = w * 0.10  # at least 10% of row width
    ui_rows = np.where(row_counts > threshold)[0]
    if len(ui_rows) == 0:
        print("Temporal bottom: no dynamic UI bar detected")
        return None

    top_ui_row = ui_rows[0]
    mask_h = min(bottom_band_h - top_ui_row, max_h)
    if mask_h <= 0:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h - mask_h:, :] = 255
    print(f"Temporal bottom: dynamic UI bar detected, masking bottom {mask_h}px")
    return mask
```

- [ ] **Step 7.2: Smoke test + commit**

```bash
uv run python -c "from src.youtube_slide_extractor.detectors.bottom_temporal import get_bottom_bar_mask; print('ok')"
git add src/youtube_slide_extractor/detectors/bottom_temporal.py
git commit -m "feat: add dynamic temporal bottom-bar detector"
```

---

## Task 8: Implement Slide Quality Enhancement

**Files:**
- Create: `src/youtube_slide_extractor/enhancement/quality.py`

- [ ] **Step 8.1: Implement CLAHE + unsharp mask**

```python
# src/youtube_slide_extractor/enhancement/quality.py
import cv2
import numpy as np
from PIL import Image


def enhance_slide(img: Image.Image, clip_limit: float = 2.0, tile_size: int = 8, sharpen_amount: float = 1.0) -> Image.Image:
    """Enhance slide for OCR and sharing: CLAHE + mild unsharp mask."""
    np_img = np.array(img)

    # Convert to LAB and apply CLAHE to L channel
    lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    # Mild unsharp mask
    if sharpen_amount > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1 + sharpen_amount, blurred, -sharpen_amount, 0)

    return Image.fromarray(enhanced)
```

- [ ] **Step 8.2: Smoke test + commit**

```bash
uv run python -c "from src.youtube_slide_extractor.enhancement.quality import enhance_slide; from PIL import Image; print(enhance_slide(Image.new('RGB', (100,100))).size)"
git add src/youtube_slide_extractor/enhancement/quality.py
git commit -m "feat: add CLAHE + unsharp slide enhancement"
```

---

## Task 9: Refactor Main Script with Strategy Selection

**Files:**
- Create: `src/youtube_slide_extractor/extract_slides.py` (refactored main logic)
- Modify: `extract_slides.py` (top-level shim)

- [ ] **Step 9.1: Refactor main script**

Move the remainder of the top-level script into `src/youtube_slide_extractor/extract_slides.py`, replacing the hard-coded detector calls with strategy selection.

Key changes:
- `extract_slides(..., webcam_strategy="ensemble", bottom_strategy="temporal", enhance=True, quality_mode=True)`
- Detector dispatch table:
  ```python
  WEBCAM_DETECTORS = {
      "frequency": frequency_webcam,
      "dnn": dnn_face_webcam,
      "mediapipe": mediapipe_webcam,
      "ensemble": ensemble_webcam,
      "none": lambda _: None,
  }
  BOTTOM_DETECTORS = {
      "fixed": fixed_bottom,
      "temporal": temporal_bottom,
      "none": lambda _: None,
  }
  ```
- Fixed bottom detector signature: `fixed_bottom(first_frame)`; temporal: `temporal_bottom(frames_dir)`. Normalize invocation.
- Apply enhancement to each unique slide before OCR when `enhance=True`.
- Add CLI flags:
  - `--webcam-strategy {frequency,dnn,mediapipe,ensemble,none}` (default ensemble)
  - `--bottom-strategy {fixed,temporal,none}` (default temporal)
  - `--no-enhance` (disable quality enhancement)
  - `--speed` (alias for `--webcam-strategy frequency --bottom-strategy fixed --no-enhance`)
  - `--quality` (alias for `--webcam-strategy ensemble --bottom-strategy temporal` and enables enhancement)

- [ ] **Step 9.2: Create top-level shim**

```python
# extract_slides.py
from src.youtube_slide_extractor.extract_slides import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 9.3: Verify imports and help**

```bash
uv run python extract_slides.py --help
```

Expected: help text shows new flags.

- [ ] **Step 9.4: Commit**

```bash
git add src/youtube_slide_extractor/extract_slides.py extract_slides.py
git commit -m "refactor: strategy-based detector selection and enhancement pipeline"
```

---

## Task 10: Create A/B Test Harness

**Files:**
- Create: `src/youtube_slide_extractor/ab_test.py`

- [ ] **Step 10.1: Implement harness**

The harness should:
- Accept a list of videos and output directory.
- Run the extraction pipeline for each combination of strategies.
- Record: video, webcam_strategy, bottom_strategy, enhance, runtime, slide_count, sample_frame_paths.
- Generate `ab_report.json` with all results.
- Generate a summary CSV for easy comparison.

Pseudocode included in the plan file (full implementation in code).

- [ ] **Step 10.2: Commit**

```bash
git add src/youtube_slide_extractor/ab_test.py
git commit -m "feat: add A/B test harness for detector strategies"
```

---

## Task 11: Add Unit Tests

**Files:**
- Create: `tests/test_detectors.py`

- [ ] **Step 11.1: Write tests**

Tests for:
- `fixed_bottom` returns correct shape.
- `temporal_bottom` handles empty frames dir.
- `enhance_slide` preserves image size.
- `ensemble` falls back to frequency when ML returns None.

- [ ] **Step 11.2: Run tests**

```bash
uv run pytest tests/ -v
```

Expected: all pass.

- [ ] **Step 11.3: Commit**

```bash
git add tests/
git commit -m "test: add detector and enhancement unit tests"
```

---

## Task 12: Run A/B Tests on Target Videos

**Files:**
- Modify: none (execute harness)

- [ ] **Step 12.1: Download models and run A/B matrix**

```bash
mkdir -p ab_outputs
uv run python -m src.youtube_slide_extractor.ab_test \
  --video "https://www.youtube.com/watch?v=iP6Z2q61H0M" \
  --video "https://www.youtube.com/watch?v=dlIxzwPyzO8" \
  --output-dir ab_outputs
```

Expected: runs to completion, produces `ab_outputs/ab_report.json` and `ab_outputs/summary.csv`.

- [ ] **Step 12.2: Inspect report**

```bash
cat ab_outputs/summary.csv
```

Expected: columns for video, webcam_strategy, bottom_strategy, enhance, slide_count, runtime, artifact_score.

- [ ] **Step 12.3: Commit report and sample images**

```bash
git add ab_outputs/
git commit -m "data: A/B test results for target videos"
```

---

## Task 13: Evaluate and Lock Defaults

**Files:**
- Modify: `src/youtube_slide_extractor/extract_slides.py`
- Modify: `README.md`

- [ ] **Step 13.1: Choose winning combination**

Based on `ab_outputs/summary.csv`:
- Primary: lowest visual artifact score.
- Secondary: slide count closest to expected (9 / 7).
- Tertiary: runtime.

Update defaults in `extract_slides` to the winner (expected: `webcam_strategy="ensemble"`, `bottom_strategy="temporal"`, `enhance=True`).

- [ ] **Step 13.2: Update README**

Document new flags: `--webcam-strategy`, `--bottom-strategy`, `--no-enhance`, `--speed`, `--quality`.

- [ ] **Step 13.3: Final commit**

```bash
git add src/youtube_slide_extractor/extract_slides.py README.md
git commit -m "feat: lock ensemble webcam + temporal bottom + enhancement as defaults"
```

---

## Task 14: Final Verification

**Files:**
- Modify: none

- [ ] **Step 14.1: Run full pipeline on both videos with defaults**

```bash
uv run python extract_slides.py "https://www.youtube.com/watch?v=iP6Z2q61H0M" -o video2.pdf
uv run python extract_slides.py "https://www.youtube.com/watch?v=dlIxzwPyzO8" -o video3.pdf
```

Expected: runs successfully, PDFs created.

- [ ] **Step 14.2: Count slides in each PDF**

```bash
uv run python -c "from pypdf import PdfReader; print('video2 slides:', len(PdfReader('video2.pdf').pages))"
uv run python -c "from pypdf import PdfReader; print('video3 slides:', len(PdfReader('video3.pdf').pages))"
```

Expected: counts near 9 and 7.

- [ ] **Step 14.3: Run unit tests again**

```bash
uv run pytest tests/ -v
```

Expected: all pass.

- [ ] **Step 14.4: Final commit / lock**

```bash
git add -u
git commit -m "lock: final defaults and verified outputs"
```

---

## Self-Review Checklist

- [ ] Spec coverage: every requirement from the design doc has at least one task.
- [ ] No placeholders: every task has concrete code/commands.
- [ ] Type consistency: detector signatures unified (fixed takes frame, temporal takes frames_dir).
- [ ] Test coverage: unit tests for all new modules.
