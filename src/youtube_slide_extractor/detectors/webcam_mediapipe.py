import glob
import os
import urllib.request

import cv2
import numpy as np

_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
_MODEL_NAME = "blaze_face_short_range.tflite"


def _model_path() -> str:
    cache_dir = os.path.expanduser("~/.cache/youtube-slide-extractor")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, _MODEL_NAME)
    if not os.path.exists(path):
        print(f"Downloading MediaPipe face model to {path}...")
        urllib.request.urlretrieve(_MODEL_URL, path)
    return path


def find_webcam_mask(frames_dir: str, min_detection_confidence: float = 0.5) -> np.ndarray | None:
    """Detect persistent speaker/webcam region using MediaPipe face detection."""
    try:
        from mediapipe.tasks.python.vision.face_detector import FaceDetector, FaceDetectorOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe import Image as MPImage, ImageFormat
    except ImportError as e:
        print(f"MediaPipe tasks API not available; skipping. ({e})")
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

    model_path = _model_path()
    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionTaskRunningMode.IMAGE,
        min_detection_confidence=min_detection_confidence,
    )
    detector = FaceDetector.create_from_options(options)

    boxes = []
    for f in sampled_files:
        img = cv2.imread(f)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = MPImage(image_format=ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)
        if results and results.detections:
            for det in results.detections:
                bbox = det.bounding_box
                x, y = bbox.origin_x, bbox.origin_y
                bw, bh = bbox.width, bbox.height
                score = det.categories[0].score if det.categories else 0.0
                if score >= min_detection_confidence and bw > 10 and bh > 10:
                    boxes.append((x, y, bw, bh, float(score)))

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
    print(f"MediaPipe: webcam mask at {x0},{y0} {x1 - x0}x{y1 - y0}")
    return mask
