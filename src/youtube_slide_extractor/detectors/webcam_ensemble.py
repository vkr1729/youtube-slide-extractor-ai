import numpy as np

from .webcam_dnn_face import find_webcam_mask as dnn_mask
from .webcam_frequency import find_webcam_mask as frequency_mask
from .webcam_mediapipe import find_webcam_mask as mediapipe_mask


def _iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    if a.shape != b.shape:
        return 0.0
    intersection = np.logical_and(a == 255, b == 255).sum()
    union = np.logical_or(a == 255, b == 255).sum()
    return intersection / union if union else 0.0


def _area(mask: np.ndarray | None) -> int:
    if mask is None:
        return 0
    return int((mask == 255).sum())


def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Combine multiple webcam detectors and pick the best mask.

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
            chosen = "dnn" if _area(ml_masks["dnn"]) <= _area(ml_masks["mediapipe"]) else "mediapipe"
            print(f"Ensemble: ML detectors agree (IoU={iou:.2f}), using {chosen}")
            return ml_masks[chosen]
        if masks["frequency"] is not None:
            iou_dnn = _iou(ml_masks["dnn"], masks["frequency"])
            iou_mp = _iou(ml_masks["mediapipe"], masks["frequency"])
            chosen = "dnn" if iou_dnn >= iou_mp else "mediapipe"
            print(f"Ensemble: ML disagreement, using {chosen} (closer to frequency)")
            return ml_masks[chosen]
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
