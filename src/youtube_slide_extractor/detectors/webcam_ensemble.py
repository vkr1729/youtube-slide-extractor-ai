import numpy as np

from .webcam_dnn_face import find_webcam_mask as dnn_mask
from .webcam_frequency import find_webcam_mask as frequency_mask
from .webcam_mediapipe import find_webcam_mask as mediapipe_mask


def _safe_mask(fn, name, frames_dir):
    try:
        mask = fn(frames_dir)
        if mask is not None:
            print(f"Ensemble: {name} returned a mask")
        else:
            print(f"Ensemble: {name} returned no mask")
        return mask
    except Exception as e:
        print(f"Ensemble: {name} failed ({e}), ignoring")
        return None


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

    The ensemble is fault-tolerant: if MediaPipe fails, DNN and frequency
    still vote. If all ML detectors fail, frequency is used as the fallback.

    Priority:
    1. If DNN and MediaPipe agree (IoU > 0.3), prefer the tighter mask.
    2. If DNN fires, use it (it is the most reliable ML detector in tests).
    3. If MediaPipe fires and DNN does not, use MediaPipe.
    4. If no ML detector fires, fall back to frequency.
    """
    masks = {
        "dnn": _safe_mask(dnn_mask, "dnn", frames_dir),
        "mediapipe": _safe_mask(mediapipe_mask, "mediapipe", frames_dir),
        "frequency": _safe_mask(frequency_mask, "frequency", frames_dir),
    }

    dnn_mask_val = masks["dnn"]
    mp_mask_val = masks["mediapipe"]
    freq_mask_val = masks["frequency"]

    if dnn_mask_val is not None and mp_mask_val is not None:
        iou = _iou(dnn_mask_val, mp_mask_val)
        if iou > 0.3:
            chosen = "dnn" if _area(dnn_mask_val) <= _area(mp_mask_val) else "mediapipe"
            print(f"Ensemble: DNN and MediaPipe agree (IoU={iou:.2f}), using {chosen}")
            return masks[chosen]
        if freq_mask_val is not None:
            iou_dnn = _iou(dnn_mask_val, freq_mask_val)
            iou_mp = _iou(mp_mask_val, freq_mask_val)
            chosen = "dnn" if iou_dnn >= iou_mp else "mediapipe"
            print(f"Ensemble: ML disagreement, using {chosen} (closer to frequency)")
            return masks[chosen]
        print("Ensemble: DNN and MediaPipe disagree; defaulting to DNN")
        return dnn_mask_val

    if dnn_mask_val is not None:
        print("Ensemble: using DNN mask")
        return dnn_mask_val

    if mp_mask_val is not None:
        print("Ensemble: using MediaPipe mask")
        return mp_mask_val

    if freq_mask_val is not None:
        print("Ensemble: ML detectors produced no mask, falling back to frequency")
        return freq_mask_val

    print("Ensemble: no webcam detected")
    return None
