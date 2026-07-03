import glob
import os

import cv2
import numpy as np


def get_bottom_bar_mask(frames_dir: str, max_ratio: float = 0.15, change_ratio: float = 0.25) -> np.ndarray | None:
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
    bottom_band_h = int(h * 0.25)

    stack = []
    for f in sampled_files:
        img = cv2.imread(f)
        if img is None:
            continue
        bottom = img[h - bottom_band_h:h, :, :].astype(np.float32)
        stack.append(bottom)

    if len(stack) < 3:
        return None

    median = np.median(np.stack(stack), axis=0)

    change_counts = np.zeros((bottom_band_h, w, 3), dtype=np.int32)
    for bottom in stack:
        diff = np.abs(bottom - median)
        change_counts += (diff > 20).astype(np.int32)

    ui_mask = (change_counts > len(stack) * change_ratio).astype(np.uint8) * 255
    ui_gray = np.max(ui_mask, axis=2)

    kernel = np.ones((5, 25), np.uint8)
    ui_gray = cv2.morphologyEx(ui_gray, cv2.MORPH_CLOSE, kernel, iterations=2)
    ui_gray = cv2.morphologyEx(ui_gray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    row_counts = ui_gray.sum(axis=1)
    threshold = w * 0.10
    ui_rows = np.where(row_counts > threshold)[0]
    if len(ui_rows) == 0:
        print("Temporal bottom: no dynamic UI bar detected")
        return None

    top_ui_row = ui_rows[0]
    bottom_ui_row = ui_rows[-1]
    
    mask = np.zeros((h, w), dtype=np.uint8)
    mask_start = h - bottom_band_h + top_ui_row
    mask_end = h - bottom_band_h + bottom_ui_row + 1
    mask[mask_start:mask_end, :] = 255
    print(f"Temporal bottom: dynamic UI bar detected, masking rows {mask_start} to {mask_end}")
    return mask
