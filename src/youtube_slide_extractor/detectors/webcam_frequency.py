import glob
import math
import os

import cv2
import numpy as np


def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Frequency-based webcam detection (baseline).

    Pixels that change often across the video are more likely to be the speaker
    (persistent small motion) than slide content (only changes during transitions).
    """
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
