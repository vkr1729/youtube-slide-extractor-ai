import glob
import math
import os
import cv2
import numpy as np

def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Robust Background Subtraction (Median Difference) webcam detection.
    
    Computes the median frame of the video. The static slide forms the median,
    while the webcam area is blurred. Areas that consistently differ from the
    median frame across the video are identified as the webcam PIP window.
    """
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    # Sample up to 100 frames to keep it fast but accurate
    step = max(1, len(frame_files) // 100)
    sampled_files = frame_files[::step][:100]
    if len(sampled_files) < 2:
        return None

    frames = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in sampled_files]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None

    stacked = np.stack(frames, axis=0)
    median = np.median(stacked, axis=0).astype(np.uint8)
    
    diff_sum = np.zeros_like(frames[0], dtype=np.float32)
    for f in frames:
        diff_sum += cv2.absdiff(f, median)
    
    avg_diff = (diff_sum / len(frames)).astype(np.uint8)
    
    # Threshold the difference
    _, thresh = cv2.threshold(avg_diff, 15, 255, cv2.THRESH_BINARY)
    
    # Morphological operations to clean up noise and close gaps
    kernel = np.ones((11, 11), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
        
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    mask = np.zeros_like(frames[0])
    h, w = frames[0].shape
    
    # Minimum area (e.g. 1% of screen), maximum area (e.g. 25% of screen)
    min_area = w * h * 0.01
    max_area = w * h * 0.25
    
    for cnt in contours[:5]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        
        # Must be in a corner
        in_corner = (x < w*0.35 or x+bw > w*0.65) and (y < h*0.35 or y+bh > h*0.65)
        
        if in_corner and min_area < bw*bh < max_area:
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            circle_area = math.pi * (radius ** 2)
            
            # If the shape is very circular (area of hull is close to area of enclosing circle)
            if circle_area > 0 and (hull_area / circle_area) > 0.8:
                cv2.circle(mask, (int(cx), int(cy)), int(radius * 1.05), 255, -1)
                print(f"BgSub: Circular webcam at {cx:.0f},{cy:.0f} r={radius:.0f}")
            else:
                # Add 5% padding to catch anti-aliased borders of PIP
                pad_x, pad_y = int(bw * 0.05), int(bh * 0.05)
                cv2.rectangle(
                    mask, 
                    (max(0, x - pad_x), max(0, y - pad_y)), 
                    (min(w, x + bw + pad_x), min(h, y + bh + pad_y)), 
                    255, -1
                )
                print(f"BgSub: Rectangular webcam at {x},{y} {bw}x{bh}")
            return mask

    print("BgSub: No corner webcam detected.")
    return None
