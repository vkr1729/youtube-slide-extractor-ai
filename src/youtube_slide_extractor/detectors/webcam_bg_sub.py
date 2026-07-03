import glob
import math
import os
import cv2
import numpy as np
import mediapipe as mp

def find_webcam_mask(frames_dir: str) -> np.ndarray | None:
    """Face-anchored Background Subtraction webcam detection.
    
    Uses MediaPipe to confidently find a face. Then uses median background 
    subtraction to find the EXACT geometric borders of the PIP window surrounding 
    that face. This prevents massive false-positive rectangles on slides with animations.
    """
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        return None

    # Sample up to 50 frames to keep it fast but accurate
    step = max(1, len(frame_files) // 50)
    sampled_files = frame_files[::step][:50]
    if len(sampled_files) < 2:
        return None

    frames = [cv2.imread(f) for f in sampled_files]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
        
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    # --- 1. Find Face using MediaPipe ---
    mp_face_detection = mp.solutions.face_detection
    face_centers = []
    
    with mp_face_detection.FaceDetection(min_detection_confidence=0.5) as face_detection:
        # Check evenly spaced frames to find a face
        for frame in frames[::max(1, len(frames)//5)]:
            results = face_detection.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.detections:
                h, w = frame.shape[:2]
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    fx = int((bboxC.xmin + bboxC.width / 2) * w)
                    fy = int((bboxC.ymin + bboxC.height / 2) * h)
                    
                    # Only consider faces in the corners/edges (PIP windows)
                    if (fx < w*0.4 or fx > w*0.6) and (fy < h*0.4 or fy > h*0.6):
                        face_centers.append((fx, fy))
                if face_centers:
                    break # Found a valid corner face, stop searching
                
    if not face_centers:
        print("BgSub: No corner face detected. Assuming no webcam PIP.")
        return None

    # We assume the webcam is at the first detected face's corner
    fx, fy = face_centers[0]
    
    # --- 2. Find PIP boundaries using Median Difference ---
    stacked = np.stack(gray_frames, axis=0)
    median = np.median(stacked, axis=0).astype(np.uint8)
    
    diff_sum = np.zeros_like(gray_frames[0], dtype=np.float32)
    for f in gray_frames:
        diff_sum += cv2.absdiff(f, median)
    
    avg_diff = (diff_sum / len(gray_frames)).astype(np.uint8)
    _, thresh = cv2.threshold(avg_diff, 15, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((11, 11), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
        
    mask = np.zeros_like(gray_frames[0])
    h, w = gray_frames[0].shape
    
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, bw, bh = cv2.boundingRect(cnt)
        
        # Check if the face center is INSIDE this contour's bounding box
        if x <= fx <= x + bw and y <= fy <= y + bh:
            # We found the exact PIP window surrounding the face!
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            circle_area = math.pi * (radius ** 2)
            
            # If the shape is very circular (area of hull is close to area of enclosing circle)
            if circle_area > 0 and (hull_area / circle_area) > 0.8:
                cv2.circle(mask, (int(cx), int(cy)), int(radius * 1.05), 255, -1)
                print(f"BgSub: Face-anchored circular webcam at {cx:.0f},{cy:.0f}")
            else:
                pad_x, pad_y = int(bw * 0.02), int(bh * 0.02)
                cv2.rectangle(
                    mask, 
                    (max(0, x - pad_x), max(0, y - pad_y)), 
                    (min(w, x + bw + pad_x), min(h, y + bh + pad_y)), 
                    255, -1
                )
                print(f"BgSub: Face-anchored rectangular webcam at {x},{y}")
            return mask
            
    print("BgSub: Face detected but could not isolate PIP contour.")
    return None
