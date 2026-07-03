import cv2
import numpy as np
import glob
import os
import math
import sys

def get_sampled_frames(frames_dir, num_samples=50):
    files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not files: return []
    step = max(1, len(files) // num_samples)
    return [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files[::step][:num_samples]], files[0]

# Approach 1: Temporal Variance
def approach_1_variance(frames):
    stacked = np.stack(frames, axis=0)
    std_map = np.std(stacked, axis=0)
    _, thresh = cv2.threshold(std_map.astype(np.uint8), 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((15, 15), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    mask = np.zeros_like(frames[0])
    
    h, w = frames[0].shape
    for cnt in contours[:5]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if (x < w*0.35 or x+bw > w*0.65) and (y < h*0.35 or y+bh > h*0.65) and (bw*bh > w*h*0.01):
            cv2.rectangle(mask, (x, y), (x+bw, y+bh), 255, -1)
            return mask
    return mask

# Approach 2: Structural Edge Boundaries
def approach_2_edges(frames):
    stacked = np.stack(frames, axis=0)
    std_map = np.std(stacked, axis=0).astype(np.uint8)
    edges = cv2.Canny(std_map, 30, 100)
    
    # Dilate edges to close contours
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    mask = np.zeros_like(frames[0])
    
    h, w = frames[0].shape
    for cnt in contours[:5]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if (x < w*0.35 or x+bw > w*0.65) and (y < h*0.35 or y+bh > h*0.65) and (bw*bh > w*h*0.01):
            cv2.rectangle(mask, (x, y), (x+bw, y+bh), 255, -1)
            return mask
    return mask

# Approach 3: Background Subtraction (Median Difference)
def approach_3_bg_sub(frames):
    stacked = np.stack(frames, axis=0)
    median = np.median(stacked, axis=0).astype(np.uint8)
    
    diff_sum = np.zeros_like(frames[0], dtype=np.float32)
    for f in frames:
        diff_sum += cv2.absdiff(f, median)
    
    avg_diff = (diff_sum / len(frames)).astype(np.uint8)
    _, thresh = cv2.threshold(avg_diff, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((11, 11), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    mask = np.zeros_like(frames[0])
    
    h, w = frames[0].shape
    for cnt in contours[:5]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if (x < w*0.35 or x+bw > w*0.65) and (y < h*0.35 or y+bh > h*0.65) and (bw*bh > w*h*0.01):
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            circle_area = math.pi * (radius ** 2)
            
            if circle_area > 0 and (hull_area / circle_area) > 0.8:
                cv2.circle(mask, (int(cx), int(cy)), int(radius), 255, -1)
            else:
                cv2.rectangle(mask, (x, y), (x+bw, y+bh), 255, -1)
            return mask
    return mask

def main():
    if len(sys.argv) < 2:
        print("Usage: python ab_test_webcam.py <frames_dir>")
        sys.exit(1)
        
    frames_dir = sys.argv[1]
    frames, first_file = get_sampled_frames(frames_dir)
    if not frames:
        print("No frames found.")
        sys.exit(1)
        
    os.makedirs("outputs/ab_test", exist_ok=True)
    
    base_img = cv2.imread(first_file)
    
    m1 = approach_1_variance(frames)
    m2 = approach_2_edges(frames)
    m3 = approach_3_bg_sub(frames)
    
    def overlay(img, mask, name):
        if mask is None:
            return img
        color_mask = np.zeros_like(img)
        color_mask[mask > 0] = [0, 0, 255] # Red overlay
        out = cv2.addWeighted(img, 0.7, color_mask, 0.3, 0)
        cv2.putText(out, name, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        return out

    out1 = overlay(base_img.copy(), m1, "Approach 1: Variance")
    out2 = overlay(base_img.copy(), m2, "Approach 2: Edges")
    out3 = overlay(base_img.copy(), m3, "Approach 3: BgSub")
    
    cv2.imwrite("outputs/ab_test/m1_variance.jpg", out1)
    cv2.imwrite("outputs/ab_test/m2_edges.jpg", out2)
    cv2.imwrite("outputs/ab_test/m3_bgsub.jpg", out3)
    print("Saved AB test results to outputs/ab_test/")

if __name__ == "__main__":
    main()
