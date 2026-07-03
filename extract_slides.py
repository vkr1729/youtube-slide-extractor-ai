import os
import subprocess
import json
import shutil
import glob
import argparse
import re
import math
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageStat
from pypdf import PdfWriter
import pytesseract
from datetime import datetime

def get_playlist_entries(url):
    print(f"Fetching playlist info for {url}...")
    cmd = ["yt-dlp", "-J", "--flat-playlist", url]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    
    entries = []
    if 'entries' in data:
        for i, entry in enumerate(data['entries']):
            title = entry.get('title', f"Video_{i+1}")
            match = re.search(r'#(\d+)', title)
            if match:
                order = int(match.group(1))
            else:
                order = i + 1
            
            video_url = entry.get('url')
            if not video_url and entry.get('id'):
                video_url = f"https://www.youtube.com/watch?v={entry.get('id')}"
                
            entries.append({
                'url': video_url,
                'title': title,
                'order': order,
                'id': entry.get('id')
            })
    else:
        title = data.get('title', "Video_1")
        entries.append({
            'url': data.get('webpage_url', url),
            'title': title,
            'order': 1,
            'id': data.get('id', 'unknown')
        })
    
    entries.sort(key=lambda x: x['order'])
    return entries

def image_diff_rmse(img1, img2):
    if img1.size != img2.size:
        img2 = img2.resize(img1.size)
        
    w, h = img1.size
    crop_box = (0, 0, w, int(h * 0.88))
    img1_cropped = img1.crop(crop_box)
    img2_cropped = img2.crop(crop_box)
    
    diff = ImageChops.difference(img1_cropped, img2_cropped)
    stat = ImageStat.Stat(diff)
    sum_of_squares = sum(s for s in stat.sum2)
    return math.sqrt(sum_of_squares / (img1_cropped.size[0] * img1_cropped.size[1] * len(stat.sum2)))

def get_bottom_bar_mask(first_frame):
    # The user requested to completely replace the bottom scroll bar.
    # Since screencast UI bars (like YouTube, QuickTime) are transient and translucent,
    # computer vision edge detection is flaky.
    # We simply mask the bottom 11% of the video robustly.
    h, w = first_frame.shape
    bottom_h = int(h * 0.11)
    
    mask = np.zeros_like(first_frame)
    mask[h - bottom_h:, :] = 255
    print(f"Masking persistent bottom control bar at y={h - bottom_h}")
    return mask

def find_webcam_mask(frames_dir):
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files: return None
        
    step = max(1, len(frame_files) // 100)
    sampled_files = frame_files[::step]
    if len(sampled_files) < 2: return None
        
    first_frame = cv2.imread(sampled_files[0], cv2.IMREAD_GRAYSCALE)
    if first_frame is None: return None
    
    change_counts = np.zeros_like(first_frame, dtype=np.int32)
    prev_frame = first_frame
    
    for f in sampled_files[1:]:
        curr_frame = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        diff = cv2.absdiff(curr_frame, prev_frame)
        # Binarize the diff: any motion > 20 is considered a change
        _, bin_diff = cv2.threshold(diff, 20, 1, cv2.THRESH_BINARY)
        change_counts += bin_diff
        prev_frame = curr_frame
        
    # Webcam has persistent motion across almost all frames.
    # Slides only have motion when they transition (e.g. 5-10% of frames).
    # We threshold for pixels that changed in at least 30% of the sampled frames.
    threshold_count = int(len(sampled_files) * 0.3)
    thresh = (change_counts > threshold_count).astype(np.uint8) * 255
    
    kernel = np.ones((15,15), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((5,5), np.uint8), iterations=1)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
        
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    h, w = first_frame.shape
    max_area = w * h * 0.25 
    min_area = w * h * 0.001 # 0.1% of screen allows very small webcams
    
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
                    print(f"Detected circular webcam at {cx},{cy} r={radius*1.15}")
                else:
                    pad_x, pad_y = int(bw * 0.1), int(bh * 0.1)
                    cv2.rectangle(mask, (max(0, x-pad_x), max(0, y-pad_y)), (min(w, x+bw+pad_x), min(h, y+bh+pad_y)), 255, -1)
                    print(f"Detected rectangular webcam at {x},{y} {bw}x{bh}")
                return mask
                
    print("No corner webcam detected dynamically.")
    return None

def get_video_bg_color(frame_files, mask_np):
    step = max(1, len(frame_files) // 10)
    samples = frame_files[::step][:10]
    
    dominant_colors = []
    mask_small = None
    if mask_np is not None:
        mask_small = cv2.resize(mask_np, (200, 200))
        
    for f in samples:
        img_np = np.array(Image.open(f).convert("RGB"))
        small = cv2.resize(img_np, (200, 200))
        
        if mask_small is not None:
            pixels = small[mask_small == 0]
        else:
            pixels = small.reshape(-1, 3)
            
        if len(pixels) == 0:
            continue
            
        quantized = (pixels // 15) * 15
        unique_colors, counts = np.unique(quantized, axis=0, return_counts=True)
        bg_bucket = unique_colors[np.argmax(counts)]
        
        bucket_mask = np.all(quantized == bg_bucket, axis=1)
        true_bg_color = np.median(pixels[bucket_mask], axis=0).astype(np.uint8)
        dominant_colors.append(true_bg_color)
        
    if not dominant_colors:
        return np.array([255, 255, 255], dtype=np.uint8)
        
    dom_np = np.array(dominant_colors)
    quantized_doms = (dom_np // 15) * 15
    unique_doms, counts_doms = np.unique(quantized_doms, axis=0, return_counts=True)
    best_bucket = unique_doms[np.argmax(counts_doms)]
    
    bucket_mask = np.all(quantized_doms == best_bucket, axis=1)
    final_bg_color = np.median(dom_np[bucket_mask], axis=0).astype(np.uint8)
    
    return final_bg_color

def apply_mask(img_pil, mask_np, bg_color):
    if mask_np is None:
        return img_pil
        
    img_np = np.array(img_pil)
    img_np[mask_np == 255] = bg_color
    return Image.fromarray(img_np)

def extract_slides(video_url, output_pdf_path, enable_webcam_mask=True, enable_bottom_bar_mask=False, temp_dir="temp_processing"):
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    
    frames_dir = os.path.join(temp_dir, "frames")
    os.makedirs(frames_dir)
    video_path = os.path.join(temp_dir, "video.mp4")
    
    print(f"\nDownloading {video_url} (High Quality)...")
    dl_cmd = [
        "yt-dlp", 
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "-o", video_path,
        video_url
    ]
    subprocess.run(dl_cmd, check=True)
    
    print("Extracting frames at 0.5 FPS (1 frame every 2 seconds)...")
    ffmpeg_cmd = [
        "ffmpeg", "-i", video_path,
        "-r", "0.5",
        "-f", "image2",
        os.path.join(frames_dir, "%04d.jpg")
    ]
    subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print("Analyzing frames for dynamic overlays (webcam and bottom bar)...")
    
    webcam_mask = None
    if enable_webcam_mask:
        webcam_mask = find_webcam_mask(frames_dir)
    
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    
    bottom_mask = None
    if enable_bottom_bar_mask and frame_files:
        first_frame = cv2.imread(frame_files[0], cv2.IMREAD_GRAYSCALE)
        bottom_mask = get_bottom_bar_mask(first_frame)
        
    combined_mask = None
    if webcam_mask is not None and bottom_mask is not None:
        combined_mask = cv2.bitwise_or(webcam_mask, bottom_mask)
    elif webcam_mask is not None:
        combined_mask = webcam_mask
    elif bottom_mask is not None:
        combined_mask = bottom_mask
    
    print("Calculating consensus background color for video...")
    video_bg_color = get_video_bg_color(frame_files, combined_mask) if combined_mask is not None else None
    
    print("Deduplicating frames to identify unique slides...")
    unique_images = []
    if not frame_files:
        print("Warning: No frames extracted. Creating a dummy page.")
        img = Image.new('RGB', (1280, 720), color = 'white')
        unique_images.append(img)
    else:
        prev_img = None
        for f in frame_files:
            img = Image.open(f).convert("RGB")
            if combined_mask is not None:
                img = apply_mask(img, combined_mask, video_bg_color)
            
            if prev_img is None:
                unique_images.append(img)
                prev_img = img
            else:
                rmse = image_diff_rmse(prev_img, img)
                if rmse > 10.0:
                    unique_images.append(img)
                    prev_img = img
    
    print(f"Running OCR and creating PDF: {os.path.basename(output_pdf_path)} with {len(unique_images)} slides...")
    if unique_images:
        pdf_writer = PdfWriter()
        for idx, img in enumerate(unique_images):
            pdf_bytes = pytesseract.image_to_pdf_or_hocr(img, extension='pdf')
            temp_pdf_path = os.path.join(temp_dir, f"page_{idx}.pdf")
            with open(temp_pdf_path, "wb") as f:
                f.write(pdf_bytes)
            pdf_writer.append(temp_pdf_path)
            
        with open(output_pdf_path, "wb") as f:
            pdf_writer.write(f)
            
    print(f"Finished {os.path.basename(output_pdf_path)}")
    shutil.rmtree(temp_dir)
    return output_pdf_path

def combine_pdfs(pdf_list, output_name):
    print(f"\nCombining {len(pdf_list)} PDFs into {output_name}...")
    merger = PdfWriter()
    for pdf in pdf_list:
        if os.path.exists(pdf):
            merger.append(pdf)
    with open(output_name, "wb") as f:
        merger.write(f)
    print(f"Combined PDF saved as {output_name}")

def main():
    parser = argparse.ArgumentParser(description="Extract slides from YouTube videos.")
    parser.add_argument("url", help="YouTube video or playlist URL")
    parser.add_argument("--output", "-o", default="Combined_Slides.pdf", help="Output combined PDF name")
    parser.add_argument("--mask-bottom-bar", action="store_true", help="Enable masking of the bottom scroll bar (off by default)")
    parser.add_argument("--no-webcam-mask", action="store_true", help="Disable masking of the webcam (webcam mask is on by default)")
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("outputs", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    entries = get_playlist_entries(args.url)
    print(f"Found {len(entries)} videos. Outputs will be saved to {output_dir}/")
    
    pdf_files = []
    for i, entry in enumerate(entries):
        clean_title = "".join([c for c in entry['title'] if c.isalpha() or c.isdigit() or c==' ']).rstrip()
        clean_title = clean_title.replace(" ", "_")
        pdf_name = f"{entry['order']:02d}_{clean_title}.pdf"
        pdf_path = os.path.join(output_dir, pdf_name)
        
        try:
            extracted_path = extract_slides(entry['url'], pdf_path, not args.no_webcam_mask, args.mask_bottom_bar)
            pdf_files.append(extracted_path)
        except Exception as e:
            print(f"Failed to process {entry['title']}: {e}")
            
    if pdf_files:
        combine_pdfs(pdf_files, os.path.join(output_dir, args.output))
        
if __name__ == "__main__":
    main()
