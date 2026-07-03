import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pypdf import PdfWriter
from skimage.metrics import structural_similarity as ssim

from .detectors import bg_sub_webcam
from .enhancement import enhance_slide

WEBCAM_STRATEGIES = {
    "bg_sub": bg_sub_webcam,
    "none": lambda _: None,
}


def get_playlist_entries(url):
    print(f"Fetching playlist info for {url}...")
    cmd = ["yt-dlp", "-J", "--flat-playlist", url]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)

    entries = []
    if "entries" in data:
        for i, entry in enumerate(data["entries"]):
            title = entry.get("title", f"Video_{i+1}")
            match = re.search(r"#(\d+)", title)
            order = int(match.group(1)) if match else i + 1

            video_url = entry.get("url")
            if not video_url and entry.get("id"):
                video_url = f"https://www.youtube.com/watch?v={entry.get('id')}"

            entries.append(
                {
                    "url": video_url,
                    "title": title,
                    "order": order,
                    "id": entry.get("id"),
                }
            )
    else:
        title = data.get("title", "Video_1")
        entries.append(
            {
                "url": data.get("webpage_url", url),
                "title": title,
                "order": 1,
                "id": data.get("id", "unknown"),
            }
        )

    entries.sort(key=lambda x: x["order"])
    return entries


def dhash(image, hash_size=8):
    resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])


def is_new_slide(img1_pil, img2_pil, mode="fast"):
    if img1_pil.size != img2_pil.size:
        img2_pil = img2_pil.resize(img1_pil.size)

    w, h = img1_pil.size
    crop_box = (0, 0, w, int(h * 0.88))
    img1 = np.array(img1_pil.crop(crop_box))
    img2 = np.array(img2_pil.crop(crop_box))
    
    if mode == "heavy":
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        score, _ = ssim(gray1, gray2, full=True)
        return score < 0.95  # threshold for new slide
    else:
        h1 = dhash(img1)
        h2 = dhash(img2)
        dist = bin(h1 ^ h2).count('1')
        return dist > 10  # threshold for new slide


def apply_mask(img_pil, mask_np):
    if mask_np is None:
        return img_pil

    img_np = np.array(img_pil)
    
    y_indices, x_indices = np.where(mask_np > 0)
    if len(y_indices) == 0:
        return img_pil
        
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()
    
    pad = 10
    h, w = img_np.shape[:2]
    y_min_pad = max(0, y_min - pad)
    y_max_pad = min(h, y_max + pad)
    x_min_pad = max(0, x_min - pad)
    x_max_pad = min(w, x_max + pad)
    
    roi = img_np[y_min_pad:y_max_pad, x_min_pad:x_max_pad]
    roi_mask = mask_np[y_min_pad:y_max_pad, x_min_pad:x_max_pad]
    
    border_pixels = roi[roi_mask == 0]
    
    if len(border_pixels) > 0:
        bg_color = np.median(border_pixels, axis=0).astype(np.uint8)
    else:
        bg_color = np.array([255, 255, 255], dtype=np.uint8)
        
    img_np[mask_np > 0] = bg_color
    return Image.fromarray(img_np)


def extract_slides(
    video_url,
    output_pdf_path,
    webcam_strategy="none",
    enhance=False,
    temp_dir="temp_processing",
    dedup_mode="fast",
    quality_mode="fast",
    llm_compress=False,
):
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)

    frames_dir = os.path.join(temp_dir, "frames")
    os.makedirs(frames_dir)
    video_path = os.path.join(temp_dir, "video.mp4")

    print(f"\nDownloading {video_url} (High Quality)...")
    dl_cmd = [
        "yt-dlp",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "-o",
        video_path,
        video_url,
    ]
    subprocess.run(dl_cmd, check=True)

    print("Extracting frames at 0.5 FPS (1 frame every 2 seconds)...")
    ffmpeg_cmd = [
        "ffmpeg",
        "-i",
        video_path,
        "-r",
        "0.5",
        "-f",
        "image2",
        os.path.join(frames_dir, "%04d.jpg"),
    ]
    subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Analyzing frames for dynamic overlays (webcam)...")

    webcam_fn = WEBCAM_STRATEGIES.get(webcam_strategy, bg_sub_webcam)
    webcam_mask = webcam_fn(frames_dir)

    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))

    print("Deduplicating frames to identify unique slides...")
    unique_images = []
    if not frame_files:
        print("Warning: No frames extracted. Creating a dummy page.")
        img = Image.new("RGB", (1280, 720), color="white")
        unique_images.append(img)
    else:
        current_slide_buffer = []
        for f in frame_files:
            img = Image.open(f).convert("RGB")
            if webcam_mask is not None:
                img = apply_mask(img, webcam_mask)

            if not current_slide_buffer:
                current_slide_buffer.append(img)
            else:
                # Compare against the first frame of the current slide
                if is_new_slide(current_slide_buffer[0], img, mode=dedup_mode):
                    # Pick the chronological middle frame to avoid transient UI (like bottom bars)
                    best_frame = current_slide_buffer[len(current_slide_buffer) // 2]
                    unique_images.append(best_frame)
                    current_slide_buffer = [img]
                else:
                    current_slide_buffer.append(img)
                    
        # Append the very last slide sequence
        if current_slide_buffer:
            best_frame = current_slide_buffer[len(current_slide_buffer) // 2]
            unique_images.append(best_frame)

    print(f"Running OCR and creating PDF: {os.path.basename(output_pdf_path)} with {len(unique_images)} slides...")
    if unique_images:
        if enhance:
            unique_images = [enhance_slide(img, mode=quality_mode) for img in unique_images]
            
        if llm_compress:
            compressed_images = []
            for img in unique_images:
                img_copy = img.copy()
                img_copy.thumbnail((1280, 720), Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS)
                compressed_images.append(img_copy)
            unique_images = compressed_images

        pdf_writer = PdfWriter()
        for idx, img in enumerate(unique_images):
            pdf_bytes = pytesseract.image_to_pdf_or_hocr(img, extension="pdf")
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
    parser.add_argument(
        "--webcam-strategy",
        choices=list(WEBCAM_STRATEGIES.keys()),
        default="none",
        help="Webcam detection strategy (default: none, i.e. no masking)",
    )
    parser.add_argument("--enhance", action="store_true", help="Enable slide quality enhancement (default: disabled)")
    parser.add_argument("--speed", action="store_true", help="Fast mode: no masking + no enhancement")
    parser.add_argument("--quality", action="store_true", help="Quality mode: bg_sub webcam masking + enhancement")
    parser.add_argument("--best", action="store_true", help="Apply the best verified configuration: bg_sub webcam masking + enhancement")
    parser.add_argument("--mask-webcam", action="store_true", help="Enable webcam masking with the bg_sub strategy")
    parser.add_argument("--quality-mode", choices=["fast", "heavy"], default="fast", help="Quality mode for enhancement (default: fast)")
    parser.add_argument("--dedup-mode", choices=["fast", "heavy"], default="fast", help="Deduplication mode (default: fast)")
    parser.add_argument("--llm-compress", action="store_true", help="Compress images (max 720p) before creating PDF so LLMs can read it easily")
    args = parser.parse_args()

    webcam_strategy = args.webcam_strategy
    enhance = args.enhance
    quality_mode = args.quality_mode
    dedup_mode = args.dedup_mode
    llm_compress = args.llm_compress

    if args.speed:
        webcam_strategy = "none"
        enhance = False
    elif args.quality or args.best:
        webcam_strategy = "bg_sub"
        enhance = True
    else:
        if args.mask_webcam and webcam_strategy == "none":
            webcam_strategy = "bg_sub"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("outputs", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    entries = get_playlist_entries(args.url)
    print(f"Found {len(entries)} videos. Outputs will be saved to {output_dir}/")

    pdf_files = []
    for i, entry in enumerate(entries):
        clean_title = "".join([c for c in entry["title"] if c.isalpha() or c.isdigit() or c == " "]).rstrip()
        clean_title = clean_title.replace(" ", "_")
        pdf_name = f"{entry['order']:02d}_{clean_title}.pdf"
        pdf_path = os.path.join(output_dir, pdf_name)

        try:
            unique_temp = f"temp_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            extracted_path = extract_slides(
                entry["url"],
                pdf_path,
                webcam_strategy=webcam_strategy,
                enhance=enhance,
                temp_dir=unique_temp,
                dedup_mode=dedup_mode,
                quality_mode=quality_mode,
                llm_compress=llm_compress,
            )
            pdf_files.append(extracted_path)
        except Exception as e:
            print(f"Failed to process {entry['title']}: {e}")

    if pdf_files:
        combine_pdfs(pdf_files, os.path.join(output_dir, args.output))


if __name__ == "__main__":
    main()
