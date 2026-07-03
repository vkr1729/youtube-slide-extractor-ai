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

from .detectors import (
    dnn_face_webcam,
    ensemble_webcam,
    fixed_bottom,
    frequency_webcam,
    mediapipe_webcam,
    temporal_bottom,
    bg_sub_webcam,
)
from .enhancement import enhance_slide

WEBCAM_STRATEGIES = {
    "frequency": frequency_webcam,
    "dnn": dnn_face_webcam,
    "mediapipe": mediapipe_webcam,
    "ensemble": ensemble_webcam,
    "bg_sub": bg_sub_webcam,
    "none": lambda _: None,
}

BOTTOM_STRATEGIES = {
    "fixed": fixed_bottom,
    "temporal": temporal_bottom,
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


def _dominant_bg_color(pixels: np.ndarray) -> np.ndarray:
    """Return the dominant background color from a (N, 3) uint8 pixel array."""
    if len(pixels) == 0:
        return np.array([255, 255, 255], dtype=np.uint8)

    quantized = (pixels // 15) * 15
    unique_colors, counts = np.unique(quantized, axis=0, return_counts=True)
    bg_bucket = unique_colors[np.argmax(counts)]
    bucket_mask = np.all(quantized == bg_bucket, axis=1)
    return np.median(pixels[bucket_mask], axis=0).astype(np.uint8)


def get_local_bg_color(img_np: np.ndarray, mask_np: np.ndarray | None) -> np.ndarray:
    """Compute background color from border / clean areas of a single frame.

    Instead of sampling the whole unmasked region (which can be dominated by
    slide content/text), sample the frame borders and the strip just above the
    bottom bar mask. These areas are most likely to contain the true slide
    background.
    """
    h, w = img_np.shape[:2]
    small = cv2.resize(img_np, (200, 200))
    mask_small = None
    if mask_np is not None:
        mask_small = cv2.resize(mask_np, (200, 200))

    sample_pixels = []
    mask_pixels = []

    # Border strips (top, left, right) are usually background
    border = 10  # pixels on the resized 200x200 image
    sample_pixels.append(small[:border, :, :].reshape(-1, 3))
    sample_pixels.append(small[:, :border, :].reshape(-1, 3))
    sample_pixels.append(small[:, -border:, :].reshape(-1, 3))

    if mask_small is not None:
        mask_pixels.append(mask_small[:border, :].reshape(-1, 1))
        mask_pixels.append(mask_small[:, :border].reshape(-1, 1))
        mask_pixels.append(mask_small[:, -border:].reshape(-1, 1))

    # For bottom bar masks, sample the strip just above the mask
    if mask_small is not None:
        bottom_rows = np.where(mask_small[:, :].max(axis=1) == 255)[0]
        if len(bottom_rows) > 0:
            top_bar = max(0, bottom_rows[0] - 10)
            above_bar = small[top_bar:bottom_rows[0], :, :]
            if above_bar.size > 0:
                sample_pixels.append(above_bar.reshape(-1, 3))
                mask_pixels.append(mask_small[top_bar:bottom_rows[0], :].reshape(-1, 1))

    pixels = np.vstack(sample_pixels) if sample_pixels else small.reshape(-1, 3)

    if mask_small is not None:
        # Use only unmasked border pixels (mask is 2D)
        mask_stacked = np.vstack(mask_pixels)
        pixels = pixels[mask_stacked[:, 0] == 0]

    return _dominant_bg_color(pixels)


def apply_mask(img_pil, mask_np, bg_color):
    if mask_np is None:
        return img_pil

    img_np = np.array(img_pil)
    inpainted = cv2.inpaint(img_np, mask_np, inpaintRadius=3, flags=cv2.INPAINT_NS)
    return Image.fromarray(inpainted)


def extract_slides(
    video_url,
    output_pdf_path,
    webcam_strategy="none",
    bottom_strategy="none",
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

    print("Analyzing frames for dynamic overlays (webcam and bottom bar)...")

    webcam_fn = WEBCAM_STRATEGIES.get(webcam_strategy, ensemble_webcam)
    webcam_mask = webcam_fn(frames_dir)

    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))

    bottom_fn = BOTTOM_STRATEGIES.get(bottom_strategy, temporal_bottom)
    if bottom_strategy == "fixed" and frame_files:
        first_frame = cv2.imread(frame_files[0], cv2.IMREAD_GRAYSCALE)
        bottom_mask = fixed_bottom(first_frame)
    elif bottom_strategy == "temporal":
        bottom_mask = temporal_bottom(frames_dir)
    else:
        bottom_mask = None

    combined_mask = None
    if webcam_mask is not None and bottom_mask is not None:
        combined_mask = cv2.bitwise_or(webcam_mask, bottom_mask)
    elif webcam_mask is not None:
        combined_mask = webcam_mask
    elif bottom_mask is not None:
        combined_mask = bottom_mask

    print("Deduplicating frames to identify unique slides...")
    unique_images = []
    if not frame_files:
        print("Warning: No frames extracted. Creating a dummy page.")
        img = Image.new("RGB", (1280, 720), color="white")
        unique_images.append(img)
    else:
        prev_img = None
        for f in frame_files:
            img = Image.open(f).convert("RGB")
            if combined_mask is not None:
                local_bg = get_local_bg_color(np.array(img), combined_mask)
                img = apply_mask(img, combined_mask, local_bg)

            if prev_img is None:
                unique_images.append(img)
                prev_img = img
            else:
                if is_new_slide(prev_img, img, mode=dedup_mode):
                    unique_images.append(img)
                    prev_img = img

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
    parser.add_argument(
        "--bottom-strategy",
        choices=list(BOTTOM_STRATEGIES.keys()),
        default="none",
        help="Bottom bar detection strategy (default: none, i.e. no masking)",
    )
    parser.add_argument("--enhance", action="store_true", help="Enable slide quality enhancement (default: disabled)")
    parser.add_argument("--speed", action="store_true", help="Fast mode: frequency webcam + fixed bottom + no enhancement")
    parser.add_argument("--quality", action="store_true", help="Quality mode: ensemble webcam + temporal bottom + enhancement")
    parser.add_argument("--best", action="store_true", help="Apply the best verified configuration: ensemble webcam + temporal bottom + enhancement")
    parser.add_argument("--mask-bottom-bar", action="store_true", help="Enable bottom bar masking with the temporal strategy")
    parser.add_argument("--mask-webcam", action="store_true", help="Enable webcam masking with the ensemble strategy")
    parser.add_argument("--quality-mode", choices=["fast", "heavy"], default="fast", help="Quality mode for enhancement (default: fast)")
    parser.add_argument("--dedup-mode", choices=["fast", "heavy"], default="fast", help="Deduplication mode (default: fast)")
    parser.add_argument("--llm-compress", action="store_true", help="Compress images (max 720p) before creating PDF so LLMs can read it easily")
    args = parser.parse_args()

    webcam_strategy = args.webcam_strategy
    bottom_strategy = args.bottom_strategy
    enhance = args.enhance
    quality_mode = args.quality_mode
    dedup_mode = args.dedup_mode
    llm_compress = args.llm_compress

    if args.speed:
        webcam_strategy = "frequency"
        bottom_strategy = "fixed"
        enhance = False
    elif args.quality or args.best:
        webcam_strategy = "bg_sub"
        bottom_strategy = "temporal"
        enhance = True
    else:
        if args.mask_webcam and webcam_strategy == "none":
            webcam_strategy = "bg_sub"
        if args.mask_bottom_bar and bottom_strategy == "none":
            bottom_strategy = "temporal"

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
                bottom_strategy=bottom_strategy,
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
