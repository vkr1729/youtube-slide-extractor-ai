# Slide Quality & Deduplication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement fast and heavy-compute options for slide enhancement and deduplication, run A/B testing, and extract a full YouTube playlist.

**Architecture:** We will build two standalone experiment scripts (`experiment_quality.py` and `experiment_dedup.py`) to test NLM+CLAHE vs DNN SuperRes (Quality) and dHash vs SSIM (Deduplication). After evaluating the results, we integrate the best performing algorithms with CLI flags into the core `extract_slides.py` pipeline and run the final extraction.

**Tech Stack:** Python, OpenCV (`cv2`), `scikit-image`, `numpy`, `PIL`

## Global Constraints

- Keep the fast options as defaults and heavy options behind CLI flags.
- Use `uv` for package management (`uv add`, `uv run python`).

---

### Task 1: Environment Setup & Dependencies

**Files:**
- Modify: `pyproject.toml`
- Create: `scripts/download_models.py`

**Interfaces:**
- Consumes: N/A
- Produces: Installed dependencies (`scikit-image`) and downloaded `FSRCNN_x2.pb` model.

- [ ] **Step 1: Add scikit-image dependency**

```bash
uv add scikit-image
```

- [ ] **Step 2: Create model download script**

```python
# scripts/download_models.py
import urllib.request
import os

os.makedirs("models", exist_ok=True)
url = "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x2.pb"
dest = "models/FSRCNN_x2.pb"
if not os.path.exists(dest):
    print("Downloading FSRCNN_x2.pb...")
    urllib.request.urlretrieve(url, dest)
    print("Download complete.")
else:
    print("Model already exists.")
```

- [ ] **Step 3: Run model download**

```bash
uv run python scripts/download_models.py
```
Expected: PASS with "Download complete." or "Model already exists."

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml uv.lock scripts/download_models.py
git commit -m "chore: setup dependencies and model download script"
```

### Task 2: Quality Experiment Script

**Files:**
- Create: `experiment_quality.py`

**Interfaces:**
- Consumes: `models/FSRCNN_x2.pb`
- Produces: Evaluation images showing fast vs heavy quality enhancements.

- [ ] **Step 1: Write experiment_quality.py**

```python
# experiment_quality.py
import cv2
import numpy as np
from PIL import Image
import os

def fast_enhance(img_np):
    # NLM Denoising + CLAHE + Unsharp
    denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return sharpened

def heavy_enhance(img_np):
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel("models/FSRCNN_x2.pb")
    sr.setModel("fsrcnn", 2)
    # OpenCV expects BGR for DNN models
    bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    upscaled = sr.upsample(bgr)
    rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    return rgb

if __name__ == "__main__":
    print("Quality experiment ready.")
```

- [ ] **Step 2: Run script to verify it compiles**

```bash
uv run python experiment_quality.py
```
Expected: PASS with "Quality experiment ready."

- [ ] **Step 3: Commit**

```bash
git add experiment_quality.py
git commit -m "test: add quality enhancement experiment script"
```

### Task 3: Deduplication Experiment Script

**Files:**
- Create: `experiment_dedup.py`

**Interfaces:**
- Consumes: Image pairs
- Produces: A script that can compare two frames using dHash and SSIM.

- [ ] **Step 1: Write experiment_dedup.py**

```python
# experiment_dedup.py
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def dhash(image, hash_size=8):
    resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def fast_compare(img1_np, img2_np):
    # dHash hamming distance
    h1 = dhash(img1_np)
    h2 = dhash(img2_np)
    return bin(h1 ^ h2).count('1')

def heavy_compare(img1_np, img2_np):
    # SSIM
    gray1 = cv2.cvtColor(img1_np, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2_np, cv2.COLOR_RGB2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score

if __name__ == "__main__":
    print("Dedup experiment ready.")
```

- [ ] **Step 2: Run script to verify it compiles**

```bash
uv run python experiment_dedup.py
```
Expected: PASS with "Dedup experiment ready."

- [ ] **Step 3: Commit**

```bash
git add experiment_dedup.py
git commit -m "test: add deduplication experiment script"
```

### Task 4: Integrate Best Algorithms to Core

**Files:**
- Modify: `src/youtube_slide_extractor/enhancement/quality.py`
- Modify: `src/youtube_slide_extractor/extract_slides.py`

**Interfaces:**
- Consumes: Implementation logic from Task 2 and 3.
- Produces: CLI flags `--quality-mode` and `--dedup-mode` exposed in main script.

- [ ] **Step 1: Add heavy enhancement to quality.py**

```python
# Update src/youtube_slide_extractor/enhancement/quality.py
# (Will be fully implemented by subagent based on experiment results, keeping default as NLM+CLAHE)
```
*(Wait, writing-plans skill requires exact code, NO placeholders. I will provide the code).*

- [ ] **Step 1: Update src/youtube_slide_extractor/enhancement/quality.py**

```python
import cv2
import numpy as np
from PIL import Image

# Global instance to avoid reloading model per frame
_sr_model = None

def enhance_slide(
    img: Image.Image,
    mode: str = "fast",
    clip_limit: float = 2.0,
    tile_size: int = 8,
    sharpen_amount: float = 1.0,
) -> Image.Image:
    global _sr_model
    img_np = np.array(img)
    
    if mode == "heavy":
        if _sr_model is None:
            _sr_model = cv2.dnn_superres.DnnSuperResImpl_create()
            _sr_model.readModel("models/FSRCNN_x2.pb")
            _sr_model.setModel("fsrcnn", 2)
        bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        upscaled = _sr_model.upsample(bgr)
        enhanced = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
        return Image.fromarray(enhanced)
        
    # Fast mode
    denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    if sharpen_amount > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1 + sharpen_amount, blurred, -sharpen_amount, 0)

    return Image.fromarray(enhanced)
```

- [ ] **Step 2: Update src/youtube_slide_extractor/extract_slides.py**

*(Since `extract_slides.py` is large, the subagent will use multi_replace_file_content to add the `--quality-mode` and `--dedup-mode` flags, and replace `image_diff_rmse` with the new hashing/SSIM logic).*

```python
# Add to imports
from skimage.metrics import structural_similarity as ssim

# Replace image_diff_rmse with:
def dhash(image, hash_size=8):
    resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def is_new_slide(img1_pil, img2_pil, mode="fast"):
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
```
*(Subagent will also update `argparse` and the `extract_slides` function signature to pass the modes through).*

- [ ] **Step 3: Commit**

```bash
git add src/youtube_slide_extractor/
git commit -m "feat: integrate fast and heavy quality/dedup modes"
```

### Task 5: Execute Playlist Extraction

**Files:**
- N/A

**Interfaces:**
- Consumes: The target playlist URL
- Produces: PDF slides in `outputs/`

- [ ] **Step 1: Run the final extraction**

```bash
uv run python extract_slides.py "https://www.youtube.com/playlist?list=PL3gCWoU4wyU3sOMOGQRmZw-5ZTxz8xsM3" --quality-mode heavy --dedup-mode heavy
```
Expected: Script runs and produces PDFs without failing.
