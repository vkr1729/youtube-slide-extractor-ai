# Slide Quality & Deduplication Design

## Purpose
Enhance slide extraction quality for grainy videos and eliminate duplicate slides via robust deduplication, providing both fast defaults and high-compute heavy options as requested by the user.

## 1. Slide Quality Enhancement
We will offer two modes controlled by a CLI flag `--quality-mode [fast|heavy]`. Default is `fast`.

### Fast Mode (Default)
- **Algorithm**: Non-Local Means Denoising (`cv2.fastNlMeansDenoisingColored`) + CLAHE (Contrast Limited Adaptive Histogram Equalization) + Unsharp Masking.
- **Why**: NLM denoising aggressively smooths video compression grain while preserving text edges. It executes natively in OpenCV and is very fast.

### Heavy Mode (`--quality-mode heavy`)
- **Algorithm**: OpenCV DNN Super Resolution using a pre-trained model (e.g., FSRCNN).
- **Why**: Upscales and sharpens grainy text using AI. Drastically improves legibility at the cost of high CPU compute per frame. Requires downloading a lightweight `.pb` model file.

## 2. Slide Deduplication
We will offer two modes controlled by a CLI flag `--dedup-mode [fast|heavy]`. Default is `fast`.

### Fast Mode (Default)
- **Algorithm**: Difference Hashing (dHash).
- **Why**: Extremely fast. Hashing converts frames to 64-bit signatures that are immune to minor pixel noise and compression artifacts, avoiding false slide triggers.

### Heavy Mode (`--dedup-mode heavy`)
- **Algorithm**: Structural Similarity Index (SSIM) via `scikit-image`.
- **Why**: SSIM is the gold standard for comparing image structure while ignoring random video grain and lighting shifts. It calculates a structural difference score rather than a rigid pixel RMSE, perfectly handling video artifacts.

## 3. A/B Testing and Execution Plan
1. **Develop Scripts**: Create A/B testing scripts (`experiment_quality.py`, `experiment_dedup.py`) implementing these approaches.
2. **Quality Evaluation**: Run the quality algorithms against 5 highly grainy frames from the playlist. Evaluate OCR output confidence and visual clarity.
3. **Dedup Evaluation**: Run the deduplication algorithms across an entire test video. Log the final slide count to find the optimal threshold that yields zero duplicates and zero missed transitions.
4. **Implement**: Apply the winning parameters and new CLI flags to the main `extract_slides.py` library.
5. **Final Run**: Execute the final, optimal configuration autonomously against the full target playlist: `https://www.youtube.com/playlist?list=PL3gCWoU4wyU3sOMOGQRmZw-5ZTxz8xsM3`.
