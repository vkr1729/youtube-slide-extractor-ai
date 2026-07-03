# Slide Extractor: Elegant Webcam / Bottom-Bar Detection + Quality Enhancement

## 1. Problem Statement

`extract_slides.py` currently extracts slides from YouTube videos by:
- downloading the video with `yt-dlp`,
- extracting frames at 0.5 FPS with `ffmpeg`,
- masking webcam and/or bottom UI bar with the global consensus background color,
- deduplicating slides with RMSE,
- exporting a text-searchable PDF with Tesseract.

Two brittle spots remain:

1. **Webcam detection** is motion-based. While the recent frequency-diff fix works for tiny webcams on animated slides, it is still an indirect signal and can fail when slide animations look persistent or when the speaker is motionless.
2. **Bottom-bar masking** is a fixed 11% crop. It is safe but over-masks content that happens to live in the bottom band and under-masks taller UI overlays.
3. **Slide quality** is never enhanced, so compressed/grainy frames reduce OCR quality and visual fidelity.

## 2. Goals

- Add at least one ML-based face/webcam detector as an alternative/validation to frequency-based motion detection.
- Add an intelligent, content-aware bottom-bar detector as an alternative to the fixed 11% crop.
- Add a lightweight image-enhancement pass before OCR/PDF export.
- Build an A/B harness that runs the two test videos through every strategy combination.
- Evaluate on visual quality first, then slide-count accuracy, then speed.
- Lock the repo with the winning defaults.

## 3. Non-Goals

- Real-time processing is not required.
- Training a custom model is out of scope; only pre-trained off-the-shelf detectors.
- Adding GPU-only dependencies (CUDA/Torch/TensorFlow) is out of scope to keep the CLI installable on CPU-only machines.

## 4. Proposed Approaches

### 4.1 Webcam Detection

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **A. Frequency motion (baseline)** | Current `find_webcam_mask`: binarize inter-frame diffs, count how often each pixel changes, threshold for persistent motion. | Proved to isolate tiny webcams against big animations on Video 3. No new deps. | Indirect; fails if speaker is still or slide transitions are very frequent. |
| **B. OpenCV DNN face detector (YuNet / res10)** | Run a small OpenCV DNN face model on sampled frames, accumulate detected face boxes, expand to a mask. | Direct semantic signal; not fooled by slide animations. OpenCV DNN module is already available via `opencv-python-headless`. | Tiny/low-quality faces may be missed; needs model weights downloaded. |
| **C. MediaPipe face detection** | Use MediaPipe's lightweight face-detection model on sampled frames. | Designed for selfie/webcam scenarios; very small models; good landmark data. | Adds a new dependency. |
| **D. Ensemble (recommended default)** | Run frequency motion and face detector in parallel. If they agree, union the masks. If they disagree and one is empty, prefer the non-empty. If both are empty, fall back to no mask. | Best robustness; compensates for weaknesses of each individual method. | Slightly slower; more code paths. |

**Recommendation:** Implement B and D. ML face detection becomes the **default** if its visual output is judged better than frequency motion; frequency motion is kept as a **fallback** when the face detector returns no detections. C is a stretch goal if B under-performs.

### 4.2 Bottom-Bar Detection

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **A. Fixed 11% crop (baseline)** | Mask the bottom 11% unconditionally. | Simple, fast, already works. | Over/under masks; not content-aware. |
| **B. Temporal consistency / outlier detection** | Build a temporal median image of the bottom band; pixels that deviate from the median for a sustained fraction of frames are UI. | Catches translucent, fading bars without hard-coded height. | Requires parameter tuning; can erase legitimate slide footers. |
| **C. Edge + line detection (Hough)** | Detect strong horizontal lines near the bottom that persist across frames; mask below the lowest persistent line. | More precise height. | Translucent bars have weak edges; Hough thresholds are brittle. |
| **D. Hybrid: temporal outlier capped by max height (recommended default)** | Compute a dynamic UI mask from temporal consistency, but never exceed the bottom 15% to avoid destroying real content. | Content-aware yet bounded. | Still has parameters. |

**Recommendation:** Implement B and D. The dynamic temporal detector becomes the **default** because the fixed 11% crop is visually ugly; the fixed crop remains available as a fallback and for A/B comparison.

### 4.3 Slide Quality Enhancement

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **A. None (baseline)** | Pass raw frames straight to Tesseract. | Fast, no artifacts. | Grainy/compressed text hurts OCR. |
| **B. CLAHE + unsharp mask** | Apply CLAHE (contrast-limited adaptive histogram equalization) then a mild unsharp mask. | Improves local contrast and edge sharpness; lightweight. | Can amplify noise if parameters too strong. |
| **C. Denoise + sharpen** | Non-local means or fast NL denoise followed by sharpening. | Reduces compression artifacts. | Non-local means is slow; easy to over-smooth. |

**Recommendation:** Implement B as **default and on by default**, because the output slides must be sharp enough for downstream tools and sharing. A flag can disable it for speed, but quality is preferred. B is fast and well-suited for text.

## 5. Architecture

Introduce small, focused units:

```
extract_slides.py
├── detectors/
│   ├── webcam/
│   │   ├── frequency.py      # current algorithm
│   │   ├── dnn_face.py       # OpenCV DNN YuNet/res10
│   │   └── ensemble.py       # combine detectors
│   └── bottom_bar/
│       ├── fixed.py          # fixed % crop
│       └── temporal.py       # temporal consistency
├── enhancement/
│   └── quality.py            # CLAHE + unsharp
└── ab_test.py                # orchestrates A/B runs + scoring
```

The main `extract_slides` function accepts strategy options:
- `webcam_strategy`: `"frequency"`, `"dnn_face"`, `"ensemble"`
- `bottom_strategy`: `"fixed"`, `"temporal"`
- `enhance`: bool

A/B test harness runs every combination on each video and writes a structured report (`ab_report.json`) plus sample images.

## 6. A/B Test Strategy

### 6.1 Videos

- `https://www.youtube.com/watch?v=iP6Z2q61H0M` (Video 2, expected ~9 slides)
- `https://www.youtube.com/watch?v=dlIxzwPyzO8` (Video 3, expected ~7 slides)

### 6.2 Strategy Matrix

| Webcam | Bottom Bar | Enhancement | Runs per video |
|--------|------------|-------------|----------------|
| frequency | fixed | off | baseline |
| frequency | temporal | off |  |
| dnn_face | fixed | off |  |
| dnn_face | temporal | off |  |
| ensemble | fixed | off |  |
| ensemble | temporal | off |  |
| *best above* | *best above* | on |  |

### 6.3 Scoring Rubric

Each run is scored on three axes (lower is better):

1. **Visual artifact score (primary)** — 0-100. 0 = no visible webcam/bar artifacts and masked regions blend perfectly. 100 = obvious unmasked artifacts or mismatched fill. Computed by sampling frames and using a heuristic (edge/entropy difference around mask boundary) plus manual inspection of representative frames.
2. **Count penalty (secondary)** — `|actual_unique_slides - expected|`. Expected is 9 for Video 2 and 7 for Video 3.
3. **Time penalty (tertiary)** — runtime in seconds, used only to break ties.

Final score: `visual_score + 5 * count_penalty + 0.001 * runtime_seconds` (time breaks ties). A separate flag `--quality` vs `--speed` lets users choose whether to enable the slower ensemble + enhancement pipeline or the faster baseline.

## 7. Evaluation Criteria (amended)

The original test criteria are amended as follows:
- Visual quality (no visible artifacts, native-looking fill) is the primary success metric.
- Slide count should be close to expected (9 / 7), but a small deviation is acceptable if visual quality is superior.
- Processing time must remain reasonable for a CPU-only pipeline (target < 2x baseline runtime).

## 8. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Face detector misses tiny webcam | Ensemble keeps frequency motion as fallback. |
| Temporal bottom-bar detector erases real footer | Cap dynamic mask at 15% height. |
| CLAHE/unsharp creates artifacts | Conservative defaults; optional off switch. |
| New dependency install fails on some systems | Prefer pure-CPU pip packages; document install. |
| A/B test takes very long | Run only the two target videos; cache downloads. |

## 9. Dependencies

New runtime dependencies (to be added to `pyproject.toml` if used):
- `opencv-python-headless` already present; DNN module included.
- `mediapipe` (only if Approach C is needed).
- No new system dependencies.

Model weights will be downloaded on first run (YuNet or res10 from OpenCV zoo) and cached locally.

## 10. Exit Criteria

- A/B report generated for both videos across all strategy combinations.
- Best combination selected by the scoring rubric.
- `extract_slides.py` defaults updated to the winning combination.
- README and usage docs updated if new flags are added.
- Final commit on `master` with the locked fix.
