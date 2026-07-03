# Bottom Mask Optimization Log

## Baseline
- command used: `uv run python extract_slides.py <url> --bottom-strategy temporal --webcam-strategy none -o baseline_video<N>.pdf`
- slide counts: video2: 4 slides, video3: 7 slides
- visual verdict: minor artifacts / visible hard band (baseline solid color fill)

## Candidate A (Column-wise color propagation)
- experiment ID: expA
- approach name: Column-wise color propagation
- exact code changes: modified `apply_mask` in `src/youtube_slide_extractor/extract_slides.py` (lines 204-219)
- command used: `uv run python extract_slides.py <url> --bottom-strategy temporal --webcam-strategy none -o expA_video<N>.pdf`
- slide counts: video2: 4 slides, video3: 7 slides
- visual verdict: minor color shift (score 1) - creates vertical streaks on horizontal gradients but blends better than baseline
- better than current default: Yes

## Candidate B (OpenCV Telea inpainting)
- experiment ID: expB
- approach name: OpenCV Telea inpainting
- exact code changes: modified `apply_mask` in `src/youtube_slide_extractor/extract_slides.py` (lines 204-210)
- command used: `uv run python extract_slides.py <url> --bottom-strategy temporal --webcam-strategy none -o expB_video<N>.pdf`
- slide counts: video2: 4 slides, video3: 7 slides
- visual verdict: invisible seam (score 0) - very smooth blending
- better than current default: Yes

## Candidate C (OpenCV Navier-Stokes inpainting)
- experiment ID: expC
- approach name: OpenCV Navier-Stokes inpainting
- exact code changes: modified `apply_mask` in `src/youtube_slide_extractor/extract_slides.py` (line 209) to use `cv2.INPAINT_NS`
- command used: `uv run python extract_slides.py <url> --bottom-strategy temporal --webcam-strategy none -o expC_video<N>.pdf`
- slide counts: video2: 4 slides, video3: 7 slides
- visual verdict: invisible seam (score 0) - similarly smooth, perhaps slightly sharper gradients than Telea
- better than current default: Yes

## Candidate D (Multi-row gradient interpolation)
- experiment ID: expD
- approach name: Multi-row gradient interpolation (vectorized + horizontal blur)
- exact code changes: modified `apply_mask` in `src/youtube_slide_extractor/extract_slides.py` (lines 208-243)
- command used: `uv run python extract_slides.py <url> --bottom-strategy temporal --webcam-strategy none -o expD_video<N>.pdf`
- slide counts: video2: 10 slides, video3: 7 slides
- visual verdict: minor color shift (score 1) - extrapolating local gradients magnifies video compression noise, which broke deduplication on video 2 (10 slides instead of 4)
- better than current default: No (causes deduplication failures)

