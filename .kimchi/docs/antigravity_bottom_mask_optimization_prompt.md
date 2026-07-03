# Antigravity Overnight Prompt — Bottom-Bar Masking Optimization

Run this prompt in Antigravity to systematically improve the bottom-bar masking/inpainting quality in the YouTube slide extractor.

---

## 0. Persistence Rules (MANDATORY)

Antigravity MUST remain persistent across the entire run. Do the following after **every single experiment**:

1. Append a dated entry to `/home/kedarnath-reddy-vallaboina/youtube-slide-extractor/.kimchi/docs/bottom_mask_optimization_log.md` with:
   - experiment ID
   - approach name
   - exact code changes (file paths + line ranges)
   - command used
   - slide counts for both videos
   - visual verdict (clean / minor artifacts / major artifacts)
   - whether it is better than the current default (no bottom masking)
2. `git add` and `git commit` the code change + log update with a descriptive message.
3. Save representative bottom-crop PNGs for each video under `/home/kedarnath-reddy-vallaboina/youtube-slide-extractor/.kimchi/docs/bottom_mask_experiments/<experiment_id>/`.
4. If the run is interrupted, resume from the last committed experiment and continue.

---

## 1. Goal

Improve the visual quality of bottom-bar masking so that the inpainted region blends naturally with each slide's background, even when slides have different background colors or gradients.

Do NOT change webcam masking or slide enhancement. Keep them at their current defaults.

---

## 2. Baseline

Work in `/home/kedarnath-reddy-vallaboina/youtube-slide-extractor`.

Run this baseline for both videos and save the outputs:

```bash
cd /home/kedarnath-reddy-vallaboina/youtube-slide-extractor
uv run python extract_slides.py "https://www.youtube.com/watch?v=iP6Z2q61H0M" --bottom-strategy temporal --webcam-strategy none -o baseline_video2.pdf
uv run python extract_slides.py "https://www.youtube.com/watch?v=dlIxzwPyzO8" --bottom-strategy temporal --webcam-strategy none -o baseline_video3.pdf
```

Convert the last page of each PDF to a PNG and note where the bottom-bar fill looks mismatched.

---

## 3. Candidate Approaches (try in order)

For each candidate, modify only `src/youtube_slide_extractor/extract_slides.py` (or create a dedicated helper in `src/youtube_slide_extractor/enhancement/` if appropriate). Keep changes minimal and focused.

### Candidate A — Column-wise color propagation
Instead of filling the bottom bar with a single color, fill each column by propagating the color of the nearest unmasked pixel directly above the bar downward.

### Candidate B — OpenCV Telea inpainting
Use `cv2.inpaint(..., cv2.INPAINT_TELEA)` on the masked region. Pass the original slide and a binary mask of the bottom bar.

### Candidate C — OpenCV Navier-Stokes inpainting
Use `cv2.inpaint(..., cv2.INPAINT_NS)` on the masked region.

### Candidate D — Multi-row gradient interpolation
Sample 3–5 rows above the bottom bar and interpolate the color gradient downward through the masked region. Useful for gradient backgrounds.

### Candidate E — Smaller mask height
Reduce the temporal bottom-bar mask height to the minimum detected UI bar height (do not pad up to 15%). Only the actual translucent UI pixels should be masked.

---

## 4. Evaluation Protocol

For each candidate, run:

```bash
uv run python extract_slides.py "https://www.youtube.com/watch?v=iP6Z2q61H0M" --bottom-strategy temporal --webcam-strategy none -o expX_video2.pdf
uv run python extract_slides.py "https://www.youtube.com/watch?v=dlIxzwPyzO8" --bottom-strategy temporal --webcam-strategy none -o expX_video3.pdf
```

For each output:
1. Count slides (should match baseline or improve).
2. Convert the first, middle, and last pages to PNGs.
3. Crop the bottom 100 px and inspect the seam between the slide and the masked region.
4. Score: 0 = invisible seam, 1 = minor color shift, 2 = visible hard band, 3 = clearly wrong color/content clipped.
5. Compare against the baseline (no bottom masking) and the previous best candidate.

A candidate is a **win** if it scores ≤ 1 on both videos AND is better than baseline.

---

## 5. Lock Rules

- If one candidate is clearly the best, update `src/youtube_slide_extractor/extract_slides.py` to make that approach the implementation used by `--bottom-strategy temporal`.
- If no candidate beats the baseline (no bottom masking), do NOT change defaults. Instead, document the findings in the log and conclude that bottom masking should remain opt-in.
- In either case, run `uv run pytest tests/ -v` before the final commit.
- Final commit message should summarize the winning approach or the decision to keep masking opt-in.

---

## 6. Stop Conditions

Stop when ANY of the following is true:
- A clear winner is found and committed.
- All 5 candidates have been tested, scored, and logged.
- Total runtime exceeds 8 hours.
- A candidate crashes the pipeline more than twice.

Before stopping, write a concise summary to the log and commit it.
