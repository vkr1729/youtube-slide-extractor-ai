# Antigravity Prompt: YouTube Slide Extractor Playlist A/B

Copy and paste the block below into Antigravity. Replace `YOUR_PLAYLIST_URL` with the target YouTube playlist URL.

## Prompt

```text
Use the YouTube Slide Extractor repository at /home/kedarnath-reddy-vallaboina/youtube-slide-extractor.

Goal: Run the extractor on this playlist with multiple feature combinations and report which configuration produced the cleanest slides.

Repository:
- Path: /home/kedarnath-reddy-vallaboina/youtube-slide-extractor
- Entry command: uv run python extract_slides.py

Task:
1. Clone the repo if needed, or use the existing path above.
2. Run the extractor on the playlist URL "YOUR_PLAYLIST_URL" with each of the following configurations. Save each run into a distinct output subfolder under outputs/ so results do not overwrite each other. The tool already uses unique temp dirs per run, but use different output subfolders (or run sequentially) to avoid any conflict.

   Configurations:
   - No masking, enhancement on (defaults):
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --output outputs/no_masking/Combined_Slides.pdf
   - Webcam masking only:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --mask-webcam --output outputs/webcam_only/Combined_Slides.pdf
   - Bottom-bar masking only:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --mask-bottom-bar --output outputs/bottom_only/Combined_Slides.pdf
   - Both webcam and bottom-bar masking:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --mask-webcam --mask-bottom-bar --output outputs/both_masks/Combined_Slides.pdf
   - Quality preset:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --quality --output outputs/quality/Combined_Slides.pdf
   - Speed preset:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --speed --output outputs/speed/Combined_Slides.pdf
   - No enhancement:
     uv run python extract_slides.py "YOUR_PLAYLIST_URL" --no-enhance --output outputs/no_enhance/Combined_Slides.pdf

3. Spawn parallel subagents where possible, but ensure no two subagents use the same output subfolder at the same time. If you are unsure about temp dir safety, run configurations sequentially.
4. After all runs finish, inspect the generated Combined_Slides.pdf files in outputs/*/ and count/report:
   - Number of pages (slides) extracted by each configuration.
   - Any obvious artifacts such as remaining webcams, bottom bars, distorted text, or blurry slides.
   - Which configuration produced the cleanest, most usable slide deck and why.
5. Return a concise summary table plus your recommendation.
```
