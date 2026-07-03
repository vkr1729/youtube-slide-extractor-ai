# Kimi K-2.7 / Claude Optimization Prompt

**Hello Kimi / Claude!** 

You are stepping into a project that extracts presentation slides from YouTube videos. The orchestrator script is `extract_slides.py`. It downloads a video using `yt-dlp`, extracts frames using `ffmpeg` at 0.5 FPS, dynamically masks the webcam/speaker and the video bottom bar, applies a consensus background color to those masked regions, deduplicates identical slides using RMSE, and exports to a PDF using Tesseract OCR.

### The Issues Encountered & Current Fixes

We recently encountered two major challenges while processing a playlist, specifically on highly animated slides and very small picture-in-picture webcams:

1. **The Webcam Detection Issue (Video 3 - dlIxzwPyzO8)**: 
   
   - **Problem:** The webcam was extremely small (< 0.3% area) and the slides had massive animations. The initial logic tracked motion by accumulating raw pixel differences across frames. The massive slide transitions completely dominated the difference map, swallowing the tiny webcam contour.
   
   - **Current Fix:** We overhauled `find_webcam_mask` to use **frequency-based diffing**. It now binarizes the differences (`diff > 20`) and counts *how often* a pixel moves across the video. Since slide pixels only move during transitions (~10% of frames), but the speaker moves constantly, it perfectly isolates the webcam. We also relaxed the corner margins to 35% and lowered the minimum area limit to 0.1%.

2. **The Translucent Bottom Bar Issue**:
   
   - **Problem:** Screencast UI overlays (like YouTube playback bars or QuickTime controls) are translucent, fade in/out, and resist standard edge-detection.
   
   - **Current Fix:** We updated `get_bottom_bar_mask` to just unconditionally crop the bottom 11% of the video. The masked area is seamlessly filled with the Global Consensus Background Color of the presentation. (Note: These features are now controlled via `--mask-bottom-bar` and `--no-webcam-mask` flags).

### Your Task: Deep Review & Elegant Fixes

Your objective is to do a deep, thorough review of `extract_slides.py` and find **more elegant and robust fixes** for the above issues. 

1. **Explore Elegant Alternatives:** 
   
   - Can we use an ML-based face detection model (like OpenCV Haar Cascades, MediaPipe, or `face_recognition`) to detect the speaker instead of relying purely on frame-differencing?
   
   - Can we intelligently detect the bottom bar instead of a fixed 11% crop?
   
   - **Slide Quality Enhancement:** The frames grabbed from the YouTube video can often be grainy, compressed, or lack sharpness (especially for text). Implement a method to enhance the image quality (e.g., sharpening, contrast adjustment, super-resolution, or specialized OCR-preprocessing) of the final slide before it is written to the PDF.
   
   - Make any code enhancements or refactoring you see fit.

2. **A-B Testing:**
   
   - Implement your elegant fixes and perform A-B testing against the current frequency-based masking and fixed bottom-crop masking.
   
   - Test them on these two videos: `https://www.youtube.com/watch?v=dlIxzwPyzO8` (Video 3) and `https://www.youtube.com/watch?v=iP6Z2q61H0M` (Video 2).

3. **Evaluation & Lock:**
   
   - Pick the absolute best approach based on robustness, accuracy, and performance. Lock the repo with the superior fix.

### Test Criteria

To check if the issue is truly fixed, verify the following after running the script:

1. **Video 2 (`iP6Z2q61H0M`):** Should produce exactly **9 unique, clean slides** with no visible speaker or bottom bar artifacts.
2. **Video 3 (`dlIxzwPyzO8`):** Should produce exactly **7 unique, clean slides** with no visible speaker or bottom bar artifacts.
3. The generated PDF slides must look native (the masked regions should perfectly blend with the slide's background color without looking like a stitched box).

*Note to Kimi:* If you feel this test criteria is incorrect, too loose, or if a different metric (like SSIM) is better suited for evaluation, you have the full authority to amend the criteria before executing your tests.

### Execution Strategy (Kimchi CLI & Kimi-K2.7)

To tackle this complex optimization effectively, please leverage your full capabilities as **Kimi-K2.7** running within the **Kimchi CLI**:

1. **Initiate an Autonomous Workflow:** Use the Kimchi `/ferment` command to initiate a multi-step, autonomous project mode for this task. Break the problem down into distinct milestones (e.g., Phase 1: ML Face Detection, Phase 2: Dynamic Bar Detection, Phase 3: Slide Quality Enhancement).
2. **Spawn a Subagent Swarm:** Utilize your advanced reasoning and agentic capabilities to spawn specialized subagents to tackle each milestone in parallel. 
3. **CRITICAL - Maintain Model Consistency:** Ensure that **every single subagent** spawned during the `/ferment` process is explicitly instructed to use the **Kimi-K2.7** model. The `/ferment` feature must NOT switch to a different model for any worker or reviewer. Stay locked on Kimi-K2.7.
4. **Deep Reasoning:** Utilize your native "thinking mode" to thoroughly analyze the pixel dynamics before writing code.
5. **Set and Forget:** Complete the A-B tests autonomously and generate a final PR or locked commit with the superior fix.

Good luck, Kimi!
