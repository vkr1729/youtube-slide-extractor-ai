<div align="center">
  
# 🎯 YouTube Slide Extractor
**An AI-Powered CLI Tool and Agent Skill to Extract Pristine Presentation Slides from Videos**

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![AI Skill](https://img.shields.io/badge/AI_Skill-Antigravity_Ready-purple.svg)]()

</div>

<br/>

The **YouTube Slide Extractor** is a powerful pipeline that downloads YouTube videos or playlists, extracts frames, mathematically identifies and removes webcams, upscales image quality using AI Super-Resolution, deduplicates identical slides, and generates high-quality, text-searchable PDFs. 

It is designed to be used both as a standalone CLI tool by humans, and natively as a **Skill** by AI pair programming agents (like Antigravity or Claude).

---

## ✨ Features

- **🎥 Playlist & Video Support**: Provide a single YouTube URL or a full playlist. 
- **🤖 Robust Webcam Masking**: Uses Median Background Subtraction to dynamically identify webcam PIP windows (regardless of whether they are circular, rectangular, or feature avatars/vtubers) without relying on fragile face-detection models.
- **🎨 Seamless Gap Filling**: Uses Navier-Stokes inpainting algorithms to seamlessly fluid-simulate colors and gradients from the slide into the masked webcam region, making the webcam completely disappear.
- **🗑️ Smart Deduplication**: Features `fast` (dHash) and `heavy` (SSIM) modes to perfectly track and deduplicate slide transitions, completely eliminating duplicate slides even with video compression artifacts.
- **📈 AI Super-Resolution**: Features `fast` (CLAHE contrast enhancement) and `heavy` (OpenCV DNN FSRCNN Super-Resolution) modes to significantly enhance the quality of extracted slides.
- **🧠 LLM Optimized Export**: Optional `--llm-compress` flag downscales output PDFs using high-quality LANCZOS resampling, keeping file sizes manageable for LLM vision parsing.
- **📄 OCR Integration**: Generated PDFs contain actual selectable, searchable text using Tesseract OCR.
- **📂 Timestamped Outputs**: Every run automatically creates a clean, dedicated folder in `outputs/YYYY-MM-DD_HH-MM-SS/` containing your PDFs.

<br/>

## 🏗️ Architecture

Below is the execution pipeline for a single video. When a playlist is provided, this loop runs concurrently for each entry and then perfectly merges the outputs.

```mermaid
graph TD
    A[User / AI Agent] -->|youtube_url| B(Download High-Res 1080p MP4 via yt-dlp)
    
    subgraph Computer Vision Pipeline
        B --> C{Extract Frames via FFmpeg at 0.5 FPS}
        C --> D[Calculate Median Frame over Video]
        D --> E[Calculate Frame Diff vs Median]
        E --> F[Extract Convex Hull of Diff Threshold]
        F --> G[Generate Geometric PIP Mask]
    end
    
    G --> K[Apply PIP Mask & Navier-Stokes Inpainting]
    
    subgraph Extraction & Export
        K --> L[Deduplicate Frames via dHash or SSIM]
        L --> M[Upscale Frames via FSRCNN SuperRes]
        M --> X[Optional: Downscale for LLMs]
        X --> N[Pass Unique Frames to Tesseract OCR]
        N --> O[Generate Text-Searchable Individual PDFs]
        O --> P(Merge into Final Slide Deck PDF)
    end
```

<br/>

## 🚀 Usage (For Humans)

1. **Install uv** (if you don't have it):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Install system dependencies**:
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr
   ```
3. **Run the tool** (defaults: fast modes, no enhancement):
   ```bash
   uv run python -m youtube_slide_extractor.extract_slides "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID"
   ```

### Command Line Flags

| Flag | Description |
|------|-------------|
| `--mask-webcam` | Enable dynamic webcam masking (using `bg_sub` strategy). |
| `--enhance` | Enable slide quality enhancement. |
| `--quality-mode {fast,heavy}` | Enhancement mode. `fast`: CLAHE. `heavy`: FSRCNN AI Super-Resolution. |
| `--dedup-mode {fast,heavy}` | Deduplication mode. `fast`: dHash. `heavy`: SSIM thresholding. |
| `--llm-compress` | Compress final images (max 720p) before creating PDF so LLMs can read it easily. |
| `--best` | Ultimate Quality Macro: enables `bg_sub` webcam masking + `--enhance` (defaults to `fast` modes unless overridden). |
| `--speed` | Ultimate Speed Macro: disables masking and enhancement. |
| `--output`, `-o` | Name of the combined output PDF. |

Outputs will be saved in a new folder located at `./outputs/YYYY-MM-DD_HH-MM-SS/`.

<br/>

## 🤖 Usage (For AI Agents)

This repository includes a native `SKILL.md` file.

If you are using an AI agent (like Google Antigravity) and want it to extract slides for you:
1. Provide your agent with the link to this GitHub repository.
2. Ask the agent: *"Install the youtube slide extractor skill from this repo and use it to extract the slides from [YouTube URL]"*
3. The agent will automatically read the `SKILL.md` file, install dependencies, run the pipeline, and point you to the output directory!
