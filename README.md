<div align="center">
  
# 🎯 YouTube Slide Extractor
**An AI-Powered CLI Tool and Agent Skill to Extract Pristine Presentation Slides from Videos**

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![AI Skill](https://img.shields.io/badge/AI_Skill-Antigravity_Ready-purple.svg)]()

</div>

<br/>

![Slide Extractor AI Web UI](assets/webui_preview.jpg)

<br/>

The **YouTube Slide Extractor** is a powerful pipeline that downloads YouTube videos or playlists, extracts frames, upscales image quality using AI Super-Resolution, perfectly deduplicates identical slides, and generates high-quality, text-searchable PDFs. 

It is designed to be used both as a standalone CLI tool by humans, and natively as a **Skill** by AI pair programming agents (like Antigravity or Claude).

---

## ✨ Features

- **🎥 Playlist & Video Support**: Provide a single YouTube URL or a full playlist. 
- **🗑️ Smart Deduplication**: The heavy SSIM deduplication logic uses sliding window buffers to perfectly track slide transitions and automatically select the chronological middle frame, completely bypassing transient UI overlays (like video progress bars or mouse cursors).
- **📈 AI Super-Resolution**: Features OpenCV DNN FSRCNN Super-Resolution to massively upscale the quality and text legibility of extracted slides.
- **🧠 LLM Optimized Export**: Downscales output PDFs using high-quality LANCZOS resampling, keeping file sizes manageable for LLM vision parsing without losing quality.
- **📄 OCR Integration**: Generated PDFs contain actual selectable, searchable text using Tesseract OCR.
- **📂 Timestamped Outputs**: Every run automatically creates a clean, dedicated folder in `outputs/YYYY-MM-DD_HH-MM-SS/` containing your PDFs.

<br/>

## 🏗️ Architecture

Below is the execution pipeline for a single video. When a playlist is provided, this loop runs concurrently for each entry and then perfectly merges the outputs.

```mermaid
graph TD
    A[User / AI Agent] -->|youtube_url| B(Download High-Res 1080p MP4 via yt-dlp)
    
    subgraph Extraction
        B --> C{Extract Frames via FFmpeg at 0.5 FPS}
    end
    
    subgraph Processing & Export
        C --> L[Deduplicate Frames via SSIM Sliding Window]
        L --> M[Upscale Frames via FSRCNN SuperRes]
        M --> X[Optional: Downscale for LLMs]
        X --> N[Pass Unique Frames to Tesseract OCR]
        N --> O[Generate Text-Searchable Individual PDFs]
        O --> P(Merge into Final Slide Deck PDF)
    end
```

<br/>

## 🖥️ Web UI & One-Click Desktop Shortcut

This repository features a stunning Next.js Web UI for easy, visual interactions and live extraction monitoring.

If you are on Linux and want a **one-click desktop launch icon**, run the provided setup script from the repository root:

```bash
chmod +x install_desktop_shortcut.sh
./install_desktop_shortcut.sh
```

This script will automatically drop a shortcut named `Slide Extractor AI` onto your Desktop. Whenever you double-click it, it will automatically start the background server and open the Web UI directly in your default browser!

If you prefer to run the UI manually, you can navigate to `webui/` and run `npm run dev`.

<br/>

## 🚀 CLI Usage (For Humans)

1. **Install uv** (if you don't have it):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Install system dependencies**:
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr
   ```
3. **Run the tool**:
   ```bash
   uv run python -m youtube_slide_extractor.extract_slides "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID"
   ```

### Command Line Flags

By default, the pipeline runs with **Maximum Quality** (AI Enhancement, Heavy SSIM Deduplication, and LLM Compression).

| Flag | Description |
|------|-------------|
| `--lite` | Disables AI enhancement, drops to basic dHash deduplication, and skips LLM compression for maximum processing speed. |
| `--output`, `-o` | Name of the combined output PDF. |

Outputs will be saved in a new folder located at `./outputs/YYYY-MM-DD_HH-MM-SS/`.

<br/>

## 🤖 Usage (For AI Agents)

This repository includes a native `SKILL.md` file.

If you are using an AI agent (like Google Antigravity) and want it to extract slides for you:
1. Provide your agent with the link to this GitHub repository.
2. Ask the agent: *"Install the youtube slide extractor skill from this repo and use it to extract the slides from [YouTube URL]"*
3. The agent will automatically read the `SKILL.md` file, install dependencies, run the pipeline, and point you to the output directory!
