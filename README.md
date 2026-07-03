<div align="center">

# ?YouTube Slide Extractor

**An AI-Powered CLI Tool and Agent Skill to Extract Pristine Presentation Slides from Videos**

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![AI Skill](https://img.shields.io/badge/AI_Skill-Antigravity_Ready-purple.svg)]()

</div>

<br/>

The **YouTube Slide Extractor** is a powerful pipeline that downloads YouTube videos or playlists, extracts frames, mathematically identifies and removes webcams and control bars, deduplicates identical slides, and generates high-quality, text-searchable PDFs. 

It is designed to be used both as a standalone CLI tool by humans, and natively as a **Skill** by AI pair programming agents (like Antigravity or Claude).

---

## ✨ Features

- **? Playlist & Video Support**: Provide a single YouTube URL or a full playlist. 
- **?? Dynamic AI Masking**: Automatically detects circular or rectangular webcam overlays (even if they move slightly) and bottom control bars using computer vision algorithms (contours, convex hulls, and Hough lines).
- **? Global Consensus Background Fill**: Algorithmically determines the true dominant background color of the presentation across the entire video, and seamlessly fills the masked webcam/UI areas so they completely disappear.
- **??? Smart Deduplication**: Tracks pixel motion using RMSE (Root Mean Square Error) to accurately detect when slides transition, completely eliminating duplicate slides even with video compression artifacts.
- **? OCR Integration**: Generated PDFs contain actual selectable, searchable text using Tesseract OCR.
- **? Timestamped Outputs**: Every run automatically creates a clean, dedicated folder in `outputs/YYYY-MM-DD_HH-MM-SS/` containing your PDFs.

<br/>

## ??? Architecture

Below is the execution pipeline for a single video. When a playlist is provided, this loop runs concurrently for each entry and then perfectly merges the outputs.

```mermaid
graph TD
    A[User / AI Agent] -->|youtube_url| B(Download High-Res 1080p MP4 via yt-dlp)

    subgraph Computer Vision Pipeline
        B --> C{Extract Frames via FFmpeg at 0.5 FPS}
        C --> D[Calculate Temporal Motion Diff]
        D --> E{Detect Bounding Contours}
        E -->|Webcam Detected| F[Calculate Geometric Enclosing Shape]
        E -->|No Webcam| G
        F --> G[Detect Persistent Bottom UI Lines]
        G --> H[Create Unified Mask]

        C --> I[Sample Frame Colors]
        I --> J[Quantize and Find Global Consensus Background Color]
    end

    H --> K
    J --> K[Apply Unified Mask & Fill with Global Background Color]

    subgraph Extraction & Export
        K --> L[Deduplicate Frames via RMSE Threshold]
        L --> M[Pass Unique Frames to Tesseract OCR]
        M --> N[Generate Text-Searchable Individual PDFs]
        N --> O(Merge into Final Slide Deck PDF)
    end
```

<br/>

## ? Usage (For Humans)

1. **Install uv** (if you don't have it):
   
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Install system dependencies**:
   
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr
   ```
3. **Run the tool** (defaults: no masking, enhancement enabled):
   
   ```bash
   uv run python extract_slides.py "https://www.youtube.com/playlist?list=YOUR_PLAYLIST_ID"
   ```

### Optional flags

| Flag                                                        | Description                                                                             |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `--webcam-strategy {frequency,dnn,mediapipe,ensemble,none}` | Webcam detection method. Default: `none` (no masking).                                  |
| `--bottom-strategy {fixed,temporal,none}`                   | Bottom bar detection method. Default: `none` (no masking).                              |
| `--mask-webcam`                                             | Convenience flag: enable ensemble webcam masking.                                       |
| `--mask-bottom-bar`                                         | Convenience flag: enable temporal bottom-bar masking.                                   |
| `--no-enhance`                                              | Disable slide quality enhancement (default is ON).                                      |
| `--best`                                                    | Apply the best verified configuration: ensemble webcam + temporal bottom + enhancement. |
| `--quality`                                                 | Alias for `--best`.                                                                     |
| `--speed`                                                   | Fast mode: frequency webcam + fixed bottom + no enhancement.                            |
| `--output`, `-o`                                            | Name of the combined output PDF.                                                        |

Outputs will be saved in a new folder located at `./outputs/YYYY-MM-DD_HH-MM-SS/`.

<br/>

## ?? Usage (For AI Agents)

This repository includes a native `SKILL.md` file.

If you are using an AI agent (like Google Antigravity) and want it to extract slides for you:

1. Provide your agent with the link to this GitHub repository.
2. Ask the agent: *"Install the youtube slide extractor skill from this repo and use it to extract the slides from [YouTube URL]"*
3. The agent will automatically read the `SKILL.md` file, install dependencies, run the pipeline, and point you to the output directory!
