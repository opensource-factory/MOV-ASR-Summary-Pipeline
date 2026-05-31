# MOV ASR Summary Pipeline: Video to Transcript and AI Summary

![MOV ASR Summary Pipeline dashboard showing upload controls, a live DAG, transcript output, and AI summary results](images/dashboard.png)

**MOV ASR Summary Pipeline** is a local FastAPI application that converts MOV, MP4, M4V, and QuickTime video files into enhanced speech audio, accurate ASR transcripts, and concise AI-generated summaries. It combines audio extraction, LavaSR speech enhancement, Qwen3 automatic speech recognition, and Ollama-powered summarization behind a clean browser dashboard with live pipeline status.

Use it as a private video transcription tool, meeting summary generator, lecture summarizer, interview transcription pipeline, or speech-to-text workflow for media review.

## Table of Contents

- [Key Features](#key-features)
- [Pipeline Overview](#pipeline-overview)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Model Dependencies](#model-dependencies)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [SEO Keywords](#seo-keywords)

## Key Features

- **Video to transcript**: upload `.mov`, `.mp4`, `.m4v`, or `.qt` files and generate readable speech transcripts.
- **AI video summary**: summarize transcripts into an executive summary, key points, and action items.
- **LavaSR audio enhancement**: restructure and enhance speech audio at 48 kHz before transcription.
- **Qwen3 ASR transcription**: use `Qwen/Qwen3-ASR-1.7B` for automatic speech recognition.
- **Ollama local LLM summaries**: generate summaries through a local Ollama HTTP API.
- **GPU-aware model loading**: automatically tries available CUDA devices, balanced multi-GPU maps, and CPU fallback.
- **Browser dashboard**: monitor an Airflow-style DAG for upload, extraction, restructuring, transcription, and summarization.
- **Artifact preview and download**: preview or download the source video, extracted audio, enhanced audio, transcript, and summary.
- **Local-first workflow**: run the complete video ASR and summarization stack on your own machine.

## Pipeline Overview

```text
MOV / MP4 upload
  -> Audio extraction as mono 16 kHz WAV
  -> LavaSR speech restructuring / enhancement to 48 kHz WAV
  -> Qwen3 ASR transcription
  -> Ollama summary generation
  -> Downloadable transcript, summary, and audio artifacts
```

Each run is stored under `runs/<job_id>/` with the input video, raw audio, restructured audio, transcript, and summary.

## Tech Stack

- **Backend**: FastAPI, Uvicorn, Python
- **Frontend**: HTML, CSS, vanilla JavaScript
- **Audio processing**: `imageio-ffmpeg`, `soundfile`, NumPy
- **Audio enhancement**: LavaSR
- **Speech recognition**: Qwen3 ASR
- **Summarization**: Ollama local model API
- **Acceleration**: CUDA-aware PyTorch model placement when GPUs are available

## Quick Start

Start the full application:

```bash
./start.sh
```

Open the dashboard:

```text
http://127.0.0.1:5500
```

Default ports:

| Port | Service |
| --- | --- |
| `5500` | FastAPI backend and frontend dashboard |
| `5501` | Ollama HTTP API |

For faster frontend or API development without installing heavy ML dependencies:

```bash
INSTALL_ML_DEPS=0 ./start.sh
```

Skip the Ollama model pull during quick UI checks:

```bash
OLLAMA_PULL=0 INSTALL_ML_DEPS=0 ./start.sh
```

## Model Dependencies

Core web dependencies are installed from `requirements.txt`. Heavy ML dependencies are installed from `requirements-ml.txt` unless `INSTALL_ML_DEPS=0` is set.

Default models:

| Task | Default |
| --- | --- |
| ASR | `Qwen/Qwen3-ASR-1.7B` |
| Audio restructuring | `YatharthS/LavaSR` |
| Summary through `start.sh` | `gemma4:e2b` |
| Summary in app config fallback | `llama3.2:1b` |

`start.sh` creates `.venv`, upgrades `pip`, installs dependencies, starts Ollama when available, pulls the configured Ollama model, exposes detected NVIDIA GPUs through `CUDA_VISIBLE_DEVICES`, and launches Uvicorn.

Dependency install markers are cached in `.start-cache`. Delete `.start-cache` to force dependency installation again.

## Configuration

Environment variables can tune ports, models, GPU placement, and fallback behavior.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_HOST` | `127.0.0.1` | FastAPI host |
| `APP_PORT` | `5500` | FastAPI port |
| `OLLAMA_HOST_OVERRIDE` | `127.0.0.1:5501` | Ollama host used by `start.sh` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:5501` | Ollama API base URL |
| `OLLAMA_MODEL` | `gemma4:e2b` in `start.sh` | Local LLM used for summaries |
| `OLLAMA_PULL` | `1` | Pull the Ollama model at startup |
| `INSTALL_ML_DEPS` | `1` | Install `requirements-ml.txt` |
| `ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | Qwen ASR model name |
| `ASR_DEVICE_MAP` | `auto` | Device map for ASR loading |
| `ASR_LANGUAGE` | auto-detect | Optional ASR language override |
| `ASR_MAX_NEW_TOKENS` | `4096` | Maximum generated ASR tokens |
| `ASR_MAX_BATCH_SIZE` | `8` | ASR inference batch size |
| `ASR_MIN_CUDA_FREE_MB` | `2048` | Preferred free CUDA memory threshold |
| `ASR_MOCK` | `0` | Return a mock transcript for testing |
| `LAVASR_MODEL` | `YatharthS/LavaSR` | LavaSR model identifier |
| `LAVASR_DENOISE` | `false` | Enable LavaSR denoise option |
| `LAVASR_BATCH` | `true` | Enable LavaSR batch option |
| `LAVASR_ALLOW_FALLBACK` | `1` | Use ffmpeg denoise/loudness fallback if LavaSR fails |
| `USE_ALL_GPUS` | `1` | Expose all detected GPUs when possible |

Example model override:

```bash
OLLAMA_MODEL=qwen3:0.6b ASR_DEVICE_MAP=auto ./start.sh
```

Try a specific GPU first while preserving fallback behavior:

```bash
ASR_DEVICE_MAP=cuda:1 ./start.sh
```

Use another Ollama port if `5501` is busy:

```bash
OLLAMA_HOST_OVERRIDE=127.0.0.1:5502 ./start.sh
```

## API Reference

### Health Check

```http
GET /api/health
```

Returns:

```json
{"status":"ok"}
```

### List Jobs

```http
GET /api/jobs
```

Returns all in-memory jobs, newest first.

### Create a Video Transcription Job

```http
POST /api/jobs
Content-Type: multipart/form-data
```

Upload field:

| Field | Type | Description |
| --- | --- | --- |
| `file` | file | `.mov`, `.mp4`, `.m4v`, or `.qt` video file |

Example:

```bash
curl -F "file=@sample.mov" http://127.0.0.1:5500/api/jobs
```

### Get Job Status

```http
GET /api/jobs/{job_id}
```

Returns job status, step state, artifact paths, transcript text, summary text, and errors.

### Download or Preview an Artifact

```http
GET /api/jobs/{job_id}/artifacts/{artifact_key}
```

Available artifact keys:

| Key | File |
| --- | --- |
| `input_video` | Original uploaded video |
| `raw_audio` | Extracted 16 kHz WAV |
| `restructured_audio` | Enhanced 48 kHz WAV |
| `transcript` | Transcript text file |
| `summary` | Summary text file |

## Project Structure

```text
.
├── app/
│   ├── main.py        # FastAPI routes and static frontend serving
│   ├── pipeline.py    # Job orchestration
│   ├── ml.py          # LavaSR, Qwen ASR, and Ollama integration
│   ├── media.py       # Audio extraction and fallback processing
│   ├── job_store.py   # In-memory job state
│   └── config.py      # Environment-driven settings
├── frontend/
│   ├── index.html     # Dashboard markup
│   ├── app.js         # Upload, polling, preview, and DAG UI
│   └── styles.css     # Dashboard styles
├── images/
│   └── dashboard.png  # README screenshot
├── requirements.txt
├── requirements-ml.txt
└── start.sh
```

## Troubleshooting

### Ollama is missing

Install Ollama and make sure `ollama` is available on `PATH`. The summary step requires the Ollama API.

### Port 5501 is busy

Run with a different Ollama host:

```bash
OLLAMA_HOST_OVERRIDE=127.0.0.1:5502 ./start.sh
```

### CUDA out of memory

The ASR loader already tries available GPUs, balanced multi-GPU maps, `auto`, and CPU. You can also reduce batch size:

```bash
ASR_MAX_BATCH_SIZE=1 ./start.sh
```

### LavaSR fails

By default, the app falls back to an ffmpeg denoise/loudness audio processing path when LavaSR is unavailable. Disable that fallback only when you want failures to surface directly:

```bash
LAVASR_ALLOW_FALLBACK=0 ./start.sh
```

### Develop without ML models

Use mock or lightweight startup settings during frontend/API work:

```bash
INSTALL_ML_DEPS=0 OLLAMA_PULL=0 ASR_MOCK=1 ./start.sh
```

## SEO Keywords

MOV transcription, MP4 transcription, video to text, video summarizer, AI video summary, speech-to-text pipeline, automatic speech recognition, ASR pipeline, Qwen3 ASR, LavaSR audio enhancement, Ollama summarization, FastAPI transcription app, local AI transcription, meeting transcription, lecture summarizer, interview transcription, audio enhancement for ASR, video transcript generator, local LLM summary, private video transcription tool.
