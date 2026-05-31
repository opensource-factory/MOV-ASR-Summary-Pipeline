from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"
RUNS_DIR = ROOT_DIR / "runs"

APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "5500"))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:5501")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

ASR_MODEL = os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
ASR_DEVICE_MAP = os.getenv("ASR_DEVICE_MAP", "auto")
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE") or None
ASR_MAX_NEW_TOKENS = int(os.getenv("ASR_MAX_NEW_TOKENS", "4096"))
ASR_MAX_BATCH_SIZE = int(os.getenv("ASR_MAX_BATCH_SIZE", "8"))
ASR_MIN_CUDA_FREE_MB = int(os.getenv("ASR_MIN_CUDA_FREE_MB", "2048"))
ASR_MOCK = os.getenv("ASR_MOCK", "0") == "1"

LAVASR_MODEL = os.getenv("LAVASR_MODEL", "YatharthS/LavaSR")
LAVASR_DENOISE = os.getenv("LAVASR_DENOISE", "false").lower() in {"1", "true", "yes"}
LAVASR_BATCH = os.getenv("LAVASR_BATCH", "true").lower() in {"1", "true", "yes"}
LAVASR_ALLOW_FALLBACK = os.getenv("LAVASR_ALLOW_FALLBACK", "1") == "1"

USE_ALL_GPUS = os.getenv("USE_ALL_GPUS", "1") == "1"
