from __future__ import annotations

import importlib
import gc
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

from app import config
from app.media import fallback_restructure


def _is_cuda_oom(exc: Exception) -> bool:
    message = str(exc).lower()
    return "cuda out of memory" in message or "cudnn_status_not_supported" in message


def _is_cuda_unavailable(exc: Exception) -> bool:
    message = str(exc).lower()
    markers = (
        "cuda error",
        "invalid device ordinal",
        "cuda-capable device",
        "no cuda gpus are available",
        "cuda unavailable",
    )
    return any(marker in message for marker in markers)


def _cleanup_cuda_memory() -> None:
    gc.collect()
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return

    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return

    for idx in range(torch.cuda.device_count()):
        try:
            with torch.cuda.device(idx):
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass


def _clear_lavasr_cache() -> None:
    _lava_model.cache_clear()
    _cleanup_cuda_memory()


def _lava_device_candidates() -> list[str]:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return ["cpu"]

    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return ["cpu"]

    count = torch.cuda.device_count()
    return [f"cuda:{idx}" for idx in range(count)] + ["cpu"]


def configure_all_gpus() -> str:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return "torch unavailable"

    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return "CUDA unavailable, using CPU"

    count = torch.cuda.device_count()
    if config.USE_ALL_GPUS and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(count))

    names = [torch.cuda.get_device_name(i) for i in range(count)]
    return f"CUDA GPUs visible: {', '.join(names)}"


@lru_cache(maxsize=2)
def _lava_model(device: str) -> Any:
    configure_all_gpus()
    torch = importlib.import_module("torch")
    lava_module = importlib.import_module("LavaSR.model")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    return lava_module.LavaEnhance2(config.LAVASR_MODEL, device)


def _run_lavasr_on_device(input_wav: Path, output_wav: Path, device: str) -> str:
    soundfile = importlib.import_module("soundfile")
    torch = importlib.import_module("torch")
    model = _lava_model(device)
    input_audio, _ = model.load_audio(str(input_wav), input_sr=16000)
    output_audio = model.enhance(
        input_audio,
        denoise=config.LAVASR_DENOISE,
        batch=config.LAVASR_BATCH,
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    audio_np = output_audio.detach().cpu().numpy().squeeze()
    soundfile.write(str(output_wav), audio_np, 48000)
    return f"Enhanced with LavaSR at 48 kHz on {device}"


def restructure_with_lavasr(input_wav: Path, output_wav: Path) -> str:
    last_exc: Exception | None = None
    for device in _lava_device_candidates():
        try:
            return _run_lavasr_on_device(input_wav, output_wav, device)
        except Exception as exc:
            last_exc = exc
            if device.startswith("cuda"):
                _cleanup_cuda_memory()
                continue
            break

    if not config.LAVASR_ALLOW_FALLBACK:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LavaSR failed without a captured exception")

    fallback_restructure(input_wav, output_wav)
    return f"LavaSR unavailable, used ffmpeg denoise/loudness fallback: {last_exc}"


def _cuda_device_maps() -> list[str]:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return []

    if not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return []

    preferred: list[str] = []
    crowded: list[str] = []
    for idx in range(torch.cuda.device_count()):
        device_map = f"cuda:{idx}"
        try:
            with torch.cuda.device(idx):
                free_mb = torch.cuda.mem_get_info()[0] // (1024 * 1024)
        except Exception:
            preferred.append(device_map)
            continue

        if free_mb >= config.ASR_MIN_CUDA_FREE_MB:
            preferred.append(device_map)
        else:
            crowded.append(device_map)

    return preferred + crowded


def _asr_device_map_candidates() -> list[str]:
    requested = config.ASR_DEVICE_MAP.strip()
    requested_lower = requested.lower()
    cuda_maps = _cuda_device_maps()

    if requested_lower == "cpu":
        return ["cpu"]

    if not cuda_maps:
        return ["cpu"]

    candidates: list[str] = []
    if requested and requested_lower not in {"auto", "smart"}:
        candidates.append(requested)

    candidates.extend(cuda_maps)

    if len(cuda_maps) > 1:
        # Try explicit multi-GPU placement before the generic auto map. This gives
        # the model a chance to fit when neither 8 GB card can hold it alone.
        candidates.extend(["balanced_low_0", "balanced"])

    candidates.extend(["auto", "cpu"])
    return list(dict.fromkeys(candidates))


@lru_cache(maxsize=1)
def _asr_model(device_map: str, max_inference_batch_size: int) -> Any:
    gpu_note = configure_all_gpus()
    qwen_asr = importlib.import_module("qwen_asr")
    torch = importlib.import_module("torch")

    if device_map != "cpu" and torch.cuda.is_available():
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
        device_map = "cpu"

    model = qwen_asr.Qwen3ASRModel.from_pretrained(
        config.ASR_MODEL,
        dtype=dtype,
        device_map=device_map,
        max_inference_batch_size=max_inference_batch_size,
        max_new_tokens=config.ASR_MAX_NEW_TOKENS,
    )
    setattr(model, "_codex_gpu_note", gpu_note)
    setattr(model, "_codex_device_map", device_map)
    setattr(model, "_codex_batch_size", max_inference_batch_size)
    return model


def _transcribe_with_asr_model(audio_path: Path, device_map: str) -> tuple[str, str]:
    model = _asr_model(device_map, config.ASR_MAX_BATCH_SIZE)
    results = model.transcribe(audio=str(audio_path), language=config.ASR_LANGUAGE)
    first = results[0]
    text = getattr(first, "text", str(first)).strip()
    language = getattr(first, "language", None)
    gpu_note = getattr(model, "_codex_gpu_note", "")
    loaded_device_map = getattr(model, "_codex_device_map", device_map)
    batch_size = getattr(model, "_codex_batch_size", config.ASR_MAX_BATCH_SIZE)
    detail_parts = [
        f"Transcribed with {config.ASR_MODEL}",
        f"device_map={loaded_device_map}",
        f"batch={batch_size}",
    ]
    if language:
        detail_parts.append(f"language={language}")
    if gpu_note:
        detail_parts.append(gpu_note)
    return text, "; ".join(detail_parts)


def transcribe_with_qwen(audio_path: Path) -> tuple[str, str]:
    if config.ASR_MOCK:
        return "Mock transcript because ASR_MOCK=1.", "ASR mock mode"

    _clear_lavasr_cache()
    failures: list[str] = []
    last_exc: Exception | None = None

    for device_map in _asr_device_map_candidates():
        try:
            return _transcribe_with_asr_model(audio_path, device_map)
        except Exception as exc:
            last_exc = exc
            failures.append(f"{device_map}: {exc}")
            _asr_model.cache_clear()
            _cleanup_cuda_memory()

            if device_map == "cpu":
                break

            if _is_cuda_oom(exc) or _is_cuda_unavailable(exc):
                continue

            # Some placement failures only surface as generic ValueError/RuntimeError
            # from Accelerate/Transformers. Continue through the fallback ladder so
            # CPU still gets a chance to produce a transcript.
            continue

    detail = " | ".join(failures)
    if last_exc is not None:
        raise RuntimeError(f"Qwen ASR failed after device fallbacks: {detail}") from last_exc
    raise RuntimeError("Qwen ASR failed without a captured exception")


def summarize_with_ollama(transcript: str) -> str:
    prompt = (
        "Summarize this transcript for a human reviewer. Output only the final summary. Return:\n"
        "1. A concise executive summary\n"
        "2. Key points\n"
        "3. Action items or decisions if present\n\n"
        f"Transcript:\n{transcript}"
    )
    response = requests.post(
        f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        json={
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 8192,
                "num_predict": 512,
            },
        },
        timeout=900,
    )
    response.raise_for_status()
    data = response.json()
    summary = str(data.get("response", "")).strip()
    if not summary:
        raise RuntimeError("Ollama returned an empty summary")
    return summary
