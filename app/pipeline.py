from __future__ import annotations

from pathlib import Path

from app.job_store import store
from app.media import extract_mov_audio
from app.ml import restructure_with_lavasr, summarize_with_ollama, transcribe_with_qwen


def run_pipeline(job_id: str, input_path: Path, run_dir: Path) -> None:
    try:
        raw_audio = run_dir / "audio_16k.wav"
        enhanced_audio = run_dir / "audio_restructured_48k.wav"
        transcript_path = run_dir / "transcript.txt"
        summary_path = run_dir / "summary.txt"

        store.start_step(job_id, "extract_audio", "Extracting mono 16 kHz WAV from MOV")
        extract_mov_audio(input_path, raw_audio)
        store.set_artifact(job_id, "raw_audio", str(raw_audio))
        store.complete_step(job_id, "extract_audio", "Audio extracted")

        store.start_step(job_id, "restructure", "Enhancing/restructuring speech audio")
        restructure_detail = restructure_with_lavasr(raw_audio, enhanced_audio)
        store.set_artifact(job_id, "restructured_audio", str(enhanced_audio))
        store.complete_step(job_id, "restructure", restructure_detail)

        store.start_step(job_id, "transcribe", "Running Qwen3 ASR")
        transcript, transcribe_detail = transcribe_with_qwen(enhanced_audio)
        transcript_path.write_text(transcript, encoding="utf-8")
        store.set_artifact(job_id, "transcript", str(transcript_path))
        store.set_result(job_id, transcript=transcript)
        store.complete_step(job_id, "transcribe", transcribe_detail)

        store.start_step(job_id, "summarize", "Generating Ollama summary")
        summary = summarize_with_ollama(transcript)
        summary_path.write_text(summary, encoding="utf-8")
        store.set_artifact(job_id, "summary", str(summary_path))
        store.set_result(job_id, summary=summary)
        store.complete_step(job_id, "summarize", "Summary generated")
        store.mark_job(job_id, "completed")
    except Exception as exc:
        failed_step = _active_or_next_step(job_id)
        store.fail_step(job_id, failed_step, str(exc))


def _active_or_next_step(job_id: str) -> str:
    job = store.get(job_id)
    if not job:
        return "extract_audio"
    for step in job.steps:
        if step.status == "running":
            return step.key
    for step in job.steps:
        if step.status == "pending":
            return step.key
    return job.steps[-1].key

