from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any


STEP_ORDER = [
    ("upload", "MOV upload"),
    ("extract_audio", "Audio extraction"),
    ("restructure", "Sound restructuring"),
    ("transcribe", "Qwen ASR"),
    ("summarize", "Ollama summary"),
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StepState:
    key: str
    title: str
    status: str = "pending"
    detail: str = ""
    started_at: str | None = None
    ended_at: str | None = None


@dataclass
class JobState:
    id: str
    filename: str
    status: str = "queued"
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    steps: list[StepState] = field(default_factory=lambda: [StepState(k, t) for k, t in STEP_ORDER])
    artifacts: dict[str, str] = field(default_factory=dict)
    transcript: str = ""
    summary: str = ""
    error: str = ""


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}
        self._lock = Lock()

    def create(self, job_id: str, filename: str) -> JobState:
        with self._lock:
            job = JobState(id=job_id, filename=filename)
            job.steps[0].status = "completed"
            job.steps[0].detail = "File saved"
            job.steps[0].started_at = job.created_at
            job.steps[0].ended_at = job.created_at
            self._jobs[job_id] = job
            return self._copy(job)

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._copy(job) if job else None

    def list(self) -> list[JobState]:
        with self._lock:
            return [self._copy(job) for job in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def mark_job(self, job_id: str, status: str, error: str = "") -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = status
            job.error = error
            job.updated_at = now_iso()

    def start_step(self, job_id: str, step_key: str, detail: str = "") -> None:
        with self._lock:
            job = self._jobs[job_id]
            step = self._step(job, step_key)
            step.status = "running"
            step.detail = detail
            step.started_at = now_iso()
            step.ended_at = None
            job.status = "running"
            job.updated_at = step.started_at

    def complete_step(self, job_id: str, step_key: str, detail: str = "") -> None:
        with self._lock:
            job = self._jobs[job_id]
            step = self._step(job, step_key)
            step.status = "completed"
            step.detail = detail
            step.ended_at = now_iso()
            job.updated_at = step.ended_at

    def fail_step(self, job_id: str, step_key: str, error: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            step = self._step(job, step_key)
            step.status = "failed"
            step.detail = error
            step.ended_at = now_iso()
            job.status = "failed"
            job.error = error
            job.updated_at = step.ended_at

    def set_artifact(self, job_id: str, key: str, value: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.artifacts[key] = value
            job.updated_at = now_iso()

    def set_result(self, job_id: str, transcript: str | None = None, summary: str | None = None) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if transcript is not None:
                job.transcript = transcript
            if summary is not None:
                job.summary = summary
            job.updated_at = now_iso()

    def to_dict(self, job: JobState) -> dict[str, Any]:
        return asdict(job)

    def _step(self, job: JobState, step_key: str) -> StepState:
        return next(step for step in job.steps if step.key == step_key)

    def _copy(self, job: JobState) -> JobState:
        return JobState(
            id=job.id,
            filename=job.filename,
            status=job.status,
            created_at=job.created_at,
            updated_at=job.updated_at,
            steps=[StepState(**asdict(step)) for step in job.steps],
            artifacts=dict(job.artifacts),
            transcript=job.transcript,
            summary=job.summary,
            error=job.error,
        )


store = JobStore()

