from __future__ import annotations

import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.job_store import store
from app.pipeline import run_pipeline


config.RUNS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MOV ASR Summary Pipeline")
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/jobs")
def list_jobs() -> dict[str, object]:
    return {"jobs": [store.to_dict(job) for job in store.list()]}


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)) -> dict[str, object]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mov", ".mp4", ".m4v", ".qt"}:
        raise HTTPException(status_code=400, detail="Upload a MOV-compatible video file.")

    job_id = uuid.uuid4().hex[:12]
    run_dir = config.RUNS_DIR / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / f"input{suffix}"

    with input_path.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    job = store.create(job_id, file.filename or input_path.name)
    store.set_artifact(job_id, "input_video", str(input_path))
    executor.submit(run_pipeline, job_id, input_path, run_dir)
    return store.to_dict(store.get(job_id) or job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return store.to_dict(job)


@app.get("/api/jobs/{job_id}/artifacts/{artifact_key}")
def get_artifact(job_id: str, artifact_key: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    path = job.artifacts.get(artifact_key)
    if not path:
        raise HTTPException(status_code=404, detail="Artifact not found")
    artifact = Path(path)
    if not artifact.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing")
    return FileResponse(artifact)


app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIR), name="assets")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")
