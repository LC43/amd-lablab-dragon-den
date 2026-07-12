from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, HttpUrl

from app.caption import caption_looks_incomplete
from app.config import Config
from app.extractor import Extractor
from app.logger import logger, setup_logger
from app.pipeline import Pipeline
from app.styles import get_style_names, get_style_profiles
from app.utils import ensure_dir, load_json, save_json


BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")


class JobExecutor(Protocol):
    def submit(self, fn, *args, **kwargs): ...


@dataclass(frozen=True)
class WebParams:
    project_root: Path
    web_dir: Path
    assets_dir: Path
    job_dir: Path
    config_factory: Any = Config.from_env

    @classmethod
    def defaults(cls, project_root: Path | None = None) -> WebParams:
        root = project_root or Path(__file__).resolve().parent.parent
        return cls(
            project_root=root,
            web_dir=root / "htdocs",
            assets_dir=root / "assets",
            job_dir=root / "web_jobs",
        )


class JobRequest(BaseModel):
    video_url: HttpUrl
    styles: list[str] = Field(default_factory=lambda: ["formal"])


class JobCreated(BaseModel):
    job_id: str
    status: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_path(job_dir: Path, job_id: str) -> Path:
    return job_dir / f"{job_id}.json"


def read_job(job_dir: Path, job_id: str) -> dict[str, Any] | None:
    data = load_json(job_path(job_dir, job_id))
    return data if isinstance(data, dict) else None


def write_job(job_dir: Path, job: dict[str, Any]) -> None:
    ensure_dir(job_dir)
    save_json(job_path(job_dir, job["job_id"]), job)


def normalize_styles(styles: list[str]) -> list[str]:
    allowed = set(get_style_names())
    normalized = []
    for style in styles or ["formal"]:
        if style not in allowed:
            raise HTTPException(status_code=422, detail=f"Unknown style: {style}")
        if style not in normalized:
            normalized.append(style)
    return normalized


def build_commentary_timeline(
    captions: dict[str, str],
    styles: list[str],
    duration: float,
) -> list[dict[str, Any]]:
    lines = [
        {"speaker": "Dragon A", "style": style, "text": captions[style]}
        for style in styles
        if captions.get(style) and not caption_looks_incomplete(captions[style])
    ]
    if not lines:
        return []

    safe_duration = max(float(duration or 0), 1.0)
    intro_offset = min(1.0, safe_duration * 0.15)
    usable_duration = max(safe_duration - intro_offset, 0.5)
    slot = usable_duration / len(lines)
    bubble_length = min(7.0, max(0.75, slot * 0.82))

    timeline = []
    for index, line in enumerate(lines):
        start = intro_offset + index * slot
        start = min(start, max(safe_duration - 0.25, 0))
        end = min(start + bubble_length, safe_duration)
        if end <= start:
            start = max(0, safe_duration - 0.75)
            end = safe_duration
        timeline.append({
            "start": round(start, 2),
            "end": round(end, 2),
            **line,
        })
    return timeline


def create_app(
    params: WebParams | None = None,
    executor: JobExecutor | None = None,
) -> FastAPI:
    setup_logger()
    params = params or WebParams.defaults()
    executor = executor or ThreadPoolExecutor(max_workers=1)
    jobs_lock = Lock()
    web_app = FastAPI(title="Dragon Commentary Studio")

    def update_job(job_id: str, **updates: Any) -> dict[str, Any]:
        with jobs_lock:
            job = read_job(params.job_dir, job_id)
            if job is None:
                raise KeyError(job_id)
            job.update(updates)
            job["updated_at"] = utc_now()
            write_job(params.job_dir, job)
            return job

    def add_job_step(job_id: str, message: str) -> None:
        with jobs_lock:
            job = read_job(params.job_dir, job_id)
            if job is None:
                raise KeyError(job_id)
            step = {"time": utc_now(), "message": message}
            job.setdefault("steps", []).append(step)
            job["progress"] = message
            job["updated_at"] = step["time"]
            write_job(params.job_dir, job)

    def run_job(job_id: str) -> None:
        job = read_job(params.job_dir, job_id)
        if job is None:
            return

        try:
            update_job(job_id, status="running", progress="Starting")
            add_job_step(job_id, "Loading configuration")
            config = params.config_factory()
            def progress_callback(message: str, updates: dict[str, Any] | None = None) -> None:
                add_job_step(job_id, message)
                if updates:
                    update_job(job_id, **updates)

            add_job_step(
                job_id,
                "Creating pipeline: "
                f"vision={getattr(config, 'vision_model', 'unknown')}, "
                f"captions={getattr(config, 'llm_model', 'unknown')}",
            )
            import inspect
            try:
                sig = inspect.signature(Pipeline.__init__)
                has_progress = "progress_callback" in sig.parameters
            except Exception:
                has_progress = False

            if has_progress:
                pipeline = Pipeline(config, progress_callback=progress_callback)
            else:
                pipeline = Pipeline(config)
            task = {
                "task_id": job_id,
                "video_url": job["video_url"],
                "styles": job["styles"],
            }

            result = pipeline.process_task(
                task,
                progress=progress_callback,
            )
            add_job_step(job_id, "Resolving cached video path")
            video_path = pipeline.downloader.cached_path(job["video_url"])
            duration = 0.0
            if video_path.exists():
                add_job_step(job_id, "Reading video duration")
                duration = Extractor(config.work_dir).get_duration(video_path)

            captions = result.get("captions", {})
            add_job_step(job_id, "Building timed dragon commentary")
            commentary = build_commentary_timeline(captions, job["styles"], duration)
            update_job(
                job_id,
                status="completed",
                progress="Complete",
                captions=captions,
                commentary=commentary,
                duration=duration,
                video_ready=video_path.exists(),
                canonical=result.get("canonical", {}),
                frames=result.get("frames", []),
            )
        except TimeoutError as exc:
            logger.error("Web job %s timed out: %s", job_id, exc)
            try:
                add_job_step(job_id, f"Timed out: {exc}")
            finally:
                update_job(job_id, status="failed", progress="Timed out", error=str(exc))
        except Exception as exc:
            logger.exception("Web job %s failed", job_id)
            try:
                add_job_step(job_id, f"Failed: {exc}")
            finally:
                update_job(job_id, status="failed", progress="Failed", error=str(exc))

    @web_app.post("/api/jobs", response_model=JobCreated)
    def create_job(request: JobRequest) -> JobCreated:
        styles = normalize_styles(request.styles)
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "progress": "Queued",
            "video_url": str(request.video_url),
            "styles": styles,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "captions": {},
            "commentary": [],
            "steps": [{"time": utc_now(), "message": "Queued"}],
            "video_ready": False,
        }
        with jobs_lock:
            write_job(params.job_dir, job)
        executor.submit(run_job, job_id)
        return JobCreated(job_id=job_id, status=job["status"])

    @web_app.get("/api/dragons")
    def get_dragons() -> list[dict[str, Any]]:
        profiles = get_style_profiles()
        for profile in profiles:
            img = profile.get("profile_image", "")
            if img:
                profile["profile_image"] = BASE_URL + img
            animations = profile.get("animations", [])
            if animations:
                profile["animations"] = [
                    [BASE_URL + frame for frame in anim_set]
                    for anim_set in animations
                ]
        return profiles

    @web_app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = read_job(params.job_dir, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.get("video_ready"):
            job["playback_url"] = f"{BASE_URL}/api/jobs/{job_id}/video"
        return job

    @web_app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        job = read_job(params.job_dir, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")

        config = params.config_factory()
        pipeline = Pipeline(config)
        video_path = pipeline.downloader.cached_path(job["video_url"])
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Video is not ready")
        return FileResponse(video_path, media_type="video/mp4")

    @web_app.get("/@fs/{file_path:path}", response_class=PlainTextResponse)
    def read_project_marker(file_path: str) -> str:
        path = Path("/") / file_path
        try:
            resolved = path.resolve()
            resolved.relative_to(params.project_root)
        except ValueError:
            raise HTTPException(status_code=404, detail="File not found")

        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return resolved.read_text()

    work_dir = params.project_root / "work"
    ensure_dir(work_dir)
    web_app.mount("/work", StaticFiles(directory=work_dir), name="work")

    if params.assets_dir.exists():
        web_app.mount("/assets", StaticFiles(directory=params.assets_dir), name="assets")
    if params.web_dir.exists():
        web_app.mount("/", StaticFiles(directory=params.web_dir, html=True), name="web")

    return web_app


app = create_app()
