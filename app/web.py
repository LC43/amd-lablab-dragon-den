from __future__ import annotations

import os
import random
import re
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, HttpUrl

from app.caption import DragonBCaptionGenerator, caption_looks_incomplete, sanitize_quick_chat_reply
from app.config import Config
from app.downloader import Downloader
from app.extractor import Extractor
from app.logger import logger, setup_logger
from app.pipeline import Pipeline
from app.styles import StyleDefinition, get_style_by_key, get_style_names, get_style_profiles
from app.utils import ensure_dir, load_json, save_json


BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")
IP_SUBMISSIONS_PER_HOUR = int(os.environ.get("IP_SUBMISSIONS_PER_HOUR", "10"))
IP_ACTIVE_JOB_LIMIT = int(os.environ.get("IP_ACTIVE_JOB_LIMIT", "2"))
GLOBAL_ACTIVE_JOB_LIMIT = int(os.environ.get("GLOBAL_ACTIVE_JOB_LIMIT", "8"))
RATE_LIMIT_WINDOW_SEC = 3600
MAX_JOB_ATTEMPTS = 3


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
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=16, max_length=64)
    video_url: HttpUrl
    styles: list[str] = Field(default_factory=lambda: ["formal"])
    use_lora: bool = False
    unrepeated_topic: bool = False
    phase_a_only: bool = False


class JobCreated(BaseModel):
    job_id: str
    status: str


class QuickChatReplyRequest(BaseModel):
    source_style: str
    source_text: str = Field(min_length=1, max_length=500)
    reply_style: str


class QuickChatReplyResponse(BaseModel):
    style: str
    text: str
    reply_to_text: str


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


def find_job_by_request_id(job_dir: Path, request_id: str) -> dict[str, Any] | None:
    if not job_dir.exists():
        return None
    for path in job_dir.glob("*.json"):
        job = load_json(path)
        if isinstance(job, dict) and job.get("request_id") == request_id:
            return job
    return None


def fallback_captions(styles: list[str]) -> dict[str, str]:
    messages = {
        "formal": "This video clip could not be processed into a reliable caption.",
        "sarcastic": "The video apparently chose mystery over cooperation.",
        "humorous_tech": "The caption pipeline hit an exception before shipping a usable build.",
        "humorous_non_tech": "This clip refused to play along, so the caption took a rain check.",
    }
    return {style: messages.get(style, messages["formal"]) for style in styles}


def normalize_styles(styles: list[str]) -> list[str]:
    allowed = set(get_style_names())
    normalized = []
    for style in styles or ["formal"]:
        if style not in allowed:
            raise HTTPException(status_code=422, detail=f"Unknown style: {style}")
        if style not in normalized:
            normalized.append(style)
    return normalized


def _clean_message_list(messages: Any) -> list[str]:
    if not isinstance(messages, list):
        return []
    return [
        message.strip()
        for message in messages
        if isinstance(message, str) and message.strip()
    ]


def load_quick_chat_messages(assets_dir: Path) -> dict[str, dict[str, list[str]]]:
    quick_chat_path = assets_dir / "dragons" / "quick_chat" / "modal_quick_chat.json"
    data = load_json(quick_chat_path)
    styles = get_style_names()
    if not isinstance(data, dict):
        return {
            style: {"introductions": [], "messages": []}
            for style in styles
        }

    messages_by_style: dict[str, dict[str, list[str]]] = {}
    for style in styles:
        style_data = data.get(style, {})
        if isinstance(style_data, dict):
            introductions = _clean_message_list(style_data.get("introduction"))
            messages = _clean_message_list(style_data.get("waiting"))
        else:
            introductions = []
            messages = _clean_message_list(style_data)
        messages_by_style[style] = {
            "introductions": introductions,
            "messages": messages,
        }
    return messages_by_style


def sample_quick_chat_messages(
    messages_by_style: dict[str, dict[str, list[str]]],
    limit: int,
) -> dict[str, dict[str, list[str]]]:
    sampled = {}
    for style in get_style_names():
        style_messages = messages_by_style.get(style, {})
        introductions = style_messages.get("introductions", [])
        messages = style_messages.get("messages", [])
        introduction_count = min(limit, len(introductions))
        message_count = min(limit, len(messages))
        sampled[style] = {
            "introductions": random.sample(introductions, introduction_count) if introduction_count else [],
            "messages": random.sample(messages, message_count) if message_count else [],
        }
    return sampled


def fallback_quick_chat_reply(style: StyleDefinition) -> str:
    if style.canned_responses:
        response = random.choice(style.canned_responses)
    elif style.key == "sarcastic":
        response = "Naturally, the waiting room has developed a plot arc."
    elif style.key == "humorous_tech":
        response = "Queued, threaded, and somehow still spiritually blocking."
    elif style.key == "humorous_non_tech":
        response = "I brought snacks for the suspense."
    else:
        response = "Acknowledged. I will continue observing while processing proceeds."
    return sanitize_quick_chat_reply(response) or "I will continue observing."


def normalize_quick_chat_copy_text(text: str) -> str:
    cleaned = sanitize_quick_chat_reply(text, max_words=500, max_chars=2000)
    cleaned = cleaned.strip().strip('"\'')
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.rstrip(".,!?;:")
    return cleaned.casefold()


def quick_chat_reply_copies_source(reply_text: str, source_text: str) -> bool:
    reply_normalized = normalize_quick_chat_copy_text(reply_text)
    source_normalized = normalize_quick_chat_copy_text(source_text)
    return bool(reply_normalized and source_normalized and reply_normalized == source_normalized)


def dedupe_frame_reactions(reactions: list[Any]) -> list[Any]:
    deduped = []
    seen = set()
    for reaction in reactions:
        if not isinstance(reaction, dict):
            deduped.append(reaction)
            continue
        key = (
            reaction.get("frame_id"),
            reaction.get("style"),
            reaction.get("time"),
            reaction.get("text"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(reaction)
    return deduped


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
    quota_lock = Lock()
    submission_times: dict[str, deque[float]] = defaultdict(deque)
    active_by_ip: dict[str, int] = defaultdict(int)
    job_clients: dict[str, str] = {}
    active_total = 0
    cancel_events: dict[str, Event] = {}
    cancel_events_lock = Lock()
    web_app = FastAPI(title="Dragon Commentary Studio")

    def reserve_job(client_ip: str) -> None:
        nonlocal active_total
        now = time.monotonic()
        cutoff = now - RATE_LIMIT_WINDOW_SEC
        with quota_lock:
            history = submission_times[client_ip]
            while history and history[0] < cutoff:
                history.popleft()
            if len(history) >= IP_SUBMISSIONS_PER_HOUR:
                raise HTTPException(status_code=429, detail="Submission quota exceeded")
            if active_by_ip[client_ip] >= IP_ACTIVE_JOB_LIMIT:
                raise HTTPException(status_code=429, detail="Too many active jobs for this IP")
            if active_total >= GLOBAL_ACTIVE_JOB_LIMIT:
                raise HTTPException(status_code=503, detail="Job queue is full")
            history.append(now)
            active_by_ip[client_ip] += 1
            active_total += 1

    def release_job(client_ip: str) -> None:
        nonlocal active_total
        with quota_lock:
            active_by_ip[client_ip] = max(0, active_by_ip[client_ip] - 1)
            active_total = max(0, active_total - 1)

    def update_job(job_id: str, **updates: Any) -> dict[str, Any]:
        with jobs_lock:
            job = read_job(params.job_dir, job_id)
            if job is None:
                raise KeyError(job_id)
            if "captions" in updates:
                updates = {
                    **updates,
                    "captions": {
                        **job.get("captions", {}),
                        **updates.get("captions", {}),
                    },
                }
            if "validation_events" in updates:
                incoming_events = updates.get("validation_events") or []
                if not isinstance(incoming_events, list):
                    incoming_events = [incoming_events]
                updates = {
                    **updates,
                    "validation_events": [
                        *job.get("validation_events", []),
                        *incoming_events,
                    ],
                }
            if "frame_reactions" in updates:
                incoming_reactions = updates.get("frame_reactions") or []
                if not isinstance(incoming_reactions, list):
                    incoming_reactions = [incoming_reactions]
                updates = {
                    **updates,
                    "frame_reactions": dedupe_frame_reactions([
                        *job.get("frame_reactions", []),
                        *incoming_reactions,
                    ]),
                }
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
        with quota_lock:
            client_ip = job_clients.get(job_id, "unknown")

        started = time.monotonic()
        total_timeout = 600
        last_error = ""
        pipeline = None

        try:
            base_config = params.config_factory()
            total_timeout = int(getattr(base_config, "max_total_duration_sec", total_timeout))
            update_job(job_id, status="running", progress="Starting")
            for attempt in range(1, MAX_JOB_ATTEMPTS + 1):
                remaining = total_timeout - (time.monotonic() - started)
                if remaining <= 0:
                    last_error = f"Job exceeded maximum runtime of {total_timeout}s"
                    break

                update_job(job_id, attempt=attempt, progress=f"Attempt {attempt} of {MAX_JOB_ATTEMPTS}")
                add_job_step(job_id, f"Starting attempt {attempt} of {MAX_JOB_ATTEMPTS}")
                config = replace(base_config, max_total_duration_sec=max(1, int(remaining))) if isinstance(base_config, Config) else base_config
                try:
                    config.use_lora = job.get("use_lora", False)
                    config.unrepeated_topic = job.get("unrepeated_topic", False)
                    config.enable_frame_reactions = True
                    config.emit_validation_events = True
                    config.max_total_duration_sec = max(1, int(remaining))
                except AttributeError:
                    pass

                def progress_callback(message: str, updates: dict[str, Any] | None = None) -> None:
                    add_job_step(job_id, message)
                    if updates:
                        update_job(job_id, **updates)

                try:
                    add_job_step(job_id, "Loading configuration")
                    import inspect
                    try:
                        has_progress = "progress_callback" in inspect.signature(Pipeline.__init__).parameters
                    except Exception:
                        has_progress = False
                    pipeline = Pipeline(config, progress_callback=progress_callback) if has_progress else Pipeline(config)
                    with cancel_events_lock:
                        cancel = getattr(pipeline, "cancel_event", None)
                        if cancel is not None:
                            cancel_events[job_id] = cancel
                    cancel = getattr(pipeline, "cancel_event", None)
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("Job cancelled")
                    result = pipeline.process_task(
                        {
                            "task_id": job_id,
                            "video_url": job["video_url"],
                            "styles": job["styles"],
                            "phase_a_only": job.get("phase_a_only", False),
                        },
                        progress=progress_callback,
                    )
                    video_path = pipeline.downloader.cached_path(job["video_url"])
                    duration = 0.0
                    if video_path.exists():
                        add_job_step(job_id, "Reading video duration")
                        duration = Extractor(config.work_dir).get_duration(video_path)
                    captions = result.get("captions", {})
                    commentary = build_commentary_timeline(captions, job["styles"], duration)
                    is_phase_a = job.get("phase_a_only", False)
                    update_job(
                        job_id,
                        status="completed",
                        progress="Phase A complete" if is_phase_a else "Complete",
                        captions=captions,
                        commentary=commentary,
                        duration=duration,
                        video_ready=video_path.exists(),
                        canonical=result.get("canonical", {}),
                        frames=result.get("frames", []),
                        frame_reactions=result.get("frame_reactions", []),
                        frame_observations=result.get("frame_observations", []),
                        fallback_used=False,
                        error=None,
                    )
                    return
                except Exception as exc:
                    last_error = str(exc)
                    logger.exception("Web job %s attempt %d failed", job_id, attempt)
                    add_job_step(job_id, f"Attempt {attempt} failed: {exc}")
                    if attempt < MAX_JOB_ATTEMPTS and time.monotonic() - started < total_timeout:
                        add_job_step(job_id, "Retrying shortly")

            captions = fallback_captions(job["styles"])
            add_job_step(job_id, "Using local fallback commentary")
            update_job(
                job_id,
                status="completed",
                progress="Complete with fallback",
                captions=captions,
                commentary=build_commentary_timeline(captions, job["styles"], 8.0),
                duration=0.0,
                video_ready=False,
                canonical={},
                frames=[],
                fallback_used=True,
                error=last_error or "Processing attempts exhausted",
            )
        except Exception as exc:
            logger.exception("Web job %s failed before processing attempts completed", job_id)
            captions = fallback_captions(job["styles"])
            try:
                add_job_step(job_id, f"Using local fallback after error: {exc}")
                update_job(
                    job_id,
                    status="completed",
                    progress="Complete with fallback",
                    captions=captions,
                    commentary=build_commentary_timeline(captions, job["styles"], 8.0),
                    duration=0.0,
                    video_ready=False,
                    canonical={},
                    frames=[],
                    fallback_used=True,
                    error=str(exc),
                )
            except Exception:
                logger.exception("Web job %s could not persist fallback result", job_id)
        finally:
            with cancel_events_lock:
                cancel_events.pop(job_id, None)
            release_job(client_ip)
            with quota_lock:
                job_clients.pop(job_id, None)

    @web_app.get("/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @web_app.post("/api/jobs", response_model=JobCreated)
    def create_job(job_request: JobRequest, request: Request) -> JobCreated:
        styles = normalize_styles(job_request.styles)
        video_url = str(job_request.video_url)
        with jobs_lock:
            existing = find_job_by_request_id(params.job_dir, job_request.request_id)
        if existing is not None:
            return JobCreated(job_id=existing["job_id"], status=existing["status"])
        try:
            admission_config = params.config_factory()
            allow_local_network = bool(getattr(admission_config, "allow_local_network_videos", False))
            if allow_local_network:
                try:
                    Downloader.validate_url(video_url, allow_local_network=True)
                except TypeError:
                    Downloader.validate_url(video_url)
            else:
                Downloader.validate_url(video_url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        client_ip = request.client.host if request.client else "unknown"
        job_id = ""
        try:
            with jobs_lock:
                existing = find_job_by_request_id(params.job_dir, job_request.request_id)
                if existing is not None:
                    return JobCreated(job_id=existing["job_id"], status=existing["status"])
                reserve_job(client_ip)
                job_id = uuid.uuid4().hex[:12]
                job = {
                    "job_id": job_id,
                    "request_id": job_request.request_id,
                    "status": "queued",
                    "progress": "Queued",
                    "video_url": video_url,
                    "styles": styles,
                    "use_lora": job_request.use_lora,
                    "unrepeated_topic": job_request.unrepeated_topic,
                    "phase_a_only": job_request.phase_a_only,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "captions": {},
                    "commentary": [],
                    "validation_events": [],
                    "frame_reactions": [],
                    "steps": [{"time": utc_now(), "message": "Queued"}],
                    "video_ready": False,
                    "attempt": 0,
                    "max_attempts": MAX_JOB_ATTEMPTS,
                    "fallback_used": False,
                }
                write_job(params.job_dir, job)
            with quota_lock:
                job_clients[job_id] = client_ip
            executor.submit(run_job, job_id)
        except Exception:
            if job_id:
                release_job(client_ip)
            with quota_lock:
                job_clients.pop(job_id, None)
            with jobs_lock:
                if job_id:
                    job_path(params.job_dir, job_id).unlink(missing_ok=True)
            raise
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

    @web_app.get("/api/dragons/quick-chat")
    def get_dragon_quick_chat(
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, dict[str, list[str]]]:
        messages = load_quick_chat_messages(params.assets_dir)
        return sample_quick_chat_messages(messages, limit)

    @web_app.post("/api/dragons/quick-chat/reply", response_model=QuickChatReplyResponse)
    def create_dragon_quick_chat_reply(
        request: QuickChatReplyRequest,
    ) -> QuickChatReplyResponse | Response:
        source_style = get_style_by_key(request.source_style)
        reply_style = get_style_by_key(request.reply_style)
        if source_style is None:
            raise HTTPException(status_code=422, detail=f"Unknown style: {request.source_style}")
        if reply_style is None:
            raise HTTPException(status_code=422, detail=f"Unknown style: {request.reply_style}")
        if source_style.key == reply_style.key:
            raise HTTPException(status_code=422, detail="Reply style must differ from source style")

        source_text = request.source_text.strip()
        if not source_text:
            raise HTTPException(status_code=422, detail="Source text is required")

        config = params.config_factory()
        generator = DragonBCaptionGenerator(
            backend=config.llm_backend,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            model=config.llm_model,
            lora_models=config.lora_models,
            use_lora=config.use_lora,
        )

        MAX_REPLY_RETRIES = 3
        text = None
        for attempt in range(MAX_REPLY_RETRIES):
            try:
                candidate = generator.generate_quick_chat_reply(source_style, source_text, reply_style)
            except Exception as exc:
                logger.warning(
                    "Quick-chat reply attempt %d/%d failed: %s",
                    attempt + 1, MAX_REPLY_RETRIES, exc,
                )
                continue

            if quick_chat_reply_copies_source(candidate, source_text):
                logger.info(
                    "Quick-chat reply attempt %d/%d copies source, retrying",
                    attempt + 1, MAX_REPLY_RETRIES,
                )
                continue

            text = candidate
            break

        if text is None:
            text = fallback_quick_chat_reply(reply_style)
            if quick_chat_reply_copies_source(text, source_text):
                return Response(status_code=204)

        return QuickChatReplyResponse(
            style=reply_style.key,
            text=text,
            reply_to_text=source_text,
        )

    @web_app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str) -> dict[str, str]:
        job = read_job(params.job_dir, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] in ("completed", "cancelled", "failed"):
            return {"status": job["status"], "detail": "Job already finished"}
        with cancel_events_lock:
            cancel = cancel_events.get(job_id)
            if cancel is not None:
                cancel.set()
        update_job(job_id, status="cancelled", progress="Cancelled")
        return {"status": "cancelled", "detail": "Job cancelled"}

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

    work_dir = params.project_root / "work"
    ensure_dir(work_dir)
    web_app.mount("/work", StaticFiles(directory=work_dir), name="work")

    if params.assets_dir.exists():
        web_app.mount("/assets", StaticFiles(directory=params.assets_dir), name="assets")
    if params.web_dir.exists():
        web_app.mount("/", StaticFiles(directory=params.web_dir, html=True), name="web")

    return web_app


app = create_app()
