from __future__ import annotations

import concurrent.futures
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any, Callable, Optional

from app.cache import DiskCache
from app.caption import DragonBCaptionGenerator
from app.config import Config
from app.downloader import Downloader
from app.extractor import Extractor
from app.logger import logger
from app.merger import merge_observations
from app.sampler import adaptive_sample
from app.scenes import detect_scenes_histogram
from app.styles import get_style_by_key
from app.validator import CaptionValidator
from app.vision import DragonAVision
from app.whisper import AudioTranscriber


class Pipeline:
    @staticmethod
    def frame_timestamp(frame_id: str, fps: float) -> float:
        match = re.search(r"(\d+)$", frame_id)
        frame_index = int(match.group(1)) if match else 0
        return max(frame_index - 1, 0) / fps

    def __init__(
        self,
        config: Config,
        progress_callback: Optional[Callable[..., None]] = None,
    ):
        self.config = config
        self.cancel_event = Event()
        self.cache = DiskCache(config.cache_dir, enabled=config.enable_caching)
        self.downloader = Downloader(
            config.cache_dir,
            retries=config.download_retries,
            timeout=config.download_timeout,
            max_bytes=config.max_download_bytes,
            cancel_event=self.cancel_event,
            allow_local_network=config.allow_local_network_videos,
        )
        self.extractor = Extractor(config.work_dir, cancel_event=self.cancel_event)
        self.vision = DragonAVision(
            backend=config.vision_backend,
            api_key=config.vision_api_key,
            base_url=config.vision_base_url,
            model=config.vision_model,
            review_model=config.vision_review_model,
            cache=self.cache,
            detail=config.vision_detail,
        )
        self.transcriber = AudioTranscriber(
            model_name=config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
            cache=self.cache,
        )
        validator = None
        if config.validation_enabled:
            validator = CaptionValidator(
                backend=config.validation_backend,
                api_key=config.validation_api_key,
                base_url=config.validation_base_url,
                model=config.validation_model,
                min_score=config.validation_min_score,
                progress_callback=progress_callback,
            )
        self.caption_gen = DragonBCaptionGenerator(
            backend=config.llm_backend,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            model=config.llm_model,
            validator=validator,
            revision_attempts=config.caption_revision_attempts,
            lora_models=config.lora_models,
            use_lora=config.use_lora,
            unrepeated_topic=config.unrepeated_topic,
            emit_validation_events=config.emit_validation_events,
            caption_workers=config.max_workers,
        )
        logger.info(
            "Pipeline models configured: vision=%s/%s caption=%s/%s validation=%s/%s whisper=%s",
            config.vision_backend,
            config.vision_model,
            config.llm_backend,
            config.llm_model,
            config.validation_backend if config.validation_enabled else "disabled",
            config.validation_model if config.validation_enabled else "",
            config.whisper_model,
        )

    def process_task(
        self,
        task: dict,
        progress: Callable[..., None] | None = None,
        total_task_count: int = 1,
        batch_started_at: float | None = None,
    ) -> dict:
        video_url = task.get("video_url", task.get("url", ""))
        task_id = task.get("task_id", task.get("id", video_url[:40]))
        requested_styles = task.get("styles")
        logger.info("Processing task %s", task_id)

        def step(message: str, updates: dict[str, Any] | None = None) -> None:
            logger.info("Task %s step: %s", task_id, message)
            if progress:
                import inspect
                try:
                    params = list(inspect.signature(progress).parameters.values())
                    has_two = len(params) >= 2 or any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
                except Exception:
                    has_two = False
                if has_two:
                    progress(message, updates)
                else:
                    progress(message)

        cache_key = f"task_result_{self.cache_key_for_task(task)}"
        cached = self.cache.get_json(cache_key)
        if cached is not None:
            step("Using cached caption result")
            return cached

        start_time = time.time()
        start_monotonic = time.monotonic()
        timeout = self.config.max_total_duration_sec

        def _run() -> dict:
            step("Downloading video")
            video_path = self.downloader.download(video_url)
            step(f"Video ready: {video_path.name}")

            def extract_frames():
                step("Extracting video frames")
                return self.extractor.extract_frames(
                    video_path,
                    self.config.work_dir / "frames" / Path(video_path).stem,
                    fps=self.config.fps,
                    max_frames=self.config.max_frames,
                    scale=self.config.frame_scale,
                    qscale=self.config.frame_quality,
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                frame_future = pool.submit(extract_frames)
                frames = frame_future.result()
            step(f"Extracted {len(frames)} frame(s)")
            transcript = ""
            step("Audio parsing disabled")

            step("Detecting scene changes")
            scene_indices = detect_scenes_histogram(frames, self.config.scene_threshold)
            step(f"Detected {len(scene_indices)} scene marker(s)")

            step("Selecting representative frames")
            sampled_frames = adaptive_sample(
                frames,
                scene_indices,
                self.config.max_vision_frames,
            )
            frame_urls = [f"/work/frames/{Path(video_path).stem}/{f.name}" for f in sampled_frames]
            step(f"Selected {len(sampled_frames)} frame(s) for vision", updates={"frames": frame_urls})

            # Audio parsing is disabled for the competition path; run visual analysis only.
            step(
                f"Running one vision batch for {len(sampled_frames)} frame(s) "
                f"with {self.config.vision_backend}/{self.config.vision_model}"
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                vision_future = pool.submit(self.vision.analyze_frames_detailed, sampled_frames)
                detailed = vision_future.result()
                vision_results = [detailed["canonical"]]
                frame_observations = detailed["frame_observations"]

            step(f"Vision returned {len(vision_results)} result(s)")

            step("Merging visual observations")
            canonical = merge_observations(vision_results, transcript)
            step("Visual observations merged", updates={"canonical": canonical})

            selected_styles = [style for style in (requested_styles or []) if style]
            frame_reactions: list[dict[str, Any]] = []
            if self.config.enable_frame_reactions and selected_styles and frame_observations:
                def react(item: dict[str, Any]) -> dict[str, Any]:
                    style = random.choice(selected_styles)
                    frame_id = item["frame_id"]
                    text = self.caption_gen.generate_frame_reaction(
                        item["observation"], style, merged_context=canonical,
                    )
                    style_def = get_style_by_key(style)
                    return {
                        "type": "frame_reaction",
                        "frame": item["frame"],
                        "frame_id": frame_id,
                        "time": self.frame_timestamp(frame_id, self.config.fps),
                        "style": style,
                        "dragon_name": (style_def.character_name or style_def.name) if style_def else style,
                        "text": text,
                    }

                # Fork: generate frame reactions in parallel and stream results
                with ThreadPoolExecutor(max_workers=len(frame_observations)) as reaction_pool:
                    reaction_futures = [reaction_pool.submit(react, item) for item in frame_observations]
                    for future in concurrent.futures.as_completed(reaction_futures):
                        try:
                            reaction = future.result()
                            if reaction["text"]:
                                frame_reactions.append(reaction)
                                step("Frame reaction ready", updates={"frame_reactions": [reaction]})
                        except Exception as exc:
                            logger.warning("Frame reaction failed; continuing job: %s", exc)

            phase_a_only = task.get("phase_a_only", False)
            if phase_a_only:
                step("Phase A only — skipping caption generation")
                captions = {}
            else:
                phase_b_started_at = batch_started_at if batch_started_at is not None else start_monotonic
                elapsed = time.monotonic() - phase_b_started_at
                task_count = max(1, int(total_task_count or 1))
                phase_b_remaining = max(0.0, float(timeout) - elapsed - 30.0)
                phase_b_budget = phase_b_remaining / task_count
                phase_b_deadline = time.monotonic() + phase_b_budget
                step(
                    f"Generating styled captions with "
                    f"{self.config.llm_backend}/{self.config.llm_model}"
                )
                captions = self.caption_gen.generate_all(
                    canonical,
                    requested_styles,
                    progress=step,
                    phase_b_deadline=phase_b_deadline,
                )
                step(f"Generated {len(captions)} caption(s)")

            result = {
                "task_id": task_id,
                "captions": captions,
                "canonical": canonical,
                "frames": [f"/work/frames/{Path(video_path).stem}/{f.name}" for f in sampled_frames],
                "frame_reactions": sorted(frame_reactions, key=lambda item: item["time"]),
                "frame_observations": [
                    {"frame_id": obs["frame_id"], "observation": obs["observation"]}
                    for obs in frame_observations
                ],
            }

            self.cache.set_json(cache_key, result)
            logger.info("Task %s complete in %.1fs", task_id, time.time() - start_time)
            return result

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            elapsed = time.time() - start_time
            self.cancel_event.set()
            future.cancel()
            logger.error(
                "Task %s timed out after %.1fs (limit %ds)",
                task_id, elapsed, timeout,
            )
            raise TimeoutError(
                f"Task {task_id} exceeded maximum runtime of {timeout}s"
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def cache_key_for_task(self, task: dict) -> str:
        payload = {
            "task_id": task.get("task_id", task.get("id", "")),
            "video_url": task.get("video_url", task.get("url", "")),
            "styles": task.get("styles", []),
            "vision_model": self.config.vision_model,
            "llm_model": self.config.llm_model,
            "validation_model": self.config.validation_model if self.config.validation_enabled else "",
            "max_vision_frames": self.config.max_vision_frames,
            "phase_a_only": task.get("phase_a_only", False),
            "enable_frame_reactions": self.config.enable_frame_reactions,
        }
        import hashlib

        encoded = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(encoded.encode()).hexdigest()[:16]

    def run(self, tasks: list[dict]) -> list[dict]:
        results = []
        total_task_count = max(1, len(tasks))
        batch_started_at = time.monotonic()
        for task in tasks:
            try:
                result = self.process_task(
                    task,
                    total_task_count=total_task_count,
                    batch_started_at=batch_started_at,
                )
                results.append(result)
            except Exception as e:
                logger.error("Task failed: %s", e)
                task_id = task.get("task_id", task.get("id", "unknown"))
                styles = task.get("styles") or [
                    "formal",
                    "sarcastic",
                    "humorous_tech",
                    "humorous_non_tech",
                ]
                results.append({
                    "task_id": task_id,
                    "captions": self._fallback_captions(styles),
                })
        return results

    def _fallback_captions(self, styles: list[str]) -> dict[str, str]:
        messages = {
            "formal": "This video clip could not be processed into a reliable caption.",
            "sarcastic": "The video apparently chose mystery over cooperation.",
            "humorous_tech": "The caption pipeline hit an exception before shipping a usable build.",
            "humorous_non_tech": "This clip refused to play along, so the caption took a rain check.",
        }
        return {style: messages.get(style, messages["formal"]) for style in styles}
