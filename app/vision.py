from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from app.cache import DiskCache
from app.graph import ObservationGraph
from app.logger import logger
from app.prompts import (
    DRAGON_A_BATCH_SYSTEM,
    DRAGON_A_BATCH_USER,
    DRAGON_A_FRAME_SYSTEM,
    DRAGON_A_FRAME_USER,
)


class DragonAVision:
    def __init__(
        self,
        backend: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o",
        review_model: Optional[str] = None,
        cache: Optional[DiskCache] = None,
        detail: str = "high",
    ):
        self.backend = backend
        self.api_key = api_key or self._api_key_from_env()
        self.base_url = base_url or self._base_url_from_env()
        self.model = model
        # Kept for config/backward compatibility; per-frame analysis no longer
        # asks a review model to produce the final JSON.
        self.review_model = review_model or model
        self.cache = cache
        self.detail = detail

    def _encode_image(self, path: Path) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def analyze_frames(self, frames: list[Path]) -> dict[str, Any]:
        return self.analyze_frames_detailed(frames)["canonical"]

    def analyze_frames_detailed(self, frames: list[Path]) -> dict[str, Any]:
        cache_key = self._cache_key(frames)

        if self.cache:
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                if isinstance(cached, dict) and cached.get("reviewed") is True:
                    logger.info("Using cached deterministic vision result for %d frames", len(frames))
                    if "frame_observations" in cached:
                        self._log_frame_observations(cached["frame_observations"], source="cache")
                        return {
                            "canonical": cached["result"],
                            "frame_observations": cached["frame_observations"],
                        }
                    return {"canonical": cached["result"], "frame_observations": []}
                else:
                    logger.info("Found cached legacy vision result for %d frames", len(frames))
                    if isinstance(cached, dict) and "subjects" in cached:
                        self.cache.set_json(cache_key, {"reviewed": True, "result": cached})
                        return {"canonical": cached, "frame_observations": []}

        frame_results = self._analyze_frame_batch(frames)
        reviewed_result = self._merge_frame_results(frame_results)
        frame_observations = [
            {"frame": str(frame), "frame_id": frame.stem, "observation": observation}
            for frame, observation in zip(frames, frame_results)
        ]
        self._log_frame_observations(frame_observations, source="vision")

        if self.cache:
            self.cache.set_json(cache_key, {
                "reviewed": True,
                "result": reviewed_result,
                "frame_observations": frame_observations,
            })

        return {
            "canonical": reviewed_result,
            "frame_observations": frame_observations,
        }

    def _log_frame_observations(self, frame_observations: list[dict[str, Any]], source: str) -> None:
        for item in frame_observations:
            logger.info(
                "Frame analysis result [%s] frame_id=%s observation=%s",
                source,
                item.get("frame_id", ""),
                json.dumps(item.get("observation", {}), ensure_ascii=False, sort_keys=True),
            )

    def _cache_key(self, frames: list[Path]) -> str:
        import hashlib
        names = "_".join(f.stem for f in frames[:10])
        if len(frames) > 10:
            names += f"__{len(frames)}frames"
        return f"vision_{hashlib.md5(names.encode()).hexdigest()[:12]}"

    def _call_openai_compatible(self, frames: list[Path]) -> dict[str, Any]:
        frame_results = self._analyze_frame_batch(frames)
        return self._merge_frame_results(frame_results)

    def _analyze_frame_batch(self, frames: list[Path]) -> list[dict[str, Any]]:
        if not frames:
            return []
        for attempt in range(2):
            try:
                if self.backend in ("openai", "fireworks"):
                    text = self._call_openai_compatible_batch(frames)
                elif self.backend == "ollama":
                    text = self._call_ollama_batch(frames)
                else:
                    raise ValueError(f"Unknown vision backend: {self.backend}")
                return self._parse_frame_batch(text, frames)
            except Exception as exc:
                if attempt == 0:
                    logger.warning("Frame batch analysis failed; retrying once (%s)", exc)
                    continue
                logger.warning("Frame batch analysis failed; falling back to per-frame analysis (%s)", exc)
        logger.info("Falling back to per-frame analysis for %d frame(s)", len(frames))
        from concurrent.futures import ThreadPoolExecutor, as_completed
        results: dict[int, dict[str, Any] | Exception] = {}
        with ThreadPoolExecutor(max_workers=min(6, len(frames))) as pool:
            futures = {pool.submit(self._analyze_single_frame, frame): i for i, frame in enumerate(frames)}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.warning("Per-frame analysis failed for frame %d: %s", idx, exc)
                    results[idx] = self._empty_vision_result(frames[idx])
        return [results.get(i, self._empty_vision_result(frames[i])) for i in range(len(frames))]

    def _analyze_single_frame(self, frame: Path) -> dict[str, Any]:
        for attempt in range(2):
            try:
                if self.backend in ("openai", "fireworks"):
                    text = self._call_openai_compatible_frame(frame)
                elif self.backend == "ollama":
                    text = self._call_ollama_frame(frame)
                else:
                    raise ValueError(f"Unknown vision backend: {self.backend}")
                parsed = self._parse_frame_analysis(text, frame)
                return self._normalize_frame_analysis(parsed)
            except Exception as exc:
                if attempt == 0:
                    logger.warning("Frame analysis parse failed for %s; retrying once (%s)", frame, exc)
                    continue
                logger.warning("Frame analysis failed for %s; using empty observation (%s)", frame, exc)
                return self._empty_vision_result(frame)

        return self._empty_vision_result(frame)

    def _call_openai_compatible_frame(self, frame: Path) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        logger.info(
            "Pinging vision LLM backend=%s model=%s mode=single_frame frame_id=%s detail=%s",
            self.backend,
            self.model,
            frame.stem,
            self.detail,
        )

        b64 = self._encode_image(frame)
        content = [
            {"type": "text", "text": DRAGON_A_FRAME_USER.format(frame_id=frame.stem)},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": self.detail},
            },
        ]

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": DRAGON_A_FRAME_SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": 1200,
        }

        response = client.chat.completions.create(**request_kwargs)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Vision model returned empty content")
        return self._strip_reasoning(text)

    @staticmethod
    def _strip_reasoning(text: str) -> str:
        result = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        result = re.sub(r"<reasoning>.*?</reasoning>", "", result, flags=re.DOTALL)
        result = re.sub(r"\[think\].*?\[/think\]", "", result, flags=re.DOTALL)
        result = re.sub(r"\[thinking\].*?\[/thinking\]", "", result, flags=re.DOTALL)
        result = re.sub(r"\[reasoning\].*?\[/reasoning\]", "", result, flags=re.DOTALL)
        return result.strip()

    def _call_openai_compatible_batch(self, frames: list[Path]) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        frame_ids = [frame.stem for frame in frames]
        logger.info(
            "Pinging vision LLM backend=%s model=%s mode=batch frames=%s detail=%s",
            self.backend,
            self.model,
            ", ".join(frame_ids),
            self.detail,
        )
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": DRAGON_A_BATCH_USER.format(
                count=len(frames),
                frame_ids=", ".join(frame_ids),
            ),
        }]
        for frame in frames:
            content.extend([
                {"type": "text", "text": f"Frame id: {frame.stem}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self._encode_image(frame)}",
                        "detail": self.detail,
                    },
                },
            ])

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": DRAGON_A_BATCH_SYSTEM},
                {"role": "user", "content": content},
            ],
            temperature=0,
            max_tokens=max(1200, 900 * len(frames)),
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Vision model returned empty content")
        return self._strip_reasoning(text)

    def _call_ollama(self, frames: list[Path]) -> dict[str, Any]:
        frame_results = self._analyze_frame_batch(frames)
        return self._merge_frame_results(frame_results)

    def _call_ollama_batch(self, frames: list[Path]) -> str:
        import httpx

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        logger.info(
            "Pinging vision LLM backend=ollama model=%s mode=batch frames=%s",
            self.model,
            ", ".join(frame.stem for frame in frames),
        )
        content = DRAGON_A_BATCH_USER.format(
            count=len(frames),
            frame_ids=", ".join(frame.stem for frame in frames),
        )
        content += "\n\n" + "\n".join(f"Image {index + 1}: {frame.stem}" for index, frame in enumerate(frames))
        payload = {
            "model": self.model,
            "messages": [{
                "role": "system",
                "content": DRAGON_A_BATCH_SYSTEM,
            }, {
                "role": "user",
                "content": content,
                "images": [self._encode_image(frame) for frame in frames],
            }],
            "stream": False,
            "options": {"temperature": 0},
        }
        resp = httpx.post(f"{base.rstrip('/')}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return (resp.json()["message"]["content"] or "").strip()

    def _parse_frame_batch(self, text: str, frames: list[Path]) -> list[dict[str, Any]]:
        stripped = self._strip_reasoning(text)
        blocks = re.findall(
            r"BEGIN_FRAME_ANALYSIS.*?END_FRAME_ANALYSIS",
            stripped,
            flags=re.DOTALL,
        )
        if not blocks:
            logger.warning("No tagged blocks found in vision response; trying fallback line-by-line parse")
            blocks = self._fallback_parse_blocks(stripped, frames)

        parsed_by_id: dict[str, dict[str, Any]] = {}
        for block in blocks:
            frame_match = re.search(r"^FRAME:\s*(.+?)\s*$", block, flags=re.MULTILINE | re.IGNORECASE)
            if not frame_match:
                continue
            frame_id = frame_match.group(1).strip()
            matching_frame = next((frame for frame in frames if frame.stem == frame_id), None)
            if matching_frame is None:
                continue
            try:
                parsed_by_id[frame_id] = self._normalize_frame_analysis(
                    self._parse_frame_analysis(block, matching_frame)
                )
            except Exception as exc:
                logger.warning("Ignoring malformed analysis for %s: %s", frame_id, exc)

        if not parsed_by_id:
            raise ValueError("No frame analysis blocks matched the requested frames")
        return [
            parsed_by_id.get(frame.stem, self._empty_vision_result(frame))
            for frame in frames
        ]

    def _call_ollama_frame(self, frame: Path) -> str:
        import httpx

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{base.rstrip('/')}/api/chat"
        logger.info(
            "Pinging vision LLM backend=ollama model=%s mode=single_frame frame_id=%s",
            self.model,
            frame.stem,
        )

        user_content = [{
            "type": "text",
            "text": DRAGON_A_FRAME_USER.format(frame_id=frame.stem),
        }, {
            "type": "image",
            "image": self._encode_image(frame),
        }]

        messages = [
            {"role": "system", "content": DRAGON_A_FRAME_SYSTEM},
            {"role": "user", "content": user_content},
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }

        resp = httpx.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return (data["message"]["content"] or "").strip()

    def _fallback_parse_blocks(self, text: str, frames: list[Path]) -> list[str]:
        frame_ids = {frame.stem for frame in frames}
        blocks: list[str] = []
        for fid in frame_ids:
            pattern = re.compile(
                rf"FRAME:\s*{re.escape(fid)}.*?(?=FRAME:|\Z)",
                re.DOTALL | re.IGNORECASE,
            )
            match = pattern.search(text)
            if match:
                blocks.append(f"BEGIN_FRAME_ANALYSIS\nFRAME: {fid}\n{match.group().strip()}\nEND_FRAME_ANALYSIS")
        if blocks:
            logger.info("Fallback parse recovered %d/%d frame block(s)", len(blocks), len(frames))
        return blocks

    def _parse_frame_analysis(self, text: str, frame: Path) -> dict[str, Any]:
        block = self._extract_frame_block(text)
        fields: dict[str, str] = {}

        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line in {"BEGIN_FRAME_ANALYSIS", "END_FRAME_ANALYSIS"}:
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().upper()
            if key in {
                "FRAME",
                "SUBJECTS",
                "ACTIONS",
                "SETTING",
                "INDOOR",
                "WEATHER",
                "LIGHTING",
                "OBJECTS",
                "OCR_TEXT",
                "EVENTS",
                "CAMERA_MOVEMENT",
                "CAMERA_ANGLE",
            }:
                fields[key] = value.strip()

        if not fields:
            raise ValueError("No tagged frame analysis fields found")

        return {
            "frame": fields.get("FRAME") or frame.stem,
            "frame_number": self._frame_number(frame),
            "subjects": self._parse_subjects(fields.get("SUBJECTS", "")),
            "actions": self._parse_actions(fields.get("ACTIONS", "")),
            "setting": self._none_to_empty(fields.get("SETTING", "")),
            "indoor": self._parse_bool(fields.get("INDOOR", "")),
            "weather": self._none_to_null(fields.get("WEATHER", "")),
            "lighting": self._none_to_empty(fields.get("LIGHTING", "")) or "unknown",
            "objects": self._parse_objects(fields.get("OBJECTS", "")),
            "ocr_text": self._parse_text_list(fields.get("OCR_TEXT", "")),
            "events": self._parse_text_list(fields.get("EVENTS", "")),
            "camera_movement": self._none_to_empty(fields.get("CAMERA_MOVEMENT", "")) or "unknown",
            "camera_angle": self._none_to_empty(fields.get("CAMERA_ANGLE", "")) or "unknown",
        }

    def _extract_frame_block(self, text: str) -> str:
        cleaned = self._strip_reasoning(text)
        start = cleaned.find("BEGIN_FRAME_ANALYSIS")
        end = cleaned.find("END_FRAME_ANALYSIS")
        if start != -1 and end != -1 and end > start:
            return cleaned[start:end + len("END_FRAME_ANALYSIS")]
        return cleaned.strip()

    def _normalize_frame_analysis(self, parsed: dict[str, Any]) -> dict[str, Any]:
        frame_number = parsed["frame_number"]
        return {
            "subjects": parsed["subjects"],
            "actions": parsed["actions"],
            "environment": {
                "setting": parsed["setting"],
                "indoor": parsed["indoor"],
                "weather": parsed["weather"],
                "lighting": parsed["lighting"],
            },
            "objects": parsed["objects"],
            "ocr_text": parsed["ocr_text"],
            "events": [
                {"description": description, "frames": [frame_number]}
                for description in parsed["events"]
            ],
            "camera": {
                "movement": parsed["camera_movement"],
                "angle": parsed["camera_angle"],
            },
        }

    def _merge_frame_results(self, frame_results: list[dict[str, Any]]) -> dict[str, Any]:
        merged = ObservationGraph()
        for result in frame_results:
            merged.merge(ObservationGraph.from_vision_result(result))
        return merged.to_canonical_json()

    def _empty_vision_result(self, frame: Path) -> dict[str, Any]:
        return {
            "subjects": [],
            "actions": [],
            "environment": {
                "setting": "",
                "indoor": None,
                "weather": None,
                "lighting": "unknown",
            },
            "objects": [],
            "ocr_text": [],
            "events": [],
            "camera": {"movement": "unknown", "angle": "unknown"},
        }

    def _parse_subjects(self, value: str) -> list[dict[str, Any]]:
        subjects = []
        for item in self._split_items(value):
            parts = [part.strip() for part in item.split("|")]
            if not parts or not parts[0]:
                continue
            subjects.append({
                "name": parts[0],
                "count": self._parse_int(parts[1]) if len(parts) > 1 else 1,
                "attributes": self._split_csv(parts[2]) if len(parts) > 2 else [],
            })
        return subjects

    def _parse_actions(self, value: str) -> list[dict[str, Any]]:
        actions = []
        for item in self._split_items(value):
            parts = [part.strip() for part in item.split("|")]
            if len(parts) < 2 or not parts[0] or not parts[1]:
                continue
            target = parts[2] if len(parts) > 2 else None
            actions.append({
                "subject": parts[0],
                "action": parts[1],
                "target": self._none_to_null(target or ""),
            })
        return actions

    def _parse_objects(self, value: str) -> list[dict[str, Any]]:
        objects = []
        for item in self._split_items(value):
            parts = [part.strip() for part in item.split("|")]
            if not parts or not parts[0]:
                continue
            objects.append({
                "name": parts[0],
                "count": self._parse_int(parts[1]) if len(parts) > 1 else 1,
            })
        return objects

    def _parse_text_list(self, value: str) -> list[str]:
        return self._split_items(value)

    def _split_items(self, value: str) -> list[str]:
        value = value.strip()
        if not value or value.lower() in {"none", "null", "n/a", "unknown"}:
            return []
        return [
            item.strip()
            for item in value.split(";")
            if item.strip() and item.strip().lower() not in {"none", "null", "n/a"}
        ]

    def _split_csv(self, value: str) -> list[str]:
        value = value.strip()
        if not value or value.lower() in {"none", "null", "n/a", "unknown"}:
            return []
        return [item.strip() for item in value.split(",") if item.strip()]

    def _parse_int(self, value: str) -> int:
        match = re.search(r"\d+", value)
        if match:
            return max(1, int(match.group()))
        return 1

    def _parse_bool(self, value: str) -> Optional[bool]:
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        return None

    def _none_to_null(self, value: str) -> Optional[str]:
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"none", "null", "n/a", "unknown"}:
            return None
        return cleaned

    def _none_to_empty(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"none", "null", "n/a"}:
            return ""
        return cleaned

    def _frame_number(self, frame: Path) -> int:
        match = re.search(r"(\d+)$", frame.stem)
        if match:
            return int(match.group(1))
        return 0

    def _api_key_from_env(self) -> str:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_API_KEY", "")
        return os.environ.get("OPENAI_API_KEY", "")

    def _base_url_from_env(self) -> Optional[str]:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
        return None

    def _apply_cross_batch_ocr_check(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(results) <= 1:
            return results

        from collections import Counter
        ocr_counter = Counter()
        for res in results:
            seen_in_batch = {text.strip().lower() for text in res.get("ocr_text", []) if text.strip()}
            for text_norm in seen_in_batch:
                ocr_counter[text_norm] += 1

        for res in results:
            filtered_ocr = []
            for text in res.get("ocr_text", []):
                if text.strip().lower() in ocr_counter and ocr_counter[text.strip().lower()] >= 2:
                    filtered_ocr.append(text)
                else:
                    logger.info("Removing hallucinated or single-batch OCR text: %s", text)
            res["ocr_text"] = filtered_ocr

        return results

    def analyze_frames_batch(
        self,
        frame_groups: list[list[Path]],
    ) -> list[dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor
        
        # Process the frame batches in parallel since they are network I/O bound LLM calls
        with ThreadPoolExecutor(max_workers=len(frame_groups)) as executor:
            results = list(executor.map(self.analyze_frames, frame_groups))
            
        results = self._apply_cross_batch_ocr_check(results)
        return results

    def analyze_frames_batch_detailed(
        self,
        frame_groups: list[list[Path]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        from concurrent.futures import ThreadPoolExecutor

        if not frame_groups:
            return [], []
        with ThreadPoolExecutor(max_workers=len(frame_groups)) as executor:
            detailed = list(executor.map(self.analyze_frames_detailed, frame_groups))
        canonical = self._apply_cross_batch_ocr_check([item["canonical"] for item in detailed])
        observations = [
            observation
            for item in detailed
            for observation in item["frame_observations"]
        ]
        return canonical, observations
