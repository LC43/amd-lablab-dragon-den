from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Optional

from app.cache import DiskCache
from app.logger import logger
from app.prompts import DRAGON_A_SYSTEM, DRAGON_A_USER
from app.utils import extract_json_object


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
        # review_model is used for the text-only JSON correction pass.
        # It should be a fast non-reasoning model that honours json_object mode.
        # Falls back to the vision model if not specified.
        self.review_model = review_model or model
        self.cache = cache
        self.detail = detail

    def _encode_image(self, path: Path) -> str:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def analyze_frames(self, frames: list[Path]) -> dict[str, Any]:
        cache_key = self._cache_key(frames)
        candidate_json = None

        if self.cache:
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                if isinstance(cached, dict) and cached.get("reviewed") is True:
                    logger.info("Using cached reviewed vision result for %d frames", len(frames))
                    return cached["result"]
                else:
                    logger.info("Found cached raw vision result for %d frames, running review", len(frames))
                    candidate_json = cached if "subjects" in cached else None

        if candidate_json is None:
            if self.backend in ("openai", "fireworks"):
                candidate_json = self._call_openai_compatible(frames)
            elif self.backend == "ollama":
                candidate_json = self._call_ollama(frames)
            else:
                raise ValueError(f"Unknown vision backend: {self.backend}")

        try:
            if self.backend in ("openai", "fireworks"):
                reviewed_result = self._review_openai_compatible(frames, candidate_json)
            elif self.backend == "ollama":
                reviewed_result = self._review_ollama(frames, candidate_json)
            else:
                reviewed_result = candidate_json
        except Exception as exc:
            logger.warning(
                "Review pass failed for %d frames (%s); using raw analysis result",
                len(frames),
                exc,
            )
            reviewed_result = candidate_json

        if self.cache:
            self.cache.set_json(cache_key, {"reviewed": True, "result": reviewed_result})

        return reviewed_result

    def _cache_key(self, frames: list[Path]) -> str:
        import hashlib
        names = "_".join(f.stem for f in frames[:10])
        if len(frames) > 10:
            names += f"__{len(frames)}frames"
        return f"vision_{hashlib.md5(names.encode()).hexdigest()[:12]}"

    def _call_openai_compatible(self, frames: list[Path]) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        content = [{"type": "text", "text": DRAGON_A_USER.format(
            count=len(frames),
            indices=[f.stem for f in frames],
        )}]

        for f in frames:
            b64 = self._encode_image(f)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            })

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": DRAGON_A_SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": 4000,
        }
        if self.backend in ("openai", "fireworks"):
            request_kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**request_kwargs)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Vision model returned empty content")
        return extract_json_object(text)

    def _call_ollama(self, frames: list[Path]) -> dict[str, Any]:
        import httpx

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{base.rstrip('/')}/api/chat"

        messages = [{"role": "system", "content": DRAGON_A_SYSTEM}]
        user_content = []

        user_content.append({
            "type": "text",
            "text": DRAGON_A_USER.format(count=len(frames), indices=[f.stem for f in frames]),
        })
        for f in frames:
            b64 = self._encode_image(f)
            user_content.append({
                "type": "image",
                "image": b64,
            })

        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }

        resp = httpx.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return extract_json_object(data["message"]["content"])

    def _review_openai_compatible(self, frames: list[Path], candidate_json: dict[str, Any]) -> dict[str, Any]:
        from openai import OpenAI
        from app.prompts import DRAGON_A_REVIEW_SYSTEM, DRAGON_A_REVIEW_USER

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        logger.info("Review pass using model=%s for %d frames with detail=%s", self.review_model, len(frames), self.detail)
        user_text = DRAGON_A_REVIEW_USER.format(
            count=len(frames),
            indices=[f.stem for f in frames],
            candidate_json=json.dumps(candidate_json, indent=2),
        )

        content = [{"type": "text", "text": user_text}]
        for f in frames:
            b64 = self._encode_image(f)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": self.detail},
            })

        request_kwargs: dict[str, Any] = {
            "model": self.review_model,
            "messages": [
                {"role": "system", "content": DRAGON_A_REVIEW_SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": 16000,
        }
        if self.backend in ("openai", "fireworks"):
            request_kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**request_kwargs)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Vision model review returned empty content")
        return extract_json_object(text)

    def _review_ollama(self, frames: list[Path], candidate_json: dict[str, Any]) -> dict[str, Any]:
        import httpx
        from app.prompts import DRAGON_A_REVIEW_SYSTEM, DRAGON_A_REVIEW_USER

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{base.rstrip('/')}/api/chat"

        messages = [{"role": "system", "content": DRAGON_A_REVIEW_SYSTEM}]
        user_content = []

        user_content.append({
            "type": "text",
            "text": DRAGON_A_REVIEW_USER.format(
                count=len(frames),
                indices=[f.stem for f in frames],
                candidate_json=json.dumps(candidate_json, indent=2),
            ),
        })
        for f in frames:
            b64 = self._encode_image(f)
            user_content.append({
                "type": "image",
                "image": b64,
            })

        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }

        resp = httpx.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return extract_json_object(data["message"]["content"])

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

