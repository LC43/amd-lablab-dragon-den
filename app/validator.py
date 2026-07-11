from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Optional

from app.logger import logger
from app.styles import StyleDefinition
from app.utils import extract_json_object


JUDGE_SYSTEM = """You are a strict caption quality judge. Return valid JSON only. Do NOT think out loud, write chain-of-thought, or write any introductory or conversational text. Start your response directly with the opening curly brace '{'."""

JUDGE_USER_TEMPLATE = """Rate the caption against the canonical video facts.

Style key: {style_key}
Style description: {style_description}

Canonical video facts:
{canonical}

Caption:
{caption}

Rate each field as an integer from 1 to 5:
- style_fit: how well the caption matches the requested style
- accuracy: how faithfully it follows the canonical facts
- specificity: how concrete and non-generic it is

Return exactly this JSON shape:
{{"style_fit":1,"accuracy":1,"specificity":1,"issue":"short reason if any score is below 4, else empty string"}}
"""


@dataclass(frozen=True)
class ValidationResult:
    style_fit: int
    accuracy: int
    specificity: int
    issue: str = ""
    source: str = "local"

    def passes(self, min_score: int) -> bool:
        return (
            self.style_fit >= min_score
            and self.accuracy >= min_score
            and self.specificity >= min_score
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CaptionValidator:
    def __init__(
        self,
        backend: str = "fireworks",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "accounts/fireworks/models/minimax-m3",
        min_score: int = 4,
    ):
        self.backend = backend
        self.api_key = api_key or self._api_key_from_env()
        self.base_url = base_url or self._base_url_from_env()
        self.model = model
        self.min_score = min_score

    def judge(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        caption: str,
    ) -> ValidationResult:
        local = self._local_sanity(style, caption)
        if not local.passes(self.min_score):
            return local

        if self.backend in ("openai", "fireworks"):
            try:
                return self._judge_openai_compatible(canonical, style, caption)
            except Exception as exc:
                logger.warning("Caption validation failed, using local sanity result: %s", exc)
                return local

        if self.backend == "none":
            return local

        raise ValueError(f"Unknown validation backend: {self.backend}")

    def _api_key_from_env(self) -> str:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_API_KEY", "")
        return os.environ.get("OPENAI_API_KEY", "")

    def _base_url_from_env(self) -> Optional[str]:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
        return None

    def _judge_openai_compatible(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        caption: str,
    ) -> ValidationResult:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        user_prompt = JUDGE_USER_TEMPLATE.format(
            style_key=style.key,
            style_description=style.description,
            canonical=json.dumps(canonical, ensure_ascii=False, indent=2),
            caption=caption,
        )

        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": 400,
        }
        if self.backend in ("openai", "fireworks"):
            request_kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**request_kwargs)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Validator model returned empty content")
        data = extract_json_object(text)
        return ValidationResult(
            style_fit=self._clamp_score(data.get("style_fit")),
            accuracy=self._clamp_score(data.get("accuracy")),
            specificity=self._clamp_score(data.get("specificity")),
            issue=str(data.get("issue") or "").strip(),
            source=self.backend,
        )

    def _local_sanity(self, style: StyleDefinition, caption: str) -> ValidationResult:
        text = caption.strip()
        lowered = text.lower()
        if not text:
            return ValidationResult(1, 1, 1, "empty caption")
        if any(
            marker in lowered
            for marker in (
                "canonical video summary",
                "json",
                "the user wants",
                "caption:",
                "style:",
            )
        ):
            return ValidationResult(1, 2, 2, "caption leaked prompt/meta text")

        words = text.split()
        if len(words) < 5:
            return ValidationResult(2, 3, 2, "caption is too short")
        if len(words) > 80:
            return ValidationResult(3, 3, 2, "caption is too long")

        if style.key == "humorous_tech":
            tech_terms = (
                "code",
                "bug",
                "server",
                "deploy",
                "debug",
                "stack",
                "runtime",
                "algorithm",
                "api",
                "software",
            )
            if not any(term in lowered for term in tech_terms):
                return ValidationResult(2, 4, 4, "humorous_tech lacks a tech reference")

        if style.key == "humorous_non_tech":
            tech_terms = ("code", "bug", "server", "deploy", "debug", "api", "runtime")
            if any(term in lowered for term in tech_terms):
                return ValidationResult(2, 4, 4, "humorous_non_tech includes tech jargon")

        return ValidationResult(4, 4, 4, "", source="local")

    def _clamp_score(self, value: Any) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            return 1
        return max(1, min(5, score))
