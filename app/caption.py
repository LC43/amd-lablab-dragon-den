from __future__ import annotations

import json
import os
from typing import Any, Optional

from app.logger import logger
from app.prompts import DRAGON_B_SYSTEM_TEMPLATE
from app.utils import extract_plain_caption
from app.styles import ALL_STYLES, StyleDefinition, get_style_by_key
from app.validator import CaptionValidator


class EmptyCaptionError(RuntimeError):
    pass


class DragonBCaptionGenerator:
    def __init__(
        self,
        backend: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        validator: Optional[CaptionValidator] = None,
        revision_attempts: int = 0,
    ):
        self.backend = backend
        self.api_key = api_key or self._api_key_from_env()
        self.base_url = base_url or self._base_url_from_env()
        self.model = model
        self.validator = validator
        self.revision_attempts = revision_attempts

    def generate_all(
        self,
        canonical: dict[str, Any],
        requested_styles: Optional[list[str]] = None,
    ) -> dict[str, str]:
        styles = self._resolve_styles(requested_styles)
        from concurrent.futures import ThreadPoolExecutor

        def process_style(style):
            caption = self._generate_with_validation(canonical, style)
            return style.key, caption

        with ThreadPoolExecutor(max_workers=len(styles)) as executor:
            results = executor.map(process_style, styles)

        captions = dict(results)
        logger.info("Generated %d caption styles", len(captions))
        return captions


    def _resolve_styles(self, requested_styles: Optional[list[str]]) -> list[StyleDefinition]:
        if not requested_styles:
            return ALL_STYLES

        styles = []
        for key in requested_styles:
            style = get_style_by_key(key)
            if style is None:
                logger.warning("Ignoring unknown requested style: %s", key)
                continue
            styles.append(style)
        return styles or ALL_STYLES

    def _generate_with_validation(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
    ) -> str:
        try:
            caption = self._generate(canonical, style)
            if self._caption_looks_incomplete(caption):
                logger.warning("Generated %s caption looks incomplete; retrying", style.key)
                raise EmptyCaptionError("Caption looked incomplete")
        except EmptyCaptionError:
            logger.warning("Retrying empty %s caption response with stricter prompt", style.key)
            try:
                caption = self._generate_retry(canonical, style)
                if self._caption_looks_incomplete(caption):
                    logger.warning("Retry for %s still looks incomplete", style.key)
                    raise EmptyCaptionError("Caption retry looked incomplete")
            except EmptyCaptionError:
                logger.warning("Using local fallback for %s caption after empty model response", style.key)
                caption = self._fallback_caption(canonical, style)

        if self.validator is None:
            return caption

        judge = self.validator.judge(canonical, style, caption)
        logger.info(
            "Validation for %s: style=%d accuracy=%d specificity=%d source=%s",
            style.key,
            judge.style_fit,
            judge.accuracy,
            judge.specificity,
            judge.source,
        )
        if judge.passes(self.validator.min_score):
            return caption

        revised = caption
        for attempt in range(self.revision_attempts):
            logger.info(
                "Revising %s caption after validation issue: %s",
                style.key,
                judge.issue or "low score",
            )
            try:
                revised = self._revise(canonical, style, revised, judge.issue)
            except EmptyCaptionError:
                logger.warning("Revision for %s returned empty content; keeping prior caption", style.key)
                break
            if self._caption_looks_incomplete(revised):
                logger.warning("Revision for %s looked incomplete; keeping prior caption", style.key)
                break
            judge = self.validator.judge(canonical, style, revised)
            if judge.passes(self.validator.min_score):
                return revised
            logger.info(
                "Revision %d for %s still weak: style=%d accuracy=%d specificity=%d",
                attempt + 1,
                style.key,
                judge.style_fit,
                judge.accuracy,
                judge.specificity,
            )

        return revised or caption

    def _get_system_prompt(self, style: StyleDefinition) -> str:
        if style.character_name:
            profile_lines = []
            if style.description:
                profile_lines.append(f"Description: {style.description}")
            if style.traits:
                profile_lines.append("Traits:\n" + "\n".join(f"- {t}" for t in style.traits))
            if style.personality:
                profile_lines.append(f"Personality: {style.personality}")
            if style.signature_style:
                profile_lines.append("Signature Style:\n" + "\n".join(f"- {s}" for s in style.signature_style))
            if style.canned_responses:
                profile_lines.append(
                    "Canned responses/Catchphrases (for tone/nudge reference only, do not output them standalone):\n" +
                    "\n".join(f'- "{r}"' for r in style.canned_responses)
                )
            if style.key_quote:
                profile_lines.append(f'Key Quote: "{style.key_quote}"')

            character_profile = "\n\n".join(profile_lines)
            character_name = style.character_name
        else:
            character_name = "Dragon B"
            character_profile = f"Style: {style.description}"

        return DRAGON_B_SYSTEM_TEMPLATE.format(
            style_name=style.name,
            character_name=character_name,
            character_profile=character_profile,
        )

    def _generate(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        system_prompt = self._get_system_prompt(style)

        user_prompt = (
            "Canonical video summary:\n"
            f"{json.dumps(canonical, indent=2, ensure_ascii=False)}\n\n"
            f"Write a {style.name} caption based on this summary."
        )

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(system_prompt, user_prompt)
        elif self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _generate_retry(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        system_prompt = (
            "You write short video captions. Return exactly one non-empty caption sentence. "
            "Do not return JSON, markdown, labels, analysis, or an empty message."
        )
        user_prompt = (
            f"Style: {style.name} - {style.description}\n"
            "Use only these facts:\n"
            f"{json.dumps(canonical, ensure_ascii=False)}\n\n"
            "Write one concise caption now."
        )

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(
                system_prompt,
                user_prompt,
                temperature=0.1,
                max_tokens=1024 if self.backend == "fireworks" else 240,
            )
        if self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _revise(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        caption: str,
        issue: str,
    ) -> str:
        system_prompt = self._get_system_prompt(style)
        user_prompt = (
            "Revise the caption using only the canonical facts.\n"
            f"Validation issue: {issue or 'low judge score'}\n\n"
            f"Canonical video summary:\n{json.dumps(canonical, indent=2, ensure_ascii=False)}\n\n"
            f"Previous caption:\n{caption}\n\n"
            "Return only the improved caption text."
        )

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(system_prompt, user_prompt, temperature=0.1)
        if self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _call_openai(self, system: str, user: str) -> str:
        return self._call_openai_compatible(system, user)

    def _call_openai_compatible(
        self,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens or (4096 if self.backend == "fireworks" else 240),
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            logger.warning(
                "Empty caption response from model=%s backend=%s response_id=%s finish_reason=%s",
                self.model,
                self.backend,
                getattr(response, "id", None),
                getattr(choice, "finish_reason", None),
            )
            raise EmptyCaptionError("Model returned empty caption content")
        return extract_plain_caption(content)

    def _caption_looks_incomplete(self, caption: str) -> bool:
        stripped = caption.strip()
        if not stripped:
            return True
        if stripped[-1] not in ".!?":
            return True
        trailing_words = {
            "a",
            "an",
            "and",
            "as",
            "at",
            "by",
            "for",
            "from",
            "in",
            "of",
            "on",
            "the",
            "to",
            "while",
            "with",
        }
        last_word = stripped.rstrip(".!?").split()[-1].lower()
        return last_word in trailing_words

    def _fallback_caption(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        subjects = [s.get("name", "") for s in canonical.get("subjects", []) if s.get("name")]
        actions = [a.get("action", "") for a in canonical.get("actions", []) if a.get("action")]
        objects = [o.get("name", "") for o in canonical.get("objects", []) if o.get("name")]
        env = canonical.get("environment", {}) or {}
        setting = (env.get("setting") or "the scene").strip()

        useful_subjects = [
            subject for subject in subjects
            if subject.strip().lower() not in {"video", "the video", "scene", "unknown"}
        ]
        action_text = actions[0].strip() if actions else "shows steady activity"
        if useful_subjects:
            subject_text = ", ".join(useful_subjects[:2])
            base = f"{subject_text.capitalize()} {action_text} in {setting}."
        elif objects:
            object_text = " and ".join(objects[:2])
            if action_text.lower().startswith("shows "):
                base = f"The clip {action_text} in {setting}."
            elif action_text.lower().split(" ", 1)[0] in {"driving", "moving", "traveling", "travelling"}:
                base = f"The clip shows {object_text} {action_text} in {setting}."
            else:
                base = f"The clip shows {object_text} while the scene {action_text} in {setting}."
        else:
            base = f"The clip {action_text} in {setting}."

        if style.key == "sarcastic":
            return f"{base[:-1]}, because apparently subtlety needed a camera crew."
        if style.key == "humorous_tech":
            return f"{base[:-1]}, running the real-world demo without a rollback plan."
        if style.key == "humorous_non_tech":
            return f"{base[:-1]}, making an ordinary moment look ready for its close-up."
        return base

    def _api_key_from_env(self) -> str:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_API_KEY", "")
        return os.environ.get("OPENAI_API_KEY", "")

    def _base_url_from_env(self) -> Optional[str]:
        if self.backend == "fireworks":
            return os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
        return None

    def _call_ollama(self, system: str, user: str) -> str:
        import httpx

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{base.rstrip('/')}/api/chat"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        }

        resp = httpx.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return extract_plain_caption(data["message"]["content"])
