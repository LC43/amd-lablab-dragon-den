from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from app.logger import logger
from app.styles import StyleDefinition
from app.utils import extract_json_object


JUDGE_SYSTEM = """You are a strict caption quality judge. Return valid JSON only. Do NOT think out loud, write chain-of-thought, or write any introductory or conversational text. Start your response directly with the opening curly brace '{'."""

WEIGHTED_RUBRIC = {
    "accuracy": 0.35,
    "style_fit": 0.25,
    "specificity": 0.20,
    "hallucination_control": 0.15,
    "completeness": 0.05,
}


STYLE_CHECKLIST = {
    "formal": "Clear, professional, objective, and factual.",
    "sarcastic": "Sarcastic or dryly ironic while still accurately describing the video.",
    "humorous_tech": "Uses technology/developer humor plus real video details.",
    "humorous_non_tech": "Funny everyday humour with no technical jargon.",
}

EVIDENCE_FORMAT_LEAK_PATTERNS = (
    "canonical video summary",
    "canonical json",
    "canonical facts",
    "dataset",
    "json",
    "metadata",
    "annotation",
    "annotations",
    "observation",
    "observations",
    "video frame",
    "video frames",
    "frame annotation",
    "frame annotations",
    "frames of",
    "instance",
    "instances",
)


JUDGE_USER_TEMPLATE = """Rate the reaction commentary against the canonical video facts and requested style.

Style key: {style_key}
Style description: {style_description}
Style checklist: {style_checklist}

Covered object/OCR topics from already approved non-formal dragons:
{covered_topics}

Duplicate object/OCR topics detected in this candidate:
{duplicate_topics}

Canonical video facts:
{canonical}

Reaction commentary:
{caption}

Rate each field as an integer from 1 to 5:
- accuracy: how faithfully it follows the canonical facts. This is the most important score.
- style_fit: how well it matches the requested style checklist.
- specificity: how many concrete video details it uses instead of generic wording.
- hallucination_control: whether it avoids major invented subjects, actions, objects, setting, visible text, or events.
- completeness: whether the output is non-empty, complete, and usable as the requested style's final commentary.

Weighted score formula:
- accuracy: {accuracy_weight:.0%}
- style_fit: {style_fit_weight:.0%}
- specificity: {specificity_weight:.0%}
- hallucination_control: {hallucination_weight:.0%}
- completeness: {completeness_weight:.0%}

Scoring guidance:
- Higher scores require accurate captions, correct requested style, specific video details, no major hallucinations, and complete usable output.
- Penalize sarcastic or humorous reactions that are funny but inaccurate.
- Penalize formal reactions that sound casual, jokey, or speculative.
- For sarcastic and humorous styles, allow obvious analogy, metaphor, exaggeration, and persona jokes when they are anchored to real video details and not presented as literal new facts.
- For humorous_tech, tech terms such as rendering bug, opacity, shader, alpha channel, compiling, server, cache, or API may be valid figurative jokes. Do not mark them as hallucinations unless the caption asserts them as literal visible facts or replaces the actual video content.
- Penalize humorous_tech reactions that lack tech humor or invent literal technical devices, interfaces, visible text, events, or causes not grounded in the video.
- Penalize humorous_non_tech reactions that use technical jargon.
- If duplicate object/OCR topics are listed, mention that in `issue` and lower specificity unless the reaction clearly adds a new factual angle.
- Penalize any reaction that refers to the evidence format instead of the video itself, including words like dataset, JSON, annotations, observations, frames, frame count, or instances.
- Penalize any reaction that appears to convert repeated sampled-frame observations into simultaneous object counts, such as describing many identical copies when the facts only support one recurring subject.

Return exactly this JSON shape:
{{"style_fit":1,"accuracy":1,"specificity":1,"hallucination_control":1,"completeness":1,"weighted_score":1.0,"issue":"short reason if weighted_score or any important score is below 4, else empty string"}}
"""


@dataclass(frozen=True)
class ValidationResult:
    style_fit: int
    accuracy: int
    specificity: int
    issue: str = ""
    source: str = "local"
    hallucination_control: int = 4
    completeness: int = 4
    weighted_score: float = 4.0

    def passes(self, min_score: int) -> bool:
        weighted_score = self.weighted_score or self._component_average()
        return (
            self.style_fit >= min_score
            and self.accuracy >= min_score
            and self.specificity >= min_score
            and self.hallucination_control >= min_score
            and self.completeness >= min_score
            and weighted_score >= min_score
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _component_average(self) -> float:
        return (
            self.style_fit
            + self.accuracy
            + self.specificity
            + self.hallucination_control
            + self.completeness
        ) / 5


class CaptionValidator:
    def __init__(
        self,
        backend: str = "fireworks",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "accounts/fireworks/models/minimax-m3",
        min_score: int = 4,
        progress_callback: Optional[Callable[..., None]] = None,
    ):
        self.backend = backend
        self.api_key = api_key or self._api_key_from_env()
        self.base_url = base_url or self._base_url_from_env()
        self.model = model
        self.min_score = min_score
        self.progress_callback = progress_callback

    def judge(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        caption: str,
        covered_topics: Optional[list[str]] = None,
        duplicate_topics: Optional[list[str]] = None,
    ) -> ValidationResult:
        local = self._local_sanity(style, caption)
        if not local.passes(self.min_score):
            return local

        if self.backend in ("openai", "fireworks"):
            try:
                return self._judge_openai_compatible(
                    canonical,
                    style,
                    caption,
                    covered_topics=covered_topics,
                    duplicate_topics=duplicate_topics,
                )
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
        covered_topics: Optional[list[str]] = None,
        duplicate_topics: Optional[list[str]] = None,
    ) -> ValidationResult:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        logger.info(
            "Pinging validation LLM backend=%s model=%s style=%s",
            self.backend,
            self.model,
            style.key,
        )
        user_prompt = JUDGE_USER_TEMPLATE.format(
            style_key=style.key,
            style_description=style.description,
            style_checklist=STYLE_CHECKLIST.get(style.key, style.description),
            covered_topics=self._format_topic_list(covered_topics),
            duplicate_topics=self._format_topic_list(duplicate_topics),
            canonical=json.dumps(canonical, ensure_ascii=False, indent=2),
            caption=caption,
            accuracy_weight=WEIGHTED_RUBRIC["accuracy"],
            style_fit_weight=WEIGHTED_RUBRIC["style_fit"],
            specificity_weight=WEIGHTED_RUBRIC["specificity"],
            hallucination_weight=WEIGHTED_RUBRIC["hallucination_control"],
            completeness_weight=WEIGHTED_RUBRIC["completeness"],
        )

        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": 2048,
        }
        if self.backend in ("openai", "fireworks"):
            request_kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**request_kwargs)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Validator model returned empty content")
        data = extract_json_object(text)
        component_scores = {
            "accuracy": self._clamp_score(data.get("accuracy")),
            "style_fit": self._clamp_score(data.get("style_fit")),
            "specificity": self._clamp_score(data.get("specificity")),
            "hallucination_control": self._clamp_score(data.get("hallucination_control")),
            "completeness": self._clamp_score(data.get("completeness")),
        }
        return ValidationResult(
            style_fit=component_scores["style_fit"],
            accuracy=component_scores["accuracy"],
            specificity=component_scores["specificity"],
            hallucination_control=component_scores["hallucination_control"],
            completeness=component_scores["completeness"],
            weighted_score=self._weighted_score(component_scores, data.get("weighted_score")),
            issue=str(data.get("issue") or "").strip(),
            source=self.backend,
        )

    def _local_sanity(self, style: StyleDefinition, caption: str) -> ValidationResult:
        text = caption.strip()
        lowered = text.lower()
        if not text:
            return ValidationResult(1, 1, 1, "empty caption", hallucination_control=1, completeness=1, weighted_score=1.0)
        if any(marker in lowered for marker in EVIDENCE_FORMAT_LEAK_PATTERNS):
            return ValidationResult(1, 2, 2, "caption leaked prompt/evidence-format text", hallucination_control=1, completeness=2, weighted_score=1.55)
        if any(
            marker in lowered
            for marker in (
                "the user wants",
                "caption:",
                "style:",
            )
        ):
            return ValidationResult(1, 2, 2, "caption leaked prompt/evidence-format text", hallucination_control=1, completeness=2, weighted_score=1.55)
        if any(
            marker in lowered
            for marker in (
                "identical kittens",
                "identical cats",
                "identical puppies",
                "identical dogs",
                "identical trees",
                "perfectly stationary",
            )
        ):
            return ValidationResult(2, 2, 2, "caption treated sampled-frame repetition as video content", hallucination_control=2, completeness=3, weighted_score=2.15)

        if len(text) <= 20:
            return ValidationResult(2, 3, 2, "caption is too short", hallucination_control=4, completeness=2, weighted_score=2.55)
        if len(text) > 400:
            return ValidationResult(3, 3, 2, "caption is too long", hallucination_control=4, completeness=2, weighted_score=2.9)

        return ValidationResult(4, 4, 4, "", source="local", hallucination_control=4, completeness=4, weighted_score=4.0)

    def _clamp_score(self, value: Any) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            return 1
        return max(1, min(5, score))

    def _weighted_score(
        self,
        scores: dict[str, int],
        model_weighted_score: Any = None,
    ) -> float:
        calculated = sum(scores[key] * weight for key, weight in WEIGHTED_RUBRIC.items())
        try:
            model_score = float(model_weighted_score)
        except (TypeError, ValueError):
            return round(calculated, 2)
        if model_score < 1 or model_score > 5:
            return round(calculated, 2)
        return round(model_score, 2)

    def _format_topic_list(self, topics: Optional[list[str]]) -> str:
        clean_topics = [topic for topic in topics or [] if topic]
        if not clean_topics:
            return "None"
        return "\n".join(f"- {topic}" for topic in clean_topics)
