from __future__ import annotations

import json
import os
import random
import re
import inspect
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

from app.logger import logger
from app.prompts import DRAGON_B_FRAME_REACTION_TEMPLATE, DRAGON_B_SYSTEM_TEMPLATE
from app.utils import extract_plain_caption
from app.styles import ALL_STYLES, StyleDefinition, get_style_by_key
from app.validator import CaptionValidator, ValidationResult


class EmptyCaptionError(RuntimeError):
    pass


def _normalize_topic(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


_PLACEHOLDER_VALUES = {
    "",
    "-",
    "--",
    "---",
    ".",
    "..",
    "...",
    "…",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "unspecified",
    "not specified",
}

_CAPTION_EVIDENCE_LEAK_PATTERNS = (
    r"\bcanonical\s+(?:video\s+)?(?:summary|json|facts?)\b",
    r"\b(?:the\s+)?dataset\b",
    r"\bjson\b",
    r"\bmetadata\b",
    r"\bannotation(?:s)?\b",
    r"\bobservation(?:s)?\b",
    r"\b(?:video\s+)?frames?\b",
    r"\b(?:frame|frames)\s+of\b",
    r"\b(?:instance|instances)\b",
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+(?:identical\s+)?(?:frames?|instances?)\b",
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\s+identical\s+\w+",
)


def _is_placeholder_text(value: str) -> bool:
    cleaned = re.sub(r"\s+", " ", value).strip().lower()
    if cleaned in _PLACEHOLDER_VALUES:
        return True
    return bool(re.fullmatch(r"[\W_]*\.{2,}[\W_]*", cleaned))


def caption_leaks_evidence_format(caption: str) -> bool:
    lowered = caption.lower()
    return any(re.search(pattern, lowered) for pattern in _CAPTION_EVIDENCE_LEAK_PATTERNS)


def _clean_canonical_facts(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = re.sub(r"\s+", " ", value).strip()
        return "" if _is_placeholder_text(cleaned) else cleaned
    if isinstance(value, list):
        cleaned_items = []
        for item in value:
            cleaned = _clean_canonical_facts(item)
            if cleaned not in ("", None, [], {}):
                cleaned_items.append(cleaned)
        return cleaned_items
    if isinstance(value, dict):
        cleaned_dict = {}
        for key, item in value.items():
            cleaned = _clean_canonical_facts(item)
            if cleaned not in ("", None, [], {}):
                cleaned_dict[key] = cleaned
        return cleaned_dict
    return value


def extract_object_ocr_topics(canonical: dict[str, Any]) -> list[str]:
    topics = []
    seen = set()

    for item in canonical.get("objects", []) or []:
        if isinstance(item, dict):
            value = item.get("name")
        else:
            value = item
        if isinstance(value, str):
            topic = value.strip()
            if _is_placeholder_text(topic):
                continue
            normalized = _normalize_topic(topic)
            if len(normalized) >= 3 and normalized not in seen:
                seen.add(normalized)
                topics.append(topic)

    for item in canonical.get("ocr_text", []) or []:
        if isinstance(item, str):
            topic = item.strip()
            if _is_placeholder_text(topic):
                continue
            normalized = _normalize_topic(topic)
            if len(normalized) >= 3 and normalized not in seen:
                seen.add(normalized)
                topics.append(topic)

    return topics


def caption_mentions_topics(caption: str, topics: list[str]) -> list[str]:
    normalized_caption = f" {_normalize_topic(caption)} "
    mentioned = []
    for topic in topics:
        normalized_topic = _normalize_topic(topic)
        plural_topic = f"{normalized_topic}s" if normalized_topic and not normalized_topic.endswith("s") else ""
        if normalized_topic and (
            f" {normalized_topic} " in normalized_caption
            or (plural_topic and f" {plural_topic} " in normalized_caption)
        ):
            mentioned.append(topic)
    return mentioned


def caption_looks_incomplete(caption: str) -> bool:
    stripped = caption.strip()
    if not stripped:
        return True
    if caption_leaks_evidence_format(stripped):
        return True
    if not re.search(r"[A-Za-z0-9]", stripped):
        return True
    if sum(1 for c in stripped if c.isalnum()) < 8:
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


_FRAME_REACTION_META_PATTERNS = (
    r"\bwe need to\b",
    r"\bi need to\b",
    r"\bthe user\b",
    r"\bthe annotation\b",
    r"\bthis frame annotation\b",
    r"\bsingle[- ]frame\b",
    r"\bcaption as\b",
    r"\breacting to\b",
    r"\bcharacter is\b",
    r"\bstyle is\b",
    r"\bprompt\b",
    r"\breturn text\b",
    r"\bowns this frame\b",
    r"\bstays in focus\b",
    r"\bdominates the frame\b",
    r"\bis shown in\b",
    r"\bcan be seen\b",
    r"\bappears in\b",
    r"\bthe subject\b",
    r"\bthis frame features\b",
    r"\bis visible\b",
    r"\bin this shot\b",
    r"\bin the frame\b",
    r"\breact to this\b",
    r"\bshort,? witty\b",
    r"\bshort phrase\b",
    r"\bin 3 to 8\b",
    r"\bone.?liner\b",
    r"\bvideo snapshot\b",
)

_FRAME_REACTION_TRIVIAL_RESPONSES = {
    "a",
    "an",
    "and",
    "but",
    "or",
    "so",
    "the",
    "this",
    "that",
    "it",
    "yes",
    "no",
    "none",
    "null",
    "n/a",
}


def _list_names(items: Any) -> list[str]:
    names = []
    if not isinstance(items, list):
        return names
    for item in items:
        if isinstance(item, dict):
            value = item.get("name") or item.get("description")
        else:
            value = item
        if isinstance(value, str) and value.strip():
            names.append(value.strip())
    return names


def _clean_phrase(text: str, max_words: int = 9) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip().strip(".!?")
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words])
    return cleaned


def _first_distinct(primary: str, candidates: list[str]) -> str:
    primary_norm = _normalize_topic(primary)
    for candidate in candidates:
        if _normalize_topic(candidate) != primary_norm:
            return candidate
    return ""


def fallback_frame_reaction(observation: dict[str, Any]) -> str:
    subjects = _list_names(observation.get("subjects"))
    objects = _list_names(observation.get("objects"))
    events = _list_names(observation.get("events"))
    actions = observation.get("actions") if isinstance(observation.get("actions"), list) else []
    ocr_text = [
        text.strip()
        for text in observation.get("ocr_text", [])
        if isinstance(text, str) and text.strip()
    ]
    environment = observation.get("environment") if isinstance(observation.get("environment"), dict) else {}
    setting = environment.get("setting") if isinstance(environment, dict) else ""
    lighting = environment.get("lighting") if isinstance(environment, dict) else ""
    subject = subjects[0] if subjects else ""

    if events:
        return _clean_phrase(events[0])

    for action in actions:
        if not isinstance(action, dict):
            continue
        actor = action.get("subject") or subject
        verb = action.get("action")
        target = action.get("target")
        if actor and verb and target:
            return _clean_phrase(f"{actor} {verb} {target}")
        if actor and verb:
            return _clean_phrase(f"{actor} {verb}")

    if subject:
        distinct_object = _first_distinct(subject, objects)
        if distinct_object:
            return _clean_phrase(f"{subject} near {distinct_object}")
        if ocr_text:
            return _clean_phrase(f"{subject} passes {ocr_text[0]}")
        if setting:
            return _clean_phrase(f"{subject} in {setting}")
        if lighting and lighting != "unknown":
            return _clean_phrase(f"{subject} in {lighting}")
        return _clean_phrase(f"{subject} holds the scene still")

    if objects:
        return _clean_phrase(f"{objects[0]} enters view")
    if ocr_text:
        return _clean_phrase(f"{ocr_text[0]} gets the spotlight")
    if setting and lighting and lighting != "unknown":
        return _clean_phrase(f"{lighting} {setting}")
    if setting:
        return _clean_phrase(str(setting))
    return "Quiet moment, nothing to see"


def sanitize_frame_reaction(text: str, observation: dict[str, Any]) -> str:
    cleaned = extract_plain_caption(text).strip().strip('"\'')
    cleaned = re.sub(r"^\s*(caption|reaction|answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    lower = cleaned.lower()
    is_meta = any(re.search(pattern, lower) for pattern in _FRAME_REACTION_META_PATTERNS)
    is_trivial = lower.strip(" .!?") in _FRAME_REACTION_TRIVIAL_RESPONSES
    too_long = len(cleaned.split()) > 14 or len(cleaned) > 110
    too_short = sum(1 for char in cleaned if char.isalnum()) < 3
    if not cleaned or is_meta or is_trivial or too_short or too_long:
        return ""
    if re.search(r"\.$", cleaned) and not re.search(r"[!?]$", cleaned):
        cleaned = cleaned.rstrip(".")
    return cleaned


def sanitize_quick_chat_reply(text: str, max_words: int = 28, max_chars: int = 180) -> str:
    cleaned = extract_plain_caption(text).strip().strip('"\'')
    cleaned = re.sub(r"^\s*(reply|answer|dialogue|caption)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.split(r"[\r\n]+", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"\'')
    if not cleaned:
        return ""

    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return cleaned.strip().strip('"\'')


class DragonBCaptionGenerator:
    def __init__(
        self,
        backend: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        validator: Optional[CaptionValidator] = None,
        revision_attempts: int = 0,
        lora_models: dict[str, str] = {},
        use_lora: bool = False,
        unrepeated_topic: bool = False,
        emit_validation_events: bool = True,
        caption_workers: int = 4,
    ):
        self.backend = backend
        self.api_key = api_key or self._api_key_from_env()
        self.base_url = base_url or self._base_url_from_env()
        self.model = model
        self.validator = validator
        self.revision_attempts = revision_attempts
        self.lora_models = lora_models if use_lora else {}
        self.use_lora = use_lora
        self.unrepeated_topic = unrepeated_topic
        self.emit_validation_events = emit_validation_events
        self.caption_workers = max(1, caption_workers)
        self._active_covered_topics: list[str] = []
        self._active_duplicate_topics: list[str] = []
        self._last_caption_validation_status = "unvalidated"

    def _build_profile(self, style: StyleDefinition) -> str:
        lines = []
        if style.description:
            lines.append(f"Description: {style.description}")
        if style.traits:
            lines.append("Traits:\n" + "\n".join(f"- {t}" for t in style.traits))
        if style.personality:
            lines.append(f"Personality: {style.personality}")
        if style.signature_style:
            lines.append("Signature Style:\n" + "\n".join(f"- {s}" for s in style.signature_style))
        if style.canned_responses:
            lines.append(
                "Canned responses/Catchphrases (for tone reference only):\n" +
                "\n".join(f'- "{r}"' for r in style.canned_responses)
            )
        if style.key_quote:
            lines.append(f'Key Quote: "{style.key_quote}"')
        return "\n\n".join(lines)

    def generate_frame_reaction(
        self,
        observation: dict[str, Any],
        style_key: str,
        merged_context: dict[str, Any] | None = None,
    ) -> str:
        style = get_style_by_key(style_key)
        if style is None:
            raise ValueError(f"Unknown frame reaction style: {style_key}")
        character_name = style.character_name or style.name
        system_prompt = DRAGON_B_FRAME_REACTION_TEMPLATE.format(
            character_name=character_name,
            character_profile=self._build_profile(style),
        )
        lines = [f"Frame annotation:\n{json.dumps(observation, ensure_ascii=False)}"]
        if merged_context:
            lines.append(f"Overall video context:\n{json.dumps(merged_context, ensure_ascii=False)}")
        lines.append(f"React as {character_name} in 3 to 8 words.")
        user_prompt = "\n\n".join(lines)
        if self.backend in ("openai", "fireworks"):
            text = self._call_openai_compatible(
                system_prompt, user_prompt, temperature=1.0, max_tokens=500,
                model=self._model_for_style(style),
            )
        elif self.backend == "ollama":
            text = self._call_ollama(system_prompt, user_prompt, temperature=1.0)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")
        return sanitize_frame_reaction(text, observation)

    def generate_quick_chat_reply(
        self,
        source_style: StyleDefinition,
        source_text: str,
        reply_style: StyleDefinition,
    ) -> str:
        source_name = source_style.character_name or source_style.name
        reply_name = reply_style.character_name or reply_style.name
        system_prompt = (
            f"You are the dragon {reply_name}.\n"
            f"{self._build_profile(reply_style)}\n\n"
            "You are casually idle-chatting with another selected dragon while a video job runs.\n"
            "Reply in character to the latest line. Output one short raw dialogue line only.\n"
            "Do not write JSON, markdown, labels, greetings, stage directions, speaker names, or metadata.\n"
            "Wrap your reply in <<<< and >>>> markers."
        )
        user_prompt = (
            f"The original dragon is {source_name} ({source_style.name}).\n"
            f"Latest quick-chat line:\n{source_text.strip()}\n\n"
            f"Reply as {reply_name} in one short line."
        )
        if self.backend in ("openai", "fireworks"):
            text = self._call_openai_compatible(
                system_prompt,
                user_prompt,
                temperature=1.0,
                max_tokens=120,
                model=self._model_for_style(reply_style),
            )
        elif self.backend == "ollama":
            text = self._call_ollama(system_prompt, user_prompt, temperature=1.0)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        reply = sanitize_quick_chat_reply(text)
        if not reply:
            raise EmptyCaptionError("Model returned empty quick-chat reply")
        return reply

    def generate_all(
        self,
        canonical: dict[str, Any],
        requested_styles: Optional[list[str]] = None,
        progress: Optional[Callable[..., None]] = None,
        phase_b_deadline: float | None = None,
    ) -> dict[str, str]:
        styles = self._resolve_styles(requested_styles)
        reference_topics = extract_object_ocr_topics(canonical) if self.unrepeated_topic else []
        covered_topics: list[str] = []

        def report_progress(message: str, updates: dict[str, Any] | None = None) -> None:
            if not progress:
                return
            if updates is None:
                progress(message)
                return
            try:
                params = list(inspect.signature(progress).parameters.values())
                accepts_updates = len(params) >= 2 or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    for p in params
                )
            except Exception:
                accepts_updates = False
            if accepts_updates:
                progress(message, updates)
            else:
                progress(message)

        def process_style(style):
            def remember_topics(caption: str) -> None:
                if not self.unrepeated_topic or style.key == "formal":
                    return
                for topic in caption_mentions_topics(caption, reference_topics):
                    if topic not in covered_topics:
                        covered_topics.append(topic)

            caption = self._generate_with_validation(
                canonical,
                style,
                progress=progress,
                reference_topics=reference_topics,
                covered_topics=covered_topics,
                remember_topics=remember_topics,
                phase_b_deadline=phase_b_deadline,
            )
            report_progress(
                f"[{style.character_name or style.name}] Final commentary approved.",
                {"captions": {style.key: caption}},
            )
            return style.key, caption

        if self.unrepeated_topic or len(styles) <= 1:
            captions = dict(process_style(style) for style in styles)
        else:
            captions: dict[str, str] = {}
            max_workers = min(self.caption_workers, len(styles))
            logger.info("Generating %d caption style(s) in parallel with %d worker(s)", len(styles), max_workers)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(process_style, style): style for style in styles}
                for future in as_completed(futures):
                    key, caption = future.result()
                    captions[key] = caption

            captions = {style.key: captions[style.key] for style in styles if style.key in captions}
        logger.info("Generated %d caption styles", len(captions))
        return captions

    def _report_progress(
        self,
        progress: Optional[Callable[..., None]],
        message: str,
        updates: dict[str, Any] | None = None,
    ) -> None:
        if not progress:
            return
        if updates is None:
            progress(message)
            return
        try:
            params = list(inspect.signature(progress).parameters.values())
            accepts_updates = len(params) >= 2 or any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in params
            )
        except Exception:
            accepts_updates = False
        if accepts_updates:
            progress(message, updates)
        else:
            progress(message)

    def _validation_result_event(
        self,
        style: StyleDefinition,
        caption: str,
        judge: ValidationResult,
        status: str,
    ) -> dict[str, Any]:
        return {
            "type": "validation_result",
            "style": style.key,
            "dragon_name": style.character_name or style.name,
            "caption": caption,
            "status": status,
            "issue": judge.issue or "",
            "style_fit": judge.style_fit,
            "accuracy": judge.accuracy,
            "specificity": judge.specificity,
            "hallucination_control": judge.hallucination_control,
            "completeness": judge.completeness,
            "weighted_score": judge.weighted_score,
            "source": judge.source,
        }

    def _validation_reply_event(
        self,
        commenter_style: StyleDefinition,
        text: str,
        reply_to_caption: str,
        issue: str,
    ) -> dict[str, Any]:
        return {
            "type": "validation_reply",
            "style": commenter_style.key,
            "dragon_name": commenter_style.character_name or commenter_style.name,
            "text": text,
            "reply_to_caption": reply_to_caption,
            "issue": issue,
        }

    def _emit_validation_result(
        self,
        progress: Optional[Callable[..., None]],
        message: str,
        style: StyleDefinition,
        caption: str,
        judge: ValidationResult,
        status: str,
    ) -> None:
        if not self.emit_validation_events:
            return
        self._report_progress(
            progress,
            message,
            {
                "validation_events": [
                    self._validation_result_event(style, caption, judge, status)
                ]
            },
        )

    def _emit_failure_comment(
        self,
        progress: Optional[Callable[..., None]],
        failed_caption: str,
        issue: str,
        commenter_style: StyleDefinition,
        comment: str,
    ) -> None:
        if not self.emit_validation_events:
            return
        commenter_dragon_name = commenter_style.character_name or commenter_style.name
        self._report_progress(
            progress,
            f"[{commenter_dragon_name}] {comment}",
            {
                "validation_events": [
                    self._validation_reply_event(
                        commenter_style,
                        comment,
                        failed_caption,
                        issue,
                    )
                ]
            },
        )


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

    def _model_for_style(self, style: StyleDefinition) -> str:
        return self.lora_models.get(style.key, self.model)

    def _generate_with_validation(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        progress: Optional[Callable[..., None]] = None,
        reference_topics: Optional[list[str]] = None,
        covered_topics: Optional[list[str]] = None,
        remember_topics: Optional[Callable[[str], None]] = None,
        phase_b_deadline: float | None = None,
    ) -> str:
        dragon_name = style.character_name or style.name
        canonical = _clean_canonical_facts(canonical)
        reference_topics = reference_topics or (extract_object_ocr_topics(canonical) if self.unrepeated_topic else [])
        covered_topics = covered_topics or []
        is_non_formal = self.unrepeated_topic and style.key != "formal"
        self._active_covered_topics = list(covered_topics) if is_non_formal else []
        self._active_duplicate_topics = []
        self._last_caption_validation_status = "unvalidated"
        if progress:
            progress(f"[{dragon_name}] Generating initial commentary response...")

        caption = self._generate_valid_caption(
            canonical,
            style,
            progress=progress,
            phase_b_deadline=phase_b_deadline,
        )

        if self.validator is None:
            if progress:
                progress(f"[{dragon_name}] Generated: \"{caption}\" (no validator configured)")
            self._last_caption_validation_status = "unvalidated"
            if remember_topics:
                remember_topics(caption)
            return caption

        if progress:
            progress(f"[{dragon_name}] Generated candidate: \"{caption}\"")
            progress(f"[{dragon_name}] Running validation...")

        duplicate_topics = (
            [topic for topic in caption_mentions_topics(caption, reference_topics) if topic in covered_topics]
            if is_non_formal
            else []
        )
        self._active_duplicate_topics = duplicate_topics
        judge = self._judge_caption(canonical, style, caption, covered_topics, duplicate_topics)
        logger.info(
            "Validation for %s: style=%d accuracy=%d specificity=%d source=%s",
            style.key,
            judge.style_fit,
            judge.accuracy,
            judge.specificity,
            judge.source,
        )
        passed = judge.passes(self.validator.min_score)
        if passed:
            self._last_caption_validation_status = "passed"
            if progress:
                self._emit_validation_result(
                    progress,
                    f"[{dragon_name}] Validation passed (style={judge.style_fit}, accuracy={judge.accuracy}, specificity={judge.specificity})",
                    style,
                    caption,
                    judge,
                    "passed",
                )
            if remember_topics:
                remember_topics(caption)
            return caption

        if progress:
            self._emit_validation_result(
                progress,
                f"[{dragon_name}] Validation failed: {judge.issue or 'low score'} (style={judge.style_fit}, accuracy={judge.accuracy}, specificity={judge.specificity})",
                style,
                caption,
                judge,
                "failed",
            )
            if self.emit_validation_events and ALL_STYLES:
                commenter_style = random.choice(ALL_STYLES)
                comment = self._generate_failure_comment(
                    failed_dragon_name=dragon_name,
                    failed_style_name=style.name,
                    issue=judge.issue or 'low score',
                    commenter_style=commenter_style,
                )
                if comment:
                    self._emit_failure_comment(
                        progress,
                        caption,
                        judge.issue or "low score",
                        commenter_style,
                        comment,
                    )

        revised = caption
        attempt = 0
        while attempt < self.revision_attempts:
            if not self._has_phase_b_time(phase_b_deadline):
                msg = f"[{dragon_name}] Phase B retry budget exhausted; using last generated commentary."
                logger.warning(msg)
                if progress:
                    progress(msg)
                self._last_caption_validation_status = "failed_budget_exhausted"
                if remember_topics:
                    remember_topics(revised)
                return revised
            attempt += 1
            msg = f"[{dragon_name}] Revising caption (attempt {attempt}) due to: {judge.issue or 'low score'}"
            logger.info(msg)
            if progress:
                progress(msg)
            try:
                self._active_covered_topics = list(covered_topics) if is_non_formal else []
                self._active_duplicate_topics = duplicate_topics
                revised = self._revise(canonical, style, revised, judge.issue)
            except EmptyCaptionError:
                msg = f"[{dragon_name}] Revision returned empty content; requesting a fresh reaction"
                logger.warning(msg)
                if progress:
                    progress(msg)
                revised = self._generate_valid_caption(
                    canonical,
                    style,
                    use_initial=False,
                    progress=progress,
                    phase_b_deadline=phase_b_deadline,
                )
            if self._caption_looks_incomplete(revised):
                msg = f"[{dragon_name}] Revision looked incomplete; requesting a fresh reaction"
                logger.warning(msg)
                if progress:
                    progress(msg)
                revised = self._generate_valid_caption(
                    canonical,
                    style,
                    use_initial=False,
                    progress=progress,
                    phase_b_deadline=phase_b_deadline,
                )

            if progress:
                progress(f"[{dragon_name}] Revised candidate: \"{revised}\"")
                progress(f"[{dragon_name}] Running validation on revised candidate...")
            duplicate_topics = (
                [topic for topic in caption_mentions_topics(revised, reference_topics) if topic in covered_topics]
                if is_non_formal
                else []
            )
            self._active_duplicate_topics = duplicate_topics
            judge = self._judge_caption(canonical, style, revised, covered_topics, duplicate_topics)
            if judge.passes(self.validator.min_score):
                self._last_caption_validation_status = "passed"
                if progress:
                    self._emit_validation_result(
                        progress,
                        f"[{dragon_name}] Revision validation passed (style={judge.style_fit}, accuracy={judge.accuracy}, specificity={judge.specificity})",
                        style,
                        revised,
                        judge,
                        "passed",
                    )
                if remember_topics:
                    remember_topics(revised)
                return revised
            logger.info(
                "Revision %d for %s still weak: style=%d accuracy=%d specificity=%d",
                attempt,
                style.key,
                judge.style_fit,
                judge.accuracy,
                judge.specificity,
            )
            if progress:
                self._emit_validation_result(
                    progress,
                    f"[{dragon_name}] Revised caption still failed: {judge.issue or 'low score'} (style={judge.style_fit}, accuracy={judge.accuracy}, specificity={judge.specificity})",
                    style,
                    revised,
                    judge,
                    "failed",
                )
                if self.emit_validation_events and ALL_STYLES:
                    commenter_style = random.choice(ALL_STYLES)
                    comment = self._generate_failure_comment(
                        failed_dragon_name=dragon_name,
                        failed_style_name=style.name,
                        issue=judge.issue or 'low score',
                        commenter_style=commenter_style,
                    )
                    if comment:
                        self._emit_failure_comment(
                            progress,
                            revised,
                            judge.issue or "low score",
                            commenter_style,
                            comment,
                        )

        if progress:
            progress(f"[{dragon_name}] Exhausted revision attempts; using grounded fallback commentary.")
        fallback = self._fallback_caption(canonical, style)
        self._last_caption_validation_status = "fallback"
        if remember_topics:
            remember_topics(fallback)
        return fallback

    def _judge_caption(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        caption: str,
        covered_topics: list[str],
        duplicate_topics: list[str],
    ):
        if self.unrepeated_topic and duplicate_topics:
            return ValidationResult(
                4,
                4,
                3,
                f"duplicate covered object/OCR topic(s): {', '.join(duplicate_topics)}",
                hallucination_control=4,
                completeness=4,
                weighted_score=3.8,
            )
        try:
            params = inspect.signature(self.validator.judge).parameters
            if "covered_topics" in params:
                return self.validator.judge(
                    canonical,
                    style,
                    caption,
                    covered_topics=covered_topics,
                    duplicate_topics=duplicate_topics,
                )
        except Exception:
            pass
        return self.validator.judge(canonical, style, caption)

    def _generate_failure_comment(
        self,
        failed_dragon_name: str,
        failed_style_name: str,
        issue: str,
        commenter_style: StyleDefinition,
    ) -> str:
        commenter_name = commenter_style.character_name or commenter_style.name

        system_prompt = (
            f"You are the dragon {commenter_name}.\n"
            f"Personality: {commenter_style.personality}\n"
            f"Traits: {', '.join(commenter_style.traits)}\n"
            f"Signature Style: {', '.join(commenter_style.signature_style)}\n"
            f"Key Quote: {commenter_style.key_quote}\n\n"
            f"You are watching a caption generated by another dragon ({failed_dragon_name}) fail validation.\n"
            f"The style of the failed caption was: {failed_style_name}.\n"
            f"The caption failed validation because of this issue: \"{issue}\".\n\n"
            "Write a very short, quick, single-sentence reaction (under 15 words) in character commenting on the failure or the reason it failed.\n"
            "Be witty, funny, sarcastic, or analytical depending on your persona.\n"
            "Do NOT write any introduction, greetings, JSON, markdown, or metadata. Output ONLY the raw character dialogue."
        )
        user_prompt = "React to this caption validation failure."

        try:
            if self.backend in ("openai", "fireworks"):
                comment = self._call_openai_compatible(
                    system_prompt,
                    user_prompt,
                    temperature=1.0,
                    max_tokens=560,
                    model=self._model_for_style(commenter_style),
                )
            elif self.backend == "ollama":
                comment = self._call_ollama(
                    system_prompt,
                    user_prompt,
                    temperature=1.0,
                )
            else:
                comment = ""

            comment = comment.strip().strip('"\'')
        except Exception as e:
            logger.warning("Failed to generate dragon failure comment: %s", e)
            comment = ""

        if not comment and commenter_style.canned_responses:
            comment = random.choice(commenter_style.canned_responses).strip().strip('"\'')

        return comment

    def _generate_valid_caption(
        self,
        canonical: dict[str, Any],
        style: StyleDefinition,
        use_initial: bool = True,
        progress: Optional[Callable[..., None]] = None,
        phase_b_deadline: float | None = None,
    ) -> str:
        dragon_name = style.character_name or style.name
        if use_initial:
            try:
                caption = self._generate(canonical, style)
                if not self._caption_looks_incomplete(caption):
                    return caption
                msg = f"[{dragon_name}] Generated response looks incomplete; retrying..."
                logger.warning(msg)
                if progress:
                    progress(msg)
            except EmptyCaptionError:
                msg = f"[{dragon_name}] Generated response was empty; retrying..."
                logger.warning(msg)
                if progress:
                    progress(msg)

        max_retries = 10
        attempt = 0
        while attempt < max_retries:
            if not self._has_phase_b_time(phase_b_deadline):
                msg = f"[{dragon_name}] Phase B retry budget exhausted before retry attempt {attempt + 1}; using fallback caption."
                logger.warning(msg)
                if progress:
                    progress(msg)
                break
            attempt += 1
            try:
                caption = self._generate_retry(canonical, style)
            except EmptyCaptionError:
                msg = f"[{dragon_name}] Retry attempt {attempt} returned empty response"
                logger.warning(msg)
                if progress:
                    progress(msg)
                continue
            if not self._caption_looks_incomplete(caption):
                return caption
            msg = f"[{dragon_name}] Retry attempt {attempt} still looked incomplete"
            logger.warning(msg)
            if progress:
                progress(msg)

        msg = f"[{dragon_name}] Exhausted {max_retries} retry attempts; using fallback caption."
        logger.warning(msg)
        if progress:
            progress(msg)
        return self._fallback_caption(canonical, style)

    @staticmethod
    def _has_phase_b_time(phase_b_deadline: float | None) -> bool:
        return phase_b_deadline is None or time.monotonic() < phase_b_deadline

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

    def _topic_guidance(self) -> str:
        lines = []
        if self._active_covered_topics:
            lines.append(
                "Already covered object/OCR topics from approved non-formal dragons:\n"
                + "\n".join(f"- {topic}" for topic in self._active_covered_topics)
            )
            lines.append(
                "Avoid repeating those object/OCR topics when another accurate detail is available."
            )
        if self._active_duplicate_topics:
            lines.append(
                "This attempt repeated covered topic(s): "
                + ", ".join(self._active_duplicate_topics)
                + ". Choose a different object or visible text detail if possible."
            )
        return "\n\n".join(lines)

    def _generate(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        system_prompt = self._get_system_prompt(style)

        user_prompt = (
            "Private internal video evidence. Use it only to understand what happens in the video; "
            "do not mention the dataset, JSON, frames, annotations, observations, frame count, or instances in the caption.\n"
            "If the same subject appears across sampled frames, describe it once; do not convert sampled repetition into multiple visible copies.\n"
            f"{json.dumps(canonical, indent=2, ensure_ascii=False)}\n\n"
            f"Write a {style.name} caption about the video itself."
        )
        topic_guidance = self._topic_guidance()
        if topic_guidance:
            user_prompt += f"\n\n{topic_guidance}"

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(system_prompt, user_prompt, temperature=1.0, model=self._model_for_style(style))
        elif self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature=1.0)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _generate_retry(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        system_prompt = self._get_system_prompt(style)
        user_prompt = (
            "The previous response was invalid, empty, too short, or failed validation.\n"
            "Write a replacement reaction for this same dragon/persona.\n"
            "Use the following private internal video evidence only to understand the visible video content.\n"
            "Do not mention the dataset, JSON, frames, annotations, observations, frame count, or instances.\n"
            "If the same subject appears across sampled frames, describe it once; do not convert sampled repetition into multiple visible copies.\n"
            f"{json.dumps(canonical, ensure_ascii=False)}\n\n"
            "Return exactly one non-empty caption sentence in the required tone/style. "
            "Do not return JSON, markdown, labels, analysis, symbols only, or an empty message."
        )
        topic_guidance = self._topic_guidance()
        if topic_guidance:
            user_prompt += f"\n\n{topic_guidance}"

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(
                system_prompt,
                user_prompt,
                temperature=1.0,
                max_tokens=1024 if self.backend == "fireworks" else 240,
                model=self._model_for_style(style),
            )
        if self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature=1.0)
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
            "Revise the caption using only the private internal video evidence.\n"
            "The caption must describe the video itself, not the evidence format.\n"
            "Do not mention the dataset, JSON, frames, annotations, observations, frame count, or instances.\n"
            "If the same subject appears across sampled frames, describe it once; do not convert sampled repetition into multiple visible copies.\n"
            f"Validation issue: {issue or 'low judge score'}\n\n"
            f"Private internal video evidence:\n{json.dumps(canonical, indent=2, ensure_ascii=False)}\n\n"
            f"Previous caption:\n{caption}\n\n"
            "Return only the improved caption text."
        )
        topic_guidance = self._topic_guidance()
        if topic_guidance:
            user_prompt += f"\n\n{topic_guidance}"

        if self.backend in ("openai", "fireworks"):
            return self._call_openai_compatible(system_prompt, user_prompt, temperature=1.0, model=self._model_for_style(style))
        if self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature=1.0)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _call_openai(self, system: str, user: str) -> str:
        return self._call_openai_compatible(system, user)

    def _call_openai_compatible(
        self,
        system: str,
        user: str,
        temperature: float = 1.0,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        resolved = model or self.model
        try:
            return self._do_openai_compatible_call(client, resolved, system, user, temperature, max_tokens)
        except Exception:
            if resolved != self.model:
                logger.warning(
                    "Model %s failed, falling back to %s",
                    resolved, self.model,
                )
                return self._do_openai_compatible_call(client, self.model, system, user, temperature, max_tokens)
            raise

    def _do_openai_compatible_call(
        self,
        client,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int | None,
    ) -> str:
        resolved_max_tokens = max_tokens or (4096 if self.backend == "fireworks" else 240)
        logger.info(
            "Pinging caption LLM backend=%s model=%s temperature=%.2f max_tokens=%s",
            self.backend,
            model,
            temperature,
            resolved_max_tokens,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=resolved_max_tokens,
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            logger.warning(
                "Empty caption response from model=%s backend=%s response_id=%s finish_reason=%s",
                model,
                self.backend,
                getattr(response, "id", None),
                getattr(choice, "finish_reason", None),
            )
            raise EmptyCaptionError("Model returned empty caption content")
        return extract_plain_caption(content)

    def _caption_looks_incomplete(self, caption: str) -> bool:
        return caption_looks_incomplete(caption)

    def _fallback_caption(self, canonical: dict[str, Any], style: StyleDefinition) -> str:
        canonical = _clean_canonical_facts(canonical)
        subjects = [s.get("name", "") for s in canonical.get("subjects", []) if s.get("name")]
        actions = [a.get("action", "") for a in canonical.get("actions", []) if a.get("action")]
        objects = [o.get("name", "") for o in canonical.get("objects", []) if o.get("name")]
        env = canonical.get("environment", {}) or {}
        setting = (env.get("setting") or "the scene").strip()

        useful_subjects = [
            subject for subject in subjects
            if subject.strip().lower() not in {"video", "the video", "scene", "unknown"}
            and "unidentifiable" not in subject.strip().lower()
            and "unidentified" not in subject.strip().lower()
        ]
        action_text = actions[0].strip() if actions else ""
        if not useful_subjects and not objects and not action_text and setting == "the scene":
            base = "The clip shows limited visible detail."
            if style.key == "sarcastic":
                return "The clip shows limited visible detail, which is bold for a visual medium."
            if style.key == "humorous_tech":
                return "The clip shows limited visible detail, like a bug report with no repro steps."
            if style.key == "humorous_non_tech":
                return "The clip shows limited visible detail, leaving the imagination to do overtime."
            return base

        action_text = action_text or "shows limited visible detail"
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

    def _call_ollama(self, system: str, user: str, temperature: float = 1.0) -> str:
        import httpx

        base = self.base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{base.rstrip('/')}/api/chat"
        logger.info(
            "Pinging caption LLM backend=ollama model=%s temperature=%.2f",
            self.model,
            temperature,
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }

        resp = httpx.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return extract_plain_caption(data["message"]["content"])
