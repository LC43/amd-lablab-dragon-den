from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.prompts import STYLE_DEFINITIONS


@dataclass
class StyleDefinition:
    key: str
    name: str
    description: str
    character_name: str = ""
    profile_image: str = ""
    traits: list[str] = field(default_factory=list)
    canned_responses: list[str] = field(default_factory=list)
    personality: str = ""
    signature_style: list[str] = field(default_factory=list)
    key_quote: str = ""


PROFILE_IMAGE_EXTENSIONS = {".avif", ".gif", ".jpg", ".jpeg", ".png", ".webp"}
ANIMATION_IMAGE_EXTENSIONS = PROFILE_IMAGE_EXTENSIONS


def parse_dragon_file(file_path: Path) -> dict[str, Any]:
    if not file_path.exists():
        return {}

    try:
        content = file_path.read_text(encoding="utf-8")
        sections = {}
        current_header = None
        current_content = []

        for line in content.splitlines():
            match = re.match(r"^#\s+(.+)$", line)
            if match:
                if current_header:
                    sections[current_header] = "\n".join(current_content).strip()
                current_header = match.group(1).strip().lower()
                current_content = []
            else:
                current_content.append(line)

        if current_header:
            sections[current_header] = "\n".join(current_content).strip()

        def parse_list(text: str) -> list[str]:
            items = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                first_char = line[0]
                if first_char in ("-", "*", "•"):
                    item = line[1:].strip()
                elif not first_char.isalnum() and first_char not in ('"', "'", "(", "[", "{"):
                    parts = line.split(maxsplit=1)
                    if len(parts) > 1:
                        item = parts[1].strip()
                    else:
                        item = line
                else:
                    item = line
                # Clean quotes and commas
                item = item.strip('",')
                if item:
                    items.append(item)
            return items

        canned_raw = sections.get("canned", "")
        canned_responses = parse_list(canned_raw)

        sig_raw = sections.get("signature style", "")
        signature_style = parse_list(sig_raw)

        traits_raw = sections.get("traits", "")
        traits = parse_list(traits_raw)

        key_quote = sections.get("key quote", "").strip().strip('"')

        return {
            "character_name": sections.get("name", "").strip(),
            "description": sections.get("description", "").strip(),
            "traits": traits,
            "canned_responses": canned_responses,
            "personality": sections.get("personality", "").strip(),
            "signature_style": signature_style,
            "key_quote": key_quote,
        }
    except Exception as e:
        import logging
        logging.getLogger("app").warning(f"Error parsing dragon file {file_path}: {e}")
        return {}


def _load_styles() -> list[StyleDefinition]:
    styles = []
    parent_dir = Path(__file__).resolve().parent.parent
    dragons_dir = parent_dir / "assets" / "dragons"

    for k, v in STYLE_DEFINITIONS.items():
        parsed = {}
        dragon_dir = dragons_dir / k
        markdown_files = sorted(dragon_dir.glob("*.md"))
        if markdown_files:
            parsed = parse_dragon_file(markdown_files[0])

        profile_image = ""
        profile_dir = dragon_dir / "profile"
        if profile_dir.exists():
            for image_path in sorted(profile_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in PROFILE_IMAGE_EXTENSIONS:
                    profile_image = f"/assets/dragons/{k}/profile/{image_path.name}"
                    break

        styles.append(
            StyleDefinition(
                key=k,
                name=v["name"],
                description=parsed.get("description") or v["description"],
                character_name=parsed.get("character_name") or "",
                profile_image=profile_image,
                traits=parsed.get("traits") or [],
                canned_responses=parsed.get("canned_responses") or [],
                personality=parsed.get("personality") or "",
                signature_style=parsed.get("signature_style") or [],
                key_quote=parsed.get("key_quote") or "",
            )
        )
    return styles


def _animation_frame_sets(dragon_key: str) -> list[list[str]]:
    parent_dir = Path(__file__).resolve().parent.parent
    animations_dir = parent_dir / "assets" / "dragons" / dragon_key / "animations"
    if not animations_dir.exists():
        return []

    frame_sets = []
    for animation_dir in sorted(path for path in animations_dir.iterdir() if path.is_dir()):
        frames = [
            f"/assets/dragons/{dragon_key}/animations/{animation_dir.name}/{image_path.name}"
            for image_path in sorted(animation_dir.iterdir())
            if image_path.is_file() and image_path.suffix.lower() in ANIMATION_IMAGE_EXTENSIONS
        ]
        if frames:
            frame_sets.append(frames)
    return frame_sets


ALL_STYLES: list[StyleDefinition] = _load_styles()


def get_style_names() -> list[str]:
    return [s.key for s in ALL_STYLES]


def get_style_profiles() -> list[dict[str, Any]]:
    return [
        {
            "key": style.key,
            "name": style.name,
            "description": style.description,
            "character_name": style.character_name,
            "profile_image": style.profile_image,
            "canned_responses": style.canned_responses,
            "animations": _animation_frame_sets(style.key),
        }
        for style in ALL_STYLES
    ]


def get_style_by_key(key: str) -> StyleDefinition | None:
    for s in ALL_STYLES:
        if s.key == key:
            return s
    return None
