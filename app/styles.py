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
    traits: list[str] = field(default_factory=list)
    canned_responses: list[str] = field(default_factory=list)
    personality: str = ""
    signature_style: list[str] = field(default_factory=list)
    key_quote: str = ""


STYLE_FILE_MAP = {
    "formal": "formal.md",
    "sarcastic": "sarcastic.md",
    "humorous_tech": "humorous_tech.md",
    "humorous_non_tech": "homorous_non_tech.md",
}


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
    dragons_dir = parent_dir / "docs" / "dragons"

    for k, v in STYLE_DEFINITIONS.items():
        filename = STYLE_FILE_MAP.get(k)
        parsed = {}
        if filename:
            parsed = parse_dragon_file(dragons_dir / filename)

        styles.append(
            StyleDefinition(
                key=k,
                name=v["name"],
                description=parsed.get("description") or v["description"],
                character_name=parsed.get("character_name") or "",
                traits=parsed.get("traits") or [],
                canned_responses=parsed.get("canned_responses") or [],
                personality=parsed.get("personality") or "",
                signature_style=parsed.get("signature_style") or [],
                key_quote=parsed.get("key_quote") or "",
            )
        )
    return styles


ALL_STYLES: list[StyleDefinition] = _load_styles()


def get_style_names() -> list[str]:
    return [s.key for s in ALL_STYLES]


def get_style_by_key(key: str) -> StyleDefinition | None:
    for s in ALL_STYLES:
        if s.key == key:
            return s
    return None
