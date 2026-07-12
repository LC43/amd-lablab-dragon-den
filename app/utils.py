from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def hash_url(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def check_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def run_cmd(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def load_json(path: Path) -> dict[str, Any] | list | None:
    if not path.exists():
        return None
    with open(path) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return None


def save_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)


def extract_json_object(text: str) -> dict[str, Any]:
    from app.logger import logger
    cleaned = text.strip()

    # 1. First try to parse the entire text as JSON directly
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown code block wrapper if present
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Try parsing again after code block strip
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # 3. Locate the JSON object using the first { and last }
    start = cleaned.find("{")
    if start != -1:
        end = cleaned.rfind("}")
        
        # Try clean parsing of the substring from first { to last }
        if end > start:
            candidate = cleaned[start : end + 1]
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

        # If clean parsing of the exact substring failed, it might be cut off.
        # Try repairing from first { to the very end of the text to capture all partial fields.
        candidate_to_end = cleaned[start:]
        try:
            from json_repair import repair_json
            repaired = repair_json(candidate_to_end)
            data = json.loads(repaired)
            if isinstance(data, dict):
                logger.info("Successfully repaired LLM JSON substring-to-end using json-repair")
                return data
        except Exception:
            pass

        # If that also failed, fallback to repairing the exact substring from first { to last }
        if end > start:
            candidate = cleaned[start : end + 1]
            try:
                from json_repair import repair_json
                repaired = repair_json(candidate)
                data = json.loads(repaired)
                if isinstance(data, dict):
                    logger.info("Successfully repaired LLM JSON substring using json-repair")
                    return data
            except Exception:
                pass

    # 4. As a last resort, try json-repair on the entire cleaned text

    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned)
        data = json.loads(repaired)
        if isinstance(data, dict):
            logger.info("Successfully repaired LLM JSON using json-repair")
            return data
    except Exception:
        pass

    logger.error("Failed to parse JSON response. Raw text: %s", text)
    raise ValueError("JSON response must be an object")


_REASONING_MAX_DIRECT_LENGTH = 600  # max chars before forcing reasoning-aware extraction

# Reasoning-model preamble patterns — lines that indicate chain-of-thought, not caption output.
_REASONING_STARTERS = (
    "the user wants",
    "the user says",
    "the user asked",
    "the user is",
    "let me ",
    "i need to",
    "we need to",
    "we should",
    "we can",
    "i don't need",
    "i should",
    "i'll ",
    "i will ",
    "i want to",
    "i think",
    "i see",
    "wait,",
    "hmm,",
    "okay,",
    "ok,",
    "actually,",
    "looking at",
    "looking more",
    "based on",
    "checking ",
    "first,",
    "now,",
    "so,",
    "draft",
    "attempt",
    "check:",
    "possible angle",
    "canonical ",
    "this is confusing",
    "this seems",
    "let's ",
    "let us ",
    "here is",
    "here's",
    "note:",
    "note that",
    "however,",
    "but wait",
    "but i",
    "but the",
    "but this",
    "validation issue",
    "style fit",
    "accuracy",
    "key details",
    "character traits",
    "constraints",
    "possible angles",
    "draft ideas",
    "requirements",
    "persona",
    "adopting the",
    "the raw",
    "analysis",
    "rewrite",
)


def extract_plain_caption(text: str) -> str:
    """Strip chain-of-thought reasoning and extract the final caption from a response.

    Kimi K2.6 (and other reasoning models) often prefix plain-text responses with
    lengthy chain-of-thought analysis.  The actual caption is usually either:
      1. The only content in the response (no reasoning), OR
      2. Enclosed in double-quotes somewhere in the response (draft captions).

    Strategy:
    - If the text is short and doesn't start with a reasoning marker, return as-is.
    - Otherwise, scan for the LAST double-quoted string that ends with sentence
      punctuation and is at least 20 chars (likely a complete caption sentence).
    - Fall back to backwards paragraph scan if no quoted candidate is found.
    """
    import re
    from app.logger import logger

    stripped = text.strip()
    if not stripped:
        return stripped

    # Strategy 0: extract content between <<<< and >>>> markers.
    import re as _re
    marker_match = _re.search(r'<<<<\s*(.*?)\s*>>>>', stripped, _re.DOTALL)
    if marker_match:
        result = marker_match.group(1).strip()
        if result:
            logger.info(
                "Extracted marker-wrapped caption from reasoning response (%d → %d chars)",
                len(text),
                len(result),
            )
            return result

    # If the full response is short and non-reasoning, return it directly.
    # Check if ANY line starts with a reasoning marker (model may ramble
    # mid-response, not just at the start).
    is_reasoning = False
    for line in stripped.splitlines():
        cleaned = line.lower().lstrip()
        if cleaned and any(cleaned.startswith(m) for m in _REASONING_STARTERS):
            is_reasoning = True
            break
    if not is_reasoning and len(stripped) < _REASONING_MAX_DIRECT_LENGTH:
        return stripped

    # Strategy 1: find all double-quoted strings, take the last complete-looking one.
    # A complete caption ends with . ! ? and is at least 20 characters.
    quoted = re.findall(r'"([^"]{20,})"', stripped)
    for candidate in reversed(quoted):
        candidate = candidate.strip()
        if candidate and candidate[-1] in ".!?":
            logger.info(
                "Extracted quoted caption from reasoning response (%d → %d chars)",
                len(text),
                len(candidate),
            )
            return candidate

    # Strategy 2: backwards paragraph scan — skip paragraphs that look like reasoning.
    paragraphs = [p.strip() for p in stripped.split("\n\n") if p.strip()]

    def _looks_like_reasoning(para: str) -> bool:
        first = para.splitlines()[0].lower().strip()
        return any(first.startswith(marker) for marker in _REASONING_STARTERS)

    for para in reversed(paragraphs):
        if not _looks_like_reasoning(para):
            # Take the last line of the paragraph and strip surrounding quotes.
            line = para.splitlines()[-1].strip().strip('"').strip("'")
            # Only accept if it looks like a proper sentence (ends with punctuation).
            if line and line[-1] in ".!?":
                logger.info(
                    "Stripped reasoning preamble from caption response (%d → %d chars)",
                    len(text),
                    len(line),
                )
                return line

    # Strategy 3: last non-empty line.
    for line in reversed(stripped.splitlines()):
        line = line.strip().strip('"').strip("'")
        if line:
            return line

    return stripped



def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"
