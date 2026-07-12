from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def load_dotenv_file(path: Path = Path(".env")) -> None:
    if not path.exists():
        return

    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Config:
    input_path: Path = Path("input/tasks.json")
    output_path: Path = Path("output/results.json")
    cache_dir: Path = Path("cache")
    work_dir: Path = Path("work")

    fps: float = 1.0
    scene_threshold: float = 30.0
    frame_scale: str = "800:-2"
    frame_quality: int = 5

    whisper_model: str = "base"
    whisper_device: str = "auto"
    whisper_compute_type: str = "float16"

    llm_backend: str = "fireworks"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: str = "accounts/fireworks/models/kimi-k2p6"

    vision_backend: str = "fireworks"
    vision_api_key: Optional[str] = None
    vision_base_url: Optional[str] = None
    vision_model: str = "accounts/fireworks/models/kimi-k2p6"
    # Review/correction pass uses the same vision model so it can verify frames.
    # Override with FIREWORKS_REVIEW_MODEL if desired.
    vision_review_model: Optional[str] = None
    vision_detail: str = "low"

    validation_enabled: bool = True
    validation_backend: str = "fireworks"
    validation_api_key: Optional[str] = None
    validation_base_url: Optional[str] = None
    validation_model: str = "accounts/fireworks/models/deepseek-v4-pro"
    validation_min_score: int = 4
    caption_revision_attempts: int = 1
    lora_models: dict[str, str] = field(default_factory=dict)

    max_workers: int = 4
    download_retries: int = 3
    download_timeout: int = 120

    max_total_duration_sec: int = 600
    max_frames: int = 300
    max_vision_frames: int = 24
    vision_batch_size: int = 16

    enable_caching: bool = True
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Config:
        load_dotenv_file()
        kwargs = {}
        for f in cls.__annotations__:
            env_val = os.environ.get(f.upper())
            if env_val is None:
                continue
            default_val = getattr(cls, f)
            if isinstance(default_val, bool):
                kwargs[f] = env_val.lower() in ("1", "true", "yes")
            elif isinstance(default_val, int):
                kwargs[f] = int(env_val)
            elif isinstance(default_val, float):
                kwargs[f] = float(env_val)
            elif isinstance(default_val, Path):
                kwargs[f] = Path(env_val)
            else:
                kwargs[f] = env_val
        config = cls(**kwargs)

        fireworks_key = os.environ.get("FIREWORKS_API_KEY")
        fireworks_base_url = os.environ.get(
            "FIREWORKS_BASE_URL",
            "https://api.fireworks.ai/inference/v1",
        )
        fireworks_model = os.environ.get("FIREWORKS_MODEL")
        fireworks_text_model = os.environ.get("FIREWORKS_TEXT_MODEL") or fireworks_model
        fireworks_vision_model = os.environ.get("FIREWORKS_VISION_MODEL") or fireworks_model
        fireworks_review_model = os.environ.get("FIREWORKS_REVIEW_MODEL")
        fireworks_validation_model = os.environ.get("FIREWORKS_VALIDATION_MODEL")

        if config.llm_backend == "fireworks":
            config.llm_api_key = config.llm_api_key or fireworks_key
            config.llm_base_url = config.llm_base_url or fireworks_base_url
            config.llm_model = fireworks_text_model or config.llm_model

        if config.vision_backend == "fireworks":
            config.vision_api_key = config.vision_api_key or fireworks_key
            config.vision_base_url = config.vision_base_url or fireworks_base_url
            config.vision_model = fireworks_vision_model or config.vision_model
            if fireworks_review_model:
                config.vision_review_model = fireworks_review_model

        if config.validation_backend == "fireworks":
            config.validation_api_key = config.validation_api_key or fireworks_key
            config.validation_base_url = config.validation_base_url or fireworks_base_url
            if fireworks_validation_model:
                config.validation_model = fireworks_validation_model

        lora_raw = os.environ.get("LORA_MODELS", "")
        if lora_raw:
            try:
                config.lora_models = json.loads(lora_raw)
            except json.JSONDecodeError:
                import logging
                logging.getLogger("app").warning("Failed to parse LORA_MODELS env var, ignoring")

        return config

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        kwargs = {}
        for f in cls.__annotations__:
            if f in d:
                val = d[f]
                if isinstance(getattr(cls, f), Path):
                    val = Path(val)
                kwargs[f] = val
        return cls(**kwargs)

    def to_dict(self) -> dict:
        d = {}
        for f in self.__annotations__:
            val = getattr(self, f)
            if isinstance(val, Path):
                val = str(val)
            d[f] = val
        return d
