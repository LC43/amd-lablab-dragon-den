from __future__ import annotations

from pathlib import Path

from app.config import Config


def test_from_env_parses_lora_models_default_factory_field(monkeypatch):
    monkeypatch.setenv(
        "LORA_MODELS",
        '{"formal": "accounts/fireworks/models/formal-lora"}',
    )

    config = Config.from_env()

    assert config.lora_models == {
        "formal": "accounts/fireworks/models/formal-lora",
    }


def test_from_env_coerces_path_fields(monkeypatch):
    monkeypatch.setenv("CACHE_DIR", "custom-cache")

    config = Config.from_env()

    assert config.cache_dir == Path("custom-cache")


def test_from_dict_handles_default_factory_fields():
    config = Config.from_dict(
        {
            "cache_dir": "custom-cache",
            "lora_models": {"formal": "model-a"},
        }
    )

    assert config.cache_dir == Path("custom-cache")
    assert config.lora_models == {"formal": "model-a"}
