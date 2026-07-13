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


def test_frame_reaction_workers_defaults_to_bounded_max_workers():
    assert Config.from_dict({"max_workers": 9}).frame_reaction_workers == 4
    assert Config.from_dict({"max_workers": 2}).frame_reaction_workers == 2


def test_local_network_videos_are_enabled_by_default():
    assert Config.from_dict({}).allow_local_network_videos is True


def test_interactive_pipeline_features_are_disabled_by_default():
    config = Config.from_dict({})

    assert config.enable_frame_reactions is False
    assert config.emit_validation_events is False


def test_default_text_model_is_deepseek_not_reasoning_model(monkeypatch):
    monkeypatch.delenv("FIREWORKS_MODEL", raising=False)
    monkeypatch.delenv("FIREWORKS_TEXT_MODEL", raising=False)

    config = Config.from_env()

    assert config.llm_model == "accounts/fireworks/models/deepseek-v4-pro"
    assert config.vision_model == "accounts/fireworks/models/kimi-k2p6"
