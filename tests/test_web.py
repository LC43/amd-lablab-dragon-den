from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from app import web


class NoopExecutor:
    def submit(self, fn, *args, **kwargs):
        return None


def make_client(tmp_path: Path, executor=None, config_factory=None) -> TestClient:
    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=config_factory or web.Config.from_env,
    )
    return TestClient(web.create_app(params=params, executor=executor or NoopExecutor()))


def test_build_commentary_timeline_uses_requested_style_order():
    captions = {
        "formal": "A city street carries traffic under autumn trees.",
        "sarcastic": "Cars bravely discover the concept of a road.",
    }

    timeline = web.build_commentary_timeline(captions, ["sarcastic", "formal"], 30)

    assert [line["style"] for line in timeline] == ["sarcastic", "formal"]
    assert timeline[0]["start"] == 1.0
    assert timeline[0]["end"] > timeline[0]["start"]
    assert timeline[1]["start"] > timeline[0]["start"]


def test_build_commentary_timeline_handles_missing_captions():
    timeline = web.build_commentary_timeline(
        {"formal": "A concise caption."},
        ["formal", "sarcastic"],
        4,
    )

    assert len(timeline) == 1
    assert timeline[0]["style"] == "formal"
    assert timeline[0]["end"] <= 4.0


def test_build_commentary_timeline_stays_inside_short_video_duration():
    captions = {
        "formal": "One dragon watches traffic.",
        "sarcastic": "Two cars discover asphalt.",
        "humorous_tech": "Three packets cross the street.",
        "humorous_non_tech": "Four trees witness the scene.",
    }

    timeline = web.build_commentary_timeline(captions, list(captions), 6)

    assert len(timeline) == 4
    assert all(0 <= line["start"] < line["end"] <= 6 for line in timeline)


def test_build_commentary_timeline_filters_invalid_captions():
    timeline = web.build_commentary_timeline(
        {
            "formal": "A valid caption enters the timeline.",
            "humorous_tech": "-",
            "sarcastic": "-.",
        },
        ["formal", "humorous_tech", "sarcastic"],
        10,
    )

    assert [line["style"] for line in timeline] == ["formal"]


def test_get_unknown_job_returns_404(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/api/jobs/not-real")

    assert response.status_code == 404


def test_project_file_route_is_not_exposed(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/@fs/app/config.py")

    assert response.status_code == 404


def test_create_job_validates_unknown_style(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/jobs",
        json={
            "video_url": "https://example.com/video.mp4",
            "styles": ["nope"],
        },
    )

    assert response.status_code == 422


def test_get_dragons_returns_profile_metadata(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/api/dragons")

    assert response.status_code == 200
    payload = response.json()
    formal = next(item for item in payload if item["key"] == "formal")
    assert formal["character_name"] == "Trí Long"
    assert formal["name"] == "Formal"
    assert formal["profile_image"] == "/assets/dragons/formal/profile/w3.png"
    assert "Analysis initiated. I will now observe the available data." in formal["canned_responses"]
    assert formal["animations"][0][0] == "/assets/dragons/formal/animations/animation1/w1.png"


def test_get_quick_chat_returns_empty_lists_without_asset(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/api/dragons/quick-chat")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"formal", "sarcastic", "humorous_tech", "humorous_non_tech"}
    assert all(
        messages == {"introductions": [], "messages": []}
        for messages in payload.values()
    )


def test_get_quick_chat_samples_from_asset_with_limit(tmp_path: Path):
    asset_path = tmp_path / "assets" / "dragons" / "quick_chat" / "modal_quick_chat.json"
    asset_path.parent.mkdir(parents=True)
    asset_path.write_text(
        json.dumps(
            {
                "formal": {
                    "introduction": ["formal intro 1", "formal intro 2", "formal intro 3"],
                    "waiting": ["formal wait 1", "formal wait 2", "formal wait 3"],
                },
                "sarcastic": {"introduction": ["sarcastic intro 1"], "waiting": ["sarcastic wait 1"]},
                "humorous_tech": {"introduction": [""], "waiting": ["tech wait 1", ""]},
                "humorous_non_tech": ["legacy general 1", "legacy general 2"],
            }
        )
    )
    client = make_client(tmp_path)

    response = client.get("/api/dragons/quick-chat?limit=2")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["formal"]["introductions"]) == 2
    assert len(payload["formal"]["messages"]) == 2
    assert set(payload["formal"]["introductions"]).issubset({"formal intro 1", "formal intro 2", "formal intro 3"})
    assert set(payload["formal"]["messages"]).issubset({"formal wait 1", "formal wait 2", "formal wait 3"})
    assert payload["sarcastic"]["introductions"] == ["sarcastic intro 1"]
    assert payload["sarcastic"]["messages"] == ["sarcastic wait 1"]
    assert payload["humorous_tech"]["introductions"] == []
    assert payload["humorous_tech"]["messages"] == ["tech wait 1"]
    assert payload["humorous_non_tech"]["introductions"] == []
    assert len(payload["humorous_non_tech"]["messages"]) == 2


def test_quick_chat_reply_rejects_unknown_styles(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "nope",
        },
    )

    assert response.status_code == 422


def test_quick_chat_reply_rejects_same_style(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "formal",
        },
    )

    assert response.status_code == 422


def test_quick_chat_reply_rejects_empty_source_text(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "",
            "reply_style": "sarcastic",
        },
    )

    assert response.status_code == 422


def test_quick_chat_reply_returns_mocked_llm_payload(tmp_path: Path, monkeypatch):
    calls = []

    def fake_generate(self, source_style, source_text, reply_style):
        calls.append((source_style.key, source_text, reply_style.key))
        return "Naturally, the obvious has achieved enlightenment."

    monkeypatch.setattr(web.DragonBCaptionGenerator, "generate_quick_chat_reply", fake_generate)
    client = make_client(tmp_path, config_factory=lambda: web.Config())

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing. Initial observations indicate activity.",
            "reply_style": "sarcastic",
        },
    )

    assert response.status_code == 200
    assert calls == [("formal", "Processing. Initial observations indicate activity.", "sarcastic")]
    assert response.json() == {
        "style": "sarcastic",
        "text": "Naturally, the obvious has achieved enlightenment.",
        "reply_to_text": "Processing. Initial observations indicate activity.",
    }


def test_quick_chat_reply_suppresses_exact_copied_reply(tmp_path: Path, monkeypatch):
    call_count = 0

    def fake_generate(self, source_style, source_text, reply_style):
        nonlocal call_count
        call_count += 1
        return source_text

    monkeypatch.setattr(web.DragonBCaptionGenerator, "generate_quick_chat_reply", fake_generate)
    client = make_client(tmp_path, config_factory=lambda: web.Config())

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "sarcastic",
        },
    )

    assert call_count == 3
    assert response.status_code == 200
    payload = response.json()
    assert payload["style"] == "sarcastic"
    assert payload["reply_to_text"] == "Processing is underway."
    assert payload["text"]


def test_quick_chat_reply_suppresses_normalized_copied_reply(tmp_path: Path, monkeypatch):
    call_count = 0

    def fake_generate(self, source_style, source_text, reply_style):
        nonlocal call_count
        call_count += 1
        return 'reply: "processing is underway!"'

    monkeypatch.setattr(web.DragonBCaptionGenerator, "generate_quick_chat_reply", fake_generate)
    client = make_client(tmp_path, config_factory=lambda: web.Config())

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "sarcastic",
        },
    )

    assert call_count == 3
    assert response.status_code == 200
    payload = response.json()
    assert payload["style"] == "sarcastic"
    assert payload["reply_to_text"] == "Processing is underway."
    assert payload["text"]


def test_quick_chat_reply_falls_back_to_canned_response(tmp_path: Path, monkeypatch):
    def fake_generate(self, source_style, source_text, reply_style):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(web.DragonBCaptionGenerator, "generate_quick_chat_reply", fake_generate)
    client = make_client(tmp_path, config_factory=lambda: web.Config())

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "sarcastic",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["style"] == "sarcastic"
    assert payload["reply_to_text"] == "Processing is underway."
    assert payload["text"]


def test_quick_chat_reply_suppresses_copied_fallback(tmp_path: Path, monkeypatch):
    def fake_generate(self, source_style, source_text, reply_style):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(web.DragonBCaptionGenerator, "generate_quick_chat_reply", fake_generate)
    monkeypatch.setattr(web, "fallback_quick_chat_reply", lambda style: "Processing is underway.")
    client = make_client(tmp_path, config_factory=lambda: web.Config())

    response = client.post(
        "/api/dragons/quick-chat/reply",
        json={
            "source_style": "formal",
            "source_text": "Processing is underway.",
            "reply_style": "sarcastic",
        },
    )

    assert response.status_code == 204
    assert response.content == b""


def test_create_job_persists_queued_job_without_running_worker(
    tmp_path: Path,
):
    client = make_client(tmp_path)

    response = client.post(
        "/api/jobs",
        json={
            "video_url": "https://example.com/video.mp4",
            "styles": ["formal"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    job = web.read_job(tmp_path / "web_jobs", payload["job_id"])
    assert job is not None
    assert job["status"] == "queued"
    assert job["styles"] == ["formal"]
    assert job["steps"][0]["message"] == "Queued"


def test_create_job_rejects_unsafe_video_url(tmp_path: Path, monkeypatch):
    client = make_client(tmp_path)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: (_ for _ in ()).throw(ValueError("disallowed address")))

    response = client.post(
        "/api/jobs",
        json={"video_url": "http://127.0.0.1/video.mp4", "styles": ["formal"]},
    )

    assert response.status_code == 422


def test_create_job_enforces_per_ip_active_limit(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web, "IP_ACTIVE_JOB_LIMIT", 1)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: None)
    client = make_client(tmp_path)

    first = client.post("/api/jobs", json={"video_url": "https://example.com/one.mp4", "styles": ["formal"]})
    second = client.post("/api/jobs", json={"video_url": "https://example.com/two.mp4", "styles": ["formal"]})

    assert first.status_code == 200
    assert second.status_code == 429


def test_create_job_enforces_global_active_limit(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web, "GLOBAL_ACTIVE_JOB_LIMIT", 1)
    monkeypatch.setattr(web, "IP_ACTIVE_JOB_LIMIT", 5)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: None)
    client = make_client(tmp_path)

    first = client.post("/api/jobs", headers={"X-Forwarded-For": "198.51.100.1"}, json={"video_url": "https://example.com/one.mp4", "styles": ["formal"]})
    second = client.post("/api/jobs", headers={"X-Forwarded-For": "198.51.100.2"}, json={"video_url": "https://example.com/two.mp4", "styles": ["formal"]})

    assert first.status_code == 200
    assert second.status_code == 503


def test_create_job_is_idempotent_for_request_id(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web, "IP_ACTIVE_JOB_LIMIT", 1)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: None)
    client = make_client(tmp_path)
    payload = {
        "request_id": "request-idempotency-1234",
        "video_url": "https://example.com/video.mp4",
        "styles": ["formal"],
    }

    first = client.post("/api/jobs", json=payload)
    second = client.post("/api/jobs", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["job_id"] == first.json()["job_id"]
    assert len(list((tmp_path / "web_jobs").glob("*.json"))) == 1


def test_job_retries_then_completes(tmp_path: Path, monkeypatch):
    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    attempts = []

    class FakeDownloader:
        def cached_path(self, url):
            return tmp_path / "missing.mp4"

    class FakePipeline:
        def __init__(self, config):
            self.downloader = FakeDownloader()

        def process_task(self, task, progress=None):
            attempts.append(task["task_id"])
            if len(attempts) < 3:
                raise RuntimeError("temporary API failure")
            return {"captions": {"formal": "Recovered commentary."}}

    monkeypatch.setattr(web, "Pipeline", FakePipeline)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: None)
    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=lambda: object(),
    )
    client = TestClient(web.create_app(params=params, executor=SyncExecutor()))

    response = client.post(
        "/api/jobs",
        json={"video_url": "https://example.com/video.mp4", "styles": ["formal"]},
    )
    job = web.read_job(tmp_path / "web_jobs", response.json()["job_id"])

    assert len(attempts) == 3
    assert job["status"] == "completed"
    assert job["attempt"] == 3
    assert job["fallback_used"] is False
    assert job["captions"] == {"formal": "Recovered commentary."}


def test_job_uses_local_fallback_after_three_failures(tmp_path: Path, monkeypatch):
    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    attempts = []

    class FakePipeline:
        def __init__(self, config):
            attempts.append(config)

        def process_task(self, task, progress=None):
            raise RuntimeError("external API unavailable")

    monkeypatch.setattr(web, "Pipeline", FakePipeline)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url: None)
    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=lambda: object(),
    )
    client = TestClient(web.create_app(params=params, executor=SyncExecutor()))

    response = client.post(
        "/api/jobs",
        json={
            "video_url": "https://example.com/video.mp4",
            "styles": ["formal", "sarcastic"],
        },
    )
    job = web.read_job(tmp_path / "web_jobs", response.json()["job_id"])

    assert len(attempts) == 3
    assert job["status"] == "completed"
    assert job["fallback_used"] is True
    assert set(job["captions"]) == {"formal", "sarcastic"}
    assert len(job["commentary"]) == 2
    assert job["error"] == "external API unavailable"


def test_job_runner_records_steps(tmp_path: Path):
    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    class FakeDownloader:
        def cached_path(self, url):
            return tmp_path / "missing.mp4"

    class FakePipeline:
        def __init__(self, config):
            self.downloader = FakeDownloader()

        def process_task(self, task, progress=None):
            progress("Fake download")
            progress("Fake caption generation")
            return {"task_id": task["task_id"], "captions": {"formal": "A fake caption."}}

    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=lambda: object(),
    )
    original_pipeline = web.Pipeline
    web.Pipeline = FakePipeline
    try:
        client = TestClient(web.create_app(params=params, executor=SyncExecutor()))
        response = client.post(
            "/api/jobs",
            json={
                "video_url": "https://example.com/video.mp4",
                "styles": ["formal"],
            },
        )
    finally:
        web.Pipeline = original_pipeline

    assert response.status_code == 200
    payload = response.json()
    job = web.read_job(tmp_path / "web_jobs", payload["job_id"])
    messages = [step["message"] for step in job["steps"]]
    assert "Loading configuration" in messages
    assert "Fake download" in messages
    assert "Fake caption generation" in messages


def test_web_jobs_enable_interactive_pipeline_features(tmp_path: Path, monkeypatch):
    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    class FakeDownloader:
        def cached_path(self, url):
            return tmp_path / "missing.mp4"

    seen_config = {}

    class FakePipeline:
        def __init__(self, config, progress_callback=None):
            seen_config["enable_frame_reactions"] = config.enable_frame_reactions
            seen_config["emit_validation_events"] = config.emit_validation_events
            seen_config["progress_callback"] = progress_callback is not None
            self.downloader = FakeDownloader()

        def process_task(self, task, progress=None):
            return {"task_id": task["task_id"], "captions": {"formal": "A fake caption."}}

    monkeypatch.setattr(web, "Pipeline", FakePipeline)
    monkeypatch.setattr(web.Downloader, "validate_url", lambda url, **_kwargs: None)
    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=lambda: web.Config(
            cache_dir=tmp_path / "cache",
            work_dir=tmp_path / "work",
        ),
    )
    client = TestClient(web.create_app(params=params, executor=SyncExecutor()))

    response = client.post(
        "/api/jobs",
        json={
            "video_url": "https://example.com/video.mp4",
            "styles": ["formal"],
        },
    )

    assert response.status_code == 200
    assert seen_config == {
        "enable_frame_reactions": True,
        "emit_validation_events": True,
        "progress_callback": True,
    }


def test_job_runner_merges_partial_caption_updates(tmp_path: Path):
    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fn(*args, **kwargs)

    class FakeDownloader:
        def cached_path(self, url):
            return tmp_path / "missing.mp4"

    class FakePipeline:
        def __init__(self, config):
            self.downloader = FakeDownloader()

        def process_task(self, task, progress=None):
            progress("Formal approved", {"captions": {"formal": "A formal caption."}})
            progress("Frame one", {"frame_reactions": [{"frame_id": "frame_000001", "text": "First"}]})
            progress("Frame two", {"frame_reactions": [{"frame_id": "frame_000012", "text": "Second"}]})
            progress("Formal validation", {"validation_events": [{"type": "validation_result", "style": "formal"}]})
            progress("Sarcastic approved", {"captions": {"sarcastic": "A sarcastic caption."}})
            progress("Sarcastic validation", {"validation_events": [{"type": "validation_result", "style": "sarcastic"}]})
            return {
                "task_id": task["task_id"],
                "captions": {"formal": "A formal caption."},
                "frame_reactions": [
                    {"frame_id": "frame_000001", "text": "First"},
                    {"frame_id": "frame_000024", "text": "Third"},
                ],
            }

    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
        config_factory=lambda: object(),
    )
    original_pipeline = web.Pipeline
    web.Pipeline = FakePipeline
    try:
        client = TestClient(web.create_app(params=params, executor=SyncExecutor()))
        response = client.post(
            "/api/jobs",
            json={
                "video_url": "https://example.com/video.mp4",
                "styles": ["formal", "sarcastic"],
            },
        )
    finally:
        web.Pipeline = original_pipeline

    assert response.status_code == 200
    payload = response.json()
    job = web.read_job(tmp_path / "web_jobs", payload["job_id"])
    assert job["captions"] == {
        "formal": "A formal caption.",
        "sarcastic": "A sarcastic caption.",
    }
    assert job["validation_events"] == [
        {"type": "validation_result", "style": "formal"},
        {"type": "validation_result", "style": "sarcastic"},
    ]
    assert job["frame_reactions"] == [
        {"frame_id": "frame_000001", "text": "First"},
        {"frame_id": "frame_000012", "text": "Second"},
        {"frame_id": "frame_000024", "text": "Third"},
    ]
