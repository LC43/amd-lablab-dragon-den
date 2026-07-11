from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app import web


class NoopExecutor:
    def submit(self, fn, *args, **kwargs):
        return None


def make_client(tmp_path: Path, executor=None) -> TestClient:
    params = web.WebParams(
        project_root=tmp_path,
        web_dir=tmp_path / "htdocs",
        assets_dir=tmp_path / "assets",
        job_dir=tmp_path / "web_jobs",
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
