from pathlib import Path
from threading import Event

from app.caption import DragonBCaptionGenerator
from app.config import Config
from app.pipeline import Pipeline


FRAME_OBSERVATION = {
    "subjects": [{"name": "tall palm tree"}],
    "actions": [],
    "objects": [{"name": "red-roof building"}],
    "ocr_text": ["YAYA"],
    "events": [],
    "environment": {"setting": "urban street", "lighting": "daylight"},
}


class FakeFrameReactionGenerator(DragonBCaptionGenerator):
    def __init__(self, response: str):
        super().__init__(backend="fireworks", api_key="test")
        self.response = response

    def _call_openai_compatible(self, system, user, temperature=1.0, max_tokens=None, model=None):
        return self.response


def test_frame_timestamps_use_extracted_frame_number_and_fps():
    assert Pipeline.frame_timestamp("frame_000001", 1.0) == 0.0
    assert Pipeline.frame_timestamp("frame_000012", 1.0) == 11.0
    assert Pipeline.frame_timestamp("frame_000012", 2.0) == 5.5


def test_frame_reaction_discards_reasoning_and_uses_grounded_fallback():
    generator = FakeFrameReactionGenerator(
        "We need to write a single sentence caption as Gemma Trí Tech, reacting to this frame annotation. "
        "The annotation is a single frame with subjects: tall palm tree and a building with a red roof."
    )

    reaction = generator.generate_frame_reaction(
        FRAME_OBSERVATION,
        "humorous_tech",
    )

    assert reaction == ""
    assert "We need to" not in reaction


def test_frame_reaction_discards_connector_words():
    generator = FakeFrameReactionGenerator("and")

    reaction = generator.generate_frame_reaction(FRAME_OBSERVATION, "formal")

    assert reaction == ""


def test_frame_reaction_fallback_prefers_actions():
    generator = FakeFrameReactionGenerator("and")

    reaction = generator.generate_frame_reaction(
        {
            "subjects": [{"name": "woman"}],
            "actions": [{"subject": "woman", "action": "walks", "target": "through sunlight"}],
            "objects": [{"name": "woman"}],
            "ocr_text": [],
            "events": [],
            "environment": {"setting": "street", "lighting": "daylight"},
        },
        "sarcastic",
    )

    assert reaction == ""


def test_reactions_use_selected_styles_and_emit_once_per_sampled_frame(monkeypatch, tmp_path: Path):
    config = Config(
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        enable_caching=False,
        validation_enabled=False,
        fps=2.0,
        frame_reaction_workers=2,
        enable_frame_reactions=True,
    )
    pipeline = Pipeline(config)
    frames = [tmp_path / "frame_000001.jpg", tmp_path / "frame_000012.jpg"]
    pipeline.downloader.download = lambda _url: tmp_path / "video.mp4"
    pipeline.extractor.extract_frames = lambda *args, **kwargs: frames
    monkeypatch.setattr("app.pipeline.detect_scenes_histogram", lambda *_args: [])
    monkeypatch.setattr("app.pipeline.adaptive_sample", lambda *_args: frames)
    pipeline.vision.analyze_frames_detailed = lambda _frames: {
        "canonical": {"subjects": [], "actions": [], "environment": {}, "objects": [], "ocr_text": [], "events": [], "camera": {}},
        "frame_observations": [
            {"frame": str(frame), "frame_id": frame.stem, "observation": {"objects": [frame.stem]}}
            for frame in frames
        ],
    }
    used_styles = []
    pipeline.caption_gen.generate_frame_reaction = lambda observation, style, **kwargs: used_styles.append(style) or observation["objects"][0]
    pipeline.caption_gen.generate_all = lambda *_args, **_kwargs: {"formal": "done"}
    monkeypatch.setattr("app.pipeline.random.choice", lambda styles: styles[-1])
    updates = []

    result = pipeline.process_task(
        {"task_id": "reaction-test", "video_url": "https://example.com/video.mp4", "styles": ["formal", "sarcastic"]},
        progress=lambda _message, update=None: updates.append(update) if update else None,
    )

    reactions = [update["frame_reactions"][0] for update in updates if update and "frame_reactions" in update]
    assert used_styles == ["sarcastic", "sarcastic"]
    assert len(reactions) == 2
    assert {reaction["frame_id"] for reaction in reactions} == {"frame_000001", "frame_000012"}
    assert {reaction["time"] for reaction in reactions} == {0.0, 5.5}
    assert result["frame_reactions"] == sorted(reactions, key=lambda reaction: reaction["time"])


def test_canonical_merge_happens_before_frame_reactions(monkeypatch, tmp_path: Path):
    config = Config(
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        enable_caching=False,
        validation_enabled=False,
        frame_reaction_workers=1,
        enable_frame_reactions=True,
    )
    pipeline = Pipeline(config)
    frames = [tmp_path / f"frame_{index:06d}.jpg" for index in range(1, 4)]
    pipeline.downloader.download = lambda _url: tmp_path / "video.mp4"
    pipeline.extractor.extract_frames = lambda *args, **kwargs: frames
    monkeypatch.setattr("app.pipeline.detect_scenes_histogram", lambda *_args: [])
    monkeypatch.setattr("app.pipeline.adaptive_sample", lambda *_args: frames)
    pipeline.vision.analyze_frames_detailed = lambda _frames: {
        "canonical": {"subjects": [], "actions": [], "environment": {}, "objects": [], "ocr_text": [], "events": [], "camera": {}},
        "frame_observations": [
            {"frame": str(frame), "frame_id": frame.stem, "observation": {"objects": [frame.stem]}}
            for frame in frames
        ],
    }

    merge_done = Event()
    started: list[str] = []

    def generate_reaction(observation, _style, **kwargs):
        assert merge_done.is_set(), "merge must complete before any reaction starts"
        started.append(observation["objects"][0])
        return observation["objects"][0]

    def merge_and_signal(_results, _transcript):
        merge_done.set()
        return {}

    pipeline.caption_gen.generate_frame_reaction = generate_reaction
    pipeline.caption_gen.generate_all = lambda *_args, **_kwargs: {"formal": "done"}
    monkeypatch.setattr("app.pipeline.merge_observations", merge_and_signal)

    pipeline.process_task({
        "task_id": "merge-first",
        "video_url": "https://example.com/video.mp4",
        "styles": ["formal"],
    })

    assert set(started) == {frame.stem for frame in frames}


def test_frame_reactions_are_disabled_by_default(monkeypatch, tmp_path: Path):
    config = Config(
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        enable_caching=False,
        validation_enabled=False,
    )
    pipeline = Pipeline(config)
    frames = [tmp_path / "frame_000001.jpg"]
    pipeline.downloader.download = lambda _url: tmp_path / "video.mp4"
    pipeline.extractor.extract_frames = lambda *args, **kwargs: frames
    monkeypatch.setattr("app.pipeline.detect_scenes_histogram", lambda *_args: [])
    monkeypatch.setattr("app.pipeline.adaptive_sample", lambda *_args: frames)
    pipeline.vision.analyze_frames_detailed = lambda _frames: {
        "canonical": {"subjects": [], "actions": [], "environment": {}, "objects": [], "ocr_text": [], "events": [], "camera": {}},
        "frame_observations": [
            {"frame": str(frame), "frame_id": frame.stem, "observation": {"objects": [frame.stem]}}
            for frame in frames
        ],
    }

    def fail_frame_reaction(*_args, **_kwargs):
        raise AssertionError("batch mode must not generate frame reactions")

    pipeline.caption_gen.generate_frame_reaction = fail_frame_reaction
    pipeline.caption_gen.generate_all = lambda *_args, **_kwargs: {"formal": "done"}

    result = pipeline.process_task({
        "task_id": "no-reactions",
        "video_url": "https://example.com/video.mp4",
        "styles": ["formal"],
    })

    assert result["captions"] == {"formal": "done"}
    assert result["frame_reactions"] == []


def test_frame_reaction_setting_is_part_of_task_cache_key(tmp_path: Path):
    task = {
        "task_id": "cache-key",
        "video_url": "https://example.com/video.mp4",
        "styles": ["formal"],
    }
    batch_pipeline = Pipeline(Config(
        cache_dir=tmp_path / "batch-cache",
        work_dir=tmp_path / "batch-work",
        enable_frame_reactions=False,
    ))
    web_pipeline = Pipeline(Config(
        cache_dir=tmp_path / "web-cache",
        work_dir=tmp_path / "web-work",
        enable_frame_reactions=True,
    ))

    assert batch_pipeline.cache_key_for_task(task) != web_pipeline.cache_key_for_task(task)


def test_pipeline_run_passes_input_task_count_to_each_task():
    pipeline = Pipeline.__new__(Pipeline)
    seen_counts = []
    seen_batch_starts = []

    def process_task(task, progress=None, total_task_count=1, batch_started_at=None):
        seen_counts.append(total_task_count)
        seen_batch_starts.append(batch_started_at)
        return {"task_id": task["task_id"], "captions": {"formal": "done"}}

    pipeline.process_task = process_task

    results = Pipeline.run(pipeline, [
        {"task_id": "one", "styles": ["formal"]},
        {"task_id": "two", "styles": ["formal"]},
    ])

    assert [result["task_id"] for result in results] == ["one", "two"]
    assert seen_counts == [2, 2]
    assert seen_batch_starts[0] is not None
    assert seen_batch_starts[0] == seen_batch_starts[1]


def test_phase_b_budget_is_divided_by_input_task_count_not_styles(monkeypatch, tmp_path: Path):
    config = Config(
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
        enable_caching=False,
        validation_enabled=False,
        max_total_duration_sec=100,
    )
    pipeline = Pipeline(config)
    frames = [tmp_path / "frame_000001.jpg"]
    pipeline.downloader.download = lambda _url: tmp_path / "video.mp4"
    pipeline.extractor.extract_frames = lambda *args, **kwargs: frames
    monkeypatch.setattr("app.pipeline.detect_scenes_histogram", lambda *_args: [])
    monkeypatch.setattr("app.pipeline.adaptive_sample", lambda *_args: frames)
    pipeline.vision.analyze_frames_detailed = lambda _frames: {
        "canonical": {"subjects": [], "actions": [], "environment": {}, "objects": [], "ocr_text": [], "events": [], "camera": {}},
        "frame_observations": [],
    }
    captured = {}

    def generate_all(_canonical, requested_styles=None, progress=None, phase_b_deadline=None):
        captured["styles"] = requested_styles
        captured["remaining"] = phase_b_deadline - __import__("time").monotonic()
        return {style: "done" for style in requested_styles}

    pipeline.caption_gen.generate_all = generate_all

    result = pipeline.process_task(
        {
            "task_id": "budget-test",
            "video_url": "https://example.com/video.mp4",
            "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"],
        },
        total_task_count=2,
        batch_started_at=__import__("time").monotonic() - 10,
    )

    assert result["captions"] == {
        "formal": "done",
        "sarcastic": "done",
        "humorous_tech": "done",
        "humorous_non_tech": "done",
    }
    assert captured["styles"] == ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
    assert 29.0 <= captured["remaining"] <= 30.0
