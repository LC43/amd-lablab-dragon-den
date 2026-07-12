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
