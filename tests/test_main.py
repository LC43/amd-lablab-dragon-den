from __future__ import annotations

import json
from pathlib import Path

from app import main
from app.config import Config


def test_cli_output_strips_web_only_pipeline_fields(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "input" / "tasks.json"
    output_path = tmp_path / "output" / "results.json"
    input_path.parent.mkdir(parents=True)
    input_path.write_text(
        json.dumps([
            {
                "task_id": "batch-1",
                "video_url": "https://example.com/video.mp4",
                "styles": ["formal"],
            }
        ])
    )

    config = Config(
        input_path=input_path,
        output_path=output_path,
        cache_dir=tmp_path / "cache",
        work_dir=tmp_path / "work",
    )

    class FakePipeline:
        def __init__(self, received_config):
            assert received_config is config

        def run(self, tasks):
            assert tasks[0]["task_id"] == "batch-1"
            return [
                {
                    "task_id": "batch-1",
                    "captions": {"formal": "Final commentary."},
                    "canonical": {"subjects": []},
                    "frames": ["/work/frames/video/frame_000001.jpg"],
                    "frame_observations": [{"frame_id": "frame_000001", "observation": {}}],
                    "frame_reactions": [{"frame_id": "frame_000001", "text": "Banter"}],
                }
            ]

    monkeypatch.setattr(main.Config, "from_env", lambda: config)
    monkeypatch.setattr(main, "Pipeline", FakePipeline)

    assert main.main() == 0
    assert json.loads(output_path.read_text()) == [
        {
            "task_id": "batch-1",
            "captions": {"formal": "Final commentary."},
        }
    ]
