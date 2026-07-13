from __future__ import annotations

import sys
from pathlib import Path

from app.config import Config
from app.logger import logger, setup_logger
from app.pipeline import Pipeline
from app.utils import load_json, save_json


def main() -> int:
    config = Config.from_env()
    setup_logger(level=config.log_level)

    logger.info("Video Captioning Agent starting")
    logger.info("Config: %s", config.to_log_dict())

    input_path = config.input_path
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1

    tasks = load_json(input_path)
    if tasks is None:
        logger.error("Failed to load tasks from %s", input_path)
        return 1

    if isinstance(tasks, dict):
        tasks = tasks.get("tasks", [tasks])

    if not isinstance(tasks, list):
        logger.error("Input must be a list of tasks or {tasks: [...]}")
        return 1

    logger.info("Loaded %d task(s) from %s", len(tasks), input_path)

    pipeline = Pipeline(config)
    results = pipeline.run(tasks)

    # Strip internal fields — output must only have task_id + captions
    clean = [
        {"task_id": r["task_id"], "captions": r["captions"]}
        for r in results
    ]

    output_path = config.output_path
    save_json(output_path, clean)
    logger.info("Results written to %s", output_path)
    logger.info("All done. %d/%d tasks succeeded.", 
        sum(1 for r in results if "error" not in r), len(results))

    return 0


if __name__ == "__main__":
    sys.exit(main())
