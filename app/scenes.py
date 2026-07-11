from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.logger import logger


def detect_scenes_histogram(
    frames: list[Path],
    threshold: float = 30.0,
) -> list[int]:
    if len(frames) < 2:
        return list(range(len(frames)))

    scene_indices = [0]
    prev_hist = None

    for idx, frame_path in enumerate(frames):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()

        if prev_hist is not None:
            diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CHISQR)
            if diff > threshold:
                scene_indices.append(idx)
                logger.debug("Scene change at frame %d (diff=%.1f)", idx, diff)

        prev_hist = hist

    if scene_indices[-1] != len(frames) - 1:
        scene_indices.append(len(frames) - 1)

    logger.info("Detected %d scenes from %d frames", len(scene_indices), len(frames))
    return scene_indices


def detect_scenes_pyscenedetect(
    frames: list[Path],
    threshold: float = 30.0,
) -> list[int]:
    try:
        from scenedetect import ContentDetector, open_video, SceneManager
    except ImportError:
        logger.warning("PySceneDetect not available, falling back to histogram")
        return detect_scenes_histogram(frames, threshold)

    if not frames:
        return []

    video_path = frames[0].parent.parent
    video_files = list(video_path.glob("*.mp4")) + list(video_path.glob("*.webm"))
    if not video_files:
        return detect_scenes_histogram(frames, threshold)

    video = open_video(str(video_files[0]))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)

    timestamps = []
    for start, _ in scene_manager.get_scene_list():
        timestamps.append(start.get_seconds())

    fps_est = len(frames) / max(video.duration, 1)
    indices = [max(0, min(len(frames) - 1, int(t * fps_est))) for t in timestamps]
    indices = sorted(set(indices))
    if indices and indices[0] != 0:
        indices.insert(0, 0)
    if indices and indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)

    logger.info("PySceneDetect found %d scenes", len(indices))
    return indices or [0, len(frames) - 1]
