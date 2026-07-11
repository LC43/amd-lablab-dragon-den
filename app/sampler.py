from __future__ import annotations

from pathlib import Path

from app.logger import logger


def uniform_sample(frames: list[Path], max_frames: int) -> list[Path]:
    if len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    sampled = []
    for i in range(max_frames):
        idx = int(i * step)
        if idx < len(frames):
            sampled.append(frames[idx])
    logger.info("Uniform sampled %d -> %d frames", len(frames), len(sampled))
    return sampled


def adaptive_sample(
    frames: list[Path],
    scene_indices: list[int],
    max_frames: int,
) -> list[Path]:
    if not scene_indices:
        return uniform_sample(frames, max_frames)

    scene_frames = [frames[i] for i in scene_indices if i < len(frames)]
    remaining = max_frames - len(scene_frames)

    if remaining <= 0:
        return scene_frames[:max_frames]

    other_indices = [i for i in range(len(frames)) if i not in scene_indices]
    step = max(1, len(other_indices) // remaining) if remaining > 0 else 1
    uniform_pick = [other_indices[i] for i in range(0, len(other_indices), step)][:remaining]
    uniform_frames = [frames[i] for i in uniform_pick]

    combined = sorted(
        scene_frames + uniform_frames,
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    logger.info("Adaptive sampled %d -> %d frames", len(frames), len(combined))
    return combined
