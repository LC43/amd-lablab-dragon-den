from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from app.logger import logger
from app.utils import check_ffmpeg, check_ffprobe, ensure_dir, format_timestamp


class Extractor:
    def __init__(self, work_dir: Path):
        self.work_dir = ensure_dir(work_dir)
        self._check_deps()

    def _check_deps(self) -> None:
        if not check_ffmpeg():
            raise RuntimeError("ffmpeg not found")
        if not check_ffprobe():
            raise RuntimeError("ffprobe not found")

    def get_metadata(self, video_path: Path) -> dict:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        import json
        return json.loads(result.stdout)

    def get_duration(self, video_path: Path) -> float:
        md = self.get_metadata(video_path)
        return float(md.get("format", {}).get("duration", 0))

    def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        fps: float = 1.0,
        max_frames: int = 300,
        scale: Optional[str] = "1280:-2",
        qscale: int = 5,
    ) -> list[Path]:
        ensure_dir(output_dir)
        duration = self.get_duration(video_path)
        total_frames = min(int(duration * fps), max_frames)
        logger.info(
            "Extracting %d frames at %.1f FPS (duration=%.1fs, scale=%s)",
            total_frames, fps, duration, scale or "native",
        )

        vf_parts = [f"fps={fps}"]
        if scale:
            vf_parts.append(f"scale={scale}")
        vf_filter = ",".join(vf_parts)

        pattern = str(output_dir / "frame_%06d.jpg")
        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vf", vf_filter,
            "-qscale:v", str(qscale),
            "-frames:v", str(total_frames),
            "-y",
            pattern,
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)

        frames = sorted(output_dir.glob("frame_*.jpg"))
        logger.info("Extracted %d frames", len(frames))
        return frames

    def extract_audio(self, video_path: Path, output_path: Optional[Path] = None) -> Path:
        if output_path is None:
            output_path = video_path.with_suffix(".wav")
            output_path = self.work_dir / output_path.name

        ensure_dir(output_path.parent)

        if output_path.exists():
            logger.info("Using cached audio: %s", output_path)
            return output_path

        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y",
            str(output_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)

        logger.info("Audio extracted: %s", output_path)
        return output_path
