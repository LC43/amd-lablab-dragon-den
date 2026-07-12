from __future__ import annotations

import subprocess
import os
import signal
import time
from pathlib import Path
from threading import Event
from typing import Optional

from app.logger import logger
from app.utils import check_ffmpeg, check_ffprobe, ensure_dir, format_timestamp


class Extractor:
    def __init__(self, work_dir: Path, cancel_event: Event | None = None):
        self.work_dir = ensure_dir(work_dir)
        self.cancel_event = cancel_event
        self._check_deps()

    def _run(self, cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        started = time.monotonic()
        try:
            while process.poll() is None:
                if self.cancel_event and self.cancel_event.is_set():
                    raise TimeoutError("Media processing cancelled")
                if time.monotonic() - started > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                time.sleep(0.1)
            stdout, stderr = process.communicate()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, cmd, stdout, stderr)
            return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise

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
        result = self._run(cmd)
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
        self._run(cmd)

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
        self._run(cmd)

        logger.info("Audio extracted: %s", output_path)
        return output_path
