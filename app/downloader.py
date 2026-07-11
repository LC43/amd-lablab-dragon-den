from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import requests

from app.logger import logger
from app.utils import ensure_dir, hash_url


class Downloader:
    def __init__(self, cache_dir: Path, retries: int = 3, timeout: int = 120):
        self.cache_dir = ensure_dir(cache_dir / "downloads")
        self.retries = retries
        self.timeout = timeout

    def _cached_path(self, url: str) -> Path:
        ext = self._guess_ext(url)
        return self.cache_dir / f"{hash_url(url)}{ext}"

    def cached_path(self, url: str) -> Path:
        return self._cached_path(url)

    def _guess_ext(self, url: str) -> str:
        cleaned = url.split("?")[0].split("#")[0].rstrip("/")
        for ext in [".mp4", ".webm", ".mov", ".avi", ".mkv", ".flv", ".wmv"]:
            if cleaned.endswith(ext):
                return ext
        return ".mp4"

    def download(self, url: str, output: Optional[Path] = None) -> Path:
        dest = output or self._cached_path(url)

        if dest.exists():
            logger.info("Using cached download: %s", dest)
            return dest

        ensure_dir(dest.parent)

        last_exc = None
        for attempt in range(1, self.retries + 1):
            try:
                logger.info("Downloading [%d/%d]: %s", attempt, self.retries, url)
                resp = requests.get(url, stream=True, timeout=self.timeout)
                resp.raise_for_status()

                total = int(resp.headers.get("content-length", 0))
                downloaded = 0
                chunk_size = 8192

                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)

                logger.info("Downloaded %s (%d bytes)", dest.name, downloaded)
                return dest

            except (requests.RequestException, IOError) as e:
                last_exc = e
                logger.warning("Attempt %d failed: %s", attempt, e)
                if dest.exists():
                    dest.unlink()

        raise RuntimeError(f"Failed to download {url} after {self.retries} attempts") from last_exc

    def download_youtube(self, url: str, output: Optional[Path] = None) -> Path:
        dest = output or (self.cache_dir / f"{hash_url(url)}.mp4")
        if dest.exists():
            logger.info("Using cached YouTube download: %s", dest)
            return dest

        ensure_dir(dest.parent)
        logger.info("Downloading YouTube video: %s", url)
        subprocess.run(
            [
                "yt-dlp",
                "--format", "best[height<=720]",
                "--output", str(dest),
                "--no-playlist",
                url,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        logger.info("YouTube download complete: %s", dest)
        return dest
