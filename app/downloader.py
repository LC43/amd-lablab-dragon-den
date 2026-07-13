from __future__ import annotations

import subprocess
import ipaddress
import socket
from threading import Event
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests

from app.logger import logger
from app.utils import ensure_dir, hash_url


class Downloader:
    MAX_BYTES = 100 * 1024 * 1024
    MAX_REDIRECTS = 5
    ALLOWED_CONTENT_TYPES = {
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-msvideo",
        "video/x-matroska",
        "video/x-flv",
        "video/x-ms-wmv",
    }

    def __init__(self, cache_dir: Path, retries: int = 3, timeout: int = 120, max_bytes: int = MAX_BYTES, cancel_event: Event | None = None, allow_local_network: bool = False):
        self.cache_dir = ensure_dir(cache_dir / "downloads")
        self.retries = retries
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.cancel_event = cancel_event
        self.allow_local_network = allow_local_network

    @staticmethod
    def validate_url(url: str, allow_local_network: bool = False) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only HTTP(S) video URLs are allowed")
        try:
            addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError("Video host could not be resolved") from exc
        for address in {item[4][0] for item in addresses}:
            ip = ipaddress.ip_address(address)
            if allow_local_network and (ip.is_loopback or ip.is_private or ip.is_link_local):
                continue
            if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_unspecified or ip.is_multicast:
                raise ValueError("Video host resolves to a disallowed network address")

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
                current_url = url
                for redirect in range(self.MAX_REDIRECTS + 1):
                    if self.allow_local_network:
                        self.validate_url(current_url, allow_local_network=True)
                    else:
                        self.validate_url(current_url)
                    resp = requests.get(current_url, stream=True, timeout=self.timeout, allow_redirects=False)
                    if resp.is_redirect:
                        if redirect >= self.MAX_REDIRECTS:
                            raise ValueError("Too many redirects")
                        location = resp.headers.get("Location")
                        if not location:
                            raise ValueError("Redirect missing destination")
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    content_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                    if content_type not in self.ALLOWED_CONTENT_TYPES:
                        raise ValueError("URL did not return an allowed video content type")
                    total = int(resp.headers.get("content-length", 0))
                    if total > self.max_bytes:
                        raise ValueError("Video exceeds the maximum allowed size")
                    downloaded = 0
                    with open(dest, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            if self.cancel_event and self.cancel_event.is_set():
                                raise RuntimeError("Download cancelled")
                            if chunk:
                                downloaded += len(chunk)
                                if downloaded > self.max_bytes:
                                    raise ValueError("Video exceeds the maximum allowed size")
                                f.write(chunk)
                    break

                logger.info("Downloaded %s (%d bytes)", dest.name, downloaded)
                return dest

            except (requests.RequestException, IOError, ValueError, RuntimeError) as e:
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
