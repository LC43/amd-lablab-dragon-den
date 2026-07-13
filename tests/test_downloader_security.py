from __future__ import annotations

import socket
from pathlib import Path

import pytest

from app.downloader import Downloader


class FakeResponse:
    def __init__(self, *, headers=None, chunks=None, status_code=200):
        self.headers = headers or {}
        self._chunks = chunks or []
        self.status_code = status_code
        self.is_redirect = status_code in {301, 302, 303, 307, 308}

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        yield from self._chunks


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "224.0.0.1"])
def test_validate_url_rejects_non_public_addresses(monkeypatch, address):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))])

    with pytest.raises(ValueError, match="disallowed"):
        Downloader.validate_url("https://example.com/video.mp4")


def test_validate_url_rejects_non_http_scheme():
    with pytest.raises(ValueError, match="HTTP"):
        Downloader.validate_url("file:///etc/passwd")


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "169.254.1.20"])
def test_validate_url_allows_local_addresses_when_explicitly_enabled(monkeypatch, address):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 80))])

    Downloader.validate_url("http://local.test/video.mp4", allow_local_network=True)


def test_validate_url_still_rejects_multicast_when_local_network_is_enabled(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("224.0.0.1", 80))])

    with pytest.raises(ValueError, match="disallowed"):
        Downloader.validate_url("http://local.test/video.mp4", allow_local_network=True)


def test_download_rejects_redirect_to_private_host(tmp_path, monkeypatch):
    downloader = Downloader(tmp_path, retries=1)
    monkeypatch.setattr(
        downloader,
        "validate_url",
        lambda url: (_ for _ in ()).throw(ValueError("disallowed")) if "internal" in url else None,
    )
    monkeypatch.setattr(
        "app.downloader.requests.get",
        lambda *args, **kwargs: FakeResponse(status_code=302, headers={"Location": "http://internal/video.mp4"}),
    )

    with pytest.raises(RuntimeError):
        downloader.download("https://example.com/video.mp4")
    assert not downloader.cached_path("https://example.com/video.mp4").exists()


def test_download_rejects_non_video_content_type(tmp_path, monkeypatch):
    downloader = Downloader(tmp_path, retries=1)
    monkeypatch.setattr(downloader, "validate_url", lambda url: None)
    monkeypatch.setattr(
        "app.downloader.requests.get",
        lambda *args, **kwargs: FakeResponse(headers={"Content-Type": "text/html"}),
    )

    with pytest.raises(RuntimeError):
        downloader.download("https://example.com/video.mp4")


def test_download_enforces_streamed_size_limit(tmp_path, monkeypatch):
    downloader = Downloader(tmp_path, retries=1, max_bytes=5)
    monkeypatch.setattr(downloader, "validate_url", lambda url: None)
    monkeypatch.setattr(
        "app.downloader.requests.get",
        lambda *args, **kwargs: FakeResponse(headers={"Content-Type": "video/mp4"}, chunks=[b"123", b"456"]),
    )

    with pytest.raises(RuntimeError):
        downloader.download("https://example.com/video.mp4")
    assert not downloader.cached_path("https://example.com/video.mp4").exists()
