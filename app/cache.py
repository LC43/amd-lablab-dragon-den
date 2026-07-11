from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from app.utils import ensure_dir, hash_url


class DiskCache:
    def __init__(self, cache_dir: Path, enabled: bool = True):
        self.cache_dir = ensure_dir(cache_dir)
        self.enabled = enabled

    def _key_path(self, key: str, ext: str = ".pkl") -> Path:
        return self.cache_dir / f"{key}{ext}"

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = self._key_path(key)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self._key_path(key)
        with open(path, "wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)

    def get_json(self, key: str) -> dict | list | None:
        if not self.enabled:
            return None
        path = self._key_path(key, ".json")
        if not path.exists():
            return None
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return None

    def set_json(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self._key_path(key, ".json")
        with open(path, "w") as f:
            json.dump(value, f, indent=2, ensure_ascii=False)

    def url_get(self, url: str) -> Any | None:
        return self.get(hash_url(url))

    def url_set(self, url: str, value: Any) -> None:
        self.set(hash_url(url), value)

    def clear(self) -> None:
        for f in self.cache_dir.iterdir():
            if f.is_file():
                f.unlink()
