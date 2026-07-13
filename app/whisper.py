from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.cache import DiskCache
from app.logger import logger


class AudioTranscriber:
    def __init__(
        self,
        model_name: str = "base",
        device: str = "auto",
        compute_type: str = "float16",
        cache: Optional[DiskCache] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.cache = cache
        self._model = None

    def _lazy_load(self):
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        logger.info(
            "Loading Whisper model '%s' (device=%s, compute=%s)",
            self.model_name, self.device, self.compute_type,
        )
        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> dict:
        if self.cache:
            cache_key = f"whisper_{audio_path.stem}_{self.model_name}"
            cached = self.cache.get_json(cache_key)
            if cached is not None:
                logger.info("Using cached transcription for %s", audio_path.name)
                return cached

        self._lazy_load()
        logger.info(
            "Running Whisper transcription model=%s device=%s compute=%s audio=%s",
            self.model_name,
            self.device,
            self.compute_type,
            audio_path.name,
        )

        segments, info = self._model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
        )

        result = {
            "language": info.language,
            "duration": info.duration,
            "segments": [],
            "full_text": "",
        }

        texts = []
        for seg in segments:
            segment_dict = {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            }
            result["segments"].append(segment_dict)
            texts.append(seg.text.strip())

        result["full_text"] = " ".join(texts)

        logger.info(
            "Transcribed %s: %.1fs, %d segments",
            audio_path.name, info.duration, len(result["segments"]),
        )

        if self.cache:
            self.cache.set_json(cache_key, result)

        return result
