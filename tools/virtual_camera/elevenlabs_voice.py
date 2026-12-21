"""ElevenLabs Instant Voice Cloning and Voice Changer API client."""

from __future__ import annotations

import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

RATE = 16_000
CHUNK_SAMPLES = RATE
PCM_BLOCK_BYTES = RATE // 10 * 2
BASE_URL = "https://api.elevenlabs.io"


@dataclass(frozen=True)
class ElevenLabsSettings:
    api_key: str = field(repr=False)
    voice_id: str
    target_name: str
    input_device: int | None
    output_device: int
    delay_s: float
    video_offset_s: float = 0

    def __post_init__(self) -> None:
        validate_api_key(self.api_key)
        validate_voice_id(self.voice_id)

    @property
    def video_delay_s(self) -> float:
        return self.delay_s + self.video_offset_s


class ElevenLabsAPI:
    def __init__(self, api_key: str) -> None:
        import requests

        validate_api_key(api_key)
        self._session = requests.Session()
        self._session.headers["xi-api-key"] = api_key

    def __enter__(self) -> ElevenLabsAPI:
        return self

    def __exit__(self, *_exc) -> None:
        self._session.close()

    def _request(self, method, path, *, timeout=(3.05, 5), **kwargs):
        import requests

        try:
            response = self._session.request(method, BASE_URL + path, timeout=timeout,
                                             allow_redirects=False, **kwargs)
        except requests.RequestException:
            raise RuntimeError("Could not reach ElevenLabs. Check your connection and try again.") from None
        if 200 <= response.status_code < 300:
            return response

        status = response.status_code
        response.close()
        if status in (401, 403):
            message = "Check the API key, its permissions, and your ElevenLabs plan."
        elif status == 402:
            message = "Check your ElevenLabs credits and plan."
        elif status == 404:
            message = "The ElevenLabs voice was not found. Check the Voice ID."
        elif status == 422:
            message = "ElevenLabs rejected the request. Check the recording or Voice ID."
        elif status == 429:
            message = "ElevenLabs reached a usage or rate limit. Check your account and retry."
        else:
            message = "ElevenLabs could not complete the request."
        raise RuntimeError(f"{message} (HTTP {status})")

    def clone(self, reference: Path) -> tuple[str, str]:
        name = reference.stem
        media_type = mimetypes.guess_type(reference.name)[0] or "application/octet-stream"
        with reference.open("rb") as sample:
            with self._request("POST", "/v1/voices/add", timeout=(3.05, 45),
                               data={"name": name},
                               files={"files": (reference.name, sample, media_type)}) as response:
                result = response.json()
        voice_id = result.get("voice_id")
        validate_voice_id(voice_id)
        if result.get("requires_verification"):
            raise RuntimeError(f"Verify the new voice in ElevenLabs, then use Voice ID {voice_id}.")
        return voice_id, name

    def convert(self, voice_id: str, audio: np.ndarray) -> Iterator[np.ndarray]:
        import requests

        pcm = (np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
        path = f"/v1/voice-changer/{voice_id}/stream"
        with self._request("POST", path, stream=True, params={"output_format": "pcm_16000"},
                           data={"model_id": "eleven_multilingual_sts_v2", "file_format": "pcm_s16le_16"},
                           files={"audio": ("microphone.pcm", pcm, "application/octet-stream")}) as response:
            buffered = bytearray()
            received = False
            try:
                for data in response.iter_content(chunk_size=PCM_BLOCK_BYTES):
                    received = received or bool(data)
                    buffered.extend(data)
                    if len(buffered) >= PCM_BLOCK_BYTES:
                        yield _decode_pcm(buffered[:PCM_BLOCK_BYTES])
                        del buffered[:PCM_BLOCK_BYTES]
            except requests.RequestException:
                raise RuntimeError("ElevenLabs stopped sending audio. Check your connection and retry.") from None
            if not received:
                raise RuntimeError("ElevenLabs returned no converted audio.")
            if len(buffered) % 2:
                raise RuntimeError("ElevenLabs returned incomplete PCM audio.")
            if buffered:
                yield _decode_pcm(buffered)


def validate_api_key(api_key: str) -> None:
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("Enter an ElevenLabs API key.")


def validate_voice_id(voice_id: str | None) -> None:
    if not isinstance(voice_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", voice_id):
        raise ValueError("Enter a valid ElevenLabs Voice ID.")


def _decode_pcm(data: bytes | bytearray) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
