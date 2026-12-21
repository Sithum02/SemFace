"""Timestamp and play converted microphone audio alongside the avatar webcam."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque

import numpy as np

from tools.virtual_camera.elevenlabs_voice import CHUNK_SAMPLES, RATE, ElevenLabsAPI, ElevenLabsSettings

log = logging.getLogger(__name__)


def find_cable_output() -> int | None:
    import sounddevice as sd

    devices = sd.query_devices()
    candidates = [i for i, dev in enumerate(devices)
                  if dev["max_output_channels"] and "cable input" in dev["name"].lower()]
    wasapi = [i for i in candidates if sd.query_hostapis(devices[i]["hostapi"])["name"] == "Windows WASAPI"]
    return next(iter(wasapi or candidates), None)


class AudioClock:
    """Map converted 16 kHz sample positions back to microphone capture times."""

    def __init__(self, input_rate: int) -> None:
        self.input_rate = input_rate
        self.samples = 0
        self.anchors: deque[tuple[float, float]] = deque(maxlen=256)

    def add(self, time_s: float, frames: int) -> None:
        self.anchors.append((self.samples * RATE / self.input_rate, time_s))
        self.samples += frames

    def source_time(self, sample: float) -> float:
        while len(self.anchors) > 1 and self.anchors[1][0] <= sample:
            self.anchors.popleft()
        offset, stamp = self.anchors[0]
        return stamp + (sample - offset) / RATE


class AudioPlayout:
    """Place converted samples at their scheduled time on the output device."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self._blocks: deque[tuple[float, np.ndarray]] = deque(maxlen=64)
        self._lock = threading.Lock()

    def offer(self, due: float, audio: np.ndarray) -> None:
        with self._lock:
            self._blocks.append((due, audio))

    def fill(self, out: np.ndarray, first_sample: float) -> None:
        out.fill(0)
        written = 0
        with self._lock:
            while self._blocks and written < len(out):
                due, block = self._blocks[0]
                offset = round((due - first_sample) * self.rate)
                dest = max(written, offset)
                if dest >= len(out):
                    break
                self._blocks.popleft()
                src = dest - offset
                count = min(len(out) - dest, len(block) - src)
                if count <= 0:
                    continue
                out[dest:dest + count] = block[src:src + count, None]
                written = dest + count
                consumed = src + count
                if consumed < len(block):
                    self._blocks.appendleft((due + consumed / self.rate, block[consumed:]))


def _capture_time(device_time: float, current_time: float, fallback_offset: float = 0) -> float:
    offset = device_time - current_time
    return time.perf_counter() + (offset if device_time > 0 and abs(offset) < 2 else fallback_offset)


class VoiceStream:
    def __init__(self, settings: ElevenLabsSettings | None = None) -> None:
        self.settings = settings
        self.error: str | None = None
        self.ready = False
        self.output_name = ""
        self.cloud_late = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def configure(self, settings: ElevenLabsSettings | None) -> None:
        self.stop()
        self.settings = settings
        self.error = None
        self.cloud_late = False

    def start(self) -> bool:
        if self.settings is None or not self.settings.target_name:
            return False
        if self._thread is not None and self._thread.is_alive():
            return False
        self.error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(self.settings,),
                                        name="virtual-camera-voice", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.ready = False

    def close(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=9)

    def _run(self, settings: ElevenLabsSettings) -> None:
        try:
            with ElevenLabsAPI(settings.api_key) as api:
                if not self._stop.is_set():
                    self._stream(settings, api)
        except Exception as exc:
            if not self._stop.is_set():
                self.error = str(exc)
                log.exception("ElevenLabs streaming stopped")
        finally:
            self.ready = False

    def _stream(self, settings: ElevenLabsSettings, api: ElevenLabsAPI) -> None:
        import sounddevice as sd
        import soxr

        input_info = sd.query_devices(settings.input_device, "input")
        output_info = sd.query_devices(settings.output_device, "output")
        self.output_name = output_info["name"]
        input_rate = int(input_info["default_samplerate"])
        output_rate = int(output_info["default_samplerate"])
        capture_channels = min(2, int(input_info["max_input_channels"]))
        mixed_channels = min(2, int(output_info["max_output_channels"]))
        queue_size = max(40, round(settings.delay_s * 50))
        capture: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=queue_size)
        overrun = threading.Event()
        clock = AudioClock(input_rate)
        speaker = AudioPlayout(output_rate)
        input_resampler = soxr.ResampleStream(input_rate, RATE, 1, dtype="float32")

        def record(samples, frames, timing, status):
            if self._stop.is_set():
                return
            start = _capture_time(timing.inputBufferAdcTime, timing.currentTime, -frames / input_rate)
            try:
                capture.put_nowait((start, samples[:, 0].copy()))
            except queue.Full:
                overrun.set()

        def play(out, frames, timing, status):
            if self._stop.is_set():
                out.fill(0)
            else:
                speaker.fill(out, _capture_time(timing.outputBufferDacTime, timing.currentTime))

        def chunks():
            buffered = np.empty(0, dtype=np.float32)
            offset = 0
            while not self._stop.is_set():
                if overrun.is_set():
                    raise RuntimeError("ElevenLabs couldn't keep up with the microphone. Restart voice output to retry.")
                try:
                    stamp, samples = capture.get(timeout=0.1)
                except queue.Empty:
                    continue
                clock.add(stamp, len(samples))
                buffered = np.concatenate((buffered, input_resampler.resample_chunk(samples)))
                while len(buffered) >= CHUNK_SAMPLES and not self._stop.is_set():
                    yield offset, buffered[:CHUNK_SAMPLES]
                    offset += CHUNK_SAMPLES
                    buffered = buffered[CHUNK_SAMPLES:]

        with (
            sd.OutputStream(device=settings.output_device, samplerate=output_rate,
                            channels=mixed_channels, blocksize=output_rate // 50,
                            dtype="float32", callback=play),
            sd.InputStream(device=settings.input_device, samplerate=input_rate,
                           channels=capture_channels, blocksize=input_rate // 50,
                           dtype="float32", callback=record),
        ):
            self.ready = True
            self._convert_elevenlabs(api, chunks(), clock, speaker, settings)

    def _convert_elevenlabs(self, api, chunks, clock, speaker, settings) -> None:
        from contextlib import closing

        import soxr

        for offset, samples in chunks:
            # Skip nearly silent blocks and retain their place on the capture timeline.
            if np.max(np.abs(samples)) < 0.003:
                continue
            due = clock.source_time(offset) + settings.delay_s
            if time.perf_counter() >= due:
                self.cloud_late = True
                continue
            resampler = soxr.ResampleStream(RATE, speaker.rate, 1, dtype="float32")
            sent = 0
            limit = round(len(samples) * speaker.rate / RATE)
            self.cloud_late = False

            def enqueue(playable):
                nonlocal sent
                playable = playable[:limit - sent]
                stamp = due + sent / speaker.rate
                if stamp < time.perf_counter():
                    self.cloud_late = True
                if len(playable):
                    speaker.offer(stamp, playable)
                    sent += len(playable)

            with closing(api.convert(settings.voice_id, samples)) as converted:
                for part in converted:
                    if self._stop.is_set() or sent >= limit:
                        break
                    enqueue(resampler.resample_chunk(part))
            if not self._stop.is_set() and sent < limit:
                enqueue(resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True))
