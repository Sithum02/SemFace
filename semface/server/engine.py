"""The relay's compute side: model workers and the languages they can handle.

    asr   one thread: streaming Whisper reads for every speaker, and enrolment transcripts
    mt    one thread: NLLB-200 (CTranslate2), each clause into every language its listeners hear
    tts   one thread per TTS GPU: Qwen3-TTS voice cloning, streamed; a (speaker, language) stream
          always goes to the same one, so its clauses stay in order
    post  one thread: time-stretch, 20 ms framing, Opus encoding and the mouth driver on the TTS output
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from semface.speech.languages import LANGUAGES, tts_languages

from . import backends
from .config import ServerConfig
from .mouth import MouthFactory
from .workers import Worker

log = logging.getLogger("semface.server.engine")


@dataclass
class TTSState:
    """What a TTS worker holds: its model and the voices it has encoded, by (speaker key, version)."""

    backend: Any
    voices: dict = field(default_factory=dict)

    def voice(self, key: str, version: int, reference) -> Any:
        found = self.voices.get((key, version))
        if found is None:
            for old in [k for k in self.voices if k[0] == key]:
                del self.voices[old]
            found = self.voices[(key, version)] = self.backend.make_voice(reference)
        return found


def _make_asr(config: ServerConfig):
    if config.fake_models:
        return backends.EnergyASR()
    return backends.WhisperBackend(config.asr_model, config.asr_device, config.asr_compute_type, config.asr_beam,
                                   config.asr_lid_model if config.asr_lid_sure else "")


def _make_mt(config: ServerConfig):
    if config.fake_models:
        return backends.StubTranslator()
    return backends.NllbBackend(config.mt_backend, config.mt_device, config.mt_beam, config.mt_model,
                                config.mt_compute_type)


def _make_tts(config: ServerConfig, device: str) -> TTSState:
    if config.fake_models:
        return TTSState(backends.StubTTS(rtf=config.fake_rtf))
    return TTSState(backends.QwenBackend(device, config.tts_dtype, config.tts_mode, config.tts_model,
                                         float16_talker=config.tts_fp16_talker))


def _warm_post() -> None:
    import numpy as np

    from .audio import StreamStretcher
    from .opus import OpusEncoder

    st = StreamStretcher(1.2)
    st.push(np.zeros(9600, np.float32))
    st.flush()
    OpusEncoder().encode(np.zeros(480, np.float32))


class Engine:
    def __init__(self, config: ServerConfig):
        self.config = config
        fake = config.fake_models
        self.asr = Worker("asr", partial(_make_asr, config), None if fake else config.asr_device, start=False)
        self.mt = Worker("mt", partial(_make_mt, config), None if fake else config.mt_device, start=False)
        self.tts = [Worker(f"tts{i}", partial(_make_tts, config, dev), None if fake else dev, start=False)
                    for i, dev in enumerate(config.tts_devices or ("cuda:0",))]
        self._tts_of: dict[str, Worker] = {}  # stream key -> its worker (event loop only)
        # The fake models (tests, network checks without a GPU) keep the loudness mouth instead of loading a model.
        mouth = "null" if fake and config.mouth in ("lam", "a2m") else config.mouth
        self.mouth = MouthFactory(mouth, config.lam_dir, config.lam_weight, config.mouth_device, config.lam_chunk_s,
                                  a2m_path=config.mouth_net)
        self.post = Worker("post", None, config.mouth_device if self.mouth.needs_gpu else None, start=False)
        # Languages: any in semface.speech.languages can be heard (Whisper) and translated (NLLB);
        # only Qwen3-TTS's ten can be spoken.
        self.source_languages = set(LANGUAGES)
        self.target_languages = set(tts_languages("qwen"))
        self.tts_sample_rate = backends.TTS_SAMPLE_RATE
        self.tts_streaming = True

    @classmethod
    def build(cls, config: ServerConfig, timeout: float = 1800.0, warm_up: bool = True) -> "Engine":
        """Start every worker, wait for the models to load (downloads on the first run), warm them up."""
        engine = cls(config)
        for w in [engine.asr, engine.mt, *engine.tts, engine.post]:  # one at a time: imports race otherwise
            w.start()
            w.wait_ready(timeout)
        engine.tts_sample_rate = engine.tts[0].state.backend.sample_rate
        engine.tts_streaming = bool(getattr(engine.tts[0].state.backend, "streaming", True))
        # The first librosa time-stretch costs ~4 s (imports, JIT): pay it now, not on the first clause.
        engine.post.submit(lambda _: _warm_post()).result(timeout)
        if engine.mouth.needs_gpu:
            engine.post.submit(lambda _: engine.mouth.load()).result()
        if warm_up:
            jobs = [engine.asr.submit(lambda s: s.warm_up()), engine.mt.submit(lambda s: s.warm_up())]
            jobs += [w.submit(lambda s: s.backend.warm_up()) for w in engine.tts]
            for job in jobs:
                job.result(timeout)
        if config.fake_models:
            log.info("engine ready: FAKE models (energy ASR, stub MT, tone TTS), mouth %s", engine.mouth.kind)
        else:
            log.info("engine ready: asr %s on %s, mt %s on %s, tts on %s (%s), mouth %s", config.asr_model,
                     config.asr_device, config.mt_backend, config.mt_device, ",".join(config.tts_devices),
                     config.tts_dtype, engine.mouth.kind if not engine.mouth.failed else f"null ({engine.mouth.kind} failed)")
        return engine

    def can_translate(self, source: str, target: str | None) -> bool:
        return bool(target) and source != target and source in self.source_languages and target in self.target_languages

    def tts_worker_for(self, key: str) -> Worker:
        """The same worker for the same stream, so its clauses are synthesized in order; a new stream goes to the worker
        with the fewest, so the two directions of a call do not wait for each other where there are two."""
        worker = self._tts_of.get(key)
        if worker is None:
            worker = self._tts_of[key] = min(self.tts, key=lambda w: sum(v is w for v in self._tts_of.values()))
        return worker

    def release_tts(self, key: str) -> None:
        self._tts_of.pop(key, None)

    def status(self) -> dict:
        return {w.name: {"backlog": w.backlog, "jobs": w.jobs_done, "busy_s": round(w.busy_s, 1)}
                for w in [self.asr, self.mt, *self.tts, self.post]}

    def stop(self) -> None:
        for w in [self.asr, self.mt, *self.tts, self.post]:
            w.stop()
