"""One speaker's side of the relay: their upstream audio in, clauses for translation out.

    'U' packets ─► gap-free 24 kHz stream (timeline.py) ─► resample 16 kHz ─► ASR worker:
    LocalAgreement-2 streaming Whisper + clause segmenter (semface.speech.live) ─► clause released
    ─► MT worker: into every language this speaker's listeners hear ─► TranslatedStream per language

A clause not in the speaker's chosen language (Sinhala in an English-Spanish call; ServerConfig.asr_min_language
and asr_lid_*) is not translated: its listeners hear the speaker's own voice for it, cut from the last RECENT_S of
audio and played in the translated stream at the same delay (ServerConfig.other_language_original). So does a clause
in another language the relay translates, for the listeners of that language (asr_switch_sure: English to English).

Voice enrolment, following semface.speech.live.run: the reference is cut from the speaker's first
`enrol_seconds` (15 s) of audio, transcribed and passed to select_reference (3-10 s of clean speech).
A provisional voice is made as soon as there are `enrol_min_s` of speech, so the first clauses need not
wait 15 s, and replaced once by the full enrolment.

Everything here runs on the event loop except the `_job_*` methods, which run on the ASR worker.
Only one ASR job per speaker is in flight at a time, so the transcriber needs no lock.
"""
from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from semface.speech.audio import VoiceReference, condition_reference, select_reference, without_pauses
from semface.speech.live.segmenter import ClauseSegmenter
from semface.speech.live.streaming_asr import LocalAgreementTranscriber, silero_silence
from semface.speech.live.units import SourceUnit

from .audio import Resampler
from .opus import OpusDecoder
from .protocol import SAMPLE_RATE, UpPacket, msg_error, msg_voice
from .stream import TranslatedStream
from .timeline import StreamClock, UpstreamTimeline

if TYPE_CHECKING:
    from .hub import Hub

log = logging.getLogger("semface.server.speaker")

ASR_RATE = 16_000
KEEP_UNITS = 256
TRANSLATED = ("en", "es", "fr")  # languages the relay is made for
LANGUAGE_NOTICE_S = 20.0  # at most one "that was not English" to a speaker in this long
LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "si": "Sinhala", "ta": "Tamil", "hi": "Hindi"}
RECENT_S = 30.0  # the speaker's own audio kept, for clauses passed on as said
ORIGINAL_PAD_S = 0.3  # around a clause passed on as said: word times are loose for speech Whisper does not know


class SpeakerPipeline:
    def __init__(self, hub: "Hub", room: str, peer_id: str, speaks: str):
        self.hub = hub
        self.engine = hub.engine
        self.cfg = hub.engine.config
        self.loop = hub.loop
        self.room, self.peer_id, self.speaks = room, peer_id, speaks
        self.timeline = UpstreamTimeline(SAMPLE_RATE)
        self.clock = StreamClock()
        self.streams: dict[str, TranslatedStream] = {}
        self.units: dict[int, SourceUnit] = {}  # released clauses, by id (read by the post worker too)
        self.unit_ends: dict[int, bool] = {}  # clause id -> it ends its utterance
        self.utterance = 0
        self.quiet_until = 0.0  # nothing said after the last released clause, up to this stream time (ASR thread)
        self.closed = False
        self.last_packet_wall = 0.0
        self.packets = 0
        self._recent: deque[np.ndarray] = deque()  # the last RECENT_S of 24 kHz audio, on the stream timeline
        self._recent_first = 0  # stream sample of its first sample
        self._recent_n = 0
        # ASR (state below the line is touched only inside ASR jobs)
        self._lock = threading.Lock()
        self._pending16: list[np.ndarray] = []
        self._resampler: Resampler | None = None
        self._asr_busy = False
        self._asr_gen = 0  # bumped whenever the ASR must start afresh (activation, language change)
        self._asr_t0 = 0.0  # stream time of the first sample the current ASR gets
        self._idle_flushed = True
        self._decoder: OpusDecoder | None = None
        # ---
        self._transcriber: LocalAgreementTranscriber | None = None
        self._segmenter: ClauseSegmenter | None = None
        self._t_gen = -1
        # voice enrolment
        self.voice = None  # semface.speech.audio.VoiceReference
        self.voice_version = 0
        self.profile = False  # the voice came from a lobby recording (set_profile): live enrolment never replaces it
        self.waiting: list = []  # (stream, clause) translated before the voice existed
        self._enrol_chunks: list[np.ndarray] = []
        self._enrol_samples = 0
        self._enrol_limit_s = self.cfg.enrol_seconds  # listened to for the voice; longer if little was said in it
        self._enrol_final = False
        self._enrolling = False
        self._enrol_tried_at = 0  # enrolment samples at the last attempt
        self._language_told = -1e9  # monotonic time of the last "that was not English" notice
        # How often their clauses sounded like the language they chose (ASR thread). It starts above the 0.6 of
        # "trusted": a call's first words are often a short "Hello", which the identifiers mistake most.
        self._language_trust = 0.7

    # ── clocks ────────────────────────────────────────────────────────────────

    def now(self) -> float:
        """Current time on this speaker's stream timeline (seconds since their first sample)."""
        return self.clock.now(time.monotonic())

    @property
    def active(self) -> bool:
        """Someone needs this speaker translated."""
        return bool(self.streams)

    # ── targets ───────────────────────────────────────────────────────────────

    def set_targets(self, targets: set[str]) -> None:
        for lang in [t for t in self.streams if t not in targets]:
            self.streams.pop(lang).close()
        was_active = self.active
        for lang in sorted(targets - set(self.streams)):
            self.streams[lang] = TranslatedStream(self, lang)
            log.info("%s/%s: translating %s -> %s", self.room, self.peer_id, self.speaks, lang)
        if self.active and not was_active:
            self._restart_asr()
        elif not self.active and was_active:
            with self._lock:
                self._pending16 = []
            self._asr_gen += 1

    def set_language(self, speaks: str) -> None:
        if speaks == self.speaks:
            return
        self.speaks = speaks
        for s in self.streams.values():
            s.close()
        self.streams.clear()  # the hub recomputes the targets
        self._asr_gen += 1

    def _restart_asr(self) -> None:
        with self._lock:
            self._pending16 = []
            self._asr_gen += 1
            self._asr_t0 = self.timeline.seconds
        self._resampler = Resampler(SAMPLE_RATE, ASR_RATE)

    # ── upstream audio (event loop) ───────────────────────────────────────────

    def on_packet(self, pkt: UpPacket, wall: float) -> None:
        if self.closed:
            return
        acc = self.timeline.accept(pkt.seq, pkt.t_ms)
        if not acc.accept:
            return
        if acc.silence:
            if acc.reanchored:  # a long gap: the wall clock moved on more than the stream did
                self.clock.reset()
            self._append(np.zeros(acc.silence, np.float32))
            self.timeline.advance(acc.silence)
        if self._decoder is None:
            self._decoder = OpusDecoder()
        try:
            pcm = self._decoder.decode(pkt.payload)
        except ValueError:
            pcm = np.zeros(480, np.float32)
        self._append(pcm)
        self.timeline.advance(pcm.size, pkt.t_ms)
        self.clock.on_packet(self.timeline.seconds, wall)
        self.last_packet_wall = wall
        self.packets += 1
        self._idle_flushed = False
        self._kick_asr()
        self._maybe_enrol()

    def _append(self, pcm24: np.ndarray) -> None:
        self._recent.append(pcm24)
        self._recent_n += pcm24.size
        while self._recent_n - self._recent[0].size >= RECENT_S * SAMPLE_RATE:
            old = self._recent.popleft()
            self._recent_n -= old.size
            self._recent_first += old.size
        if not self._enrol_final and self._enrol_samples < self._enrol_limit_s * SAMPLE_RATE:
            self._enrol_chunks.append(pcm24)
            self._enrol_samples += pcm24.size
        if self.active and self._resampler is not None:
            pcm16 = self._resampler(pcm24)
            with self._lock:
                self._pending16.append(pcm16)

    def tick(self, wall: float) -> None:
        """Called periodically: if the speaker went quiet on the network, release what they said."""
        if (self.active and not self._idle_flushed and self.packets
                and wall - self.last_packet_wall > self.cfg.idle_flush_s and not self._asr_busy):
            self._idle_flushed = True
            self._submit_asr(self._job_flush)

    # ── ASR (results back on the event loop) ──────────────────────────────────

    def _kick_asr(self) -> None:
        if self._asr_busy or not self.active:
            return
        with self._lock:
            if not self._pending16:
                return
        self._submit_asr(self._job_asr)

    def _submit_asr(self, job) -> None:
        self._asr_busy = True
        future = self.engine.asr.submit(job)
        future.add_done_callback(lambda f: self._to_loop(self._asr_done, f))

    def _to_loop(self, fn, *args) -> None:
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass

    def _asr_done(self, future) -> None:
        self._asr_busy = False
        if self.closed:
            return
        if future.exception() is not None:
            log.error("%s: ASR failed: %s", self.peer_id, future.exception())
        else:
            gen, units, utterance_end = future.result()
            if gen == self._asr_gen:
                self._on_units(units, utterance_end)
        self._kick_asr()

    def _ensure_asr(self, backend) -> int:
        """(ASR thread) the transcriber and segmenter for the current generation."""
        with self._lock:
            gen, t0 = self._asr_gen, self._asr_t0
        if self._transcriber is None or self._t_gen != gen:
            cfg = self.cfg
            silero = cfg.asr_silence == "silero" and not cfg.fake_models
            self._transcriber = LocalAgreementTranscriber(
                backend.recognizer(self.speaks), ASR_RATE, step_s=cfg.asr_step_s, pause_s=cfg.pause_s,
                anchor_text=cfg.asr_anchor, edge_s=cfg.asr_edge_s, silence=silero_silence if silero else None,
                agree=cfg.asr_agree, trim_min_s=cfg.asr_trim_min_s,
                prompt_chars=cfg.asr_prompt_chars, idle_keep_s=cfg.asr_idle_keep_s)
            self._transcriber._buf_t0 = t0  # its sample 0 is this point of the stream
            self._segmenter = ClauseSegmenter(cfg.pause_s, cfg.max_unit_s, cfg.min_unit_s, cfg.hard_max_unit_s, self.speaks)
            self._t_gen = gen
        return gen

    def _job_asr(self, backend):
        gen = self._ensure_asr(backend)
        with self._lock:
            chunks, self._pending16 = self._pending16, []
        if not chunks:
            return gen, [], False
        update = self._transcriber.push(np.concatenate(chunks))
        units = self._segmenter.push(update.words, self.now(), update.utterance_end)
        waiting = self._segmenter.pending_since
        self.quiet_until = self._transcriber.quiet_until if waiting is None else waiting
        return gen, self._in_language(units), update.utterance_end

    def _job_flush(self, backend):
        gen = self._ensure_asr(backend)
        with self._lock:
            chunks, self._pending16 = self._pending16, []
        if chunks:
            self._transcriber.push(np.concatenate(chunks))
        update = self._transcriber.flush()
        now = self.now()
        units = self._segmenter.push(update.words, now, True) + self._segmenter.flush(now)
        return gen, self._in_language(units), True

    def _in_language(self, units: list[SourceUnit]) -> list[SourceUnit]:
        """(ASR thread) the clauses, unless what was said is in a language the relay does not translate."""
        floor = self.cfg.asr_min_language
        probabilities = getattr(self._transcriber.recognizer, "language_probabilities", None)
        if not units or not floor or probabilities is None:
            return units
        p = probabilities()
        heard = max(p, key=p.get, default=self.speaks)
        theirs = p.get(self.speaks, 1.0)
        trusted = self._language_trust > 0.6
        # A second opinion that knows Sinhala and Tamil, heeded only when it is sure of another language.
        language_id = getattr(self._transcriber.recognizer, "language_id", None)
        q = language_id() if language_id is not None and self.cfg.asr_lid_sure else {}
        other = max(q, key=q.get, default=None)
        sure = self.cfg.asr_lid_sure_trusted if trusted else self.cfg.asr_lid_sure
        vetoed = other is not None and other not in TRANSLATED and q[other] >= sure
        # Someone who has been speaking it is given the benefit of the doubt: a short phrase is easy to mistake.
        doubt = trusted and p.get(heard, 0.0) < 0.5
        self._language_trust += 0.3 * ((theirs >= 0.5 and not vetoed) - self._language_trust)
        if not vetoed and (theirs >= floor or heard in TRANSLATED or doubt):
            switch = self.cfg.asr_switch_sure
            if (switch and heard in TRANSLATED and heard != self.speaks and p.get(heard, 0.0) >= switch
                    and q.get(heard, 0.0) >= switch):  # said in a language some listeners may hear as it is
                log.info("%s/%s: said in %s, not %s (%.2f, %.2f to the identifier): %s", self.room, self.peer_id,
                         heard, self.speaks, p[heard], q[heard], " / ".join(u.text for u in units))
                for u in units:
                    u.spoken = heard
            return units
        spoken = other if vetoed else heard
        log.info("%s/%s: not %s (%.2f; sounds like %s%s): %s", self.room, self.peer_id, self.speaks,
                 p.get(self.speaks, 0.0), spoken, f", {q[other]:.2f} to the identifier" if vetoed else "",
                 " / ".join(u.text for u in units))
        self._to_loop(self._tell_language)
        if not self.cfg.other_language_original:
            return []
        for u in units:
            u.spoken = spoken if spoken and spoken not in TRANSLATED else "other"
        return units

    def _tell_language(self) -> None:
        now = time.monotonic()
        peer = self.hub.rooms.get(self.room, {}).get(self.peer_id)
        if peer is None or now - self._language_told < LANGUAGE_NOTICE_S:
            return
        self._language_told = now
        name = LANGUAGE_NAMES.get(self.speaks, self.speaks)
        then = "the others heard your own voice" if self.cfg.other_language_original else "it was not translated"
        peer.link.send_json(msg_error("language", f"That did not sound like {name}, so {then}"))

    def _on_units(self, units: list[SourceUnit], utterance_end: bool) -> None:
        for unit in units:
            self.units[unit.id] = unit
            ends = unit.reason in ("pause", "flush")
            self.unit_ends[unit.id] = ends
            utterance = self.utterance
            if ends:
                self.utterance += 1
            self._translate(unit, utterance)
        if utterance_end and not units and self.units:
            last = max(self.units)  # the speaker stopped after an already released clause
            if not self.unit_ends.get(last):
                self.unit_ends[last] = True
                self.utterance += 1
        for old in [i for i in self.units if i < max(self.units, default=0) - KEEP_UNITS]:
            self.units.pop(old, None)
            self.unit_ends.pop(old, None)
        if units:
            self._maybe_enrol(released=True)

    # ── MT ────────────────────────────────────────────────────────────────────

    def _translate(self, unit: SourceUnit, utterance: int) -> None:
        as_said = [t for t in self.streams if unit.spoken and (unit.spoken == t or unit.spoken not in TRANSLATED)]
        if as_said:
            said, audio = self._as_said(unit)
            for t in as_said:
                self.streams[t].on_original(said, utterance, audio)
        targets = [t for t in self.streams if t not in as_said]
        if not targets:
            return
        source = self.speaks

        def job(backend):
            return {t: backend.translate([unit.text], source, t)[0] for t in targets}

        future = self.engine.mt.submit(job)
        future.add_done_callback(lambda f: self._to_loop(self._translated, f, unit, utterance))

    def _translated(self, future, unit: SourceUnit, utterance: int) -> None:
        if self.closed:
            return
        if future.exception() is not None:
            log.error("%s: MT failed on %r: %s", self.peer_id, unit.text, future.exception())
            return
        for target, text in future.result().items():
            stream = self.streams.get(target)
            if stream is not None:
                stream.on_translation(unit, utterance, text)

    def _as_said(self, unit: SourceUnit) -> tuple[SourceUnit, np.ndarray]:
        """The clause with its span widened a little (not into the clause before), and the speaker's audio of it."""
        before = self.units.get(unit.id - 1)
        start = max(unit.src_start - ORIGINAL_PAD_S, before.src_end if before is not None else 0.0, 0.0)
        end = unit.src_end + min(ORIGINAL_PAD_S, max(0.1, unit.pause_after))
        a = max(int(round(start * SAMPLE_RATE)), self._recent_first)
        b = min(int(round(end * SAMPLE_RATE)), self._recent_first + self._recent_n)
        if b <= a:
            return unit, np.zeros(0, np.float32)
        audio = np.concatenate(self._recent)[a - self._recent_first:b - self._recent_first]
        return dataclasses.replace(unit, src_start=a / SAMPLE_RATE, src_end=b / SAMPLE_RATE), audio

    # ── voice enrolment ───────────────────────────────────────────────────────

    def _maybe_enrol(self, released: bool = False) -> None:
        if not self.active or self._enrolling or self._enrol_final or self.closed:
            return
        sr = SAMPLE_RATE
        full = self._enrol_samples >= self._enrol_limit_s * sr
        grown = self._enrol_samples - self._enrol_tried_at >= 1.0 * sr
        provisional = (self.voice is None and released and grown
                       and self._enrol_samples >= self.cfg.enrol_min_s * sr)
        if not (full or provisional):
            return
        self._enrolling = True
        self._enrol_tried_at = self._enrol_samples
        wav24 = np.concatenate(self._enrol_chunks)
        language = self.speaks

        def job(backend):
            wav16 = Resampler(SAMPLE_RATE, ASR_RATE)(wav24)
            # live enrolment has no exact transcript, so "auto" clones it as xvector too: no transcript needed
            if self.cfg.tts_mode in ("xvector", "auto") and not self.cfg.fake_models:
                ref = without_pauses(VoiceReference(wav24, SAMPLE_RATE, ""), wav16, 1.0, self.cfg.reference_max_s)
            else:
                segments = backend.transcribe(wav16, language)
                ref = select_reference(wav24, SAMPLE_RATE, segments, self.cfg.enrol_min_s, self.cfg.reference_max_s)
            return condition_reference(ref) if self.cfg.condition_reference else ref

        future = self.engine.asr.submit(job)
        future.add_done_callback(lambda f: self._to_loop(self._enrolled, f, full))

    def _enrolled(self, future, final: bool) -> None:
        self._enrolling = False
        if self.closed or self.profile:
            return
        if future.exception() is not None:
            log.info("%s: no voice reference yet (%s)", self.peer_id, future.exception())
            if final:  # not enough speech in the first window: try the next one
                self._enrol_chunks, self._enrol_samples, self._enrol_tried_at = [], 0, 0
                self._enrol_limit_s = self.cfg.enrol_seconds
            return
        self.voice = future.result()
        self.voice_version += 1
        if final and self.voice.duration < 0.4 * self.cfg.enrol_seconds and self._enrol_limit_s < 4 * self.cfg.enrol_seconds:
            # Someone who said little at first (11 Dec: 3 s in the first 15) would keep a poor voice all call long.
            final = False
            self._enrol_limit_s += self.cfg.enrol_seconds
        if final:
            self._enrol_final = True
            self._enrol_chunks = []
        log.info("%s: voice %s (%.1f s of reference, version %d)", self.peer_id,
                 "enrolled" if final else "provisional", self.voice.duration, self.voice_version)
        self._voice_ready(final)

    def set_profile(self, ref: VoiceReference) -> None:
        """A voice the speaker recorded in the lobby by reading shown text (exact transcript): used from the first
        clause, and live enrolment stops."""
        if self.closed:
            return
        self.voice, self.profile = ref, True
        self.voice_version += 1
        self._enrol_final = True
        self._enrol_chunks, self._enrolling = [], False
        log.info("%s: voice from the lobby recording (%.1f s, version %d)", self.peer_id, ref.duration,
                 self.voice_version)
        self._voice_ready(True)

    def _voice_ready(self, final: bool) -> None:
        peer = self.hub.rooms.get(self.room, {}).get(self.peer_id)
        if peer is not None:
            peer.link.send_json(msg_voice(self.peer_id, final, self.voice.duration))
        waiting, self.waiting = self.waiting, []
        for stream, clause in waiting:
            if not stream.closed:
                stream.submit(clause)

    def close(self) -> None:
        self.closed = True
        for s in self.streams.values():
            s.close()
        self.streams.clear()
