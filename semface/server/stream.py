"""One translated stream: a speaker's clauses, spoken in one target language, paced to a constant delay.

    MT result ─► TTS job (TTS worker) ─► pieces ─► post worker: plan start/speed-up (first piece),
    time-stretch, cut into exact 480-sample frames, Opus-encode, mouth driver ─► time-ordered queue
    ─► pump task on the event loop sends each frame when it is due to every listener of the stream

The schedule is the constant-delay policy of semface.speech.live.scheduler, run live: a clause
starts at max(src_start + D, its first audio, previous end + gap), is sped up (pitch kept, at most
1.3x) to fit before the next clause's slot, and is held back if the stream is not expected to keep
up. Frame k of a clause is due at start + 20 ms * k (+ any stall), and is stamped
t_ms = t_ms(src_start) + 20 * k, so the listener's A/V sync shows the speaker's video from the
start of the clause they are hearing.

A clause the speaker said in another language (SourceUnit.spoken) goes the same way with their own audio in place of
the TTS (`on_original`): same delay, same mouth driver, its caption only the language's name, e.g. "(Sinhala)".
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from semface.speech.live.scheduler import ConstantDelayScheduler, fit_speedup
from semface.speech.live.units import SourceUnit, TranslatedUnit

from .audio import FrameRechunker, Resampler, StreamStretcher
from .opus import OpusEncoder
from .protocol import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, add_t_ms, diff_t_ms, encode_mouth, msg_caption, \
    pack_down, pack_mouth_down

if TYPE_CHECKING:
    from .speaker import SpeakerPipeline

log = logging.getLogger("semface.server.stream")

FRAME_S = FRAME_MS / 1000


class LiveDelayScheduler(ConstantDelayScheduler):
    """ConstantDelayScheduler run live, on the pieces of a clause generated so far.

    The offline `schedule_next` knows every piece's arrival time. Live, the stream re-plans a clause
    each time a piece arrives, with the pieces known by then, and commits to the plan only when its
    start is near or the clause is complete. The rules are those of scheduler.py: start at
    max(src_start + D, first audio, previous end + gap); length estimated from the characters
    (learned on earlier clauses) until it is known; start pushed back until the rest of the stream
    is expected to arrive before it is needed (rate from this clause's own pieces once it has two).
    When that keep-up rule sets the start (a late clause), `keep_up_margin_s` more is added: the rate is a
    point estimate, and without slack a slower stretch of generation stalls the voice mid-clause.
    """

    keep_up_margin_s: float = 0.0

    def plan(self, unit: SourceUnit, translation: str, chunks: list[tuple[float, float]],
             next_source: SourceUnit | None, finished: bool, quiet_until: float = 0.0) -> tuple[float, float, float]:
        """(start, speed-up, deadline) on the stream timeline; `chunks` = (time generated, seconds) so far, and
        `quiet_until` = the speaker is known to have said nothing more up to there: the voice may run on into it."""
        probe = TranslatedUnit(unit, translation, np.zeros(0, np.float32), SAMPLE_RATE, chunks[0][0],
                               chunk_ready=[c[0] for c in chunks], chunk_seconds=[c[1] for c in chunks])
        start = self.earliest_start(probe)
        free_until = (next_source.src_start if next_source is not None
                      else max(unit.src_end + unit.pause_after, quiet_until))
        deadline = max(free_until, unit.src_end) + self.delay_s - self.min_gap_s
        generated = sum(c[1] for c in chunks)
        if finished:  # all of it exists: its length is known and nothing can underrun
            return start, fit_speedup(generated, deadline - start, self.max_speedup), deadline
        natural = max(generated, self._estimate_seconds(translation, start))
        speedup = fit_speedup(natural, deadline - start, self.max_speedup)
        keep = self._keep_up_start(list(chunks), natural, speedup, start) + self.keep_up_margin_s
        return max(start, keep), speedup, deadline

    def finish(self, done: TranslatedUnit, end: float) -> None:
        """The clause has been fully placed and ends at `end`: later clauses start after it."""
        self._previous_end = end
        self._learn(done)


@dataclass
class _Clause:
    """A clause on its way through the post worker."""

    unit: SourceUnit
    text: str
    utterance: int
    t0_ms: int  # sender t_ms of the clause's source start
    tts_started: float = 0.0
    start: float | None = None  # set when committed
    planned: float | None = None  # latest uncommitted plan's start
    finished: bool = False  # the TTS has produced all of it
    held: list[np.ndarray] = field(default_factory=list)  # pieces waiting for the commit
    speedup: float = 1.0
    deadline: float = 0.0
    shift: float = 0.0  # added by underruns
    frames: int = 0
    underruns: int = 0
    stall_s: float = 0.0
    stretcher: StreamStretcher | None = None
    rechunker: FrameRechunker = field(default_factory=FrameRechunker)
    resampler: Resampler | None = None
    chunk_ready: list[float] = field(default_factory=list)
    chunk_seconds: list[float] = field(default_factory=list)
    audio_samples: int = 0
    original: np.ndarray | None = None  # the speaker's own audio (24 kHz), played in place of a translation


@dataclass(order=True)
class _Out:
    due: float
    order: int
    kind: str = field(compare=False)  # "audio" | "mouth" | "json"
    data: object = field(compare=False)


class TranslatedStream:
    def __init__(self, speaker: "SpeakerPipeline", target: str):
        self.speaker = speaker
        self.engine = speaker.engine
        self.cfg = speaker.engine.config
        self.target = target
        self.key = f"{speaker.room}/{speaker.peer_id}/{target}"
        self.loop = speaker.loop
        self.scheduler = LiveDelayScheduler(self.cfg.delay_s, self.cfg.max_speedup, self.cfg.min_gap_s,
                                            stream_rtf=self.cfg.stream_rtf_prior)
        self.scheduler.keep_up_margin_s = self.cfg.keep_up_margin_s
        self.encoder = OpusEncoder()
        self.mouth = self.engine.mouth()
        self.closed = False
        self.seq = 0
        self.mouth_seq = 0
        self.stats = {"clauses": 0, "frames": 0, "underruns": 0, "skipped": 0, "late_starts": 0}
        self._heap: list[_Out] = []
        self._lock = threading.Lock()
        self._order = itertools.count()
        self._captions: dict[int, list[str]] = {}
        self._wake = asyncio.Event()
        self._task = self.loop.create_task(self._pump())
        self._log_path = Path(self.cfg.log_dir) / "units.jsonl" if self.cfg.log_dir else None

    # ── loop side ─────────────────────────────────────────────────────────────

    def on_translation(self, unit: SourceUnit, utterance: int, text: str) -> None:
        """A clause has been translated into this stream's language (event loop)."""
        if self.closed:
            return
        text = text.strip()
        if not text:
            return
        clause = _Clause(unit, text, utterance, self.speaker.timeline.t_ms_at(unit.src_start))
        if self.speaker.voice is None:  # not enrolled yet: spoken as soon as the voice exists
            self.speaker.waiting.append((self, clause))
            return
        self.submit(clause)

    def submit(self, clause: _Clause) -> None:
        sp = self.speaker
        self.engine.tts_worker_for(self.key).submit(self._tts_job, clause, sp.voice, sp.voice_version)

    def on_original(self, unit: SourceUnit, utterance: int, audio: np.ndarray) -> None:
        """A clause to be heard as the speaker said it (event loop). Through the TTS worker all the same, so that it
        keeps its place among the clauses before and after it; it needs no voice."""
        if self.closed or audio.size == 0:
            return
        from .speaker import LANGUAGE_NAMES

        name = LANGUAGE_NAMES.get(unit.spoken, "not translated" if unit.spoken == "other" else unit.spoken)
        clause = _Clause(unit, f"({name})", utterance, self.speaker.timeline.t_ms_at(unit.src_start),
                         original=np.asarray(audio, np.float32))
        self.engine.tts_worker_for(self.key).submit(self._original_job, clause)

    def close(self) -> None:
        self.closed = True
        self._task.cancel()
        self.engine.release_tts(self.key)

    async def _pump(self) -> None:
        """Send every queued item when it is due (minus the send lead)."""
        hub, sp = self.speaker.hub, self.speaker
        try:
            while not self.closed:
                with self._lock:
                    head = self._heap[0] if self._heap else None
                if head is None:
                    await self._wake.wait()
                    self._wake.clear()
                    continue
                wait = head.due - self.cfg.send_lead_s - sp.now()
                if wait > 0.001:
                    try:
                        await asyncio.wait_for(self._wake.wait(), timeout=min(wait, 0.25))
                    except asyncio.TimeoutError:
                        pass
                    self._wake.clear()
                    continue
                with self._lock:
                    item = heapq.heappop(self._heap)
                listeners = hub.listeners(sp.room, sp.peer_id, self.target)
                for peer in listeners:
                    if item.kind == "json":
                        peer.link.send_json(item.data)
                    else:
                        peer.link.send_binary(item.data)
        except asyncio.CancelledError:
            pass

    def _wake_threadsafe(self) -> None:
        try:
            self.loop.call_soon_threadsafe(self._wake.set)
        except RuntimeError:  # loop closed
            pass

    def _push(self, due: float, kind: str, data: object) -> None:
        with self._lock:
            heapq.heappush(self._heap, _Out(due, next(self._order), kind, data))
        self._wake_threadsafe()

    # ── TTS worker ────────────────────────────────────────────────────────────

    def _tts_job(self, state, clause: _Clause, reference, version: int) -> None:
        sp, post = self.speaker, self.engine.post
        if self.closed:
            return
        late = sp.now() - (clause.unit.src_start + self.cfg.delay_s)
        if late > self.cfg.max_lateness_s:  # too far behind to be worth speaking: caption only
            post.submit(lambda _: self._skip(clause, late))
            return
        clause.tts_started = sp.now()
        voice = state.voice(f"{sp.room}/{sp.peer_id}", version, reference)
        for piece in state.backend.stream(clause.text, self.target, voice):
            if self.closed:
                return
            post.submit(self._on_piece, clause, np.asarray(piece, np.float32), sp.now())
        post.submit(self._on_end, clause)

    def _original_job(self, _state, clause: _Clause) -> None:
        sp, post = self.speaker, self.engine.post
        if self.closed:
            return
        late = sp.now() - (clause.unit.src_start + self.cfg.delay_s)
        if late > self.cfg.max_lateness_s:
            post.submit(lambda _: self._skip(clause, late))
            return
        clause.tts_started = sp.now()
        post.submit(self._on_piece, clause, clause.original, sp.now())
        post.submit(self._on_end, clause)

    # ── post worker ───────────────────────────────────────────────────────────

    def _on_piece(self, _state, clause: _Clause, piece: np.ndarray, generated_at: float) -> None:
        if self.closed or piece.size == 0:
            return
        if clause.original is None and self.engine.tts_sample_rate != SAMPLE_RATE:
            clause.resampler = clause.resampler or Resampler(self.engine.tts_sample_rate, SAMPLE_RATE)
            piece = clause.resampler(piece)
        clause.chunk_ready.append(generated_at)
        clause.chunk_seconds.append(piece.size / SAMPLE_RATE)
        clause.audio_samples += piece.size
        if clause.start is not None:
            self._emit(clause, clause.stretcher.push(piece))
        else:
            clause.held.append(piece)
            self._try_commit(clause)

    def _try_commit(self, clause: _Clause) -> None:
        """Re-plan an uncommitted clause; commit when its start is near or all of it exists."""
        if self.closed or clause.start is not None or not clause.chunk_ready:
            return
        sp, unit = self.speaker, clause.unit
        now = sp.now()
        following = sp.units.get(unit.id + 1)
        if following is not None and following.released_at > now:
            following = None  # not known yet
        chunks = list(zip(clause.chunk_ready, clause.chunk_seconds))
        finished = clause.finished or not self.engine.tts_streaming
        start, speedup, deadline = self.scheduler.plan(unit, clause.text, chunks, following, finished,
                                                          sp.quiet_until)
        if not finished and start > now + self.COMMIT_MARGIN_S:
            clause.planned = start  # wait: later pieces sharpen the plan; check again near the start
            delay = max(0.01, start - self.COMMIT_MARGIN_S - now)
            self.loop.call_soon_threadsafe(self.loop.call_later, delay, self._check_commit, clause, start)
            return
        clause.start, clause.speedup, clause.deadline = max(start, now), speedup, deadline
        clause.stretcher = StreamStretcher(clause.speedup)
        if self.mouth is not None:
            self.mouth.reset()
        texts = self._captions.setdefault(clause.utterance, [])
        texts.append(clause.text)
        self._push(clause.start, "json", msg_caption(
            "text", sp.peer_id, clause.utterance, " ".join(texts), "" if clause.original is not None else unit.text,
            self.target, clause.t0_ms))
        held, clause.held = clause.held, []
        for piece in held:
            self._emit(clause, clause.stretcher.push(piece))

    COMMIT_MARGIN_S = 0.2  # commit this long before the planned start (stretch, encode, send lead)

    def _check_commit(self, clause: _Clause, planned: float) -> None:
        """(event loop) The planned start is near: let the post worker commit if nothing changed it."""
        if not self.closed and clause.start is None and clause.planned == planned:
            self.engine.post.submit(lambda _: self._try_commit(clause))

    def _emit(self, clause: _Clause, audio: np.ndarray) -> None:
        if audio.size:
            now = self.speaker.now()
            for frame in clause.rechunker.push(audio):
                self._frame(clause, frame, now)

    def _frame(self, clause: _Clause, frame: np.ndarray, now: float) -> None:
        k = clause.frames
        due = clause.start + clause.shift + k * FRAME_S
        if due < now:  # needed before it existed
            if k:
                clause.underruns += 1
                clause.stall_s += now - due
            clause.shift += now - due
            due = now
        t_ms = add_t_ms(clause.t0_ms, k * FRAME_MS)
        payload = self.encoder.encode(frame)
        self._push(due, "audio", pack_down(self.speaker.peer_id, self.seq, t_ms, payload, translated=True))
        self.seq = (self.seq + 1) & 0xFFFF
        clause.frames += 1
        if self.mouth is not None:
            self._mouth(clause, self.mouth(frame, t_ms))

    def _mouth(self, clause: _Clause, frames: list) -> None:
        for t_ms, art in frames:
            offset = diff_t_ms(t_ms, clause.t0_ms) / 1000.0
            due = clause.start + clause.shift + offset - self.cfg.mouth_lead_s
            packet = encode_mouth(self.mouth_seq, t_ms, art)
            self.mouth_seq = (self.mouth_seq + 1) & 0xFFFF
            self._push(due, "mouth", pack_mouth_down(self.speaker.peer_id, packet))

    def _on_end(self, _state, clause: _Clause) -> None:
        if self.closed:
            return
        clause.finished = True
        if clause.start is None:
            if not clause.chunk_ready:  # the TTS said nothing: caption only
                self._skip(clause, 0.0)
                return
            self._try_commit(clause)  # complete now: commits with its exact length
        self._emit(clause, clause.stretcher.flush())
        last = clause.rechunker.flush()
        if last is not None:
            self._frame(clause, last, self.speaker.now())
        if self.mouth is not None:
            self._mouth(clause, self.mouth.flush())
        end = clause.start + clause.shift + clause.frames * FRAME_S
        audio_s = clause.audio_samples / SAMPLE_RATE
        done = TranslatedUnit(clause.unit, clause.text, np.zeros(clause.audio_samples, np.float32), SAMPLE_RATE,
                              clause.chunk_ready[0], tts_started_at=clause.tts_started,
                              chunk_ready=clause.chunk_ready, chunk_seconds=clause.chunk_seconds)
        self.scheduler.finish(done, end)
        if self.speaker.unit_ends.get(clause.unit.id):
            self._end_utterance(clause, end)
        lateness = clause.start - (clause.unit.src_start + self.cfg.delay_s)
        self.stats["clauses"] += 1
        self.stats["frames"] += clause.frames
        self.stats["underruns"] += clause.underruns
        self.stats["late_starts"] += int(lateness > 0.05)
        self._record(clause, end, lateness, audio_s)

    def _skip(self, clause: _Clause, late: float) -> None:
        """A clause that will not be spoken: its text still reaches the captions."""
        now = self.speaker.now()
        texts = self._captions.setdefault(clause.utterance, [])
        texts.append(clause.text)
        self._push(now, "json", msg_caption("text", self.speaker.peer_id, clause.utterance, " ".join(texts),
                                            clause.unit.text if clause.original is None else "", self.target,
                                            clause.t0_ms))
        if self.speaker.unit_ends.get(clause.unit.id):
            self._end_utterance(clause, now)
        self.stats["skipped"] += 1
        log.warning("%s: clause %d skipped, %.1f s late", self.key, clause.unit.id, late)

    def _end_utterance(self, clause: _Clause, due: float) -> None:
        texts = self._captions.pop(clause.utterance, [clause.text])
        self._push(due, "json", msg_caption("utterance_end", self.speaker.peer_id, clause.utterance,
                                            " ".join(texts), clause.unit.text if clause.original is None else "",
                                            self.target, clause.t0_ms))
        for old in [u for u in self._captions if u < clause.utterance]:  # never-ended ones
            del self._captions[old]

    def _record(self, clause: _Clause, end: float, lateness: float, audio_s: float) -> None:
        u = clause.unit
        rec = {
            "stream": self.key, "unit": u.id, "utterance": clause.utterance, "reason": u.reason,
            "source": u.text, "translation": clause.text,
            "src_start": round(u.src_start, 3), "src_end": round(u.src_end, 3), "released_at": round(u.released_at, 3),
            "tts_started_at": round(clause.tts_started, 3), "first_audio_at": round(clause.chunk_ready[0], 3),
            "last_audio_at": round(clause.chunk_ready[-1], 3), "start": round(clause.start, 3), "end": round(end, 3),
            "start_delay": round(clause.start - u.src_start, 3), "lateness": round(lateness, 3),
            "speedup": round(clause.speedup, 3), "audio_s": round(audio_s, 3), "frames": clause.frames,
            "underruns": clause.underruns, "stall_s": round(clause.stall_s, 3), "t0_ms": clause.t0_ms,
            "as_said": u.spoken if clause.original is not None else "",
        }
        log.info("%s clause %d%s: start delay %.2f s (late %.2f), x%.2f, %d frames, %d underruns", self.key, u.id,
                 f" (as said, {u.spoken})" if clause.original is not None else "", rec["start_delay"], lateness,
                 clause.speedup, clause.frames, clause.underruns)
        if self._log_path is not None:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError as exc:
                log.debug("could not write %s: %s", self._log_path, exc)


__all__ = ["LiveDelayScheduler", "TranslatedStream", "FRAME_SAMPLES"]
