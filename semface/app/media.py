# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""Local capture and playback devices, plus the playout timing built on them.

All of it is non-blocking with respect to callers. The A/V sync pieces live
here rather than in the client because they are defined by the speaker: it is
SpeakerMixer's drain rate that says when a sample becomes audible, and that is
the clock everything else is scheduled against.

cv2 and sounddevice are imported lazily, so the timing classes (AVSync,
MotionJitterBuffer, RateMeter) can be used and unit-tested with numpy only.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Tuple

import numpy as np

from .protocol import diff_t_ms

_MASK = 0xFFFFFFFF


def capture_clock_ms() -> int:
    """The clock every t_ms on the wire is stamped with (motion and audio),
    in wrapped u32 milliseconds.

    perf_counter, not monotonic: on Windows, Python 3.11's monotonic is
    GetTickCount64 and moves in 15.6 ms steps, which is a third of a frame of
    timestamp noise on every code and audio chunk. perf_counter is
    QueryPerformanceCounter there (CLOCK_MONOTONIC on Linux): sub-microsecond,
    and since boot for every process on the machine, so two clients on one
    laptop share it and their latency can be read off directly."""
    return int(time.perf_counter() * 1000) & _MASK


def clock_ms_at(t_perf: float) -> int:
    """capture_clock_ms() for an earlier time.perf_counter() reading (a
    frame's arrival), so a code is stamped when its frame came in, not when
    the capture loop got round to it."""
    return int(t_perf * 1000) & _MASK


def _sd():
    try:
        import sounddevice as sd
    except Exception as exc:                        # pragma: no cover
        raise RuntimeError(f"sounddevice is not available ({exc})") from exc
    return sd


class FramePacer:
    """Which of a source's frames to send: every new one, at most `fps` a
    second.

    Until 8 Dec 2026 the capture loop polled on a fixed 1/fps tick: a 30 fps
    camera read at 25 Hz lost every 6th frame, and a tick landing just before
    a frame arrived lost that frame too. Here a new frame may go up to half a
    period early, so a source at the cap's own rate keeps every frame and a
    faster one is thinned evenly. Sources without a frame_id (None) are read
    once per period."""

    def __init__(self, fps: float) -> None:
        self.period = 1.0 / max(float(fps), 1.0)
        self.next_tick: Optional[float] = None
        self.last_id: Optional[int] = None

    def wait_s(self, frame_id: Optional[int], now: float) -> float:
        """0.0: read the newest frame now and call taken(); otherwise sleep
        this long and ask again."""
        if frame_id is not None and frame_id == self.last_id:
            return 0.002                            # no new frame yet
        if self.next_tick is None:
            self.next_tick = now
        early = 0.5 * self.period if frame_id is not None else 0.0
        if now < self.next_tick - early:
            return min(0.002 if frame_id is not None else self.period, self.next_tick - early - now)
        return 0.0

    def taken(self, frame_id: Optional[int], now: float) -> None:
        self.next_tick = max(now, (now if self.next_tick is None else self.next_tick) + self.period)
        self.last_id = frame_id


class CameraReader:
    """Reads the webcam on its own thread and keeps only the newest frame (BGR).

    Backend (8 Dec 2026, measured on the user's laptop webcam, 640x480): through
    DirectShow the camera delivered 16.7 fps whatever was asked (fps 30, MJPG);
    through Media Foundation (MSMF) it delivered 30.1 fps at the same brightness.
    The sender can only send as many codes as the camera delivers, so DirectShow
    capped the whole call below 25 fps (and lower in dim light). MSMF with its
    hardware transforms off also opens faster (0.9 s, against 1.6 s for
    DirectShow and 2.8 s with the transforms on). "auto" uses MSMF on Windows
    and falls back to DirectShow when MSMF cannot open the camera or gives no
    frame. `delivered_fps` measures the rate actually delivered."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: float = 30.0,
                 backend: str = "auto"):
        import os
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # read at the first MSMF open
        import cv2
        if backend not in ("auto", "msmf", "dshow", "any"):
            raise ValueError(f"unknown camera backend {backend!r}")
        if not _is_windows():
            order = [("any", 0)]
        elif backend == "auto":
            order = [("msmf", cv2.CAP_MSMF), ("dshow", cv2.CAP_DSHOW)]
        else:
            order = [(backend, {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": 0}[backend])]
        self._cap, self.backend, first = None, None, None
        for name, api in order:
            cap = cv2.VideoCapture(index, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                if fps:
                    cap.set(cv2.CAP_PROP_FPS, fps)
                ok, frame = cap.read()
                if ok:
                    self._cap, self.backend, first = cap, name, frame
                    break
            cap.release()
        if self._cap is None:
            raise RuntimeError(f"cannot open camera {index} (tried {', '.join(n for n, _ in order)})")
        self.name = f"camera {index} ({self.backend})"
        self.frame_id = 1                           # bumps on every new frame
        self._frame: Optional[np.ndarray] = first
        self._frame_t = time.perf_counter()         # its arrival (perf_counter)
        self._times: deque = deque(maxlen=60)       # arrival times, for delivered_fps
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def delivered_fps(self) -> float:
        """Frames per second the camera delivered over its last 60 frames."""
        with self._lock:
            t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                t = time.perf_counter()
                with self._lock:
                    self._frame = frame
                    self._frame_t = t
                    self.frame_id += 1
                    self._times.append(t)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def read_stamped(self) -> tuple[Optional[np.ndarray], float, int]:
        """The newest frame, its arrival time (time.perf_counter()) and its frame_id."""
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._frame_t, self.frame_id

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


class VideoFileReader:
    """Plays a video file in a loop at its own frame rate, as if it were a
    webcam: `read()` returns the newest frame (BGR). For testing two clients on
    one machine, or a repeatable demo without a camera."""

    def __init__(self, path: str, max_side: int = 640):
        import cv2
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.fps = fps if 1.0 <= fps <= 120.0 else 25.0
        self.name = path
        self.frame_id = 0                           # bumps on every new frame
        self._max_side = max_side
        self._frame: Optional[np.ndarray] = None
        self._frame_t = 0.0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        period = 1.0 / self.fps
        next_tick = time.perf_counter()
        while self._running:
            ok, frame = self._cap.read()
            if not ok:                              # end of file: loop
                self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(0.1)
                    continue
            frame = self._shrink(frame)
            t = time.perf_counter()
            with self._lock:
                self._frame = frame
                self._frame_t = t
                self.frame_id += 1
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()     # fell behind: don't try to catch up

    def _shrink(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if max(h, w) <= self._max_side:
            return frame
        s = self._max_side / max(h, w)
        return self._cv2.resize(frame, (int(w * s), int(h * s)),
                                interpolation=self._cv2.INTER_AREA)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def read_stamped(self) -> tuple[Optional[np.ndarray], float, int]:
        """The newest frame, when it was published (time.perf_counter()) and its frame_id."""
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._frame_t, self.frame_id

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


def grab_video_frames(path: str, count: int = 5, max_side: int = 640) -> list[np.ndarray]:
    """`count` frames (RGB) spread evenly through a video file, for using a
    clip as its own reference set (--reference-from-video)."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    picks = [int(n * (i + 0.5) / count) for i in range(count)] if n > count else list(range(count))
    frames = []
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            if max(h, w) > max_side:
                s = max_side / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames could be read from {path}")
    return frames


# Sound-card buffering. PortAudio's default is the device's "high" latency: 180 ms each way through MME on the
# test laptops, which put ~0.36 s into every call (14 Dec 2026 call: voice and face 0.41 s behind). "low" is
# 90 ms there and still glitch-free in the calls; SEMFACE_AUDIO_LATENCY=high brings the old behaviour back.
AUDIO_LATENCY = os.environ.get("SEMFACE_AUDIO_LATENCY", "low")


class MicReader:
    """Delivers fixed-size mono float32 chunks to a callback on the audio thread."""

    def __init__(self, on_chunk: Callable[[np.ndarray], None],
                 chunk_samples: int, device: Optional[int] = None,
                 sample_rate: Optional[int] = None):
        sd = _sd()
        info = sd.query_devices(device, "input")
        self.sample_rate = int(sample_rate or info["default_samplerate"])
        self.name = info["name"]
        self._on_chunk = on_chunk
        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=chunk_samples, device=device, callback=self._cb, latency=AUDIO_LATENCY)

    @property
    def input_latency_ms(self) -> float:
        """How long the device held a chunk before our callback got it.
        Not taken off the voice's capture stamp: camera frames are stamped
        when read too, and their own delay is similar, so the two cancel;
        correcting only the voice would put it ahead of the lips."""
        try:
            return float(self._stream.latency) * 1000
        except Exception:
            return 0.0

    def _cb(self, indata, frames, time_info, status):
        self._on_chunk(indata[:, 0].copy())

    def start(self):
        self._stream.start()

    def close(self):
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class _RealTime:
    """Calls `tick()` every `period_s`, on the wall clock (a sound card's job, without one)."""

    def __init__(self, tick: Callable[[], None], period_s: float):
        self._tick, self._period, self._on = tick, period_s, False

    def start(self):
        self._on = True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._on = False

    def _run(self):
        due = time.perf_counter()
        while self._on:
            due += self._period
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -1.0:                       # the machine slept: start again from now
                due = time.perf_counter()
            self._tick()


class WavMic:
    """A MicReader that plays a WAV file instead of a microphone, in real time, then silence (tests, demos)."""

    def __init__(self, on_chunk: Callable[[np.ndarray], None], chunk_ms: int, path: str, start_after_s: float = 0.0):
        import soundfile as sf
        pcm, self.sample_rate = sf.read(path, dtype="float32", always_2d=True)
        self._pcm = np.concatenate([np.zeros(int(start_after_s * self.sample_rate), np.float32), pcm.mean(1)])
        self.name = f"file {path}"
        self._n, self._at, self._on_chunk = int(self.sample_rate * chunk_ms / 1000), 0, on_chunk
        self._clock = _RealTime(self._tick, chunk_ms / 1000)

    def _tick(self):
        chunk = self._pcm[self._at:self._at + self._n]
        self._at += self._n
        self._on_chunk(np.pad(chunk, (0, self._n - chunk.size)))

    def start(self):
        self._clock.start()

    def close(self):
        self._clock.stop()


SHED_BLOCK_S = 0.010


def shed_backlog(buf: np.ndarray, keep: int, block: int) -> np.ndarray:
    """A live voice's queue cut back to about `keep` samples once it holds more
    than twice that, by dropping its quietest `block`-long pieces: pauses go
    first, so speech mostly survives (what NetEQ's "accelerate" does, cruder).

    Why (two-laptop call, 14 Dec 2026): voice over a WebSocket on Wi-Fi comes in
    bursts; each burst left up to the 1.5 s cap queued, the queue never drained,
    and the face, which waits for the voice (AVSync), ran 0.5-1.7 s late."""
    if keep <= 0 or block <= 0 or buf.size <= 2 * keep:
        return buf
    n = buf.size // block
    if n < 2:
        return buf[-keep:]
    head, tail = buf[: n * block].reshape(n, block), buf[n * block:]
    drop = min(n - 1, -(-(buf.size - keep) // block))
    energy = np.square(head, dtype=np.float64).mean(axis=1)
    energy[-1] = np.inf                             # never the newest whole piece
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[np.argsort(energy, kind="stable")[:drop]] = False
    return np.concatenate([head[keep_mask].ravel(), tail])


class SpeakerMixer:
    """Sums every peer's decoded audio into one output stream.

    Each peer gets its own ring buffer so a slow or bursty peer stalls only
    itself; the callback mixes whatever is available and pads with silence.
    """

    def __init__(self, sample_rate: int = 24000, blocksize: int = 480,
                 device: Optional[int] = None, buffer_seconds: float = 1.5):
        self.sample_rate = sample_rate
        self._cap = int(sample_rate * buffer_seconds)
        # Called on the audio thread with every block as played (the echo
        # canceller's far-end reference). Keep it quick; it must not block.
        self.on_played: Optional[Callable[[np.ndarray], None]] = None
        self._buffers: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self.underruns = 0
        self.shed_samples = 0                       # live-voice backlog dropped (push keep_up_s)
        self._stream = self._open(sample_rate, blocksize, device)

    def _open(self, sample_rate: int, blocksize: int, device: Optional[int]):
        return _sd().OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32",
            blocksize=blocksize, device=device, callback=self._cb, latency=AUDIO_LATENCY)

    def _cb(self, outdata, frames, time_info, status):
        outdata[:, 0] = self._mix(frames)

    def _mix(self, frames: int) -> np.ndarray:
        """The next `frames` samples to play."""
        mix = np.zeros(frames, dtype=np.float32)
        starved = False
        with self._lock:
            for pid, buf in list(self._buffers.items()):
                if buf.size == 0:
                    continue
                n = min(frames, buf.size)
                mix[:n] += buf[:n]
                self._buffers[pid] = buf[n:]
                if n < frames:
                    starved = True
        if starved:
            self.underruns += 1
        np.clip(mix, -1.0, 1.0, out=mix)
        hook = self.on_played
        if hook is not None:
            try:
                hook(mix)
            except Exception:                       # never take the audio thread down
                pass
        return mix

    def push(self, peer_id: str, pcm: np.ndarray, cap_s: Optional[float] = None,
             keep_up_s: Optional[float] = None):
        """Queue audio for one source. `cap_s` overrides the buffer limit for
        sources that arrive in bursts longer than it, like synthesised speech.
        `keep_up_s`: a live voice; once a network burst leaves more than twice
        this queued, the queue is cut back to it (shed_backlog), so the voice,
        and the face that waits for it, stay close to live."""
        cap = self._cap if cap_s is None else int(self.sample_rate * cap_s)
        with self._lock:
            buf = self._buffers.get(peer_id)
            buf = pcm.astype(np.float32) if buf is None else np.concatenate([buf, pcm])
            if buf.size > cap:                     # late audio is useless audio
                buf = buf[-cap:]
            if keep_up_s is not None:
                before = buf.size
                buf = shed_backlog(buf, int(self.sample_rate * keep_up_s), int(self.sample_rate * SHED_BLOCK_S))
                self.shed_samples += before - buf.size
            self._buffers[peer_id] = buf

    def drop(self, peer_id: str):
        with self._lock:
            self._buffers.pop(peer_id, None)

    def backlog_ms(self, peer_id: str) -> float:
        with self._lock:
            buf = self._buffers.get(peer_id)
        return 0.0 if buf is None else buf.size / self.sample_rate * 1000

    @property
    def output_latency_ms(self) -> float:
        """What the device holds behind our own buffer. MME and shared-mode
        WASAPI report tens of milliseconds here, which is the difference
        between lip sync landing and being visibly early."""
        try:
            return float(self._stream.latency) * 1000
        except Exception:
            return 0.0

    def start(self):
        self._stream.start()

    def close(self):
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class WavSpeaker(SpeakerMixer):
    """A SpeakerMixer that writes what it would play to a WAV file, in real time, and needs no sound card."""

    def __init__(self, path: str, sample_rate: int = 24000, blocksize: int = 480, **kw):
        import soundfile as sf
        self._file = sf.SoundFile(path, "w", sample_rate, 1, subtype="PCM_16")
        self._block = blocksize
        super().__init__(sample_rate, blocksize, **kw)

    def _open(self, sample_rate: int, blocksize: int, device: Optional[int]):
        return _RealTime(lambda: self._file.write(self._mix(self._block)), blocksize / sample_rate)

    @property
    def output_latency_ms(self) -> float:
        return 0.0

    def close(self):
        self._stream.stop()
        time.sleep(0.1)
        self._file.close()


class LatestSlot:
    """A one-deep mailbox: writers overwrite, readers take. Never blocks a writer."""

    def __init__(self):
        self._item = None
        self._lock = threading.Lock()

    def put(self, item):
        with self._lock:
            self._item = item

    def take(self):
        with self._lock:
            item, self._item = self._item, None
            return item

    def peek(self):
        with self._lock:
            return self._item


class RateMeter:
    """Sliding-window byte/packet rate, so the HUD shows now rather than
    an average dragged down by model loading at startup."""

    def __init__(self, window: float = 3.0):
        self.window = window
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()
        self.total_bytes = 0
        self.total_packets = 0

    def add(self, nbytes: int):
        now = time.monotonic()
        with self._lock:
            self._events.append((now, nbytes))
            self.total_bytes += nbytes
            self.total_packets += 1
            self._trim(now)

    def _trim(self, now: float):
        cutoff = now - self.window
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def kbps(self) -> float:
        with self._lock:
            self._trim(time.monotonic())
            return sum(n for _, n in self._events) * 8 / self.window / 1000

    def pps(self) -> float:
        with self._lock:
            self._trim(time.monotonic())
            return len(self._events) / self.window

    def mean_bytes(self) -> float:
        """Average size of the packets in the window (0 when idle)."""
        with self._lock:
            self._trim(time.monotonic())
            n = len(self._events)
            return sum(b for _, b in self._events) / n if n else 0.0


class AVSync:
    """Tracks where in a remote's capture timeline their audio is playing.

    Motion and audio packets from a given peer are both stamped with that
    peer's `time.monotonic()` clock, so the two are directly comparable even
    though we never negotiate clocks with them. The speaker drains each
    peer's ring buffer at a fixed sample rate, so whatever is queued for that
    peer is a countdown to when the chunk we are about to add actually
    becomes audible; anchoring the chunk's capture timestamp to that moment
    turns the pair into a live estimate of which capture instant is coming
    out of the speaker right now.

    Re-anchoring on every chunk is what keeps this honest: it costs nothing
    and it absorbs codec padding, mixer underruns and clock drift between
    the two machines, none of which can then accumulate.
    """

    def __init__(self):
        # One tuple, so the render and UI threads can never read a new
        # timestamp against a stale anchor.
        self._anchor: Optional[Tuple[int, float]] = None
        self._face: Optional[Tuple[float, float]] = None     # (t_ms, perf_counter) under a translated voice

    def note_audio_push(self, t_ms: int, delay_ms: float) -> None:
        """Audio captured at `t_ms` becomes audible `delay_ms` from now."""
        self._anchor = (t_ms, time.perf_counter() + delay_ms / 1000.0)

    def playhead_t_ms(self) -> Optional[float]:
        """Sender-clock instant the speaker is presenting right now, or None
        before any audio has been played for this peer."""
        anchor = self._anchor
        if anchor is None:
            return None
        t_ms, audible_at = anchor
        return t_ms + (time.perf_counter() - audible_at) * 1000.0

    # A translated voice starts each clause when its translation is ready, so its playhead jumps at every clause: by
    # 1.2 s on average in the relay runs of 11 Dec, back (the face would freeze) as often as forward (it would skip).
    # The lips do not need the face to follow: they come from the translated audio (the 'M' track, at the audio
    # playhead). So the head, eyes and brows follow smoothly: never slower than 0.6x, never faster than 1.3x.
    FACE_SLOWEST, FACE_FASTEST, FACE_CATCH_UP_MS, FACE_SNAP_MS = 0.6, 1.3, 4000.0, 15000.0

    def face_playhead_t_ms(self, shown_t_ms: Optional[float] = None, now: Optional[float] = None) -> Optional[float]:
        """The capture instant the face should show under a translated voice: the audio playhead, followed smoothly.
        `shown_t_ms`: the code on screen now, where to start from. One caller (the render loop)."""
        target = self.playhead_t_ms()
        if target is None:
            return None
        now = time.perf_counter() if now is None else now
        face = self._face
        if face is None:
            face = (target if shown_t_ms is None else float(shown_t_ms), now)
        t, at = face
        behind = float(diff_t_ms(int(target) & 0xFFFFFFFF, int(t) & 0xFFFFFFFF))
        if abs(behind) > self.FACE_SNAP_MS:
            t = target
        else:
            rate = 1.0 + behind / self.FACE_CATCH_UP_MS
            t += min(self.FACE_FASTEST, max(self.FACE_SLOWEST, rate)) * (now - at) * 1000.0
        self._face = (t, now)
        return t

    def face_follows_audio(self) -> None:
        """Back to an original voice: the face is in step with it again."""
        self._face = None


class MotionJitterBuffer:
    """Motion codes waiting for their moment on the peer's audio playhead.

    Holds anything with a `t_ms` attribute (here: SemanticCode). Video has to
    queue here rather than sit in a one-deep mailbox: motion arrives well
    ahead of the audio it belongs with (the sender's voice is still being
    gathered into a chunk and encoded, or translated, while the pose that
    made it is already on the wire), so keeping only the newest packet would
    never render at all. Queueing lets the buffer fill to whatever head start
    the audio path has and then drain at capture cadence.

    Late packets are still dropped, just at the far end: when the playhead
    passes several at once only the newest of them is returned. This is what
    keeps a slow renderer (GAGAvatar at ~10 fps against 25 codes/s) from
    building a backlog: it always draws the newest due code, and the counters
    below say how many it skipped.
    """

    def __init__(self, maxlen: int = 90):
        self._q: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._released_t_ms: Optional[int] = None
        self.superseded = 0     # due at the same time as a newer one: never drawn
        self.late = 0           # arrived after a newer code had been drawn
        self.overflow = 0       # pushed out by maxlen while waiting

    @property
    def dropped(self) -> int:
        """Codes that were received but will never be drawn."""
        return self.superseded + self.late + self.overflow

    def put(self, item: Any) -> None:
        with self._lock:
            if (self._released_t_ms is not None
                    and diff_t_ms(item.t_ms, self._released_t_ms) <= 0):
                self.late += 1
                return          # unordered channel reordered it past its slot
            if len(self._q) == self._q.maxlen:
                self.overflow += 1
            self._q.append(item)            # maxlen drops the oldest if we stall

    def take_due(self, playhead_t_ms: Optional[float], slack_ms: float) -> Any:
        """The newest item the playhead has reached, or None while the whole
        queue is still in the peer's future. Without a playhead (a peer with
        no audio yet) the newest item is always due."""
        with self._lock:
            due = None
            taken = 0
            if playhead_t_ms is None:
                if self._q:
                    due = self._q[-1]
                taken = len(self._q)
                self._q.clear()
            else:
                mark = int(playhead_t_ms) & _MASK
                while self._q and diff_t_ms(self._q[0].t_ms, mark) <= slack_ms:
                    item = self._q.popleft()
                    taken += 1
                    if due is None or diff_t_ms(item.t_ms, due.t_ms) > 0:
                        due = item
            if due is not None:
                self._released_t_ms = due.t_ms
                self.superseded += taken - 1
            return due

    def peek_next(self) -> Any:
        """The item that will be due next (still waiting), or None. For
        drawing in between: the code shown now blends toward it."""
        with self._lock:
            return self._q[0] if self._q else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._q)


class VideoPlayout:
    """A playhead for a peer's motion when there is no audio to follow.

    Without one the receiver draws the newest code the moment it arrives.
    With bundles that is wrong: N codes arrive together, so only the last of
    each bundle would ever be drawn and the face would move in N-frame jumps.
    This plays them out at the cadence they were captured instead:

      * it learns the offset between the sender's capture clock and ours from
        the least-delayed arrivals (a sliding minimum, so a late message
        cannot drag the schedule later), and
      * holds every code back by the capture-time span of a bundle, so the
        first code of a bundle is due as the bundle arrives and its last one
        (N-1) frame periods later.

    Every code then reaches the screen (N-1) frame periods later than without
    bundling, which is the latency bundling costs. With single packets the
    span is 0 and each code is due on arrival, the old behaviour.
    """

    def __init__(self, window_s: float = 3.0, extra_ms: float = 0.0):
        self.window_ms = window_s * 1000.0
        self.extra_ms = extra_ms
        self._base: Optional[int] = None                  # first raw offset, wrapped
        self._offsets: deque = deque()                    # (arrival ms, offset - base)
        self._spans: deque = deque()                      # (arrival ms, bundle span)
        self._span = 0.0
        self._periods: deque = deque()                    # (arrival ms, ms per code)
        self._period: Optional[float] = None
        self._last_t: Optional[int] = None
        self._lock = threading.Lock()

    @staticmethod
    def _now() -> float:
        return time.perf_counter() * 1000.0

    def note(self, t_first: int, t_last: int, now_ms: Optional[float] = None,
             count: int = 1) -> None:
        """A message carrying `count` codes stamped t_first..t_last has just
        arrived."""
        now = self._now() if now_ms is None else now_ms
        raw = (int(now) - int(t_last)) & _MASK
        span = max(0, diff_t_ms(t_last, t_first))
        with self._lock:
            if self._base is None:
                self._base = raw
            rel = diff_t_ms(raw, self._base)
            _push_window_min(self._offsets, now, rel, self.window_ms)
            # The median, not the max: one capture hiccup makes a 3-code bundle
            # span 120 ms instead of 80, and the max would hold every code back
            # by that for the next few seconds (measured: +30 ms p50 latency).
            self._spans.append((now, span))
            while self._spans[0][0] < now - self.window_ms:
                self._spans.popleft()
            self._span = float(np.median([s for _, s in self._spans]))
            # The sender's frame period: capture time advanced per code since
            # the previous message (the median shrugs off a lost message).
            if self._last_t is not None:
                step = diff_t_ms(t_last, self._last_t)
                if 0 < step < 1000:
                    self._periods.append((now, step / max(1, count)))
                    while self._periods[0][0] < now - self.window_ms:
                        self._periods.popleft()
                    self._period = float(np.median([p for _, p in self._periods]))
            self._last_t = t_last

    def playhead_t_ms(self, now_ms: Optional[float] = None) -> Optional[float]:
        """The sender-clock instant whose code is due now, or None before any
        motion has arrived."""
        now = self._now() if now_ms is None else now_ms
        with self._lock:
            if self._base is None:
                return None
            offset = self._base + self._offsets[0][1]
            span = self._span
        return (now - offset - span - self.extra_ms) % 0x100000000

    @property
    def delay_ms(self) -> float:
        """How long codes are held back for bundles (the median recent span)."""
        with self._lock:
            return self._span

    @property
    def frame_ms(self) -> Optional[float]:
        """The sender's capture period per code (None until two messages)."""
        with self._lock:
            return self._period


def render_aim(audio_playhead: Optional[float], video_playhead: Optional[float],
               render_ms: float, frame_ms: Optional[float] = None,
               audio_slack_ms: float = 10.0) -> tuple[Optional[float], float]:
    """The sender-clock instant to draw now, and how early a code may be taken.

    With audio, aim where its playhead will be once this render finishes, so
    the face lands in sync with the sound.

    Without audio, aim at the playout playhead, with no slack. The codes of a
    bundle are due one frame period apart, and looking a whole render time
    ahead (33 ms student, 100 ms teacher) plus a slack made the bundle's
    second code due the moment it landed, superseding the first. Measured
    with 3-code bundles at 25 fps: 1 of 3 codes never drawn with the student
    (16.7 fps on screen instead of 25), 2 of 3 with the teacher.

    Only the part of a render that exceeds a frame period is looked ahead: a
    GPU that cannot draw every code has to skip some anyway, and aiming ahead
    then shows a newer one (less latency) and keeps the GPU busy.
    """
    if audio_playhead is not None:
        return audio_playhead + render_ms, audio_slack_ms
    if video_playhead is None:
        return None, 0.0
    lead = max(0.0, render_ms - frame_ms) if frame_ms else 0.0
    return video_playhead + lead, 0.0


def _push_window_min(q: deque, now: float, value: float, window: float) -> None:
    """Monotonic deque: q[0] is the minimum of the values seen in `window`."""
    while q and q[-1][1] >= value:
        q.pop()
    q.append((now, value))
    while q[0][0] < now - window:
        q.popleft()


class ClockSync:
    """How far a peer's capture clock is from ours, from ping/pong round trips
    on the ctrl channel (NTP's rule: trust the sample with the shortest round
    trip, since its one-way delays are the least asymmetric).

    It turns a received code's t_ms into our time, so the receiver can show
    motion-to-photon latency (capture there to drawn here) across two
    machines. On one machine the offset comes out at about 0, since both
    clients read the same capture_clock_ms."""

    def __init__(self, keep: int = 16):
        self._samples: deque = deque(maxlen=keep)         # (rtt ms, offset ms)
        self._lock = threading.Lock()

    @staticmethod
    def ping(now_ms: Optional[int] = None) -> dict:
        return {"type": "ping", "t": capture_clock_ms() if now_ms is None else now_ms}

    @staticmethod
    def pong(ping: dict, now_ms: Optional[int] = None) -> dict:
        return {"type": "pong", "t": int(ping.get("t", 0)),
                "peer_t": capture_clock_ms() if now_ms is None else now_ms}

    def on_pong(self, msg: dict, now_ms: Optional[int] = None) -> None:
        now = capture_clock_ms() if now_ms is None else now_ms
        try:
            sent, peer_t = int(msg["t"]), int(msg["peer_t"])
        except (KeyError, TypeError, ValueError):
            return
        rtt = diff_t_ms(now, sent)
        if not 0 <= rtt < 10_000:
            return
        offset = diff_t_ms(peer_t, (sent + rtt // 2) & _MASK)
        with self._lock:
            self._samples.append((rtt, offset))

    def _best(self) -> Optional[tuple[int, int]]:
        with self._lock:
            return min(self._samples) if self._samples else None

    @property
    def offset_ms(self) -> Optional[int]:
        """Peer clock minus ours (wrapped), or None before the first pong."""
        best = self._best()
        return None if best is None else best[1]

    @property
    def rtt_ms(self) -> Optional[int]:
        best = self._best()
        return None if best is None else best[0]

    def age_ms(self, peer_t_ms: int, now_ms: Optional[int] = None) -> Optional[int]:
        """How long ago, on our clock, the peer stamped `peer_t_ms`."""
        offset = self.offset_ms
        if offset is None:
            return None
        now = capture_clock_ms() if now_ms is None else now_ms
        return diff_t_ms((now + offset) & _MASK, peer_t_ms)


def _is_windows() -> bool:
    import sys
    return sys.platform.startswith("win")


def probe_input_rate(device: Optional[int] = None) -> int:
    """The device's native capture rate, without opening a stream."""
    return int(_sd().query_devices(device, "input")["default_samplerate"])


def list_devices() -> str:
    try:
        return str(_sd().query_devices())
    except RuntimeError as exc:
        return str(exc)
