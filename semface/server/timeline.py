"""Time bookkeeping for one speaker's upstream audio.

Three clocks meet here:
  - the sender's capture clock, `t_ms` (u32 ms, wraps), stamped on every 'U' packet;
  - the *stream* timeline, in seconds: sample 0 = the first sample the server received from this
    speaker, gap-free (lost packets are filled with silence). ASR words, units and the scheduler all
    use this timeline, as in semface.speech.live;
  - the server's wall clock (time.monotonic()).

`UpstreamTimeline` maps stream time <-> t_ms (so a translated clause can be stamped with the t_ms
of its source start), and `StreamClock` estimates "now" on the stream timeline from packet
arrivals (so the constant-delay player knows when src_start + D has come).
"""
from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass

from .protocol import MASK32, diff_t_ms

SEQ_MOD = 1 << 16


@dataclass
class Accepted:
    """What to do with one upstream packet."""

    accept: bool  # False: duplicate or stale, drop it
    silence: int = 0  # samples of silence to insert before it (lost packets or a long gap)
    reanchored: bool = False  # the t_ms mapping jumped (sender clock reset, long gap)


class UpstreamTimeline:
    """Turns a speaker's packets into a gap-free sample stream and keeps the stream -> t_ms map.

    Packets are 20 ms apart in t_ms. The app re-anchors its stamps when its mic clock drifts by more
    than 30 ms, so small jumps are expected:
      - |jump| <= `tolerance_ms`: continuous;
      - forward jump up to `max_fill_ms`: lost packets, filled with exactly that much silence;
      - longer forward jump (mic paused, reconnect): `long_gap_fill_ms` of silence (so the ASR sees a
        pause) and a new anchor;
      - backward jump: a new anchor (no audio dropped), unless it is a repeat of the last packet.
    """

    def __init__(self, sample_rate: int = 24_000, tolerance_ms: float = 5.0, max_fill_ms: float = 1000.0,
                 long_gap_fill_ms: float = 1000.0, max_anchors: int = 4096):
        self.sample_rate = sample_rate
        self.tolerance_ms = tolerance_ms
        self.max_fill_ms = max_fill_ms
        self.long_gap_fill_ms = long_gap_fill_ms
        self.max_anchors = max_anchors
        self.samples = 0  # stream samples so far (including inserted silence)
        self._anchor_pos: list[int] = []  # stream sample where each anchor starts
        self._anchor_t: list[int] = []  # t_ms of that sample
        self._expected_t: int | None = None  # t_ms the next packet should carry
        self._last_seq: int | None = None

    @property
    def seconds(self) -> float:
        return self.samples / self.sample_rate

    def accept(self, seq: int, t_ms: int) -> Accepted:
        """Decide how a packet with this seq/t_ms fits; call `advance` with its length if accepted."""
        t_ms &= MASK32
        if self._expected_t is None:
            self._add_anchor(self.samples, t_ms)
            self._last_seq = seq
            return Accepted(True)
        if seq == self._last_seq and diff_t_ms(t_ms, self._expected_t) < 0:
            return Accepted(False)  # the same packet again
        self._last_seq = seq
        jump = diff_t_ms(t_ms, self._expected_t)
        if abs(jump) <= self.tolerance_ms:
            return Accepted(True)
        if 0 < jump <= self.max_fill_ms:
            n = int(round(jump * self.sample_rate / 1000))
            return Accepted(True, silence=n)  # the mapping stays linear across the filled gap
        if jump > self.max_fill_ms:
            n = int(round(self.long_gap_fill_ms * self.sample_rate / 1000))
            self._add_anchor(self.samples + n, t_ms)
            return Accepted(True, silence=n, reanchored=True)
        self._add_anchor(self.samples, t_ms)  # backwards: the sender's clock moved
        return Accepted(True, reanchored=True)

    def advance(self, n_samples: int, t_ms_of_packet: int | None = None) -> None:
        """Account for `n_samples` of audio appended to the stream (silence or a decoded packet)."""
        self.samples += n_samples
        if t_ms_of_packet is not None:
            self._expected_t = (t_ms_of_packet + int(round(n_samples * 1000 / self.sample_rate))) & MASK32

    def t_ms_at(self, stream_s: float) -> int:
        """Sender t_ms of the sample at stream time `stream_s`."""
        if not self._anchor_pos:
            raise ValueError("no packet received yet")
        pos = stream_s * self.sample_rate
        i = max(0, bisect.bisect_right(self._anchor_pos, pos) - 1)
        offset_ms = (pos - self._anchor_pos[i]) * 1000.0 / self.sample_rate
        return int(round(self._anchor_t[i] + offset_ms)) & MASK32

    def _add_anchor(self, pos: int, t_ms: int) -> None:
        if self._anchor_pos and self._anchor_pos[-1] == pos:
            self._anchor_t[-1] = t_ms
        else:
            self._anchor_pos.append(pos)
            self._anchor_t.append(t_ms)
        if len(self._anchor_pos) > self.max_anchors:
            del self._anchor_pos[0], self._anchor_t[0]


class StreamClock:
    """Estimates the current stream time from packet arrivals.

    Every packet ending at stream time `end_s` that arrives at wall time `w` says now >= end_s at w,
    i.e. offset = w - end_s is at least the network delay. The smallest offset over the last
    `window_s` belongs to the packets that came fastest; now = wall - that offset. A sliding minimum
    absorbs jitter and follows slow clock drift between the machines.
    """

    def __init__(self, window_s: float = 10.0):
        self.window_s = window_s
        self._mins: deque[tuple[float, float]] = deque()  # (wall, offset), offsets increasing

    def on_packet(self, stream_end_s: float, wall: float) -> None:
        offset = wall - stream_end_s
        while self._mins and self._mins[-1][1] >= offset:
            self._mins.pop()
        self._mins.append((wall, offset))
        while self._mins and self._mins[0][0] < wall - self.window_s:
            self._mins.popleft()

    def reset(self) -> None:
        """Forget old arrivals (after a long gap whose length was not added to the stream)."""
        self._mins.clear()

    @property
    def started(self) -> bool:
        return bool(self._mins)

    def offset(self) -> float | None:
        return self._mins[0][1] if self._mins else None

    def now(self, wall: float) -> float:
        """Stream time at wall time `wall` (0 before the first packet)."""
        return wall - self._mins[0][1] if self._mins else 0.0

    def wall_at(self, stream_s: float) -> float | None:
        """Wall time at which stream time `stream_s` is (or was) 'now'."""
        return stream_s + self._mins[0][1] if self._mins else None
