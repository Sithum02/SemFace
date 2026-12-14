# coding: utf-8
"""
The call without a window: for measurements, tests and a receiver nobody
watches.

    python -m semface.app.client --headless --room demo --name A \
        --video clip.mp4 --reference-from-video --no-audio --stun \
        --duration 60 --frames-out outputs/app_smoke/run1 --stats-json outputs/app_smoke/run1/A.json

Everything else is the real app (ConferenceApp: signaling, aiortc, the
capture, render and bundling paths); only the Qt call window is swapped for
a loop that prints stats, saves every Nth rendered frame and leaves after
--duration seconds. A call with a window is measured too, quietly, if it has
--stats-json (HeadlessRunner.watch).

What it measures, per peer, over a window that opens --warmup seconds after
the peer's avatar is ready (so the reference transfer and model warm-up stay
out of the rates):

  * sent: codes/s, motion messages/s, packet and message (payload) kbps, and
    the on-wire kbps estimated from the message sizes with the header model
    in semface/code/bundle.py (forward + the SACKs that come back);
  * measured: datagrams and bytes through the DTLS transport, both ways,
    plus 28 B of UDP/IPv4 header per datagram = the real on-wire rate;
  * received: codes/s, messages/s, payload kbps, lost (sequence gaps),
    skipped (received, never drawn: a newer code was due), render fps and ms;
  * latency: capture (sender clock) to drawn (ours), through the ctrl-channel
    clock offset (media.ClockSync); about 0 offset on one machine.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from semface.code.bundle import SACK_WIRE_BYTES, UDP_IPV4_HEADERS, datachannel_wire_bytes

log = logging.getLogger("headless")

TIMELINE_S = 10.0


@dataclass
class Snapshot:
    """Cumulative counters for one peer at one instant."""
    t: float
    tx_codes: int = 0            # codes we produced (per stream, every peer gets them)
    tx_code_bytes: int = 0
    tx_msgs: int = 0             # motion messages sent to this peer
    tx_msg_bytes: int = 0
    rx_msgs: int = 0             # motion messages from this peer
    rx_msg_bytes: int = 0
    rx_codes: int = 0
    lost: int = 0
    dropped: int = 0
    renders: int = 0
    tx_voice_msgs: int = 0       # peer-to-peer voice ('O' messages, voice_p2p.py)
    tx_voice_bytes: int = 0
    rx_voice_msgs: int = 0
    rx_voice_bytes: int = 0
    dtls: Optional[tuple] = None  # peer.TransportCounters


@dataclass
class PeerWindow:
    name: str
    ready_at: Optional[float] = None
    start: Optional[Snapshot] = None
    last: Optional[Snapshot] = None
    latency_ms: list = field(default_factory=list)
    render_ms: list = field(default_factory=list)
    voice_rx: object = None       # their peer-to-peer voice (kept: the peer may leave before the summary)
    voice_latency: object = None


class FrameSaver:
    """Writes PNGs on its own thread so the render loop never waits on disk.
    Drops frames rather than queueing if the disk falls behind."""

    def __init__(self, out_dir: str, every: int):
        import cv2
        self._cv2 = cv2
        self.dir = out_dir
        self.every = max(1, every)
        self.counts: dict[str, int] = {}
        self.saved: list[str] = []
        self._q: "queue.Queue" = queue.Queue(maxsize=32)
        os.makedirs(out_dir, exist_ok=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def offer(self, who: str, frame_bgr: np.ndarray, t_ms: int) -> None:
        n = self.counts.get(who, 0)
        self.counts[who] = n + 1
        if n % self.every or frame_bgr is None:
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in who)
        path = os.path.join(self.dir, f"{safe}_{n:05d}_t{t_ms}.png")
        try:
            self._q.put_nowait((path, frame_bgr.copy()))
        except queue.Full:
            pass

    def _loop(self) -> None:
        while True:
            path, frame = self._q.get()
            if self._cv2.imwrite(path, frame):
                self.saved.append(path)

    def drain(self, timeout: float = 5.0) -> None:
        end = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.05)


class HeadlessRunner:
    def __init__(self, app, args):
        self.app = app
        self.args = args
        self.windows: dict[str, PeerWindow] = {}
        self.saver = FrameSaver(args.frames_out, args.save_every) if args.frames_out else None
        self._started = time.perf_counter()
        self._prev: dict[str, Snapshot] = {}
        # Every TIMELINE_S, what each peer's numbers were and whether your camera, face and mic were there: a low
        # average alone does not say if the laptop was slow or you were out of view (first two-laptop call, 11 Dec).
        self._timeline: list[dict] = []
        self._row_at: dict[str, tuple[float, Snapshot]] = {}
        self._you = {"ticks": 0, "camera_off": 0, "no_face": 0, "muted": 0}
        self._frames_at = (0, 0)                     # app.frames_tracked, frames_with_face at the last timeline row
        try:
            import psutil
            self._me = psutil.Process()
            psutil.cpu_percent()                     # starts both CPU counters
            self._me.cpu_percent()
        except Exception:
            self._me = None
        self._quiet = False
        self._lock = threading.Lock()
        app.frame_hook = self._on_frame
        if self.saver is not None:
            app.capture_hook = self._on_capture

    # hooks (render and capture threads)

    def _on_frame(self, who: str, frame_bgr, code, latency_ms, render_ms) -> None:
        if self.saver is not None and code is not None:
            self.saver.offer(who, frame_bgr, code.t_ms)
        with self._lock:
            w = self.windows.get(who)
            if w is not None and w.start is not None:
                if latency_ms is not None:
                    w.latency_ms.append(int(latency_ms))
                w.render_ms.append(float(render_ms))

    def _on_capture(self, frame_bgr, t_ms: int, payload) -> None:
        self.saver.offer("camera", frame_bgr, t_ms)

    # snapshots

    def _snapshot(self, remote) -> Snapshot:
        app = self.app
        peer = app.peers.get(remote.peer_id)
        s = Snapshot(t=time.perf_counter(),
                     tx_codes=app._tx_video.total_packets, tx_code_bytes=app._tx_video.total_bytes,
                     rx_codes=remote.codec.received, lost=remote.codec.lost,
                     dropped=remote.codec.dropped, renders=remote.renders.total_packets)
        if peer is not None:
            s.tx_msgs = peer.stats_tx.motion.total_packets
            s.tx_msg_bytes = peer.stats_tx.motion.total_bytes
            s.rx_msgs = peer.stats_rx.motion.total_packets
            s.rx_msg_bytes = peer.stats_rx.motion.total_bytes
            tx_a, rx_a = getattr(peer.stats_tx, "audio", None), getattr(peer.stats_rx, "audio", None)
            if tx_a is not None and rx_a is not None:
                s.tx_voice_msgs, s.tx_voice_bytes = tx_a.total_packets, tx_a.total_bytes
                s.rx_voice_msgs, s.rx_voice_bytes = rx_a.total_packets, rx_a.total_bytes
            counters = peer.transport_counters()
            s.dtls = tuple(counters) if counters is not None else None
        return s

    def _self_snapshot(self) -> Snapshot:
        app = self.app
        return Snapshot(t=time.perf_counter(), tx_codes=app._tx_video.total_packets,
                        tx_code_bytes=app._tx_video.total_bytes,
                        renders=app._self_renders.total_packets)

    def _tick(self) -> None:
        """Open windows that are due, print one line per peer."""
        now = time.perf_counter()
        if self.app.remotes:
            self._you["ticks"] += 1
            for k, v in self._state().items():
                self._you[k] += v
        for remote in list(self.app.remotes.values()):
            peer = self.app.peers.get(remote.peer_id)
            with self._lock:
                w = self.windows.setdefault(remote.name, PeerWindow(remote.name))
            if w.ready_at is None and remote.codec.ready and peer is not None \
                    and peer._channels_open:
                w.ready_at = now
            snap = self._snapshot(remote)
            if getattr(remote, "voice_rx", None) is not None:
                w.voice_rx, w.voice_latency = remote.voice_rx, remote.voice_latency_ms
            if w.start is None and w.ready_at is not None and now - w.ready_at >= self.args.warmup:
                with self._lock:
                    w.start = snap
                if not self._quiet:
                    print(f"[{remote.name}] measurement window open")
            if w.start is not None:
                if w.last is not None and snap.rx_codes < w.last.rx_codes:
                    w.start = snap                      # they reconnected, and the counters began again
                w.last = snap
            self._note(remote, snap)
            prev = self._prev.get(remote.name)
            self._prev[remote.name] = snap
            if prev is not None and not self._quiet:
                print(f"[{remote.name}] " + _format(rates(prev, snap), remote))
        if self.app.self_preview and self.app.self_codec is not None:
            with self._lock:
                w = self.windows.setdefault("self", PeerWindow("self"))
                if w.start is None and self.app.self_codec.ready:
                    w.start = self._self_snapshot()
            w.last = self._self_snapshot()

    def _state(self) -> dict:
        app = self.app
        off = bool(getattr(app, "cam_paused", False))
        sender = getattr(app, "sender", None)
        return {"camera_off": off, "muted": bool(getattr(app, "mic_muted", False)),
                "no_face": sender is not None and not off and not getattr(sender, "face_present", True)}

    def _note(self, remote, snap: Snapshot) -> None:
        """One row of the call's timeline, every TIMELINE_S for each peer."""
        at, before = self._row_at.get(remote.name, (0.0, None))
        if before is not None and snap.t - at < TIMELINE_S:
            return
        self._row_at[remote.name] = (snap.t, snap)
        if before is None or snap.rx_codes < before.rx_codes:
            return
        r = rates(before, snap)
        lat = remote.latency_median()
        self._timeline.append({
            "s": round(snap.t - self._started), "peer": remote.name, "tx_codes": r["tx_codes_per_s"],
            "rx_codes": r["rx_codes_per_s"], "drawn": r["render_fps"], "skipped": r["skipped"], "lost": r["lost"],
            "latency_ms": None if lat is None else round(lat), "track_ms": round(getattr(self.app, "_track_ms", 0.0), 1),
            **self._machine(), **{k: v for k, v in self._state().items() if v}})

    def _machine(self) -> dict:
        """What can hold the codes we send below 30 a second while camera, face and mic are all on (first two-laptop
        call, 11 Dec: 19 a second, where this laptop sends 30 from a video for 15 minutes): the frames the camera
        delivered, the share with a face found, slow tracking (p95 over ~10 s), the whole laptop's CPU (other
        programs) against ours, and battery power."""
        out = {}
        fps = getattr(getattr(self.app, "source", None), "delivered_fps", None)
        if isinstance(fps, (int, float)):
            out["camera_fps"] = round(fps, 1)
        times = list(getattr(self.app, "track_times", ()))
        if times:
            out["track_ms_p95"] = round(float(np.percentile(times, 95)), 1)
        seen = (getattr(self.app, "frames_tracked", 0), getattr(self.app, "frames_with_face", 0))
        before, self._frames_at = self._frames_at, seen
        if seen[0] > before[0]:
            out["face_found"] = round((seen[1] - before[1]) / (seen[0] - before[0]), 3)
        try:
            import psutil
            out["cpu_all"] = round(psutil.cpu_percent())   # the whole laptop's, since the last row: other programs too
            if self._me is not None:
                out["cpu_ours"] = round(self._me.cpu_percent() / (psutil.cpu_count() or 1))
            battery = psutil.sensors_battery()
            if battery is not None and not battery.power_plugged:
                out["on_battery"] = True
        except Exception:
            pass
        return out

    # main-thread loop

    def run(self) -> None:
        deadline = self._started + self.args.duration if self.args.duration > 0 else None
        next_tick = time.perf_counter() + self.args.stats_every
        try:
            while self.app.running:
                time.sleep(0.1)
                now = time.perf_counter()
                if now >= next_tick:
                    next_tick = now + self.args.stats_every
                    self._tick()
                if deadline is not None and now >= deadline:
                    print(f"Duration of {self.args.duration:g} s reached; leaving.")
                    break
        except KeyboardInterrupt:
            print("Interrupted; leaving.")
        self._tick()
        self.app.running = False
        if self.saver is not None:
            self.saver.drain()
        summary = self.summary()
        print(json.dumps(summary, indent=2))
        self._write(summary)

    def watch(self):
        """Measure a call that has a window, on a thread of its own. Returns what to call when the call has ended."""
        self._quiet, ended = True, threading.Event()

        def loop():
            while not ended.wait(self.args.stats_every):
                try:
                    self._tick()
                except Exception:                       # someone left in the middle of it
                    log.debug("stats", exc_info=True)

        def finish():
            ended.set()
            if any(w.last is not None for name, w in self.windows.items() if name != "self"):
                self._write(self.summary())

        threading.Thread(target=loop, daemon=True).start()
        return finish

    def _write(self, summary: dict) -> None:
        if self.args.stats_json:
            os.makedirs(os.path.dirname(os.path.abspath(self.args.stats_json)), exist_ok=True)
            with open(self.args.stats_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"Wrote {self.args.stats_json}")

    def summary(self) -> dict:
        a = self.args
        out = {"name": a.name, "room": a.room, "renderer": a.renderer,
               "minutes": round((time.perf_counter() - self._started) / 60, 1),
               "speaks": a.speaks if self.app.relay is not None else None,
               "hears": a.hear if self.app.relay is not None else None,
               "fp16": a.fp16 if a.renderer == "gagavatar" else None,
               "bundle": a.bundle, "bundle_format": self.app.bundler.fmt,
               "bundle_delta": not a.no_bundle_delta,
               "bundle_max_ms": a.bundle_max_ms, "fps_cap": a.fps,
               "video": a.video, "calibrated": self.app.sender is not None
               and self.app.sender.calibration is not None,
               "self_preview": bool(self.app.self_preview),
               "self_preview_fps_cap": a.self_preview_fps,
               "camera": getattr(self.app.source, "name", None) if not a.video else None,
               "camera_fps": round(self.app.source.delivered_fps, 1)
               if hasattr(self.app.source, "delivered_fps") else None,
               "peers": {}}
        if self.saver is not None:
            out["frames_out"] = os.path.abspath(self.saver.dir)
            out["frames_saved"] = len(self.saver.saved)
        with self._lock:
            windows = dict(self.windows)
        for name, w in windows.items():
            if w.start is None or w.last is None or w.last.t <= w.start.t:
                out["peers"][name] = {"window": "never opened (peer not ready long enough)"}
                continue
            entry = rates(w.start, w.last)
            entry["latency_ms"] = _dist(w.latency_ms)
            entry["render_ms"] = _dist(w.render_ms)
            if w.voice_rx is not None:              # their peer-to-peer voice (voice_p2p.py)
                entry["voice"] = {**w.voice_rx.stats(), "latency_ms": _dist(list(w.voice_latency))}
            out["peers"][name] = entry
        n = max(1, self._you["ticks"])
        out["your_time_share"] = {k: round(v / n, 3) for k, v in self._you.items() if k != "ticks"}
        tracked = getattr(self.app, "frames_tracked", 0)
        if tracked:
            out["your_time_share"]["face_found_frames"] = round(getattr(self.app, "frames_with_face", 0) / tracked, 3)
        out["timeline"] = self._timeline
        return out


def rates(a: Snapshot, b: Snapshot) -> dict:
    """Per-second rates between two snapshots of one peer."""
    dt = max(1e-6, b.t - a.t)
    tx_msgs = b.tx_msgs - a.tx_msgs
    tx_bytes = b.tx_msg_bytes - a.tx_msg_bytes
    mean_msg = tx_bytes / tx_msgs if tx_msgs else 0.0
    r = {
        "window_s": round(dt, 2),
        "tx_codes_per_s": round((b.tx_codes - a.tx_codes) / dt, 2),
        "tx_packet_kbps": round((b.tx_code_bytes - a.tx_code_bytes) * 8 / dt / 1000, 2),
        "tx_msgs_per_s": round(tx_msgs / dt, 2),
        "tx_mean_msg_bytes": round(mean_msg, 1),
        "tx_payload_kbps": round(tx_bytes * 8 / dt / 1000, 2),
        # The header model (bundle.py) applied to what we sent: forward bytes,
        # and the SACK the peer returns for each message.
        "tx_wire_est_kbps": round(tx_msgs * datachannel_wire_bytes(round(mean_msg)) * 8 / dt / 1000, 2)
        if tx_msgs else 0.0,
        "tx_sack_est_kbps": round(tx_msgs * SACK_WIRE_BYTES * 8 / dt / 1000, 2),
        "rx_msgs_per_s": round((b.rx_msgs - a.rx_msgs) / dt, 2),
        "rx_payload_kbps": round((b.rx_msg_bytes - a.rx_msg_bytes) * 8 / dt / 1000, 2),
        "rx_codes_per_s": round((b.rx_codes - a.rx_codes) / dt, 2),
        "lost": b.lost - a.lost,
        "skipped": b.dropped - a.dropped,
        "render_fps": round((b.renders - a.renders) / dt, 2),
    }
    v_msgs = b.tx_voice_msgs - a.tx_voice_msgs
    if v_msgs or b.rx_voice_msgs - a.rx_voice_msgs:
        v_bytes = b.tx_voice_bytes - a.tx_voice_bytes
        v_mean = v_bytes / v_msgs if v_msgs else 0.0
        r.update({
            "tx_voice_msgs_per_s": round(v_msgs / dt, 2),
            "tx_voice_payload_kbps": round(v_bytes * 8 / dt / 1000, 2),
            "tx_voice_wire_est_kbps": round(v_msgs * datachannel_wire_bytes(round(v_mean)) * 8 / dt / 1000, 2)
            if v_msgs else 0.0,
            "tx_voice_sack_est_kbps": round(v_msgs * SACK_WIRE_BYTES * 8 / dt / 1000, 2),
            "rx_voice_payload_kbps": round((b.rx_voice_bytes - a.rx_voice_bytes) * 8 / dt / 1000, 2),
        })
    if a.dtls is not None and b.dtls is not None:
        ps, bs, pr, br = (y - x for x, y in zip(a.dtls, b.dtls))
        r.update({
            "dtls_tx_pkts_per_s": round(ps / dt, 2),
            "dtls_tx_kbps": round(bs * 8 / dt / 1000, 2),
            "wire_tx_kbps": round((bs + UDP_IPV4_HEADERS * ps) * 8 / dt / 1000, 2),
            "dtls_rx_pkts_per_s": round(pr / dt, 2),
            "dtls_rx_kbps": round(br * 8 / dt / 1000, 2),
            "wire_rx_kbps": round((br + UDP_IPV4_HEADERS * pr) * 8 / dt / 1000, 2),
            "dtls_tx_bytes_per_msg": round(bs / tx_msgs, 1) if tx_msgs else None,
        })
    return r


def _dist(values: list) -> dict:
    if not values:
        return {"n": 0}
    v = np.asarray(values, np.float64)
    return {"n": int(v.size), "mean": round(float(v.mean()), 1),
            "p50": round(float(np.percentile(v, 50)), 1),
            "p95": round(float(np.percentile(v, 95)), 1),
            "min": round(float(v.min()), 1), "max": round(float(v.max()), 1)}


def _format(r: dict, remote) -> str:
    lat = remote.latency_median()
    parts = [f"tx {r['tx_codes_per_s']:.1f} codes/s in {r['tx_msgs_per_s']:.1f} msg/s "
             f"({r['tx_payload_kbps']:.2f} kbps payload)",
             f"rx {r['rx_codes_per_s']:.1f} codes/s in {r['rx_msgs_per_s']:.1f} msg/s "
             f"({r['rx_payload_kbps']:.2f} kbps)",
             f"render {r['render_fps']:.1f} fps {remote.render_ms:.0f} ms",
             f"latency p50 {lat:.0f} ms" if lat is not None else "latency n/a",
             f"skipped {r['skipped']} lost {r['lost']}"]
    if "wire_tx_kbps" in r:
        parts.append(f"wire tx {r['wire_tx_kbps']:.1f} / rx {r['wire_rx_kbps']:.1f} kbps")
    return " | ".join(parts)


def run_headless(args) -> int:
    """Build the app without any Qt window and run the call until --duration."""
    from .client import ConferenceApp
    try:
        app = ConferenceApp(args)
    except KeyboardInterrupt:
        print("Cancelled while loading.")
        return 130
    except Exception:
        log.exception("could not start the call")
        return 1
    runner = HeadlessRunner(app, args)
    app.run(foreground=runner.run)
    return 0


__all__ = ["HeadlessRunner", "FrameSaver", "Snapshot", "rates", "run_headless"]
