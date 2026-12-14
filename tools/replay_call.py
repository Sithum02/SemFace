"""Re-render a recorded SemFace call (semface/app/recording.py) as a video.

    python tools/replay_call.py REC.semrec --info                  # what is in it, and its size vs 720p video
    python tools/replay_call.py REC.semrec                         # stub renderer -> REC.mp4 + REC.wav
    python tools/replay_call.py REC.semrec --renderer gagavatar \
        --refiner-ckpt weights/refiner/student_base.pt --out demo.mp4 --fps 25 --size 1280x720

A recording holds what crossed the wire (reference sets, motion messages,
voices), so the faces are drawn again here, by any renderer, the way a
receiver draws them: each participant gets a ReceiverCodec (as in
client.py) that builds their avatar from their latest reference set
(client._build_avatar), takes their motion messages in recording-clock
order and renders the code due at each output frame (client._render_loop).
When the voices carry their wire stamps, a face is timed by its voice, as
the call's AVSync does (lip sync); otherwise at the cadence it was captured
(media.VideoPlayout); both run on the recording clock instead of the wall
clock.

The grid shows everyone present at that moment, with their name; someone
whose reference has not arrived yet is a placeholder, someone who left
disappears. The video is written with OpenCV (mp4v); every voice is mixed
into <out>.wav; with an ffmpeg on PATH (or $FFMPEG, or the imageio_ffmpeg
package) both are muxed into <out>.mp4 as H.264 + AAC.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.app.codec import (RENDERERS, ReceiverCodec, decode_reference_jpeg,  # noqa: E402
                               make_renderer, map_item_of, split_reference_items)
from semface.app.media import VideoPlayout, render_aim  # noqa: E402
from semface.app.recording import SELF, CallRecording, audio_playhead  # noqa: E402

log = logging.getLogger("replay")

ZOOM_720P_MBPS = 1.2        # Zoom's published bandwidth for 720p HD video, per stream
AV_SYNC_SLACK_MS = 10.0     # as client.py
# Motion is handed to the codec this far ahead of the frame being drawn: a
# code can reach the recorder after the voice it belongs with (your own
# codes wait for tracking and bundling; the mic chunk does not).
LOOKAHEAD_MS = 1000.0

BG = (22, 22, 26)
TILE_BG = (44, 44, 52)
GAP = 6


# ── --info ───────────────────────────────────────────────────────────────────

def fmt_bytes(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.2f} MB"
    if n >= 1e3:
        return f"{n / 1e3:.1f} KB"
    return f"{n:.0f} B"


def fmt_time(s: float) -> str:
    s = max(0.0, s)
    h, rem = divmod(int(round(s)), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def audio_label(fmt: dict) -> str:
    if fmt.get("codec") == "opus":
        return f"Opus {fmt.get('kbps', 24):g} kbps, {fmt.get('sample_rate', 24000) / 1000:g} kHz mono per voice"
    if fmt.get("codec") == "pcm16":
        return f"16-bit PCM, {fmt.get('sample_rate', 16000) / 1000:g} kHz mono per voice (Opus was unavailable)"
    return "none"


def print_info(rec: CallRecording) -> None:
    s = rec.streams_summary()
    h = rec.header
    dur = rec.duration_s
    who_label = {p.who: (f"{p.name} (recorder)" if p.who == SELF else p.name)
                 for p in rec.participants.values()}
    print(f"SemFace call recording: {rec.path}")
    created = str(h.get("created", ""))[:16].replace("T", " ")
    print(f"  room '{h.get('room', '?')}', recorded by {h.get('me', '?')}" + (f" on {created}" if created else ""))
    if rec.complete:
        state = "complete"
    elif rec.truncated:
        state = f"cut short (the app stopped while writing; {fmt_bytes(rec.junk_bytes)} at the end unreadable)"
    else:
        state = "not closed (the app stopped); everything written is readable"
    print(f"  length {fmt_time(dur)} ({dur:.1f} s), {state}")
    print(f"  voices: {audio_label(rec.audio_format)}")
    if any(rec.drops.values()):
        print("  dropped while recording (disk too slow): "
              + ", ".join(f"{v} {k}" for k, v in rec.drops.items() if v))

    print("\nParticipants")
    width = max([len(v) for v in who_label.values()] + [12])
    for p in rec.participants.values():
        until = fmt_time(p.left_ms / 1000) if p.left_ms is not None else "end"
        also = [n for _, n in p.names[:-1] if n != p.name]
        extra = f"   (also: {', '.join(dict.fromkeys(also))})" if also else ""
        print(f"  {who_label[p.who]:<{width}}  {fmt_time(p.first_ms / 1000)} - {until}{extra}")

    print("\nStreams" + " " * (width + 8) + "size        rate")
    labels = {"reference": "reference", "motion": "motion", "mouth": "mouth (translated)",
              "audio": "voice"}
    control = 0
    for row in s["streams"]:
        if row["kind"] == "control":
            control += row["bytes"]
            continue
        present = max(rec.present_ms(row["who"]) / 1000.0, 1e-3)
        if row["kind"] == "reference":
            rate = "once" if row["count"] == 1 else f"{row['count']} sets"
        else:
            rate = f"{row['bytes'] * 8 / present / 1000:6.2f} kbps"
        print(f"  {who_label.get(row['who'], row['who']):<{width}}  {labels[row['kind']]:<18}"
              f"{fmt_bytes(row['bytes']):>10}   {rate}")
    print(f"  {'(names, joins, header)':<{width + 20}}{fmt_bytes(control + rec.header_bytes):>10}")
    total = rec.file_bytes
    print(f"  {'total':<{width + 20}}{fmt_bytes(total):>10}   {total * 8 / max(dur, 1e-3) / 1000:6.2f} kbps"
          f"   ({fmt_bytes(total / max(dur, 1e-3) * 60)} a minute)")

    totals = s["totals"]
    faces = totals.get("reference", 0) + totals.get("motion", 0) + totals.get("mouth", 0)
    voices = totals.get("audio", 0)
    stream_s = sum(rec.present_ms(w) for w in rec.participants) / 1000.0
    video = ZOOM_720P_MBPS * 1e6 / 8 * stream_s
    print(f"\nThe same call as 720p video (Zoom's published {ZOOM_720P_MBPS:g} Mbps per video stream)")
    print(f"  {len(rec.participants)} video streams, {fmt_time(stream_s)} of video in all:"
          f" {fmt_bytes(video)}")
    if faces:
        print(f"  faces here (reference sets + motion): {fmt_bytes(faces):>10}"
              f"   -> {video / faces:,.0f}x smaller")
    print(f"  whole call with voices: {fmt_bytes(total)} vs {fmt_bytes(video + voices)}"
          f"   -> {(video + voices) / max(total, 1):,.0f}x smaller")


# ── replay ───────────────────────────────────────────────────────────────────

class _SimClock:
    """The recording clock, in ms, as the replay advances it."""
    now_ms = 0.0


class _ReplayPlayout(VideoPlayout):
    """media.VideoPlayout reading the recording clock instead of perf_counter
    (ReceiverCodec.on_message notes each message's arrival through _now)."""

    def __init__(self, clock: _SimClock):
        super().__init__()
        self._sim = clock

    def _now(self) -> float:
        return self._sim.now_ms


@dataclass
class Face:
    who: str
    codec: ReceiverCodec
    anchors: tuple
    since_ms: float
    present: bool = True
    status: str = "waiting for their reference"
    image: Optional[np.ndarray] = None       # newest drawn frame, BGR
    renders: int = 0


class Replayer:
    def __init__(self, rec: CallRecording, renderer, lookahead_ms: float = LOOKAHEAD_MS):
        self.rec = rec
        self.renderer = renderer
        self.render_lock = threading.Lock()
        self.clock = _SimClock()
        self.lookahead_ms = lookahead_ms
        self.faces: dict[str, Face] = {}
        self.events = [r for r in rec.records if r.kind in ("name", "left", "reference")]
        self.feeds = [r for r in rec.records if r.kind in ("motion", "mouth")]
        self._ie = self._if = 0

    def face(self, who: str, t_ms: float) -> Face:
        f = self.faces.get(who)
        if f is None:
            codec = ReceiverCodec(self.renderer, render_lock=self.render_lock)
            codec.playout = _ReplayPlayout(self.clock)
            f = self.faces[who] = Face(who, codec, self.rec.audio_anchors(who), t_ms)
        f.since_ms = min(f.since_ms, t_ms)
        return f

    def advance(self, t_ms: float) -> None:
        """Apply everything recorded up to `t_ms` (motion a little further)."""
        while self._ie < len(self.events) and self.events[self._ie].t_ms <= t_ms:
            r = self.events[self._ie]
            self._ie += 1
            f = self.face(r.who, r.t_ms)
            if r.kind == "name":
                f.present = True
            elif r.kind == "left":
                f.present = False
            else:
                self._build(f, r.data)
        horizon = t_ms + self.lookahead_ms
        while self._if < len(self.feeds) and self.feeds[self._if].t_ms <= horizon:
            r = self.feeds[self._if]
            self._if += 1
            f = self.face(r.who, r.t_ms)                     # on screen from its arrival on
            self.clock.now_ms = float(r.t_ms)                # the arrival, for the playout
            if r.kind == "motion":
                f.codec.on_message(r.data)
            else:
                f.codec.on_mouth(r.data)
        self.clock.now_ms = float(t_ms)

    def _build(self, f: Face, images: list) -> None:
        """client._build_avatar, synchronously."""
        try:
            jpegs, tracked, refiner = split_reference_items(images)
            frames = [decode_reference_jpeg(j) for j in jpegs]
            f.codec.set_reference(frames, tracked=tracked, refiner=refiner, mapping=map_item_of(images))
            f.status = ""
        except Exception as exc:
            f.status = f"avatar failed: {exc}"
            log.warning("[%s] %s", self.rec.name_of(f.who), f.status)

    def visible(self, t_ms: float) -> list[Face]:
        faces = [f for f in self.faces.values() if f.present and f.since_ms <= t_ms]
        return sorted(faces, key=lambda f: (f.who != SELF, f.since_ms))

    def render(self, t_ms: float) -> list[tuple[Face, Optional[np.ndarray], str]]:
        """(face, image BGR or None, note) for everyone on screen at `t_ms`."""
        out = []
        for f in self.visible(t_ms):
            codec = f.codec
            if not codec.ready:
                out.append((f, None, f.status))
                continue
            audio = audio_playhead(f.anchors, t_ms)
            video = codec.playout.playhead_t_ms(now_ms=t_ms) if audio is None else None
            aim, slack = render_aim(audio, video, 0.0, codec.playout.frame_ms, AV_SYNC_SLACK_MS)
            try:
                if codec.frame_for(aim, slack, only_if_changed=True) is not None:
                    f.image = codec.last_frame_bgr
                    f.renders += 1
            except Exception as exc:
                log.warning("[%s] render failed: %s", self.rec.name_of(f.who), exc)
            if codec.face_lost:
                out.append((f, f.image if f.image is not None else codec.reference_bgr, "no face"))
            else:
                out.append((f, f.image if f.image is not None else codec.reference_bgr, ""))
        return out


# ── drawing ──────────────────────────────────────────────────────────────────

def grid(n: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """n tiles (x, y, w, h), the column count that gives the largest square face."""
    if n <= 0:
        return []
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        tw = (width - GAP * (cols + 1)) / cols
        th = (height - GAP * (rows + 1)) / rows
        if best is None or min(tw, th) > best[0]:
            best = (min(tw, th), cols, rows, tw, th)
    _, cols, rows, tw, th = best
    rects = []
    for i in range(n):
        r, c = divmod(i, cols)
        in_row = min(cols, n - r * cols)
        x0 = (width - (in_row * tw + (in_row - 1) * GAP)) / 2       # centre a short last row
        y0 = (height - (rows * th + (rows - 1) * GAP)) / 2
        rects.append((int(x0 + c * (tw + GAP)), int(y0 + r * (th + GAP)), int(tw), int(th)))
    return rects


def _text(img, text: str, org, scale: float, color=(255, 255, 255)) -> None:
    """Outlined text. The outline is thin copies at small offsets: a thick
    black pass has a different glyph advance and drifts (tools/demo_video.py)."""
    import cv2
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_tile(canvas: np.ndarray, rect, image: Optional[np.ndarray], name: str, note: str) -> None:
    import cv2
    x, y, w, h = rect
    canvas[y:y + h, x:x + w] = TILE_BG
    scale = max(0.4, min(0.9, h / 600))
    if image is not None:
        ih, iw = image.shape[:2]
        s = min(w / iw, h / ih)
        nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        img = cv2.resize(np.ascontiguousarray(image[..., :3]), (nw, nh), interpolation=interp)
        ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = img
    else:                                                   # no reference yet: initials
        r = int(min(w, h) * 0.18)
        cx, cy = x + w // 2, y + h // 2 - r // 3
        cv2.circle(canvas, (cx, cy), r, (96, 84, 70), -1, cv2.LINE_AA)
        initials = "".join(p[0] for p in name.split()[:2]).upper() or "?"
        isc = r / 28
        tw, th = cv2.getTextSize(initials, cv2.FONT_HERSHEY_SIMPLEX, isc, 2)[0]
        cv2.putText(canvas, initials, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, isc,
                    (240, 240, 240), 2, cv2.LINE_AA)
    if note:
        tw = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 1)[0][0]
        _text(canvas, note, (x + (w - tw) // 2, y + h // 2 + int(min(w, h) * 0.3)), scale * 0.8,
              (200, 200, 200))
    (tw, th), base = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = max(4, int(8 * scale))
    bx0, by1 = x + pad, y + h - pad
    by0 = by1 - th - base - pad
    overlay = canvas[by0:by1, bx0:bx0 + tw + 2 * pad]
    overlay[:] = (overlay * 0.4).astype(np.uint8)            # dark name chip
    cv2.putText(canvas, name, (bx0 + pad, by1 - base - pad // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def compose(tiles, width: int, height: int, t_ms: float, total_ms: float) -> np.ndarray:
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = BG
    for rect, (name, image, note) in zip(grid(len(tiles), width, height), tiles):
        draw_tile(canvas, rect, image, name, note)
    if not tiles:
        _text(canvas, "nobody here yet", (width // 2 - 90, height // 2), 0.7, (180, 180, 180))
    scale = max(0.4, min(0.7, height / 1000))
    _text(canvas, f"replay {fmt_time(t_ms / 1000)} / {fmt_time(total_ms / 1000)}",
          (GAP + 8, GAP + int(26 * scale)), scale, (220, 220, 220))
    return canvas


# ── audio and muxing ─────────────────────────────────────────────────────────

def write_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    s16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(s16.tobytes())


def find_ffmpeg() -> Optional[str]:
    for c in (os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if c and Path(c).is_file():
            return c
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mux(ffmpeg: str, video: Path, wav: Path, out: Path) -> bool:
    """Video + voices -> H.264 + AAC (re-encoded: mp4v plays in fewer places);
    stream copy if this ffmpeg has no libx264."""
    for vcodec in (["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"],
                   ["-c:v", "copy"]):
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
               "-map", "0:v:0", "-map", "1:a:0", *vcodec, "-c:a", "aac", "-b:a", "128k",
               "-movflags", "+faststart", str(out)]
        try:
            if subprocess.run(cmd, capture_output=True).returncode == 0 and out.is_file():
                return True
        except OSError:
            return False
    return False


# ── main ─────────────────────────────────────────────────────────────────────

def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1280x720") from None
    if w < 64 or h < 64:
        raise argparse.ArgumentTypeError("size must be at least 64x64")
    return w - w % 2, h - h % 2


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-render a recorded SemFace call (.semrec) as a video.")
    p.add_argument("recording", help="the .semrec file")
    p.add_argument("--info", action="store_true",
                   help="print length, participants and per-stream sizes (vs 720p video) and exit")
    p.add_argument("--out", default=None, help="output .mp4 (default: next to the recording)")
    p.add_argument("--renderer", choices=RENDERERS, default="stub")
    p.add_argument("--refiner-ckpt", default=None, metavar="PT",
                   help="gagavatar: the distilled fast refiner (e.g. weights/refiner/student_base.pt)")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="gagavatar: refiner in fp16")
    p.add_argument("--device", default=None, help="renderer device, e.g. cuda or cpu")
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--size", type=parse_size, default=(1280, 720), metavar="WxH")
    p.add_argument("--start", type=float, default=0.0, metavar="S", help="start at this second")
    p.add_argument("--duration", type=float, default=None, metavar="S", help="render only this long")
    return p.parse_args(argv)


def check_motion_tables(rec: CallRecording) -> None:
    """'R' motion decodes only with the tables it was coded with (any shipped set, picked by each bundle's tag)."""
    try:
        from semface.code.static_coder import known_tables
        have = set(known_tables())
    except Exception:
        have = set()
    used = {r.data[1] for r in rec.iter_records(("motion",)) if r.data[:1] == b"R" and len(r.data) > 1}
    missing = sorted(used - have)
    if missing:
        print(f"(warning: this call's 'R' motion was coded with motion tables {missing} and this "
              f"checkout has {sorted(have)}; those faces will not move)")


def replay(args: argparse.Namespace, rec: CallRecording) -> int:
    import cv2
    width, height = args.size
    fps = float(args.fps)
    if fps <= 0:
        print("--fps must be positive")
        return 2
    start_ms = max(0.0, args.start * 1000.0)
    end_ms = float(rec.duration_ms)
    if args.duration is not None:
        end_ms = min(end_ms, start_ms + args.duration * 1000.0)
    if end_ms <= start_ms:
        print(f"Nothing to render: the recording is {rec.duration_s:.1f} s long.")
        return 2
    n_frames = max(1, int(round((end_ms - start_ms) * fps / 1000.0)))

    out = Path(args.out) if args.out else Path(rec.path).with_suffix(".mp4")
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    silent = out.with_name(out.stem + ".video.mp4")
    wav = out.with_suffix(".wav")

    extra = {}
    if args.renderer == "gagavatar":
        extra["fp16"] = args.fp16
        if args.refiner_ckpt:
            extra["refiner_ckpt"] = args.refiner_ckpt
    elif args.refiner_ckpt:
        print(f"(--refiner-ckpt is for --renderer gagavatar; ignored with {args.renderer})")
    check_motion_tables(rec)
    print(f"Loading renderer '{args.renderer}' ...")
    renderer = make_renderer(args.renderer, device=args.device, **extra)

    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        print(f"OpenCV cannot write {silent}")
        return 1
    print(f"Rendering {fmt_time((end_ms - start_ms) / 1000)} of '{rec.header.get('room', '?')}' "
          f"({len(rec.participants)} participants) at {width}x{height}, {fps:g} fps: {n_frames} frames")

    player = Replayer(rec, renderer)
    t_wall = time.perf_counter()
    last_print = 0.0
    try:
        for i in range(n_frames):
            t_ms = start_ms + i * 1000.0 / fps
            player.advance(t_ms)
            tiles = [(rec.name_of(f.who, t_ms), image, note) for f, image, note in player.render(t_ms)]
            writer.write(compose(tiles, width, height, t_ms, rec.duration_ms))
            now = time.perf_counter()
            if now - last_print >= 0.5 or i == n_frames - 1:
                last_print = now
                done = i + 1
                rate = done / max(now - t_wall, 1e-6)
                eta = (n_frames - done) / max(rate, 1e-6)
                print(f"\r  {done}/{n_frames} frames ({100 * done / n_frames:3.0f} %)  "
                      f"{rate:5.1f} frames/s  ETA {fmt_time(eta)}   ", end="", flush=True)
    finally:
        writer.release()
        print()
    renders = ", ".join(f"{rec.name_of(f.who)} {f.renders}" for f in player.faces.values())
    print(f"  rendered in {fmt_time(time.perf_counter() - t_wall)} (face renders: {renders or 'none'})")

    has_audio = any(True for _ in rec.iter_records(("audio",)))
    if not has_audio:
        os.replace(silent, out)
        print(f"Wrote {out} (no voices in the recording)")
        return 0
    pcm, rate = rec.mix_audio(start_ms, start_ms + n_frames * 1000.0 / fps)
    write_wav(wav, pcm, rate)
    ffmpeg = find_ffmpeg()
    if ffmpeg and mux(ffmpeg, silent, wav, out):
        silent.unlink(missing_ok=True)
        print(f"Wrote {out} (video + voices) and {wav} (voices only)")
        return 0
    os.replace(silent, out)
    why = "ffmpeg failed" if ffmpeg else "no ffmpeg on PATH (or $FFMPEG / imageio_ffmpeg)"
    print(f"Wrote {out} (video only) and {wav} (voices): {why}, so they are not muxed")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        rec = CallRecording.open(args.recording)
    except (OSError, ValueError) as exc:
        print(f"Cannot read {args.recording}: {exc}")
        return 1
    if args.info:
        print_info(rec)
        return 0
    if rec.truncated:
        print(f"(the recording is cut short at {fmt_time(rec.duration_s)}; replaying what is there)")
    return replay(args, rec)


if __name__ == "__main__":
    sys.exit(main())
