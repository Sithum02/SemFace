"""Call recording (semface/app/recording.py) and its replay (tools/replay_call.py).

Fast, no GPU, no network: a two-person call is written on a fake clock with
real motion messages (SenderCodec + synthetic tracker + Bundler, as the app
sends them), synthetic reference JPEGs and voices at 48 and 24 kHz, read back,
cut short, and replayed with the stub renderer.

    python -m pytest tests/test_recording.py -q
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.app import _fallbacks  # noqa: E402
from semface.app import recording as R  # noqa: E402
from semface.app.codec import SenderCodec, encode_reference_jpeg, make_renderer  # noqa: E402
from semface.code.bundle import Bundler, split_message  # noqa: E402

MASK = 0xFFFFFFFF
DUR_S = 2.0
A_BASE = 5_000_000             # Alice's capture clock (ms) when the recording starts
B_BASE = MASK - 700            # Bob's: it wraps past 2**32 0.7 s in
BOB = "peer-b"
B_NET_S = 0.03                 # Bob's motion arrives this long after capture
B_VOICE_S = 0.06               # ... and his voice this long after
A_VOICE = (0.1, 1.9)           # Alice's mic, recording-clock seconds
B_VOICE = [(0.2, 0.8), (1.2, 1.7)]   # Bob talks twice (muted in between)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def voice(t: np.ndarray, f0: float) -> np.ndarray:
    """A few harmonics with a slow swell: something Opus keeps the waveform of."""
    x = (0.3 * np.sin(2 * np.pi * f0 * t) + 0.2 * np.sin(2 * np.pi * 2.4 * f0 * t + 1)
         + 0.1 * np.sin(2 * np.pi * 5.5 * f0 * t))
    return (x * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t))).astype(np.float32)


def reference_set(seed: int) -> list[bytes]:
    """Small synthetic 'faces' (no real person): gradients with a disc."""
    out = []
    yy, xx = np.mgrid[0:96, 0:96]
    for k in range(2):
        img = np.zeros((96, 96, 3), np.uint8)
        img[..., 0] = (xx * 2 + 40 * seed) % 256
        img[..., 1] = (yy * 2 + 30 * k) % 256
        img[..., 2] = 90
        img[(xx - 48) ** 2 + (yy - 44) ** 2 < 30 ** 2] = (200, 170, 150)
        out.append(encode_reference_jpeg(img, max_dim=96))
    return out


def write_call(path: Path, audio_codec: str = "auto") -> dict:
    """Records the scripted call; returns what was handed to the recorder."""
    clk = FakeClock()
    sent = {"self": [], BOB: []}
    events = []                                   # (time s, order, fn)

    def at(t, fn, order=0):
        events.append((round(t, 6), order, fn))

    refs = {"self": reference_set(0), BOB: reference_set(1)}
    at(0.0, lambda r: r.reference("self", refs["self"]))
    at(0.0, lambda r: r.reference("self", refs["self"]), 1)     # a repeat: not written again
    at(0.05, lambda r: r.participant(BOB, "Bob"))
    at(0.15, lambda r: r.reference(BOB, refs[BOB]))
    at(1.0, lambda r: r.participant(BOB, "Robert"))
    at(1.8, lambda r: r.left(BOB))

    # Motion, as the app makes it: synthetic tracker -> SenderCodec -> Bundler.
    frame = np.zeros((8, 8, 3), np.uint8)
    for who, base, t0, t1, delay, bundler in (
            ("self", A_BASE, 0.0, 1.96, 0.01, Bundler(3, fmt="R")),
            (BOB, B_BASE, 0.1, 1.7, B_NET_S, Bundler(2, fmt="Q"))):
        sender = SenderCodec(_fallbacks.SyntheticTracker())
        for k in range(int(round((t1 - t0) * 25)) + 1):
            c = t0 + k * 0.04
            pkt = sender.encode_frame(frame, (base + int(round(c * 1000))) & MASK)
            for msg in bundler.add(pkt):
                sent[who].append(msg)
                at(c + delay, (lambda m, w: lambda r: r.motion(w, m))(msg, who))

    # Voices: Alice's mic at 48 kHz (stamped at the end of each chunk, wire
    # stamp = its first sample), Bob's decoded voice at 24 kHz, arriving late.
    for k in range(int(round((A_VOICE[1] - A_VOICE[0]) / 0.02))):
        a = A_VOICE[0] + k * 0.02
        pcm = voice(a + np.arange(960) / 48000, 220.0)
        at(a + 0.02, (lambda p, s: lambda r: r.audio("self", p, 48000, t_ms=s))(
            pcm, (A_BASE + int(round(a * 1000))) & MASK))
    for s0, s1 in B_VOICE:
        for k in range(int(round((s1 - s0) / 0.02))):
            a = s0 + k * 0.02
            pcm = voice(a + np.arange(480) / 24000, 170.0)
            at(a + 0.02 + B_VOICE_S, (lambda p, s: lambda r: r.audio(BOB, p, 24000, t_ms=s))(
                pcm, (B_BASE + int(round(a * 1000))) & MASK))

    rec = R.CallRecorder(str(path), room="test-room", me="Alice", clock=clk, audio_codec=audio_codec)
    for t, _, fn in sorted(events, key=lambda e: (e[0], e[1])):
        clk.t = t
        fn(rec)
    clk.t = DUR_S
    rec.close()
    assert rec.closed and rec.error is None
    return {"sent": sent, "refs": refs, "bytes": rec.bytes_written, "drops": dict(rec.drops)}


@pytest.fixture(scope="module", params=["auto", "pcm16"])
def call(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(f"rec_{request.param}") / "call.semrec"
    info = write_call(path, request.param)
    return path, info


# ── round trip ───────────────────────────────────────────────────────────────

def test_round_trip(call):
    path, info = call
    rec = R.CallRecording.open(str(path))
    assert rec.complete and not rec.truncated
    assert rec.file_bytes == info["bytes"] == path.stat().st_size
    assert rec.duration_ms == int(DUR_S * 1000)
    assert rec.header["room"] == "test-room" and rec.header["me"] == "Alice"
    assert rec.drops == {"audio": 0, "motion": 0, "mouth": 0}

    # participants, names over time, leaving
    assert list(rec.participants) == ["self", BOB]
    assert rec.participants["self"].name == "Alice"
    bob = rec.participants[BOB]
    assert bob.names == [(50, "Bob"), (1000, "Robert")]
    assert bob.name_at(999) == "Bob" and bob.name_at(1500) == "Robert"
    assert bob.left_ms == 1800 and rec.participants["self"].left_ms is None

    # timestamps: monotonic, and the recorder's clock at hand-over
    ts = [r.t_ms for r in rec.records]
    assert ts == sorted(ts)
    for who in ("self", BOB):
        motion = list(rec.iter_records(("motion",), who))
        assert [r.data for r in motion] == info["sent"][who]       # every message, in order, byte for byte
        assert all(len(split_message(r.data)) >= 1 for r in motion)
    first_bob = next(rec.iter_records(("motion",), BOB))
    assert first_bob.t_ms == int(round((0.1 + 0.04 + B_NET_S) * 1000))   # 2-code bundles: sent at the 2nd

    refs = list(rec.iter_records(("reference",)))
    assert [(r.who, r.data) for r in refs] == [("self", info["refs"]["self"]), (BOB, info["refs"][BOB])]
    assert [r.t_ms for r in refs] == [0, 150]

    summary = rec.streams_summary()
    assert sum(row["bytes"] for row in summary["streams"]) + rec.header_bytes == rec.file_bytes
    kinds = {(row["who"], row["kind"]) for row in summary["streams"]}
    assert {("self", "motion"), ("self", "audio"), ("self", "reference"),
            (BOB, "motion"), (BOB, "audio"), (BOB, "reference")} <= kinds


def _span(pcm: np.ndarray, rate: int, thresh: float = 0.01) -> tuple[float, float]:
    on = np.flatnonzero(np.abs(pcm) > thresh)
    return on[0] / rate, (on[-1] + 1) / rate


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def test_audio_round_trip(call):
    path, _ = call
    rec = R.CallRecording.open(str(path))
    fmt = rec.audio_format
    opus = fmt["codec"] == "opus"
    want = 0.9 if opus else 0.999
    pcm, rate = rec.decode_audio("self")
    assert rate == fmt["sample_rate"] and pcm.dtype == np.float32
    assert abs(pcm.size / rate - DUR_S) < 0.001            # one track on the recording clock
    t = np.arange(pcm.size) / rate

    # Alice: 1.8 s of mic at 48 kHz, where it was recorded
    s0, s1 = _span(pcm, rate)
    assert abs(s0 - A_VOICE[0]) < 0.04 and abs(s1 - A_VOICE[1]) < 0.04
    assert abs((s1 - s0) - (A_VOICE[1] - A_VOICE[0])) < 0.04
    a, b = int((A_VOICE[0] + 0.02) * rate), int((A_VOICE[1] - 0.02) * rate)
    assert _corr(pcm[a:b], voice(t[a:b], 220.0)) > want

    # Bob: two runs, placed where they arrived, silence in between
    pcm_b, _ = rec.decode_audio(BOB)
    for s0, s1 in B_VOICE:
        a, b = int((s0 + B_VOICE_S + 0.02) * rate), int((s1 + B_VOICE_S - 0.02) * rate)
        assert _corr(pcm_b[a:b], voice(t[a:b] - B_VOICE_S, 170.0)) > want
    gap = pcm_b[int((B_VOICE[0][1] + B_VOICE_S + 0.04) * rate):int((B_VOICE[1][0] + B_VOICE_S - 0.02) * rate)]
    assert np.abs(gap).max() < 0.01
    s0, s1 = _span(pcm_b, rate)
    assert abs(s0 - (B_VOICE[0][0] + B_VOICE_S)) < 0.04 and abs(s1 - (B_VOICE[1][1] + B_VOICE_S)) < 0.04

    # lip-sync anchors: the voice heard at 1.0 s was captured at 0.94 s on Bob's (wrapped) clock
    head = R.audio_playhead(rec.audio_anchors(BOB), 1000.0)
    assert abs(R._diff32(int(head), (B_BASE + 940) & MASK)) <= 2
    assert R.audio_playhead(rec.audio_anchors(BOB), 100.0) is None

    mix, mrate = rec.mix_audio()
    assert mrate == rate and mix.size == pcm.size and np.abs(mix).max() <= 1.0


def test_truncated_file_still_opens(call, tmp_path):
    path, _ = call
    full = R.CallRecording.open(str(path))
    data = path.read_bytes()
    cuts = [full.header_bytes + 3, len(data) // 3, len(data) // 2, len(data) - 40, len(data) - 1]
    for cut in cuts:
        p = tmp_path / f"cut_{cut}.semrec"
        p.write_bytes(data[:cut])
        rec = R.CallRecording.open(str(p))
        assert not rec.complete
        n = len(rec.records)
        assert n < len(full.records)
        assert [(r.kind, r.who, r.t_ms) for r in rec.records] == \
            [(r.kind, r.who, r.t_ms) for r in full.records[:n]]
        rec.decode_audio("self")                          # still decodes what is there
        rec.streams_summary()
    last = R.CallRecording.open(str(tmp_path / f"cut_{len(data) - 1}.semrec"))
    assert last.truncated and len(last.records) == len(full.records) - 1   # only the end record lost

    # a crash can also leave zeros past the data (the file grew, its data never landed)
    p = tmp_path / "zeros.semrec"
    p.write_bytes(data + bytes(4096))
    rec = R.CallRecording.open(str(p))
    assert rec.truncated and rec.junk_bytes == 4096 and len(rec.records) == len(full.records)

    p = tmp_path / "header.semrec"
    p.write_bytes(data[:full.header_bytes - 5])
    with pytest.raises(ValueError):
        R.CallRecording.open(str(p))


def test_overflow_drops_audio_before_motion(tmp_path):
    """A stalled disk: the queue fills, audio goes first, motion survives."""
    clk = FakeClock()
    rec = R.CallRecorder(str(tmp_path / "slow.semrec"), room="r", me="A", clock=clk,
                         max_queue_bytes=100_000)
    gate, stuck = threading.Event(), threading.Event()
    process = rec._process

    def slow(item):
        stuck.set()
        gate.wait(5)
        process(item)

    rec._process = slow                                    # the writer stalls on its next item
    rec.motion("self", b"S-first")
    assert stuck.wait(5)
    chunk = np.zeros(4800, np.float32)                     # 19.2 KB a chunk
    for k in range(10):
        clk.t = 0.1 * (k + 1)
        rec.audio("self", chunk, 48000)
    assert rec.drops["audio"] > 0                          # did not fit: dropped
    full = rec.drops["audio"]
    big = b"S" + bytes(30_000)
    for _ in range(3):
        rec.motion("self", big)                            # makes room by dropping queued audio
    assert rec.drops["motion"] == 0 and rec.drops["audio"] > full
    gate.set()
    rec.close()
    out = R.CallRecording.open(rec.path)
    assert [r.data for r in out.iter_records(("motion",))] == [b"S-first", big, big, big]
    assert out.drops == rec.drops


# ── replay ───────────────────────────────────────────────────────────────────

def _replay_module():
    spec = importlib.util.spec_from_file_location("replay_call", ROOT / "tools" / "replay_call.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                          # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def test_replayer_timeline(call):
    """Who is on screen when, and faces drawn in step with the voices."""
    path, _ = call
    rec = R.CallRecording.open(str(path))
    mod = _replay_module()
    player = mod.Replayer(rec, make_renderer("stub"))
    seen = {}
    for t in range(0, int(DUR_S * 1000), 40):
        player.advance(t)
        seen[t] = {f.who: (image is not None, note) for f, image, note in player.render(t)}
        if t == 1000:
            for who, base, lag in (("self", A_BASE, 0), (BOB, B_BASE, int(B_VOICE_S * 1000))):
                code = player.faces[who].codec.last_code
                assert code is not None
                assert abs(R._diff32(code.t_ms, (base + t - lag) & MASK)) <= 45   # lip sync
    assert set(seen[0]) == {"self"}                       # Bob joins at 50 ms
    assert seen[120][BOB] == (False, "waiting for their reference")
    assert seen[1000]["self"][0] and seen[1000][BOB][0]
    assert BOB not in seen[1840]                          # left at 1.8 s
    assert player.faces["self"].renders > 20 and player.faces[BOB].renders > 15
    assert rec.name_of(BOB, 1500) == "Robert"


def test_replay_end_to_end(call, tmp_path):
    import cv2
    path, _ = call
    out = tmp_path / "replay.mp4"
    tool = str(ROOT / "tools" / "replay_call.py")
    run = subprocess.run([sys.executable, tool, str(path), "--out", str(out), "--renderer", "stub",
                          "--fps", "10", "--size", "320x180"], capture_output=True, text=True,
                         cwd=str(ROOT), timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert out.is_file()
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    assert len(frames) == int(DUR_S * 10)
    assert frames[0].shape == (180, 320, 3)
    assert np.abs(frames[15].astype(int) - frames[5].astype(int)).mean() > 1   # faces move
    with wave.open(str(out.with_suffix(".wav"))) as w:
        assert abs(w.getnframes() / w.getframerate() - DUR_S) < 0.01

    info = subprocess.run([sys.executable, tool, str(path), "--info"], capture_output=True,
                          text=True, cwd=str(ROOT), timeout=120)
    assert info.returncode == 0, info.stdout + info.stderr
    assert "Alice" in info.stdout and "Robert" in info.stdout and "720p" in info.stdout
