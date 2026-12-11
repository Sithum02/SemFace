"""SemFace app codec: mouth merge, cross-fade, jitter timing, sender flags.

numpy only. Run with pytest, or directly:

    python tests/test_app_codec.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest  # noqa: E402

from semface.app import _fallbacks  # noqa: E402
from semface.app import codec as C  # noqa: E402
from semface.code.channels import (ARKIT_INDEX, MOUTH_ARTICULATION_IDX,  # noqa: E402
                                   MOUTH_EMOTION_IDX, UPPER_IDX)
from semface.code.semantic_code import (FLAG_KEYFRAME, FLAG_NO_FACE,  # noqa: E402
                                        SemanticCode)

ART = list(MOUTH_ARTICULATION_IDX)
OTHER = list(MOUTH_EMOTION_IDX) + list(UPPER_IDX)


class CountingRenderer:
    """Stands in for a Renderer: records what it was asked to draw."""
    name = "counting"

    def __init__(self):
        self.codes: list[SemanticCode] = []

    def build(self, frames):
        return {"n": len(frames)}

    def render(self, avatar, code):
        self.codes.append(code)
        return np.zeros((8, 8, 3), np.uint8)


def webcam_code(t_ms: int, seed: int = 0, flags: int = 0) -> SemanticCode:
    rng = np.random.default_rng(seed)
    return SemanticCode(t_ms, rng.uniform(-1, 1, 6), rng.uniform(0, 1, 52), flags=flags)


def receiver(**kw) -> tuple[C.ReceiverCodec, CountingRenderer]:
    r = CountingRenderer()
    rc = C.ReceiverCodec(r, **kw)
    rc.set_reference([np.zeros((16, 16, 3), np.uint8)] * 3)
    return rc, r


A = np.linspace(0.1, 0.9, C.N_ARTICULATION).astype(np.float32)    # audio-driven mouth
B = np.linspace(0.9, 0.1, C.N_ARTICULATION).astype(np.float32)


def push_run(rc: C.ReceiverCodec, t0: int, t1: int, value=A, step: int = 40):
    for t in range(t0, t1 + 1, step):
        rc.push_mouth(t & 0xFFFFFFFF, value)


# ── merge ────────────────────────────────────────────────────────────────────

def test_mouth_replaces_articulation_only():
    rc, _ = receiver()
    cam = webcam_code(1000)
    rc.jitter.put(cam)
    push_run(rc, 1000, 1600)
    out = rc.code_for(1300)
    assert rc.mouth_weight == 1.0
    assert np.allclose(out.blend[ART], A)
    assert np.allclose(out.blend[OTHER], cam.blend[OTHER])       # emotion + upper from video
    assert np.allclose(out.pose, cam.pose)
    assert out.t_ms == cam.t_ms
    assert not np.allclose(cam.blend[ART], A)                     # the input is untouched


def test_mouth_interpolates_between_samples():
    rc, _ = receiver(fade_in_ms=0)
    rc.jitter.put(webcam_code(1000))
    rc.push_mouth(1000, A)
    rc.push_mouth(1040, B)
    out = rc.code_for(1010)                                       # a quarter of the way
    assert np.allclose(out.blend[ART], 0.75 * A + 0.25 * B, atol=1e-6)


def test_no_mouth_data_keeps_webcam_mouth():
    rc, _ = receiver()
    cam = webcam_code(1000)
    rc.jitter.put(cam)
    out = rc.code_for(1000)
    assert rc.mouth_weight == 0.0
    assert np.allclose(out.blend, cam.blend)


def test_no_playhead_means_no_mouth():
    rc, _ = receiver()
    cam = webcam_code(1000)
    rc.jitter.put(cam)
    push_run(rc, 0, 3000)
    out = rc.code_for(None)                                       # peer has no audio
    assert np.allclose(out.blend, cam.blend)


def test_mouth_in_the_future_is_not_used_yet():
    rc, _ = receiver()
    cam = webcam_code(1000)
    rc.jitter.put(cam)
    push_run(rc, 5000, 6000)                                      # translation not playing yet
    assert np.allclose(rc.code_for(1000).blend, cam.blend)


# ── cross-fade ───────────────────────────────────────────────────────────────

def test_cross_fade_back_to_webcam_after_150_ms():
    rc, _ = receiver(hold_ms=150, fade_out_ms=150)
    cam = webcam_code(1000)
    rc.jitter.put(cam)
    push_run(rc, 1000, 2000)                                      # last sample at 2000
    w = {}
    for t in (2100, 2150, 2225, 2300, 2500):
        out = rc.code_for(t)
        w[t] = rc.mouth_weight
        expect = w[t] * A + (1 - w[t]) * cam.blend[ART]
        assert np.allclose(out.blend[ART], expect, atol=1e-6), t
    assert w[2100] == 1.0 and w[2150] == 1.0                      # within the hold
    assert abs(w[2225] - 0.5) < 1e-6                              # half-way through the fade
    assert w[2300] == 0.0 and w[2500] == 0.0                      # back to the webcam


def test_fade_in_when_mouth_starts():
    rc, _ = receiver(fade_in_ms=50)
    rc.jitter.put(webcam_code(1000))
    push_run(rc, 1000, 2000, step=20)
    weights = []
    for t in (1000, 1025, 1050, 1200):
        rc.code_for(t)
        weights.append(rc.mouth_weight)
    assert weights[0] == 0.0 and abs(weights[1] - 0.5) < 1e-6 and weights[2:] == [1.0, 1.0]


def test_gap_starts_a_new_run_with_its_own_fade_in():
    rc, _ = receiver(hold_ms=150, fade_out_ms=150, fade_in_ms=50)
    rc.jitter.put(webcam_code(1000))
    push_run(rc, 1000, 1200)
    push_run(rc, 2000, 2400)                                      # 800 ms pause between utterances
    rc.code_for(1600)
    assert rc.mouth_weight == 0.0                                 # faded out in the pause
    rc.code_for(2010)
    assert abs(rc.mouth_weight - 0.2) < 1e-6                      # fading in again
    rc.code_for(2300)
    assert rc.mouth_weight == 1.0


def test_t_ms_wraparound():
    rc, _ = receiver(fade_in_ms=0)
    start = 0xFFFFFFFF - 100
    rc.jitter.put(webcam_code(start))
    for k in range(10):                                           # crosses 2**32
        rc.push_mouth((start + 40 * k) & 0xFFFFFFFF, A if k < 5 else B)
    out = rc.code_for((start + 40 * 7) & 0xFFFFFFFF)
    assert rc.mouth_weight == 1.0 and np.allclose(out.blend[ART], B)
    # a playhead pushed past the wrap as a plain number also works
    out = rc.code_for(float(start + 40 * 7))
    assert np.allclose(out.blend[ART], B)


def test_mouth_track_out_of_order_insert():
    track = C.MouthTrack(fade_in_ms=0)
    track.push(1080, B)
    track.push(1000, A)                                           # arrives late
    track.push(1040, A)
    art, w = track.sample(1060)
    assert w == 1.0 and np.allclose(art, 0.5 * A + 0.5 * B)


def test_a_new_clause_replaces_the_old_clauses_tail():
    # Clause 1 starts at 1000 and is spoken for 400 ms, past clause 2's start at 1200 on the same axis.
    track = C.MouthTrack(fade_in_ms=0)
    one, two = np.full(C.N_ARTICULATION, 0.8, np.float32), np.full(C.N_ARTICULATION, 0.1, np.float32)
    for t in range(1000, 1400, 40):
        track.push(t, one)
    assert track.sample(1300)[0][0] == pytest.approx(0.8)            # clause 1's own tail, while it plays
    for t in range(1210, 1400, 40):                                  # clause 2 begins: its stamps go back
        track.push(t, two)
    for t in range(1210, 1371, 10):
        assert track.sample(t)[0][0] == pytest.approx(0.1)           # not a mixture of the two
    track.push(1362, np.full(C.N_ARTICULATION, 0.5, np.float32))     # a slightly late packet is still put in place
    assert len(track._t) > 5 and track._t == sorted(track._t)


def test_under_a_translated_voice_the_mouth_rests_between_clauses():
    from semface.code.channels import ARKIT_INDEX as I
    rc, _ = receiver()
    from semface.code.semantic_code import SemanticCode
    blend = np.zeros(52, np.float32)
    blend[I["jawOpen"]], blend[I["mouthSmileLeft"]], blend[I["browInnerUp"]] = 0.7, 0.4, 0.5
    rc.jitter.put(SemanticCode(1000, np.zeros(6, np.float32), blend))
    code = rc.code_for(1000, 0.0, mouth_t_ms=900, translated=True)
    assert code.blend[I["jawOpen"]] == 0.0                           # not the webcam's silent speech
    assert code.blend[I["mouthSmileLeft"]] == pytest.approx(0.4) and code.blend[I["browInnerUp"]] == pytest.approx(0.5)
    rc.mouth.push(900, np.full(C.N_ARTICULATION, 0.3, np.float32))
    for t in range(940, 1101, 40):
        rc.mouth.push(t, np.full(C.N_ARTICULATION, 0.3, np.float32))
    code = rc.code_for(1000, 0.0, mouth_t_ms=1060, translated=True)  # the voice is elsewhere than the face
    assert code.blend[I["jawOpen"]] == pytest.approx(0.3)


def test_the_face_follows_a_translated_voice_smoothly():
    import time

    from semface.app.media import AVSync
    s, now = AVSync(), time.perf_counter()
    s._anchor = (100_000, now)                                       # the voice is at 100.0 s of their clock
    t0 = s.face_playhead_t_ms(shown_t_ms=106_000, now=now)           # the face was live, 6 s ahead
    assert t0 == pytest.approx(106_000)
    seen, t = [t0], now
    for k in range(1, 30 * 30):
        t = now + k / 30
        s._anchor = (100_000 + int(k * 1000 / 30) - (2000 if k > 600 else 0), t)   # at 20 s the voice jumps back 2 s
        real, time.perf_counter = time.perf_counter, lambda t=t: t
        try:
            seen.append(s.face_playhead_t_ms(now=t))
        finally:
            time.perf_counter = real
    step = np.diff(seen) * 30 / 1000                                 # speed: 1 = real time
    assert step.min() >= 0.59 and step.max() <= 1.31                 # never frozen, never skipping
    assert abs(seen[590] - (100_000 + 590 * 1000 / 30)) < 500        # it has caught up with the voice
    assert abs(seen[-1] - (100_000 + 899 * 1000 / 30 - 2000)) < 500
    s.face_follows_audio()
    assert s._face is None


# ── jitter / playhead timing ─────────────────────────────────────────────────

def test_webcam_code_follows_the_playhead():
    rc, _ = receiver()
    for k in range(10):
        rc.jitter.put(webcam_code(1000 + 40 * k, seed=k))
    out = rc.code_for(1100, slack_ms=10)                          # due: t <= 1110
    assert out.t_ms == 1080
    assert rc.code_for(1100, slack_ms=10).t_ms == 1080            # nothing new yet
    assert rc.code_for(1250, slack_ms=10).t_ms == 1240


def test_frame_for_renders_only_on_change():
    rc, r = receiver(mouth_step_ms=33)
    rc.jitter.put(webcam_code(1000))
    assert rc.frame_for(1000, only_if_changed=True) is not None
    assert rc.frame_for(1005, only_if_changed=True) is None       # same code, no mouth
    push_run(rc, 1000, 3000, step=20)
    assert rc.frame_for(1100, only_if_changed=True) is not None   # mouth started
    assert rc.frame_for(1101, only_if_changed=True) is None       # same mouth step
    assert rc.frame_for(1140, only_if_changed=True) is not None   # next step
    assert len(r.codes) == 3
    assert rc.last_frame_bgr is not None


def test_no_face_code_renders_nothing():
    rc, r = receiver()
    rc.jitter.put(webcam_code(1000, flags=FLAG_NO_FACE))
    assert rc.frame_for(1000) is None
    assert rc.face_lost and not r.codes


def test_on_packet_round_trip_and_loss_count():
    rc, _ = receiver()
    for seq in (0, 1, 2, 5, 6):                                   # 3 and 4 lost
        rc.on_packet(C.encode_packet(webcam_code(1000 + 40 * seq, seed=seq), seq))
    assert rc.received == 5 and rc.lost == 2
    out = rc.code_for(None)
    assert out.t_ms == 1000 + 40 * 6


def test_on_mouth_decodes_packets():
    if C.decode_mouth is _fallbacks.decode_mouth:
        encode_mouth = _fallbacks.encode_mouth
    else:
        from semface.code.packet import encode_mouth
    rc, _ = receiver(fade_in_ms=0)
    rc.jitter.put(webcam_code(1000))
    for k in range(5):
        assert rc.on_mouth(encode_mouth(t_ms=1000 + 40 * k, seq=k, articulation=A))
    assert not rc.on_mouth(b"Mxx")                                # junk is dropped
    out = rc.code_for(1080)
    assert rc.mouth_weight == 1.0
    assert np.allclose(out.blend[ART], A, atol=1 / 255 + 1e-3)    # 8-bit or better on the wire


# ── sender ───────────────────────────────────────────────────────────────────

class ScriptTracker:
    """Returns a face or no face according to a script."""

    def __init__(self, faces: list[bool]):
        self.faces = list(faces)

    def track(self, rgb, t_ms):
        face = self.faces.pop(0)
        return webcam_code(t_ms) if face else SemanticCode.empty(t_ms)


def _flags(buf: bytes) -> int:
    return C.decode_packet(buf)[1].flags


def test_sender_flags_and_sequence():
    faces = [True, True, False, False, False, False, True, True]
    sc = C.SenderCodec(ScriptTracker(faces), no_face_repeat_ms=1000)
    frame = np.zeros((4, 4, 3), np.uint8)
    out = [sc.encode_frame(frame, 1000 + 400 * i) for i in range(len(faces))]
    # face, face, lost (sent), held (+400), held (+800), repeat (+1200), back, face
    sent = [b is not None for b in out]
    assert sent == [True, True, True, False, False, True, True, True]
    seqs = [C.decode_packet(b)[0] for b in out if b is not None]
    assert seqs == list(range(6))
    assert _flags(out[0]) & FLAG_KEYFRAME                         # first packet
    assert not _flags(out[1]) & FLAG_KEYFRAME
    assert _flags(out[2]) & FLAG_NO_FACE
    assert _flags(out[6]) & FLAG_KEYFRAME                         # face is back: resync
    assert not _flags(out[7]) & FLAG_KEYFRAME
    sc.request_keyframe()
    sc.tracker.faces.append(True)
    assert _flags(sc.encode_frame(frame, 9000)) & FLAG_KEYFRAME   # R in the call
    assert C.decode_packet(out[0])[1].t_ms == 1000                # capture stamp wins


def test_sender_passes_rgb_to_tracker():
    seen = {}

    class Probe:
        def track(self, rgb, t_ms):
            seen["px"] = rgb[0, 0].tolist()
            return webcam_code(t_ms)

    sc = C.SenderCodec(Probe())
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 0] = 255                                             # blue in BGR
    sc.encode_frame(bgr, 0, bgr=True)
    assert seen["px"] == [0, 0, 255]


def test_sender_applies_neutral_calibration():
    from semface.code.calibration import NeutralCalibration

    class Rest:
        def track(self, rgb, t_ms):
            c = webcam_code(t_ms)
            c.blend[:] = 0.3                                      # the sender's resting face
            return c

    frame = np.zeros((4, 4, 3), np.uint8)
    raw = C.decode_packet(C.SenderCodec(Rest()).encode_frame(frame, 0))[1]
    assert np.allclose(raw.blend, 0.3, atol=1 / 255)
    sc = C.SenderCodec(Rest(), calibration=NeutralCalibration(np.full(52, 0.3)))
    rel = C.decode_packet(sc.encode_frame(frame, 0))[1]
    assert np.allclose(rel.blend, 0.0, atol=1 / 255)               # rest -> zero code
    assert np.allclose(rel.pose, raw.pose, atol=0.02)              # pose untouched
    sc.tracker = ScriptTracker([False])
    assert _flags(sc.encode_frame(frame, 40)) & FLAG_NO_FACE       # no-face still passes


def test_calibration_from_images_skips_other_trackers():
    assert C.calibration_from_images([np.zeros((8, 8, 3), np.uint8)], "synthetic") is None
    assert C.calibration_from_images([], "mediapipe") is None


def test_stub_renderer_end_to_end():
    renderer = C.make_renderer("stub")
    rc = C.ReceiverCodec(renderer)
    rc.set_reference([np.full((300, 400, 3), 128, np.uint8)])
    cam = webcam_code(1000)
    cam.blend[ARKIT_INDEX["jawOpen"]] = 0.0
    rc.on_packet(C.encode_packet(cam, 0))
    closed = rc.frame_for(None)
    open_mouth = A.copy()
    open_mouth[MOUTH_ARTICULATION_IDX.index(ARKIT_INDEX["jawOpen"])] = 1.0
    rc.push_mouth(1000, open_mouth)
    rc.push_mouth(1040, open_mouth)
    rc.mouth.fade_in_ms = 0
    opened = rc.frame_for(1020)
    assert closed.shape[2] >= 3 and opened.shape == closed.shape
    assert np.abs(opened.astype(int) - closed.astype(int)).sum() > 0   # the mouth moved


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                                  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
