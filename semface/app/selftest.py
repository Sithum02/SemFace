# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
Offline checks for the SemFace app, with no camera, microphone, network or
second machine.

    python -m semface.app.selftest
    python -m semface.app.selftest --renderer gagavatar --skip audio

Stage 1  wire format: reference-set blobs round-trip; SemanticCode packets
Stage 2  A/V sync: codes queue until the audio playhead reaches them
Stage 3  Opus voice codec round-trip (needs PyOgg)
Stage 4  codec: tracker code -> packet -> receiver -> renderer, plus the
         audio-driven mouth merge
"""

import argparse
import os
import sys
import time

import numpy as np

from . import protocol as P
from .media import AVSync, MotionJitterBuffer

_failures: list = []


def check(label: str, ok: bool, detail: str = ""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        _failures.append(label)


def stage_protocol():
    print("\nStage 1: wire format")
    from semface.code.semantic_code import SemanticCode
    from . import codec as C
    imgs = [os.urandom(n) for n in (40_000, 9_000, 1)]
    asm = P.ReferenceSetAssembler()
    out = [r for r in (asm.feed(c) for c in P.pack_reference_set(3, imgs)) if r is not None]
    check("reference set round-trips", out == [imgs], f"{sum(map(len, imgs))} B in 3 frames")
    rng = np.random.default_rng(0)
    code = SemanticCode(123456, rng.uniform(-1, 1, 6), rng.uniform(0, 1, 52), flags=2)
    buf = C.encode_packet(code, 7)
    seq, back = C.decode_packet(buf)
    check("motion packet header survives",
          seq == 7 and back.t_ms == 123456 and back.flags == 2, f"{len(buf)} B per frame")
    check("blendshape error small", float(np.abs(back.blend - code.blend).max()) < 0.01,
          f"max {np.abs(back.blend - code.blend).max():.4f}")
    check("t_ms wrap-around difference", P.diff_t_ms(5, 0xFFFFFFFB) == 10)
    from semface.code import bundle as Bn
    pkts = [C.encode_packet(SemanticCode(1000 + 40 * i, code.pose + 0.1 * i, code.blend), 7 + i)
            for i in range(3)]
    msg = Bn.encode_bundle(pkts)
    receiver = C.ReceiverCodec(C.make_renderer("stub"))
    got = receiver.on_message(msg)
    check("bundle of 3 codes round-trips", Bn.split_message(msg) == pkts and len(got) == 3,
          f"{len(msg)} B for 3 codes vs {sum(map(len, pkts))} B as packets")
    rmsg = Bn.encode_bundle_r(pkts)
    check("'R' bundle (static arithmetic coding) round-trips",
          Bn.split_message(rmsg) == pkts and Bn.to_legacy(rmsg) == msg,
          f"{len(rmsg)} B for 3 codes vs {len(msg)} B as 'Q'")
    check("receiver still takes single packets",
          len(receiver.on_message(C.encode_packet(code, 10))) == 1)


class _Stamped:
    def __init__(self, t_ms):
        self.t_ms = t_ms


def stage_sync():
    print("\nStage 2: A/V sync")
    sync, buf = AVSync(), MotionJitterBuffer()
    check("no playhead before audio", sync.playhead_t_ms() is None)
    for i in range(20):
        buf.put(_Stamped(1000 + i * 50))
    sync.note_audio_push(1500, 0.0)               # audio at t=1500 is audible now
    item = buf.take_due(sync.playhead_t_ms(), 10.0)
    check("renders the newest code the playhead has reached",
          item is not None and item.t_ms == 1500, f"t={item.t_ms if item else None}")
    check("later codes keep waiting", buf.take_due(sync.playhead_t_ms(), 10.0) is None)
    time.sleep(0.12)
    later = buf.take_due(sync.playhead_t_ms(), 10.0)
    check("playhead advances with the clock", later is not None and later.t_ms >= 1550,
          f"t={later.t_ms if later else None}")
    free = MotionJitterBuffer()
    free.put(_Stamped(10))
    free.put(_Stamped(60))
    check("video runs free when a peer sends no audio", free.take_due(None, 10.0).t_ms == 60)


def stage_audio(kbps: float = 24.0):
    print("\nStage 3: Opus voice codec")
    try:
        from .opus_codec import FRAME_SAMPLES, SAMPLE_RATE, OpusDecoder, OpusEncoder
        enc, dec = OpusEncoder(kbps), OpusDecoder()
    except Exception as exc:
        check("Opus available (pip install PyOgg)", False, str(exc))
        return
    t = np.arange(FRAME_SAMPLES * 50) / SAMPLE_RATE
    speech = (0.3 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    sizes, out = [], []
    for i in range(50):
        pkt = enc.encode(speech[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES])
        sizes.append(len(pkt))
        out.append(dec.decode(pkt))
    pcm = np.concatenate(out)
    check("one 20 ms frame per packet", all(o.size == FRAME_SAMPLES for o in out))
    check("decoded audio is non-silent", np.isfinite(pcm).all() and np.abs(pcm).max() > 0.01,
          f"peak {np.abs(pcm).max():.2f}")
    check("bitrate near target", np.mean(sizes) * 8 / 0.02 / 1000 < kbps * 1.6,
          f"{np.mean(sizes) * 8 / 0.02 / 1000:.1f} kbps")


def stage_codec(renderer_name: str, tracker_name: str):
    print(f"\nStage 4: codec ({tracker_name} tracker -> wire -> {renderer_name} renderer)")
    from semface.code.channels import ARKIT_INDEX, MOUTH_ARTICULATION_IDX
    from . import codec as C
    try:
        renderer = C.make_renderer(renderer_name)
    except Exception as exc:
        check(f"renderer {renderer_name} loads", False, str(exc))
        return
    sender = C.SenderCodec(C.make_tracker(tracker_name))
    receiver = C.ReceiverCodec(renderer)
    yy, xx = np.mgrid[0:480, 0:640]
    face = np.dstack([(xx // 3) % 256, (yy // 2) % 256, np.full_like(xx, 128)]).astype(np.uint8)
    t0 = time.perf_counter()
    receiver.set_reference([face] * 3)
    check("avatar built from 3 frames", receiver.ready,
          f"{(time.perf_counter() - t0) * 1000:.0f} ms")
    t0 = time.perf_counter()
    buf = sender.encode_frame(face[..., ::-1], 1000)
    check("sender produced a packet", buf is not None,
          f"{len(buf) if buf else 0} B, track {(time.perf_counter() - t0) * 1000:.0f} ms")
    if buf is None:
        return
    receiver.on_packet(buf)
    t0 = time.perf_counter()
    frame = receiver.frame_for(None)
    check("frame rendered", frame is not None and frame.ndim == 3,
          f"{frame.shape if frame is not None else None}, "
          f"{(time.perf_counter() - t0) * 1000:.0f} ms")
    art = np.zeros(len(MOUTH_ARTICULATION_IDX), np.float32)
    art[list(MOUTH_ARTICULATION_IDX).index(ARKIT_INDEX["jawOpen"])] = 1.0
    for k in range(5):
        receiver.push_mouth(1000 + 40 * k, art)
    merged = receiver.code_for(1100)
    check("audio-driven mouth merged at the playhead",
          merged is not None and merged.blend[ARKIT_INDEX["jawOpen"]] > 0.99,
          f"weight {receiver.mouth_weight:.2f}")


def main(argv=None):
    from .codec import RENDERERS, TRACKERS
    p = argparse.ArgumentParser(description="Self-test for the SemFace app")
    p.add_argument("--renderer", choices=RENDERERS, default="stub")
    p.add_argument("--tracker", choices=TRACKERS, default="synthetic")
    p.add_argument("--skip", nargs="*", default=[], choices=["protocol", "sync", "audio", "codec"])
    args = p.parse_args(argv)

    if "protocol" not in args.skip:
        stage_protocol()
    if "sync" not in args.skip:
        stage_sync()
    if "audio" not in args.skip:
        stage_audio()
    if "codec" not in args.skip:
        stage_codec(args.renderer, args.tracker)
    print()
    if _failures:
        print(f"{len(_failures)} check(s) FAILED: " + ", ".join(_failures))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
