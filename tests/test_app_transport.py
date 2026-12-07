"""SemFace app transport: bundled motion through ReceiverCodec, the video
playout clock, skipped-code counters, ClockSync, the tracked-avatar item,
ICE address filtering and the DTLS 1.2 pin.

numpy (+ aiortc for the last two). Run with pytest, or directly:

    python tests/test_app_transport.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.app import codec as C  # noqa: E402
from semface.app.media import ClockSync, MotionJitterBuffer, VideoPlayout  # noqa: E402
from semface.code import bundle as B  # noqa: E402
from semface.code import packet  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402


class CountingRenderer:
    name = "counting"

    def __init__(self):
        self.codes, self.built = [], []

    def build(self, frames):
        self.built.append(("frames", len(frames)))
        return {"n": len(frames)}

    def render(self, avatar, code):
        self.codes.append(code)
        return np.zeros((8, 8, 3), np.uint8)


class TrackedRenderer(CountingRenderer):
    def build_from_tracked(self, tracked):
        self.built.append(("tracked", tracked["shapecode"].shape))
        return {"tracked": True}


def code(t: int, v: float = 0.3) -> SemanticCode:
    return SemanticCode(t, np.full(6, v), np.full(52, v))


def packets(n: int, t0: int = 1000, step: int = 40) -> list[bytes]:
    return [packet.encode(code(t0 + i * step, 0.1 + 0.01 * i), i) for i in range(n)]


def receiver(renderer=None) -> C.ReceiverCodec:
    rc = C.ReceiverCodec(renderer or CountingRenderer())
    rc.set_reference([np.zeros((16, 16, 3), np.uint8)])
    return rc


# ── receiving bundles ────────────────────────────────────────────────────────

def test_on_message_takes_packets_and_bundles():
    rc = receiver()
    pk = packets(6)
    assert len(rc.on_message(pk[0])) == 1
    got = rc.on_message(B.encode_bundle(pk[1:4]))
    assert [c.t_ms for c in got] == [1040, 1080, 1120]
    assert rc.on_message(b"junk") == [] and rc.on_message(b"Q\x10") == []
    assert rc.received == 4 and rc.messages == 2 and rc.lost == 0
    rc.on_message(pk[5])                              # pk[4] never arrived
    assert rc.lost == 1


def test_on_message_takes_r_bundles():
    rc = receiver()
    pk = packets(7)
    got = rc.on_message(B.encode_bundle_r(pk[:3]))
    assert [c.t_ms for c in got] == [1000, 1040, 1080]
    assert len(rc.on_message(B.encode_bundle(pk[3:5]))) == 2   # 'Q' still accepted
    assert len(rc.on_message(pk[5])) == 1                      # and plain 'S'
    bad = B.encode_bundle_r(pk[6:])
    assert rc.on_message(bad[:1] + bytes([bad[1] ^ 1]) + bad[2:]) == []   # unknown tables
    assert rc.received == 6 and rc.messages == 3 and rc.lost == 0


def test_bundled_codes_play_out_at_capture_cadence():
    """A 3-code bundle arriving at once must not collapse to its last code."""
    rc = receiver()
    pl = rc.playout
    msg = B.encode_bundle(packets(3))                 # t = 1000, 1040, 1080
    codes = rc.on_message(msg)
    pl._offsets.clear(), pl._spans.clear()
    pl._base = None
    pl.note(codes[0].t_ms, codes[-1].t_ms, now_ms=5000.0)
    drawn = []
    for now in (5000.0, 5040.0, 5080.0):
        rc.frame_for(pl.playhead_t_ms(now_ms=now), slack_ms=0, only_if_changed=True)
        drawn.append(rc.last_code.t_ms)
    assert drawn == [1000, 1040, 1080]
    assert pl.delay_ms == 80
    assert rc.dropped == 0


def _simulate_bundled_call(render_ms: float, old_aim: bool = False, bundles: int = 20):
    """The client's render loop on a fake clock: 3-code bundles at 25 fps
    (one every 120 ms), each render taking render_ms, the loop polling every
    3 ms. old_aim=True is the aim before the fix (playout playhead + render
    time, 10 ms slack). Returns the receiver and each drawn code's latency."""
    from semface.app.media import render_aim
    rc = receiver()
    clock = [5000.0]
    rc.playout._now = lambda: clock[0]
    msgs = [(5000.0 + 120 * k, B.encode_bundle(packets(3, t0=1000 + 120 * k)))
            for k in range(bundles)]
    latency = []
    while msgs or clock[0] < 5000.0 + 120 * bundles:
        while msgs and msgs[0][0] <= clock[0]:
            rc.on_message(msgs.pop(0)[1])
        video = rc.playout.playhead_t_ms()
        if old_aim:
            aim, slack = (None if video is None else video + render_ms), 10.0
        else:
            aim, slack = render_aim(None, video, render_ms, rc.playout.frame_ms)
        if rc.frame_for(aim, slack, only_if_changed=True) is not None:
            clock[0] += render_ms
            latency.append(clock[0] - 4000.0 - rc.last_code.t_ms)
        else:
            clock[0] += 3.0
    return rc, latency


def test_bundled_live_loop_draws_every_code_when_the_gpu_keeps_up():
    """Measured live: the old aim never drew 1 of every 3 bundled codes."""
    old, _ = _simulate_bundled_call(33.0, old_aim=True)
    assert old.jitter.superseded >= 15
    new, latency = _simulate_bundled_call(33.0)
    assert new.playout.frame_ms == 40
    assert new.jitter.superseded == 0 and len(new.renderer.codes) == 60
    assert max(latency) <= 80 + 33 + 3            # bundle hold + render + poll


def test_slow_gpu_looks_ahead_to_the_newest_code():
    """A GPU slower than the frame rate must skip codes: aiming ahead by the
    overrun keeps it busy and shows newer ones than aiming at the playhead."""
    from semface.app.media import render_aim
    old, _ = _simulate_bundled_call(103.0, old_aim=True)
    new, latency = _simulate_bundled_call(103.0)
    assert len(new.renderer.codes) > len(old.renderer.codes)
    assert np.median(latency) < 80 + 103 + 20
    assert render_aim(None, 2000.0, 103.0, 40.0) == (2063.0, 0.0)


def test_render_aim_leads_only_for_audio():
    from semface.app.media import render_aim
    assert render_aim(1000.0, 2000.0, 33.0, 40.0) == (1033.0, 10.0)
    assert render_aim(None, 2000.0, 33.0, 40.0) == (2000.0, 0.0)
    assert render_aim(None, 2000.0, 33.0, None) == (2000.0, 0.0)
    assert render_aim(None, None, 33.0, 40.0) == (None, 0.0)


def test_slow_renderer_skips_to_the_newest_due_code():
    rc = receiver()
    for p in packets(5):
        rc.on_message(p)
    rc.frame_for(None)                                # no playhead: newest at once
    assert rc.last_code.t_ms == 1160
    assert rc.dropped == 4 and rc.jitter.superseded == 4


def test_late_reordered_code_is_counted():
    buf = MotionJitterBuffer()
    buf.put(code(100))
    buf.take_due(None, 0)
    buf.put(code(60))
    assert buf.late == 1 and len(buf) == 0


def test_playout_learns_the_least_delayed_offset():
    pl = VideoPlayout(window_s=10)
    pl.note(1000, 1000, now_ms=50_030.0)              # 30 ms in flight
    pl.note(1040, 1040, now_ms=50_050.0)              # 10 ms: the floor
    pl.note(1080, 1080, now_ms=50_110.0)              # 30 ms again
    assert pl.playhead_t_ms(now_ms=50_110.0) == pytest.approx(1100.0)


def test_playout_wraps_with_the_sender_clock():
    pl = VideoPlayout()
    pl.note(0xFFFFFFF0, 0xFFFFFFF0, now_ms=1000.0)
    pl.note(16, 16, now_ms=1032.0)
    assert pl.playhead_t_ms(now_ms=1032.0) == pytest.approx(16.0)


# ── clock offset ─────────────────────────────────────────────────────────────

def test_clock_sync_offset_and_latency():
    cs = ClockSync()
    assert cs.offset_ms is None and cs.age_ms(5) is None
    # Peer clock = ours + 5000. Ping at 100; the peer answers at its 5110; back at 120.
    cs.on_pong({"t": 100, "peer_t": 5110}, now_ms=120)
    cs.on_pong({"t": 200, "peer_t": 5260}, now_ms=300)    # slow round trip: ignored
    assert cs.rtt_ms == 20 and cs.offset_ms == 5000
    assert cs.age_ms(5_200, now_ms=300) == 100            # stamped there at our 200
    assert ClockSync.pong({"type": "ping", "t": 7}, now_ms=9) == {"type": "pong", "t": 7, "peer_t": 9}
    cs.on_pong({"t": "x"})                                # junk is ignored


# ── tracked avatar ───────────────────────────────────────────────────────────

def tracked_dict() -> dict:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:512, 0:512]
    image = np.stack([xx / 511.0, yy / 511.0, np.full_like(xx, 0.5, float)]).astype(np.float32)
    return {"image": image, "shapecode": rng.normal(0, 1, 300).astype(np.float32),
            "transform_matrix": rng.normal(0, 1, (3, 4)).astype(np.float32),
            "expcode": np.zeros(100, np.float32)}


def test_tracked_item_round_trip():
    item = C.pack_tracked_avatar(tracked_dict())
    assert C.is_tracked_item(item) and 5_000 < len(item) < 120_000
    back = C.unpack_tracked_avatar(item)
    ref = C.normalize_tracked(tracked_dict())
    assert back["image"].shape == (512, 512, 3) and back["image"].dtype == np.uint8
    assert np.abs(back["image"].astype(int) - ref["image"].astype(int)).mean() < 2
    assert np.array_equal(back["shapecode"], ref["shapecode"])
    assert np.array_equal(back["transform_matrix"], ref["transform_matrix"])
    with pytest.raises(ValueError):
        C.unpack_tracked_avatar(item[:40])
    with pytest.raises(ValueError):
        C.unpack_tracked_avatar(b"\xff\xd8 a jpeg")


def test_npz_avatar_file_loads(tmp_path):
    t = tracked_dict()
    path = tmp_path / "me_tracked.npz"
    np.savez(path, **t)
    loaded = C.load_tracked_avatar(str(path))
    assert loaded["image"].shape == (512, 512, 3) and loaded["shapecode"].shape == (300,)


def test_receiver_builds_from_tracked_when_it_can():
    jpeg = C.encode_reference_jpeg(np.zeros((32, 32, 3), np.uint8))
    items = [jpeg, C.pack_tracked_avatar(tracked_dict())]
    jpegs, tracked = C.split_reference_set(items)
    assert jpegs == [jpeg] and tracked is not None

    smart = TrackedRenderer()
    rc = C.ReceiverCodec(smart)
    rc.set_reference([C.decode_reference_jpeg(j) for j in jpegs], tracked=tracked)
    assert smart.built == [("tracked", (300,))]

    plain = CountingRenderer()                        # e.g. the stub: images only
    rc = C.ReceiverCodec(plain)
    rc.set_reference([C.decode_reference_jpeg(j) for j in jpegs], tracked=tracked)
    assert plain.built == [("frames", 1)]


def test_a_corrupt_tracked_item_falls_back_to_images():
    jpeg = C.encode_reference_jpeg(np.zeros((32, 32, 3), np.uint8))
    jpegs, tracked = C.split_reference_set([jpeg, C.TRACKED_MAGIC + b"\x01garbage"])
    assert jpegs == [jpeg] and tracked is None



def _face_like(n: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.stack([200 * x, 150 * y, 120 + 60 * np.sin(6 * x * y)], -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_reference_formats_decode_through_one_function():
    import io

    from PIL import Image, features
    rgb = _face_like()
    jpeg = C.encode_reference_image(rgb)                       # default: JPEG q90, as before
    assert jpeg[:2] == bytes([0xFF, 0xD8]) and jpeg == C.encode_reference_jpeg(rgb)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG")                       # anything PIL opens
    assert np.array_equal(C.decode_reference_jpeg(out.getvalue()), rgb)
    if features.check("avif"):
        avif = C.encode_reference_image(rgb, fmt="avif")
        back = C.decode_reference_image(avif)
        assert back.shape == rgb.shape and np.abs(back.astype(int) - rgb).mean() < 6
        big = C.encode_reference_image(np.zeros((900, 700, 3), np.uint8), max_dim=640, fmt="avif")
        assert C.decode_reference_jpeg(big).shape == (640, 498, 3)
    with pytest.raises(ValueError):
        C.decode_reference_jpeg(b"not an image")
    with pytest.raises(ValueError):
        C.encode_reference_image(rgb, fmt="gif")

# ── WebRTC plumbing (aiortc) ─────────────────────────────────────────────────

def test_ice_address_filter():
    pytest.importorskip("aiortc")
    import aioice.ice as ice

    from semface.app import peer
    try:
        peer.restrict_host_candidates(["127.0.0.1"])
        assert ice.get_host_addresses(True, False) == ["127.0.0.1"]
        peer.restrict_host_candidates(["203.0.113."])   # TEST-NET-3: matches nothing
        assert ice.get_host_addresses(True, False) == []
    finally:
        peer.restrict_host_candidates(None)
    assert ice.get_host_addresses is ice._semface_get_host_addresses


def test_dtls_is_pinned_to_1_2():
    pytest.importorskip("aiortc")
    from aiortc.rtcdtlstransport import SRTP_PROFILES, RTCCertificate

    from semface.app import peer
    from OpenSSL import SSL
    a, b = RTCCertificate.generateCertificate(), RTCCertificate.generateCertificate()
    client = SSL.Connection(a._create_ssl_context(SRTP_PROFILES))
    server = SSL.Connection(b._create_ssl_context(SRTP_PROFILES))
    client.set_connect_state()
    server.set_accept_state()
    sizes = []
    for _ in range(6):
        for conn in (client, server):
            try:
                conn.do_handshake()
            except SSL.WantReadError:
                pass
        for src, dst in ((client, server), (server, client)):
            while True:
                try:
                    data = src.bio_read(65536)
                except SSL.WantReadError:
                    break
                sizes.append(len(data))
                dst.bio_write(data)
    assert client.get_protocol_version_name() == "DTLSv1.2"
    assert max(sizes) <= 1500                         # what aiortc reads per datagram
    assert peer.DTLS1_2_VERSION == 0xFEFD


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
