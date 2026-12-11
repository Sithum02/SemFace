"""SemFace app relay routing: 'V' voice and 'M' mouth frames to the right
speaker, and the mouth landing on that speaker's face at their audio playhead.

numpy only (no Opus, aiohttp or aiortc needed). Run with pytest, or directly:

    python tests/test_app_relay.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from semface.app import _fallbacks  # noqa: E402
from semface.app import audio_relay as R  # noqa: E402
from semface.app import codec as C  # noqa: E402
from semface.app.media import AVSync  # noqa: E402
from semface.code.channels import MOUTH_ARTICULATION_IDX  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402

ART = list(MOUTH_ARTICULATION_IDX)
MOUTH = np.linspace(0.2, 0.8, C.N_ARTICULATION).astype(np.float32)


class FakeDecoder:
    """Opus stand-in: 'decodes' a payload to len(payload) samples."""
    made = 0

    def __init__(self):
        FakeDecoder.made += 1

    def decode(self, payload: bytes) -> np.ndarray:
        if payload == b"bad":
            raise ValueError("corrupt")
        return np.ones(len(payload), np.float32)


def mouth_packet(seq: int, t_ms: int, art=MOUTH) -> bytes:
    """A mouth packet in whatever format the codec decodes."""
    if C.decode_mouth is _fallbacks.decode_mouth:
        return _fallbacks.encode_mouth(t_ms=t_ms, seq=seq, articulation=art)
    from semface.code.packet import encode_mouth
    return encode_mouth(t_ms=t_ms, seq=seq, articulation=art)


def make_router():
    log = {"voice": [], "mouth": [], "rx": []}
    router = R.DownlinkRouter(
        on_voice=lambda spk, t, pcm, tr: log["voice"].append((spk, t, pcm.size, tr)),
        on_mouth=lambda spk, buf: log["mouth"].append((spk, buf)),
        on_rx=lambda spk, n: log["rx"].append((spk, n)),
        decoder_factory=FakeDecoder)
    return router, log


def test_parse_voice_frame():
    frame = R.pack_down("peerA", 7, 123456, b"opus", translated=True)
    f = R.parse_down(frame)
    assert (f.speaker, f.seq, f.t_ms, f.payload, f.translated) == ("peerA", 7, 123456, b"opus", True)
    assert R.parse_down(b"") is None
    assert R.parse_down(b"X" + frame[1:]) is None                  # unknown magic
    assert R.parse_down(frame[:R._DOWN.size + 2]) is None          # id cut short


def test_parse_mouth_frame():
    pkt = mouth_packet(3, 5000)
    assert R.parse_mouth_down(R.pack_mouth_down("peer-B", pkt)) == ("peer-B", pkt)
    assert R.parse_mouth_down(pkt) is None or R.parse_mouth_down(pkt)[1] != pkt  # no trailer
    assert R.parse_mouth_down(b"M" * 10) is None                   # too short
    assert R.parse_mouth_down(pkt + b"x" + bytes([200])) is None   # id_len past the packet


def test_framing_matches_the_server():
    """Our parsers read exactly what semface/server/protocol.py writes."""
    try:
        from semface.server import protocol as S
    except Exception as exc:                                       # server not there yet
        print(f"  (skipped: semface.server.protocol not importable: {exc})")
        return
    v = S.pack_down("abc123", 9, 777, b"opus!", True)
    f = R.parse_down(v)
    assert (f.speaker, f.seq, f.t_ms, f.payload, f.translated) == ("abc123", 9, 777, b"opus!", True)
    m = S.pack_mouth_down("abc123", S.encode_mouth(4, 888, MOUTH))
    speaker, pkt = R.parse_mouth_down(m)
    assert speaker == "abc123"
    seq, t_ms, art = C.decode_mouth(pkt)
    assert (seq, t_ms) == (4, 888) and np.allclose(art, MOUTH, atol=1 / 255 + 1e-6)


def test_voice_routed_with_a_decoder_per_stream():
    router, log = make_router()
    FakeDecoder.made = 0
    for spk, tr in (("A", False), ("A", False), ("A", True), ("B", False)):
        assert router.feed(R.pack_down(spk, 1, 1000, b"x" * 40, translated=tr)) == "voice"
    assert [v[0] for v in log["voice"]] == ["A", "A", "A", "B"]
    assert [v[3] for v in log["voice"]] == [False, False, True, False]
    assert FakeDecoder.made == 3                                   # (A,orig) (A,trans) (B,orig)
    assert router.feed(R.pack_down("A", 2, 1020, b"bad")) is None
    assert len(log["rx"]) == 4                                     # bad packet not counted


def test_mouth_routed_to_its_speaker():
    router, log = make_router()
    pkt = mouth_packet(3, 5000)
    assert router.feed(R.pack_mouth_down("B", pkt)) == "mouth"
    assert log["mouth"] == [("B", pkt)] and not log["voice"] and not log["rx"]


def test_junk_and_unhandled_frames_ignored():
    router, log = make_router()
    assert router.feed(b"") is None
    assert router.feed(b"Q" * 40) is None
    no_mouth = R.DownlinkRouter(on_voice=lambda *a: None, decoder_factory=FakeDecoder)
    assert no_mouth.feed(R.pack_mouth_down("B", mouth_packet(0, 0))) is None


def test_end_to_end_mouth_lands_on_the_right_face_at_the_playhead():
    """Relay frames -> router -> per-peer ReceiverCodec, as the client wires it."""
    codecs = {pid: C.ReceiverCodec(_fallbacks.StubRenderer(), fade_in_ms=0) for pid in "AB"}
    syncs = {pid: AVSync() for pid in "AB"}

    def on_voice(spk, t_ms, pcm, translated):
        syncs[spk].note_audio_push(t_ms, 0.0)                      # audible now

    def on_mouth(spk, buf):
        codecs[spk].on_mouth(buf)

    router = R.DownlinkRouter(on_voice, on_mouth, decoder_factory=FakeDecoder)
    cams = {pid: SemanticCode(10_000, np.zeros(6), np.full(52, 0.05)) for pid in "AB"}
    for pid in "AB":
        codecs[pid].jitter.put(cams[pid])
    # B is being translated: translated voice + mouth on the same t_ms axis
    for k in range(10):
        t = 10_000 + 20 * k
        router.feed(R.pack_down("B", k, t, b"x" * 30, translated=True))
        router.feed(R.pack_mouth_down("B", mouth_packet(k, t)))
    # A speaks untranslated: voice only
    router.feed(R.pack_down("A", 0, 10_000, b"x" * 30))

    out_b = codecs["B"].code_for(syncs["B"].playhead_t_ms())
    out_a = codecs["A"].code_for(syncs["A"].playhead_t_ms())
    assert codecs["B"].mouth_weight == 1.0
    assert np.allclose(out_b.blend[ART], MOUTH, atol=1 / 255 + 1e-3)
    assert codecs["A"].mouth_weight == 0.0 and len(codecs["A"].mouth) == 0
    assert np.allclose(out_a.blend, cams["A"].blend)


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                                   # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())


# ── enrolment bitrate: higher Opus rate until the relay has the voice ─────────

class _FakeEncoder:
    def __init__(self, kbps):
        self.bitrate_kbps = float(kbps)
        self.frames: list[float] = []      # the bitrate each frame was encoded at

    def set_bitrate(self, kbps):
        self.bitrate_kbps = float(kbps)

    def encode(self, frame):
        self.frames.append(self.bitrate_kbps)
        return b"x"


def _relay(monkeypatch, **kw):
    import types
    monkeypatch.setattr(R, "OpusEncoder", _FakeEncoder)
    r = R.AudioRelay("ws://relay", "room", "me", on_voice=lambda *a: None, **kw)
    r.loop = types.SimpleNamespace(call_soon_threadsafe=lambda *a: None)
    r.peer_id = "me"
    r.connected.set()
    return r


def _send(r, seconds):
    r.send_mic(np.zeros(int(R.SAMPLE_RATE * seconds), np.float32), 0)


def _notice(r, **ev):
    import asyncio
    import json
    asyncio.run(r._on_text(json.dumps({"type": "voice", **ev})))


def test_uplink_starts_at_the_enrolment_rate_and_drops_when_the_voice_is_final(monkeypatch):
    r = _relay(monkeypatch, bitrate_kbps=24, enrol_kbps=64)
    _send(r, 1.0)
    _notice(r, speaker="me", final=False, seconds=3.0)        # provisional: keep going
    _notice(r, speaker="someone-else", final=True, seconds=9.0)
    _send(r, 1.0)
    _notice(r, speaker="me", final=True, seconds=9.5)
    _send(r, 1.0)
    f = r._enc.frames
    assert f[:100] == [64.0] * 100 and f[100:] == [24.0] * 50


def test_without_a_notice_the_enrolment_rate_ends_after_its_limit_and_restarts_on_reconnect(monkeypatch):
    r = _relay(monkeypatch, bitrate_kbps=16, enrol_kbps=64, enrol_max_s=2.0)
    _send(r, 3.0)
    assert r._enc.frames[:100] == [64.0] * 100 and set(r._enc.frames[101:]) == {16.0}
    r._begin_enrolment()                       # a new connection to the relay
    _send(r, 0.2)
    assert r._enc.frames[-10:] == [64.0] * 10


def test_enrolment_rate_off_or_not_higher_keeps_one_rate(monkeypatch):
    for kw in ({"enrol_kbps": None}, {"enrol_kbps": 0}, {"enrol_kbps": 20}):
        r = _relay(monkeypatch, bitrate_kbps=24, **kw)
        _send(r, 1.0)
        _notice(r, speaker="me", final=True, seconds=9.0)
        _send(r, 0.2)
        assert set(r._enc.frames) == {24.0}
