"""Peer-to-peer voice (semface/app/voice_p2p.py): the 'O' message, the sender's grouping, the receiver's reordering,
waiting and concealment, and the peer's routing of 'O' messages on the motion channel."""
import numpy as np
import pytest

from semface.app import voice_p2p as V
from semface.app.opus_codec import FRAME_SAMPLES, OpusEncoder, peek_available

needs_opus = pytest.mark.skipif(peek_available() is not None, reason="Opus not available")


class _Loop:
    """call_soon_threadsafe runs at once (the tests are single-threaded)."""

    def call_soon_threadsafe(self, fn, *a):
        fn(*a)


def _tone(i: int) -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) + i * FRAME_SAMPLES
    return (0.3 * np.sin(2 * np.pi * 220 * t / 24000)).astype(np.float32)


def test_message_round_trip_and_junk():
    data = V.pack_voice(65535, 0xFFFFFFF0, [b"ab", b"cde"])
    assert V.unpack_voice(data) == [(65535, 0xFFFFFFF0, b"ab"), (0, (0xFFFFFFF0 + 20) & 0xFFFFFFFF, b"cde")]
    assert V.unpack_voice(b"S" + data[1:]) is None
    assert V.unpack_voice(data[:-1]) is None                  # truncated
    assert V.unpack_voice(data[:5]) is None


@needs_opus
def test_sender_groups_two_frames_and_splits_after_a_gap():
    sent = []
    v = V.P2PVoice("A", send=sent.append)
    v.attach(_Loop(), "pa")
    for i in range(4):                                        # 80 ms at 24 kHz in 20 ms chunks
        v.send_mic(_tone(i), 1000 + 20 * i)
    v.send_mic(_tone(4), 5000)                                # after a mute: not contiguous
    v.send_mic(_tone(5), 9000)
    msgs = [V.unpack_voice(m) for m in sent]
    assert [len(m) for m in msgs] == [2, 2, 1]                # the 5000 frame went out alone when 9000 came
    assert [f[1] for f in msgs[0] + msgs[1]] == [1000, 1020, 1040, 1060]
    assert [f[0] for m in msgs for f in m] == [0, 1, 2, 3, 4]


def _stream(n_frames: int, start_seq: int = 0, t0: int = 0) -> list:
    """Messages of 2 real Opus frames each, as P2PVoice would send them."""
    enc = OpusEncoder(24)
    out = []
    for k in range(0, n_frames, 2):
        packets = [enc.encode(_tone(k + j)) for j in range(2)]
        out.append(V.pack_voice(start_seq + k, t0 + 20 * k, packets))
    return out


@needs_opus
def test_in_order_frames_come_out_at_once():
    rx = V.VoiceReceiver()
    got = []
    for i, m in enumerate(_stream(10)):
        got += rx.feed(m, now_ms=40.0 * i)
    assert [t for t, _ in got] == list(range(0, 200, 20))
    assert all(p.size == FRAME_SAMPLES for _, p in got)
    assert rx.concealed == 0 and not rx.pending


@needs_opus
def test_a_reordered_message_is_waited_for():
    msgs = _stream(6)
    rx = V.VoiceReceiver()
    out = rx.feed(msgs[0], 0.0)
    out += rx.feed(msgs[2], 40.0)                              # overtook msgs[1]
    assert [t for t, _ in out] == [0, 20]                      # 80/100 held, waiting for 40/60
    out += rx.feed(msgs[1], 50.0)
    assert [t for t, _ in out] == [0, 20, 40, 60, 80, 100]
    assert rx.concealed == 0


@needs_opus
def test_a_lost_message_is_concealed_after_the_wait_and_a_late_copy_ignored():
    msgs = _stream(6)
    rx = V.VoiceReceiver()
    rx.feed(msgs[0], 0.0)
    assert rx.feed(msgs[2], 40.0) == []                       # held
    assert rx.drain(40.0 + rx.target_ms - 1) == []             # still waiting
    out = rx.drain(40.0 + rx.target_ms)
    assert [t for t, _ in out] == [40, 60, 80, 100]            # two concealed, then the held two
    assert rx.concealed == 2 and all(p.size == FRAME_SAMPLES for _, p in out)
    assert rx.feed(msgs[1], 200.0) == [] and rx.late == 2


@needs_opus
def test_starving_conceals_without_waiting():
    msgs = _stream(6)
    rx = V.VoiceReceiver()
    rx.feed(msgs[0], 0.0)
    out = rx.feed(msgs[2], 41.0, starving=True)
    assert [t for t, _ in out] == [40, 60, 80, 100] and rx.concealed == 2


@needs_opus
def test_long_holes_skip_and_a_restarted_sender_is_followed():
    rx = V.VoiceReceiver()
    rx.feed(_stream(2)[0], 0.0)
    far = _stream(2, start_seq=40, t0=800)[0]                  # 38 frames missing: too long for PLC
    out = rx.drain(0.0) + rx.feed(far, 900.0, starving=True)
    assert [t for t, _ in out] == [800, 820] and rx.skipped == 38 and rx.concealed == 0
    restart = _stream(4, start_seq=0, t0=5000)                 # seq back to 0: a new stream
    assert rx.feed(restart[0], 1000.0) == []                   # two late frames: could be stragglers
    assert [t for t, _ in rx.feed(restart[1], 1040.0)] == [5060]   # four in a row: followed from there


def test_jitter_allowance_follows_the_arrival_spread():
    rx = V.VoiceReceiver(decoder_factory=lambda: type("D", (), {"decode": lambda self, p: np.zeros(480)})())
    for i in range(50):                                        # steady: 40 ms apart, no spread
        rx.feed(V.pack_voice(2 * i, 40 * i, [b"x", b"y"]), now_ms=40.0 * i + 10)
    assert rx.target_ms == V.TARGET_MIN_MS
    rng = np.random.default_rng(1)
    for i in range(50, 150):                                   # up to 80 ms late
        rx.feed(V.pack_voice(2 * i, 40 * i, [b"x", b"y"]), now_ms=40.0 * i + 10 + float(rng.uniform(0, 80)))
    assert 70 <= rx.target_ms <= V.TARGET_MAX_MS


def test_peer_routes_voice_messages_beside_motion():
    import asyncio

    from semface.app.peer import NeuralPeer

    async def _sig(*a):
        pass

    async def main():                                   # aiortc wants a running loop
        peer = NeuralPeer("p1", "B", is_offerer=False, send_signal=_sig, ice_servers=[], relay_after_s=None)
        voice, motion = [], []
        peer.on_voice = lambda pid, d: voice.append((pid, d))
        peer.on_motion = lambda pid, d: motion.append((pid, d))
        msg = V.pack_voice(0, 0, [b"abc"])
        peer._on_motion_message(msg)
        peer._on_motion_message(b"S" + bytes(73))
        await peer.close()
        assert voice == [("p1", msg)] and len(motion) == 1
        assert peer.stats_rx.audio.total_bytes == len(msg) and peer.stats_rx.motion.total_bytes == 74

    asyncio.run(main())


def test_allowance_waits_for_the_face_codes():
    """Face bundles leave ~80 ms after their first code: the voice is held that much more, so no code is skipped."""
    rx = V.VoiceReceiver(decoder_factory=lambda: type("D", (), {"decode": lambda self, p: np.zeros(480)})())
    for i in range(30):
        rx.feed(V.pack_voice(2 * i, 40 * i, [b"x", b"y"]), now_ms=40.0 * i + 45)    # voice 45 ms after capture
        rx.note_face(40.0 * i + 130, 40 * i)                                        # face 130 ms after
    assert rx.target_ms == 130 - 45 + V.FACE_MARGIN_MS


def test_quiet_frames():
    assert V.is_quiet(np.zeros(480, np.float32)) and V.is_quiet(np.full(480, 0.005, np.float32))
    assert not V.is_quiet(np.full(480, 0.05, np.float32))
