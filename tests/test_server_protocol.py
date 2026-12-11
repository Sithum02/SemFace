"""Relay wire format: 'U'/'V'/'M' packets and caption messages (no network, no models).

Run: python -m pytest tests/test_server_protocol.py   or   python tests/test_server_protocol.py
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from semface.server import protocol as P


def test_up_round_trip_and_layout():
    data = P.pack_up(65537, 2**32 + 5, b"opus!")  # seq and t_ms wrap into u16 / u32
    assert data[:8] == struct.pack("<BBHI", ord("U"), 1, 1, 5)  # exactly the app's _UP header
    pkt = P.unpack_up(data)
    assert (pkt.seq, pkt.t_ms, pkt.payload) == (1, 5, b"opus!")


def test_up_rejects_other_packets():
    for bad in (b"", b"U\x01\x00", P.pack_down("a", 1, 2, b"x", True), b"U\x02" + b"\x00" * 6 + b"x"):
        try:
            P.unpack_up(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_down_round_trip_matches_app_parser():
    data = P.pack_down("Ålice-7", 513, 123456789, b"\x01\x02\x03", translated=True)
    # what fomm_conference/audio_relay.py AudioRelay._on_down does
    _, _, flags, id_len, seq, t_ms = struct.unpack_from("<BBBBHI", data)
    start = 10 + id_len
    assert data[10:start].decode() == "Ålice-7" and flags & 1 and seq == 513 and t_ms == 123456789
    assert data[start:] == b"\x01\x02\x03"
    pkt = P.unpack_down(data)
    assert pkt == P.DownPacket("Ålice-7", 513, 123456789, True, b"\x01\x02\x03")
    assert not P.unpack_down(P.pack_down("b", 0, 0, b"z", translated=False)).translated


def test_mouth_round_trip_with_speaker_trailer():
    art = np.linspace(0, 1, P.N_ARTICULATION, dtype=np.float32)
    packet = P.encode_mouth(9, 4_000_000_123, art)
    assert len(packet) == P.MOUTH_PACKET_SIZE == 30 and packet[:1] == b"M"
    msg = P.pack_mouth_down("peer-42", packet)
    assert msg[0] != ord("V")  # the unmodified conference app ignores it
    peer, bare = P.unpack_mouth_down(msg)
    assert peer == "peer-42" and bare == packet
    seq, t_ms, got = P.decode_mouth(bare)
    assert (seq, t_ms) == (9, 4_000_000_123) and np.allclose(got, art, atol=1 / 255)
    seq2, t2, got2 = P.decode_mouth(msg)  # a plain decoder reading the whole message still works
    assert (seq2, t2) == (9, 4_000_000_123) and np.allclose(got2, art, atol=1 / 255)


def test_mouth_matches_shared_packet_module_when_present():
    try:
        from semface.code import packet
    except ImportError:
        return
    art = np.random.default_rng(0).random(P.N_ARTICULATION).astype(np.float32)
    ours = P.encode_mouth(3, 777, art)
    theirs = packet.encode_mouth(t_ms=777, seq=3, articulation=art)
    assert ours == theirs
    decoded = packet.decode_mouth(P.pack_mouth_down("x", ours))
    assert (decoded.seq, decoded.t_ms) == (3, 777)


def test_t_ms_arithmetic_wraps():
    assert P.diff_t_ms(5, 2**32 - 5) == 10
    assert P.diff_t_ms(2**32 - 5, 5) == -10
    assert P.add_t_ms(2**32 - 10, 30) == 20


def test_caption_messages():
    msg = P.msg_caption("text", "A", 3, "hola a todos", "hello everyone", "es", t_ms=2**32 + 1)
    assert msg == {"type": "text", "speaker": "A", "utterance": 3, "target_text": "hola a todos",
                   "source_text": "hello everyone", "lang": "es", "t_ms": 1}
    assert P.msg_caption("utterance_end", "A", 3, "x", "y", "es")["type"] == "utterance_end"
    assert P.parse_json('{"type": "configure", "hear": "fr"}') == {"type": "configure", "hear": "fr"}
    assert P.parse_json("[1, 2]") is None and P.parse_json(b"\xff") is None


if __name__ == "__main__":
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)


def test_voice_notice_tells_the_speaker_their_voice_is_ready():
    from semface.server.protocol import msg_voice
    assert msg_voice("p1", True, 9.4567) == {"type": "voice", "speaker": "p1", "final": True, "seconds": 9.46}
    assert msg_voice("p1", False, 3)["final"] is False
