"""'R' motion bundles (semface/code/bundle.py + static_coder.py): byte-exact
round trips against 'Q', each bundle decoding on its own, malformed input,
backward compatibility and the shipped tables.

numpy only. Run with pytest, or directly:

    python tests/test_code_bundle_r.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.code import bundle as B  # noqa: E402
from semface.code import packet  # noqa: E402
from semface.code import static_coder as sc  # noqa: E402
from semface.code.semantic_code import FLAG_KEYFRAME, SemanticCode  # noqa: E402


def smooth_codes(n: int, t0: int = 1000, step: int = 40, seed: int = 0, n_res: int = 0) -> list[SemanticCode]:
    """A slowly moving, neutral-calibrated face: most blendshapes near 0."""
    rng = np.random.default_rng(seed)
    pose = np.array([2.0, 5.0, -1.0, 0.03, 0.2, -0.7]) + np.cumsum(
        rng.normal(0, [0.3, 0.3, 0.2, 2e-4, 2e-4, 1e-3], (n, 6)), axis=0)
    blend = np.clip(np.cumsum(rng.normal(0, 0.01, (n, 52)), axis=0), 0, 1)
    blend[:, 20:] = 0.0
    res = rng.normal(0, 1, (n, n_res))
    return [SemanticCode(t0 + i * step, pose[i], blend[i], res[i], flags=FLAG_KEYFRAME if i == 0 else 0)
            for i in range(n)]


def packets(codes, seq0: int = 0, bits: int = 8) -> list[bytes]:
    return [packet.encode(c, seq0 + i, blend_bits=bits) for i, c in enumerate(codes)]


def rt(pkts):
    msg = B.encode_bundle_r(pkts)
    assert msg[:1] == b"R"
    return B.decode_bundle_r(msg)


def received(pkts, tables=None):
    """What 'R' gives back: the packets, with the pose rounded to the tables' steps (layout 3, the default since
    25 Dec; layout 2 tables give the packets back byte for byte)."""
    return B.r_received(pkts, tables)


T2 = sc.MotionTables.load(sc.TABLES_DIR / "motion_r2.npz")


# ── round trips ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 5, 25])
def test_round_trip_is_byte_exact_and_matches_q(n):
    pkts = packets(smooth_codes(n))
    back = rt(pkts)
    assert back == received(pkts)
    assert B.decode_bundle(B.encode_bundle(pkts)) == pkts           # what 'Q' gives
    assert B.decode_bundle_r(B.encode_bundle_r(pkts, T2), T2) == pkts   # layout 2: byte-exact


def test_r_is_much_smaller_than_q():
    pkts = packets(smooth_codes(30))
    for n in (1, 3, 5):
        q = sum(B.bundle_sizes(pkts, n, fmt="Q"))
        r = sum(B.bundle_sizes(pkts, n, fmt="R"))
        assert r < 0.75 * q, (n, q, r)


def test_no_face_residual_and_bit_depth_mix():
    codes = smooth_codes(9, n_res=3)
    codes[2] = SemanticCode.empty(codes[2].t_ms)                # face lost mid-bundle
    codes[3] = SemanticCode.empty(codes[3].t_ms)
    pkts = packets(codes[:5]) + [packet.encode(c, 5 + i, blend_bits=6) for i, c in enumerate(codes[5:7])] \
        + [packet.encode(c, 7 + i, blend_bits=12) for i, c in enumerate(codes[7:])]
    assert rt(pkts) == received(pkts)


def test_large_jumps_and_extremes_survive():
    lo = SemanticCode(0, np.array([-327.68, -327, -327, -2, -2, -8]), np.zeros(52))
    hi = SemanticCode(40, np.array([327.67, 327, 327, 1.99, 1.99, 7.99]), np.ones(52))
    pkts = packets([lo, hi, lo, hi, hi, lo])                    # second-order residuals ~ 3 x 65535
    assert rt(pkts) == received(pkts)
    pkts = packets([hi, lo, hi], bits=15)
    assert rt(pkts) == received(pkts)


def test_odd_timestamps_and_wraps():
    codes = smooth_codes(6, t0=0xFFFFFFFF - 50)
    steps = [0, 40, 0, 7000, 1, 0x7FFFFFFF]                     # repeats, jumps, huge dt
    t = codes[0].t_ms
    for c, s in zip(codes, steps):
        t = (t + s) & 0xFFFFFFFF
        c.t_ms = t
    codes[3].t_ms = (codes[2].t_ms - 300) & 0xFFFFFFFF             # time going back
    pkts = packets(codes, seq0=0xFFFD)
    back = rt(pkts)
    assert back == received(pkts)
    assert [packet.decode(p)[0] for p in back] == [0xFFFD, 0xFFFE, 0xFFFF, 0, 1, 2]


def test_still_face_stream_ending_in_zero_bytes():
    """A face that does not move codes as a run of likely 0-bits, which the
    coder writes as zero bytes; they are stripped and the decoder reads them
    back past the end (found on uncalibrated d13 codes)."""
    c = smooth_codes(1, n_res=0)[0]
    codes = [SemanticCode(1000 + 40 * i, c.pose, c.blend) for i in range(25)]
    pkts = packets(codes)
    for n in (2, 3, 5, 25):
        msg = B.encode_bundle_r(pkts[:n])
        assert B.decode_bundle_r(msg) == received(pkts[:n])
    assert len(B.encode_bundle_r(pkts)) < len(B.encode_bundle_r(pkts[:1])) + 25


def test_r_falls_back_to_q_when_q_is_smaller():
    """Codes far from the fitted statistics (mid-range blendshapes that jump
    between frames) can cost more in 'R'; the sender then sends 'Q'."""
    rng = np.random.default_rng(2)
    codes = [SemanticCode(1000 + 40 * i, np.zeros(6), np.full(52, 0.5) if i % 2 else rng.random(52))
             for i in range(3)]
    pkts = packets(codes)
    q, r = B.pack_packets(pkts, "Q"), B.encode_bundle_r(pkts)
    sent = B.pack_packets(pkts, "R")
    assert len(sent) == min(len(q), len(r)) and B.split_message(sent) == pkts


def test_random_streams_round_trip():
    rng = np.random.default_rng(3)
    for trial in range(40):
        n = int(rng.integers(1, 8))
        codes = smooth_codes(n, seed=trial, n_res=int(rng.integers(0, 3)))
        for c in codes:
            if rng.random() < 0.15:
                c.flags = 1                                     # no face
            if rng.random() < 0.3:
                c.blend = rng.random(52)                        # wild expression
        bits = int(rng.choice([8, 8, 8, 4, 10]))
        pkts = packets(codes, seq0=int(rng.integers(0, 65536)) if trial % 2 else 0, bits=bits)
        assert rt(pkts) == received(pkts)


# ── each bundle on its own ───────────────────────────────────────────────────

def test_bundles_decode_alone_in_any_order_with_losses():
    codes = smooth_codes(40)
    for i in (11, 12, 25):
        codes[i] = SemanticCode.empty(codes[i].t_ms)
    pkts = packets(codes)
    bundler = B.Bundler(3, fmt="R")
    msgs = [m for p in pkts for m in bundler.add(p)]
    last = bundler.flush()
    if last is not None:
        msgs.append(last)
    expected = {}
    for m in msgs:
        for p in B.split_message(m):
            expected[packet.decode(p)[0]] = p
    assert sorted(expected) == list(range(40))
    order = list(range(len(msgs)))
    random.Random(5).shuffle(order)
    kept = order[::2]                                           # half of them lost
    for i in kept:
        for p in B.split_message(msgs[i]):                      # fresh decode, nothing shared
            assert p == expected[packet.decode(p)[0]]


def test_bundler_r_groups_like_q():
    codes = smooth_codes(20, step=40)
    codes[7] = SemanticCode.empty(codes[7].t_ms)
    pkts = packets(codes)

    def groups(fmt):
        b, out = B.Bundler(3, fmt=fmt), []
        for p in pkts:
            out += [B.split_message(m) for m in b.add(p)]
        return out

    def seqs(gs):
        return [[packet.decode(p)[0] for p in g] for g in gs]
    assert seqs(groups("R")) == seqs(groups("Q"))


def test_bundler_r_wraps_lone_packets_when_smaller():
    pkts = packets(smooth_codes(3))
    b = B.Bundler(1, fmt="R")
    msg = b.add(pkts[0])[0]
    assert msg[:1] == b"R" and len(msg) < len(pkts[0]) // 2
    nf = packet.encode(SemanticCode.empty(2000), 1)
    assert b.add(nf) == [nf]                                    # a 10 B no-face packet stays as it is
    with pytest.raises(ValueError):
        B.Bundler(3, fmt="X")


# ── malformed input ──────────────────────────────────────────────────────────

def test_short_and_malformed_headers_raise():
    msg = B.encode_bundle_r(packets(smooth_codes(4)))
    for cut in range(B.BUNDLE_HEADER_SIZE):
        with pytest.raises(ValueError):
            B.decode_bundle_r(msg[:cut])
    with pytest.raises(ValueError):                             # tables we do not have
        B.decode_bundle_r(msg[:1] + bytes([(msg[1] + 1) & 0xFF]) + msg[2:])
    with pytest.raises(ValueError):                             # count 0
        B.decode_bundle_r(msg[:2] + b"\0" + msg[3:])
    with pytest.raises(ValueError):
        B.decode_bundle_r(b"Q" + msg[1:])


def test_truncated_stream_never_crashes():
    """A cut stream reads as zeros past its end: it raises ValueError or,
    rarely, gives well-formed packets (datachannel messages arrive whole and
    DTLS authenticates them, so this guards against bugs, not the network)."""
    msg = B.encode_bundle_r(packets(smooth_codes(5)))
    raised = 0
    for cut in range(B.BUNDLE_HEADER_SIZE, len(msg)):
        try:
            out = B.decode_bundle_r(msg[:cut])
        except ValueError:
            raised += 1
            continue
        assert len(out) == 5
        for p in out:
            packet.decode(p)
    assert raised > 0


def test_random_corruption_only_ever_raises_value_error():
    rng = np.random.default_rng(1)
    codes = smooth_codes(5, n_res=1)
    codes[3] = SemanticCode.empty(codes[3].t_ms)
    msg = bytearray(B.encode_bundle_r(packets(codes)))
    for _ in range(400):
        bad = bytearray(msg)
        for i in rng.integers(2, len(bad), 3):
            bad[i] = int(rng.integers(0, 256))
        if rng.random() < 0.3:
            bad += bytes(rng.integers(0, 256, int(rng.integers(1, 40)), dtype=np.uint8))
        try:
            out = B.decode_bundle_r(bytes(bad))
        except ValueError:
            continue
        for p in out:                                           # if it parses, the packets do too
            packet.decode(p)


def test_encoder_rejects_what_q_rejects():
    pkts = packets(smooth_codes(3))
    with pytest.raises(ValueError):
        B.encode_bundle_r([])
    with pytest.raises(ValueError):
        B.encode_bundle_r([pkts[0], pkts[2]])                  # seq gap
    with pytest.raises(ValueError):
        B.encode_bundle_r([pkts[0][:-1]])


# ── backward compatibility ───────────────────────────────────────────────────

def test_split_message_takes_s_q_and_r():
    pkts = packets(smooth_codes(3))
    assert B.split_message(pkts[0]) == [pkts[0]]
    assert B.split_message(B.encode_bundle(pkts)) == pkts
    assert B.split_message(B.encode_bundle(pkts, delta=False)) == pkts
    assert B.split_message(B.encode_bundle_r(pkts)) == received(pkts)
    assert all(B.is_bundle(m) for m in (B.encode_bundle(pkts), B.encode_bundle_r(pkts)))
    with pytest.raises(ValueError):
        B.split_message(b"X123")


def test_to_legacy_recodes_r_as_q():
    pkts = packets(smooth_codes(3))
    r = B.encode_bundle_r(pkts)
    q = B.to_legacy(r)
    assert q[:1] == b"Q" and q == B.encode_bundle(received(pkts))
    assert B.to_legacy(pkts[0]) == pkts[0] and B.to_legacy(q) == q
    lone = B.encode_bundle_r(pkts[:1])
    assert B.to_legacy(lone) == received(pkts[:1])[0]           # one packet: plain 'S'


def test_q_bundler_unchanged():
    pkts = packets(smooth_codes(4))
    b = B.Bundler(1)
    assert b.fmt == "Q" and b.add(pkts[0]) == [pkts[0]]
    b = B.Bundler(3)
    assert b.add(pkts[0]) == [] and b.add(pkts[1]) == []
    assert b.add(pkts[2]) == [B.encode_bundle(pkts[:3])]


# ── coder and tables ─────────────────────────────────────────────────────────

def test_int_binarisation_round_trip_with_escapes():
    rng = np.random.default_rng(0)
    lut = sc.make_lut()
    row = lut[rng.integers(0, 256, 2 + sc.K_BLEND)].tolist()
    vals = [0, 1, -1, 4, 5, 255, 256, -257, 32767, -65535, 2 ** 31, -(2 ** 32)] \
        + rng.integers(-300, 300, 200).tolist()
    enc = sc.StaticEncoder()
    for v in vals:
        sc.put_int(enc, row, v, sc.K_BLEND)
    data = enc.finish()
    dec = sc.StaticDecoder(data)
    assert [sc.get_int(dec, row, sc.K_BLEND) for v in vals] == vals
    assert sc.StaticEncoder().finish() == b""                   # nothing coded, nothing sent
    for a in range(1, 5000):
        b = sc.bucket_of(a)
        assert sc.BUCKET_LO[b] <= a < sc.BUCKET_LO[b + 1]
        assert sc.BUCKET_LO[b + 1] - sc.BUCKET_LO[b] == 1 << sc.BUCKET_EB[b]


def test_shipped_tables_are_small_and_consistent():
    path = sc.DEFAULT_TABLES
    assert path.is_file() and path.stat().st_size < (8192 if sc.MotionTables.load(path).layout == 2 else 100_000)
    T = sc.load_tables()
    assert T.tag == sc.MotionTables.load(path).tag
    assert B.encode_bundle_r(packets(smooth_codes(2)))[1] == T.tag
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert not any(p in gi for p in ("*.npz", "semface/", "semface/code/tables/", "tables/"))


def test_every_shipped_table_set_decodes_by_tag():
    known = sc.known_tables()
    assert len(known) >= 2                                      # the legacy set and the default
    assert sc.load_tables().tag in known and sc.load_tables(str(sc.LEGACY_TABLES)).tag in known
    for path in sorted(sc.TABLES_DIR.glob("motion_r*.npz")):
        assert path.stat().st_size < (8192 if sc.MotionTables.load(path).layout == 2 else 100_000)
    pkts = packets(smooth_codes(6, seed=3))
    for tag, T in known.items():
        msg = B.encode_bundle_r(pkts[:3], T)
        got = received(pkts[:3], T)
        assert msg[1] == tag and B.decode_bundle_r(msg) == got and B.split_message(msg) == got
        for U in known.values():                                # re-coding for a peer with other tables
            out = B.recode_r(msg, U)
            assert B.split_message(out) == (received(got, U) if out[:1] == b"R" and out[1] != tag else got)
            assert out[:1] != b"R" or out[1] == U.tag
    assert B.recode_r(b"Q-not-an-R-message", sc.load_tables()) == b"Q-not-an-R-message"


def test_call_client_codes_each_peer_with_tables_it_holds():
    """New clients send 'R' with the default tables to new peers, with the legacy tables to a pre-10-Dec peer
    (which announces only motion_tables), and 'Q' to a peer without 'R'; their hello lets an old peer send 'R'."""
    from semface.app import client as C
    new, old = sc.load_tables().tag, sc.load_tables(str(sc.LEGACY_TABLES)).tag
    assert new != old
    app = C.ConferenceApp.__new__(C.ConferenceApp)
    app._motion_tag, app._motion_known, app._motion_hello_tag = new, sc.known_tables(), old
    app.recorder = None
    app.loop = type("Loop", (), {"call_soon_threadsafe": lambda self, f, *a: f(*a)})()
    got = {}
    app.peers = {p: type("Peer", (), {"send_motion": lambda self, m, p=p: got.setdefault(p, []).append(m)})()
                 for p in ("new", "old", "q")}
    hellos = {"new": {"motion_formats": ["S", "Q", "R"], "motion_tables": old, "motion_tables_known": [new, old]},
              "old": {"motion_formats": ["S", "Q", "R"], "motion_tables": old},
              "q": {"motion_formats": ["S", "Q"]}}
    app.remotes = {}
    for p, hello in hellos.items():
        r = C.RemoteState.__new__(C.RemoteState)
        r.motion_tag = app._pick_motion_tag(hello)
        r.motion_r = r.motion_tag is not None
        app.remotes[p] = r
    assert [app.remotes[p].motion_tag for p in ("new", "old", "q")] == [new, old, None]
    assert app._pick_motion_tag({"motion_formats": ["R"], "motion_tables_known": [250]}) is None   # nothing shared
    assert app._pick_motion_tag({"motion_formats": ["R"], "motion_tables": 250}) is None

    pkts = packets(smooth_codes(3, seed=5))
    msg = B.pack_packets(pkts, "R")                             # what our Bundler makes
    assert msg[:1] == b"R" and msg[1] == new
    app._broadcast_motion(msg)
    assert got["new"] == [msg]
    assert got["old"][0][1] == old or got["old"][0][:1] != b"R"
    assert got["q"][0][:1] != b"R"
    for p in got:
        assert B.split_message(got[p][0]) == received(pkts)


def test_fitting_from_counts_round_trips(tmp_path):
    counts = sc.CountTables()
    for seed in range(4):
        B.count_bundle_r(packets(smooth_codes(3, seed=seed)), counts)
    T = sc.fit_tables(counts, info="test")
    p = T.save(tmp_path / "t.npz")
    T2 = sc.MotionTables.load(p)
    assert T2.tag == T.tag and T2.info == "test"
    pkts = packets(smooth_codes(5, seed=9))
    msg = B.encode_bundle_r(pkts, T2)
    assert B.decode_bundle_r(msg, T) == pkts
    if T.tag not in sc.known_tables():
        with pytest.raises(ValueError):
            B.decode_bundle_r(msg)                              # tables nobody ships: refused
    other = next(U for U in sc.known_tables().values() if U.tag != T.tag)
    with pytest.raises(ValueError):
        B.decode_bundle_r(msg, other)                           # other tables given: refused


def test_fit_tool_on_a_synthetic_clip(tmp_path):
    import fit_motion_tables as F
    from semface.code.sequence import save_npz
    codes = smooth_codes(60)
    codes[30] = SemanticCode.empty(codes[30].t_ms)
    path = save_npz(tmp_path / "clip.npz", codes, fps=25.0)
    pk = F.clip_packets(str(path))
    assert len(pk) == 60
    T = F.fit([pk[:40]])
    m = F.measure(pk[40:], 3, "R", T)
    q = F.measure(pk[40:], 3, "Q")
    assert m["bits_per_code"] < q["bits_per_code"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
