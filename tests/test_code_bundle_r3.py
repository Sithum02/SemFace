"""'R' bundles with layout-3 tables (idea A: mid/side + partner and own-change contexts for the blend, coarser
pose steps). The blend must stay byte-exact; the pose comes back rounded to the tables' steps (r_received).

numpy only. Run with pytest, or directly:

    python tests/test_code_bundle_r3.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.code import bundle as B  # noqa: E402
from semface.code import packet  # noqa: E402
from semface.code import static_coder as sc  # noqa: E402
from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402
from test_code_bundle_r import packets, smooth_codes  # noqa: E402

POSE_DIV = [10, 10, 10, 8, 8, 8]


def lr_pairs() -> list[tuple[int, int]]:
    out = []
    for name, i in ARKIT_INDEX.items():
        if name.endswith("Left") and name[:-4] + "Right" in ARKIT_INDEX:
            out.append((i, ARKIT_INDEX[name[:-4] + "Right"]))
    return out


def meta(pose_div=POSE_DIV) -> dict:
    order = list(np.random.default_rng(3).permutation(52))
    partner = [-1] * 52
    for k in range(1, 52):
        if k % 3:                                    # every channel but each third one has a partner
            partner[order[k]] = order[k - 1 - (k % 2)] if k > 1 else order[0]
    return {"layout": 3, "pose_div": pose_div, "ms_pairs": lr_pairs(), "order": order, "partner": partner}


def fitted(pose_div=POSE_DIV, seeds=range(4)) -> sc.MotionTables:
    counts = sc.CountTables(meta(pose_div))
    for seed in seeds:
        pk = packets(smooth_codes(60, seed=seed))
        for phase in range(3):
            for i in range(phase, len(pk), 3):
                B.count_bundle_r(pk[i:i + 3], counts)
    return sc.fit_tables(counts, info="test")


T3 = fitted()


def rt(pkts, T=T3):
    msg = B.encode_bundle_r(pkts, T)
    assert msg[:1] == b"R" and msg[1] == T.tag
    return B.decode_bundle_r(msg, T)


def blend_and_rest(p: bytes) -> bytes:
    """Everything but the pose."""
    return p[:packet.HEADER_SIZE] + p[packet.HEADER_SIZE + 12:]


def test_mid_side_is_exact():
    rng = random.Random(0)
    pairs = lr_pairs()
    for _ in range(300):
        x = [rng.randint(0, 4095) for _ in range(52)]
        q = B._ms_forward(x, pairs)
        assert B._ms_inverse(q, pairs) == x
    assert B._ms_forward([3] * 52, pairs) != [3] * 52 or not pairs


@pytest.mark.parametrize("n", [1, 2, 3, 5, 25])
def test_blend_exact_pose_rounded(n):
    pkts = packets(smooth_codes(n, seed=7))
    back = rt(pkts)
    assert back == B.r_received(pkts, T3)
    assert [blend_and_rest(p) for p in back] == [blend_and_rest(p) for p in pkts]
    for a, b in zip(pkts, back):
        pa = np.frombuffer(a, "<i2", 6, packet.HEADER_SIZE).astype(int)
        pb = np.frombuffer(b, "<i2", 6, packet.HEADER_SIZE).astype(int)
        assert np.all(np.abs(pa - pb) <= np.array(POSE_DIV) // 2)
        assert np.all(pb % np.array(POSE_DIV) == 0)


def test_pose_div_one_is_lossless():
    T = fitted(pose_div=[1] * 6, seeds=range(2))
    pkts = packets(smooth_codes(9, seed=11))
    assert rt(pkts, T) == pkts
    assert B.r_received(pkts, T) == pkts


def test_no_face_residual_bit_depth_mix_and_extremes():
    codes = smooth_codes(9, n_res=3, seed=5)
    codes[2] = SemanticCode.empty(codes[2].t_ms)
    pkts = packets(codes[:5]) + [packet.encode(c, 5 + i, blend_bits=6) for i, c in enumerate(codes[5:7])] \
        + [packet.encode(c, 7 + i, blend_bits=12) for i, c in enumerate(codes[7:])]
    assert rt(pkts) == B.r_received(pkts, T3)
    lo = SemanticCode(0, np.array([-327.68, -327, -327, -2, -2, -8]), np.zeros(52))
    hi = SemanticCode(40, np.array([327.67, 327, 327, 1.99, 1.99, 7.99]), np.ones(52))
    pkts = packets([lo, hi, lo, hi, hi, lo])
    assert rt(pkts) == B.r_received(pkts, T3)


def test_random_streams_round_trip():
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = int(rng.integers(1, 12))
        codes = [SemanticCode(40 * i, rng.normal(0, [30, 30, 30, 0.5, 0.5, 2], 6),
                              np.clip(rng.normal(0.1, 0.3, 52), 0, 1)) for i in range(n)]
        bits = int(rng.choice([6, 8]))
        pkts = packets(codes, seq0=int(rng.integers(0, 65536)) & 0xFFF0, bits=bits)
        assert rt(pkts) == B.r_received(pkts, T3), trial


def test_saves_bits_against_layout_2_on_the_same_data():
    counts2 = sc.CountTables()
    for seed in range(4):
        pk = packets(smooth_codes(60, seed=seed))
        for phase in range(3):
            for i in range(phase, len(pk), 3):
                B.count_bundle_r(pk[i:i + 3], counts2)
    T2 = sc.fit_tables(counts2)
    pkts = packets(smooth_codes(90, seed=99))
    size = {name: sum(len(B.encode_bundle_r(pkts[i:i + 3], T)) for i in range(0, 90, 3))
            for name, T in (("r2", T2), ("r3", T3))}
    assert size["r3"] < size["r2"], size


def test_save_load_keeps_tag_and_transform(tmp_path):
    path = T3.save(tmp_path / "motion_r3.npz")
    T = sc.MotionTables.load(path)
    assert (T.tag, T.layout, T.pose_div, T.ms_pairs, T.order, T.partner) == \
        (T3.tag, 3, POSE_DIV, T3.ms_pairs, T3.order, T3.partner)
    pkts = packets(smooth_codes(6, seed=2))
    assert B.decode_bundle_r(B.encode_bundle_r(pkts, T3), T) == B.r_received(pkts, T3)


def test_layout_2_tags_unchanged():
    tags = {p.name: sc.MotionTables.load(p).tag for p in sc.TABLES_DIR.glob("motion_r[12].npz")}
    assert tags == {"motion_r1.npz": 88, "motion_r2.npz": 167}


def test_bad_transforms_are_refused():
    m = meta()
    c = m["order"][0]
    bad = dict(m, partner=[m["order"][5] if i == c else -1 for i in range(52)])     # partner coded later
    with pytest.raises(ValueError):
        sc.CountTables(bad)
    with pytest.raises(ValueError):
        sc.CountTables(dict(m, ms_pairs=[(1, 2), (2, 3)]))
    with pytest.raises(ValueError):
        sc.CountTables(dict(m, order=list(range(51)) + [50]))
    with pytest.raises(ValueError):
        sc.CountTables(dict(m, pose_div=[0, 1, 1, 1, 1, 1]))
    with pytest.raises(ValueError):
        sc.CountTables({"layout": 2, "pose_div": POSE_DIV})


def test_random_corruption_only_ever_raises_value_error():
    rng = random.Random(4)
    pkts = packets(smooth_codes(5, seed=3))
    msg = bytearray(B.encode_bundle_r(pkts, T3))
    for _ in range(400):
        m = bytearray(msg)
        for _ in range(rng.randint(1, 4)):
            m[rng.randrange(B.BUNDLE_HEADER_SIZE, len(m))] = rng.randrange(256)
        m = m[:rng.randint(B.BUNDLE_HEADER_SIZE, len(m))] if rng.random() < 0.3 else m
        try:
            got = B.decode_bundle_r(bytes(m), T3)
        except ValueError:
            continue
        for p in got:
            B._split_packet(p)                       # anything decoded is a well-formed packet


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
