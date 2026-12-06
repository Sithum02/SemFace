import json

import numpy as np
import pytest

from semface.code import ARKIT_INDEX
from semface.code.sequence import CodeArrays
from tools.compare_metrics import (ARCFACE_DST, fidelity_summary, fidelity_table, five_points,
                                   similarity_transform)
from tools.demo_video import HEADER, PANEL, compose, enrol, fidelity, pick_vvc, semface_budget
from tools.vvc_anchor import QP_RANGE, VvcAnchor, match_qp, with_intra_split


def test_fidelity_gain_and_corr():
    rng = np.random.default_rng(0)
    T = 200
    cam_pose = np.zeros((T, 6), np.float32)
    cam_pose[:, 0] = rng.normal(0, 10, T)
    cam_blend = np.zeros((T, 52), np.float32)
    j = ARKIT_INDEX["jawOpen"]
    cam_blend[:, j] = rng.uniform(0, 0.4, T)
    ren_pose, ren_blend = cam_pose * 0.8, cam_blend * 0.5
    ok = np.ones(T, bool)
    f = fidelity(cam_pose, cam_blend, ren_pose, ren_blend, ok)
    assert abs(f["yaw"]["gain"] - 0.8) < 1e-3 and f["yaw"]["corr"] > 0.999
    assert abs(f["jawOpen"]["gain"] - 0.5) < 1e-3
    assert "pitch" not in f and "mouthPucker" not in f            # channels that never move are skipped


def test_enrol_picks_neutral_frame_in_window():
    T = 100
    t_ms = np.arange(T) * 100
    pose = np.zeros((T, 6), np.float32)
    pose[:, 0] = 20.0
    pose[30, 0] = 0.0                                             # the frontal frame at 3 s
    blend = np.full((T, 52), 0.2, np.float32)
    arr = CodeArrays(t_ms, pose, blend, np.zeros(T, np.uint8), 10.0)
    idx, cal = enrol(arr)
    assert idx == 30
    assert np.allclose(cal.neutral, 0.2)


# ── equal-rate VVC: the QP search against a fake encoder ────────────────────

def fake_bits(q: int, scale: float = 1.0) -> int:
    """Codec-like rate: an I-frame part and a part that halves every 6 QP."""
    return int(scale * (20_000 * 2 ** (-q / 6) * 50 + 8_000 * 2 ** (-q / 8)))


class FakeEncoder:
    def __init__(self, fn=fake_bits):
        self.fn, self.calls, self.batches = fn, [], 0

    def __call__(self, qps):
        self.batches += 1
        self.calls += list(qps)
        return {q: self.fn(q) for q in qps}


def brute_force(target: int, lo: int, hi: int, fn=fake_bits) -> int:
    reach = [q for q in range(lo, hi + 1) if fn(q) >= target]
    return max(reach) if reach else lo


@pytest.mark.parametrize("parallel", [1, 3, 4])
@pytest.mark.parametrize("q_true", [14, 30, 41, 55, 62])
def test_match_qp_finds_closest_rate_not_below(parallel, q_true):
    target = fake_bits(q_true) - 1                     # q_true reaches it, q_true + 1 does not
    enc = FakeEncoder()
    m = match_qp(enc, target, QP_RANGE, parallel)
    assert m.qp == q_true == brute_force(target, *QP_RANGE)
    assert m.bits >= target and not m.floor and not m.under
    assert len(set(enc.calls)) == len(enc.calls)        # never encodes a QP twice
    assert len(enc.calls) <= 4 * 7                      # a search, not a sweep of all 52 QPs


@pytest.mark.parametrize("guess", [40, 41, 43, 20, 60])
def test_match_qp_with_guess(guess):
    target = fake_bits(41) - 1
    enc = FakeEncoder()
    m = match_qp(enc, target, QP_RANGE, 4, guess=guess)
    assert m.qp == 41
    if guess in (40, 41):
        assert enc.batches == 1                         # a good guess settles it in one parallel batch
    assert min(enc.calls) >= 20 or guess == 20          # a high guess never wanders to slow low QPs


def test_match_qp_floor_and_under():
    lo, hi = QP_RANGE
    m = match_qp(FakeEncoder(), fake_bits(hi) // 2, QP_RANGE, 4)    # VVC cannot go that low
    assert m.qp == hi and m.floor and m.bits > m.target_bits
    m = match_qp(FakeEncoder(), fake_bits(lo) * 2, QP_RANGE, 4)     # VVC never spends that much
    assert m.qp == lo and m.under


def test_match_qp_tolerates_non_monotone_rate():
    bump = {44: 1.8}                                     # QP 44 spends more than 40: real encoders wobble

    def fn(q):
        return int(fake_bits(q) * bump.get(q, 1.0))

    target = fake_bits(40) - 1
    enc = FakeEncoder(fn)
    m = match_qp(enc, target, QP_RANGE, 4)
    assert m.bits >= target
    reached = [fn(q) for q in enc.calls if fn(q) >= target]
    assert m.bits == min(reached)                        # the closest-from-above of everything tried


def test_with_intra_split():
    rec = {"bytes_payload": 1000, "bytes_by_unit_type": {"8": 300, "15": 20, "16": 10, "0": 670, "23": 50}}
    out = with_intra_split(rec, duration_s=2.0)
    assert out["bytes_intra"] == 330 and out["bytes_inter"] == 670
    assert out["kbps_inter"] == pytest.approx(670 * 8 / 2.0 / 1000)
    assert "bytes_intra" not in rec                      # the cached record is not modified


def test_vvc_anchor_search_and_cache(tmp_path, monkeypatch):
    """VvcAnchor's plumbing without ffmpeg: Y4M input, probe + final search, cache reuse."""
    import tools.vvc_anchor as va
    from baselines.common import read_y4m

    calls = []

    def fake_encode_one(job, ffmpeg, ffprobe, run_dir, verify, save_decoded):
        preset = job.codec.args(job.q, 1)[job.codec.args(job.q, 1).index("-preset") + 1]
        b = fake_bits(job.q, 0.93 if preset == "slower" else 1.0) // 8
        job.out_path.write_bytes(b"\0" * 16)
        calls.append((job.q, preset))
        return {"status": "ok", "bytes_payload": b, "bytes_file": b + 40, "kbps": b * 8 / 4.0 / 1000,
                "kbps_file": 0.0, "n_keyframes": 1, "bitstream": job.out_path.relative_to(run_dir).as_posix(),
                "bytes_by_unit_type": {"8": b // 4, "0": b - b // 4}}

    monkeypatch.setattr(va, "encode_one", fake_encode_one)
    monkeypatch.setattr(va, "find_ffprobe", lambda ff: "ffprobe")
    frames = np.random.default_rng(0).integers(0, 255, (8, 32, 32, 3), dtype=np.uint8)
    target = fake_bits(40, 0.93) - 8
    a = VvcAnchor(frames, 16, 2.0, tmp_path, "ffmpeg", "clip|box", jobs=3)
    m, probe = a.match(target, "slower", "faster")
    assert m.qp == 40 and probe is not None and probe.qp in (40, 41)
    assert {p for _, p in calls} == {"slower", "faster"}
    y = read_y4m(a.y4m)
    assert y.frames == 8 and y.width == 16
    n_calls = len(calls)
    b = VvcAnchor(frames, 16, 2.0, tmp_path, "ffmpeg", "clip|box", jobs=3)
    assert b.match(target, "slower", "faster")[0].qp == 40
    assert len(calls) == n_calls                        # everything came from the cache
    c = VvcAnchor(frames, 16, 2.0, tmp_path, "ffmpeg", "clip|other-box", jobs=3)
    c.encode([40], "slower")
    assert len(calls) == n_calls + 1                    # a different input never reuses the cache
    assert json.loads((tmp_path / "vvc_encodes.json").read_text())


# ── metrics helpers ──────────────────────────────────────────────────────────

def test_similarity_transform_recovers_known_transform():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 500, (5, 2))
    a, s, t = 0.3, 0.25, np.array([12.0, -7.0])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = s * src @ R.T + t
    M = similarity_transform(src, dst)
    assert np.allclose(M[:, :2], s * R, atol=1e-5) and np.allclose(M[:, 2], t, atol=1e-3)


def test_five_points_follow_the_arcface_template_order():
    # a face laid out exactly like the template, in an un-mirrored frame: the
    # subject's right eye (33/133) and mouth corner (61) are image-left
    lm = np.zeros((478, 3), np.float32)
    t = ARCFACE_DST / 112.0
    d = np.array([0.04, 0.0], np.float32)
    lm[33, :2], lm[133, :2] = t[0] - d, t[0] + d
    lm[362, :2], lm[263, :2] = t[1] - d, t[1] + d
    lm[1, :2], lm[61, :2], lm[291, :2] = t[2], t[3], t[4]
    k = five_points(lm, 112, 112)
    assert np.allclose(k, ARCFACE_DST, atol=1e-3)
    assert np.allclose(similarity_transform(k, ARCFACE_DST), [[1, 0, 0], [0, 1, 0]], atol=1e-3)
    k2 = five_points(lm, 224, 112)                                # x scales with the width, y with the height
    assert np.allclose(k2[:, 0], 2 * k[:, 0]) and np.allclose(k2[:, 1], k[:, 1])


def test_fidelity_table_side_by_side():
    vvc = {"yaw": {"corr": 0.99, "gain": 0.98}, "jawOpen": {"corr": 0.5, "gain": 0.4}}
    sf = {"yaw": {"corr": 1.0, "gain": 0.8}, "jawOpen": {"corr": 0.7, "gain": 0.6},
          "eyeBlinkLeft": {"corr": 0.6, "gain": 0.3}}
    txt = fidelity_table({"VVC 256": vvc, "SemFace": sf})
    lines = txt.splitlines()
    assert "VVC 256" in lines[0] and "SemFace" in lines[0]
    blink = next(line for line in lines if line.startswith("eyeBlinkLeft"))
    assert blink.split()[1] == "-"                                # VVC lost that channel
    assert lines[-1].startswith("mean (2 ch)")                    # mean over the shared channels
    assert fidelity_summary(sf, ["yaw", "jawOpen"]) == {"mean_corr": 0.85, "mean_gain": 0.7, "channels": 2}


# ── budget, choice of the VVC size, layout ───────────────────────────────────

def test_semface_budget_counts_everything_sent():
    b = semface_budget(reference_bytes=21_000, motion_bytes=7_000, neutral_bytes=52, n_frames=100, fps=10.0)
    assert b["bytes"] == 28_052 and b["bits"] == 8 * 28_052
    assert b["kbps"] == pytest.approx(8 * 28_052 / 10.0 / 1000, abs=1e-4)
    assert b["kbps_motion"] == pytest.approx(5.6)


def test_pick_vvc_prefers_perceptual_metrics():
    pts = [{"metrics": {"psnr_y": 30.0, "dists": 0.30}}, {"metrics": {"psnr_y": 29.0, "dists": 0.25}}]
    assert pick_vvc(pts) == (1, "dists")
    pts = [{"metrics": {"psnr_y": 30.0}}, {"metrics": {"psnr_y": 29.0}}]
    assert pick_vvc(pts) == (0, "psnr_y")


@pytest.mark.parametrize("n", [2, 3])
def test_compose_layout(n):
    panels = [np.full((PANEL, PANEL, 3), 60 * (k + 1), np.uint8) for k in range(n)]
    out = compose(panels, [f"title {k}" for k in range(n)], ["a long header line " * 12, "second line"],
                  [""] * (n - 1) + ["footer"])
    assert out.shape == (HEADER + PANEL, n * PANEL, 3)
    assert out[HEADER + PANEL // 2, PANEL // 2, 0] == 60          # panel content untouched mid-panel
    assert out[HEADER + PANEL // 2, (n - 1) * PANEL + PANEL // 2, 0] == 60 * n
