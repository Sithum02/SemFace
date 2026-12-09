"""Per-channel input curves of the ARKit->FLAME map (tools/fit_map_curves.py)."""
from __future__ import annotations

import numpy as np
import pytest

from semface.code.arkit_to_flame import ArkitToFlame
from semface.code.channels import ARKIT_INDEX
from tools.fit_map_curves import GRID, compose, fit_round, inverse_targets, isotonic, response

N = 52


def _map(seed: int = 0) -> ArkitToFlame:
    rng = np.random.default_rng(seed)
    return ArkitToFlame(rng.normal(0, 0.1, (N, 109)).astype(np.float32), rng.normal(0, 0.01, 109), 100)


def test_identity_curves_change_nothing(tmp_path):
    m = _map()
    x = np.random.default_rng(1).random((20, N)).astype(np.float32)
    ident = ArkitToFlame(m.W, m.b, 100, curve_x=np.tile(GRID, (N, 1)), curve_y=np.tile(GRID, (N, 1)))
    assert not len(ident._curved)
    for k in ("expression", "jaw_pose", "eye_pose"):
        np.testing.assert_array_equal(m(x)[k], ident(x)[k])


def test_curves_apply_save_load_and_n_exp(tmp_path):
    m = _map()
    cy = np.tile(GRID, (N, 1))
    j = ARKIT_INDEX["jawOpen"]
    cy[j] = np.minimum(GRID * 2.0, GRID + 0.3)            # doubles small openings
    mc = ArkitToFlame(m.W, m.b, 100, curve_x=np.tile(GRID, (N, 1)), curve_y=cy)
    x = np.zeros((3, N), np.float32)
    x[:, j] = [0.1, 0.5, 1.2]                             # 1.2: past the last knot, slope 1
    xc = mc.apply_curves(x)
    np.testing.assert_allclose(xc[:, j], [0.2, 0.8, 1.5], atol=1e-6)
    np.testing.assert_allclose(mc(x)["expression"], (xc @ m.W + m.b)[:, :100], atol=1e-5)
    p = mc.save(tmp_path / "m.npz")
    back = ArkitToFlame.load(p)
    np.testing.assert_array_equal(back.curve_y, mc.curve_y)
    np.testing.assert_allclose(back(x)["jaw_pose"], mc(x)["jaw_pose"], atol=1e-6)
    assert ArkitToFlame.load(p, n_exp=50).curve_y is not None
    assert ArkitToFlame.load(_map().save(tmp_path / "plain.npz")).curve_x is None


def test_bad_curves_are_refused():
    m = _map()
    g = np.tile(GRID, (N, 1))
    with pytest.raises(ValueError):
        ArkitToFlame(m.W, m.b, 100, curve_x=g, curve_y=g[:, ::-1].copy())
    with pytest.raises(ValueError):
        ArkitToFlame(m.W, m.b, 100, curve_x=g)


def test_isotonic_and_inverse():
    np.testing.assert_allclose(isotonic(np.array([0.0, 2.0, 1.0, 3.0]), np.ones(4)), [0, 1.5, 1.5, 3])
    xs, ys = np.array([0.0, 0.2, 0.4]), np.array([0.0, 0.1, 0.2])    # half gain
    s = inverse_targets(GRID, xs, ys, alpha=1.0)
    np.testing.assert_allclose(s[GRID <= 0.2], 2 * GRID[GRID <= 0.2], atol=1e-4)
    np.testing.assert_allclose(s[GRID > 0.2], 2 * GRID[GRID > 0.2], atol=1e-4)   # past the data: same ratio
    g = compose(GRID, GRID.copy(), s, max_gain=1.5)
    assert np.all(g <= GRID * 1.5 + 1e-6) and np.all(np.diff(g) >= 0)


def _loop_fn(x: np.ndarray, rng) -> np.ndarray:
    """A renderer+tracker stand-in: jaw with a dead zone, funnel at 0.4 gain,
    eyeWide with no response at all, plus read-back noise."""
    y = x.copy()
    j, f, w = ARKIT_INDEX["jawOpen"], ARKIT_INDEX["mouthFunnel"], ARKIT_INDEX["eyeWideLeft"]
    y[:, j] = np.clip(1.4 * (x[:, j] - 0.06), 0, None)
    y[:, f] = 0.4 * x[:, f]
    y[:, w] = 0.0
    return y + rng.normal(0, 0.005, y.shape)


def test_fit_round_straightens_a_nonlinear_loop():
    rng = np.random.default_rng(3)
    m = _map()
    sent = np.zeros((4000, N), np.float32)
    names = ("jawOpen", "mouthFunnel", "eyeWideLeft")
    for k in names:
        sent[:, ARKIT_INDEX[k]] = np.clip(rng.gamma(1.0, 0.12, len(sent)), 0, 1) * (rng.random(len(sent)) < 0.7)

    def err(model):
        back = _loop_fn(model.apply_curves(sent), rng)
        return {k: float(np.abs(back[:, ARKIT_INDEX[k]] - sent[:, ARKIT_INDEX[k]]).mean()) for k in names}, back

    e0, back = err(m)
    loop = {k: {"corr": 0.9} for k in names}
    for _ in range(3):
        m, gains = fit_round(m, sent, back, loop, alpha=0.8, max_gain=3.0, min_std=0.02, min_corr=0.3,
                             min_resp=0.15, symmetric=True)
        e, back = err(m)
    assert "eyeWideLeft" not in gains                      # nothing to invert: left alone
    assert e["jawOpen"] < 0.5 * e0["jawOpen"]
    assert e["mouthFunnel"] < 0.5 * e0["mouthFunnel"]
    assert m.curve_y[ARKIT_INDEX["eyeWideLeft"]].tolist() == GRID.tolist()
