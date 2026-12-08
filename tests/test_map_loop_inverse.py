import numpy as np

from semface.code.channels import ARKIT_52, ARKIT_INDEX
from tools.fit_map_loop_inverse import compensator, fit_response, mirror_perm

N = len(ARKIT_52)


def test_mirror_perm_swaps_left_and_right_only():
    m = mirror_perm()
    assert (m[m] == np.arange(N)).all()
    assert m[ARKIT_INDEX["eyeBlinkLeft"]] == ARKIT_INDEX["eyeBlinkRight"]
    assert m[ARKIT_INDEX["mouthSmileRight"]] == ARKIT_INDEX["mouthSmileLeft"]
    assert m[ARKIT_INDEX["jawOpen"]] == ARKIT_INDEX["jawOpen"]
    assert m[ARKIT_INDEX["mouthLeft"]] == ARKIT_INDEX["mouthRight"]


def test_fit_response_recovers_crosstalk():
    rng = np.random.default_rng(0)
    J = np.eye(N) * 0.6
    J[ARKIT_INDEX["mouthFunnel"], ARKIT_INDEX["jawOpen"]] = 0.3          # funnel also opens the jaw
    sent = rng.normal(0, 0.2, (4000, N))
    sent[:, ARKIT_INDEX["tongueOut"]] = 0.0                              # a channel speech never moves
    back = sent @ J + rng.normal(0, 0.02, (4000, N)) + 0.1
    active = sent.std(0) >= 0.02
    Jhat = fit_response(sent, back, active, ridge=1e-6)
    assert np.abs(Jhat[active] - J[active]).max() < 0.02
    assert (Jhat[~active] == 0).all()


def test_compensator_inverts_and_caps():
    J = np.eye(N) * 0.5
    ctrl = np.zeros(N, bool)
    ctrl[[ARKIT_INDEX["mouthFunnel"], ARKIT_INDEX["jawOpen"]]] = True
    P = compensator(J, ctrl, mu=1e-9, alpha=1.0, max_gain=10.0, symmetric=False)
    assert np.allclose(np.diag(P)[ctrl], 2.0, atol=1e-6)
    assert np.allclose(np.delete(np.delete(P, np.where(ctrl)[0], 0), np.where(ctrl)[0], 1), np.eye(N - 2))
    capped = compensator(J, ctrl, mu=1e-9, alpha=1.0, max_gain=1.5, symmetric=False)
    assert np.linalg.svd(capped, compute_uv=False).max() <= 1.5 + 1e-9
    damped = compensator(J, ctrl, mu=1e-9, alpha=0.5, max_gain=10.0, symmetric=False)
    assert np.allclose(np.diag(damped)[ctrl], 1.5, atol=1e-6)


def test_compensator_removes_crosstalk_and_is_symmetric():
    J = np.eye(N) * 0.8
    f, j = ARKIT_INDEX["mouthFunnel"], ARKIT_INDEX["jawOpen"]
    J[f, j] = 0.4
    ctrl = np.zeros(N, bool)
    ctrl[[f, j]] = True
    P = compensator(J, ctrl, mu=1e-9, alpha=1.0, max_gain=10.0, symmetric=False)
    loop = P @ J
    assert abs(loop[f, j]) < 1e-6 and abs(loop[f, f] - 1) < 1e-6 and abs(loop[j, j] - 1) < 1e-6
    L, R = ARKIT_INDEX["mouthLowerDownLeft"], ARKIT_INDEX["mouthLowerDownRight"]
    J2 = np.eye(N)
    J2[L, L], J2[R, R] = 0.4, 0.6
    ctrl2 = np.zeros(N, bool)
    ctrl2[[L, R]] = True
    S = compensator(J2, ctrl2, mu=1e-9, alpha=1.0, max_gain=10.0, symmetric=True)
    assert abs(S[L, L] - S[R, R]) < 1e-9                                  # one gain for both sides
