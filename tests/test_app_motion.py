"""Natural motion (semface/app/motion.py): the displayed face never jumps,
follows a healthy stream ~30 ms behind, carries motion through short gaps,
holds a lost face alive in its last pose and glides back to the real one;
and the bad-network simulator. No GPU, camera or network."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from semface.app.motion import GLIDE, LIVE, NaturalMotion, NetworkSimulator, changed, follow
from semface.code.channels import ARKIT_INDEX as I
from semface.code.semantic_code import SemanticCode

FPS = 30


def code(t_s, yaw=0.0, jaw=0.0, no_face=False, pitch=0.0):
    pose = np.array([yaw, pitch, 0, 0, 0, 0], np.float32)
    blend = np.zeros(52, np.float32)
    blend[I["jawOpen"]] = jaw
    return SemanticCode(int(t_s * 1000), pose, blend, flags=1 if no_face else 0)


def run(script, seconds, fps=FPS, nm=None, **kw):
    """script(t) -> (target code or None, fresh); returns [(t, shown code, mode)]."""
    nm = nm or NaturalMotion(seed=1)
    out = []
    for k in range(int(seconds * fps)):
        t = k / fps
        tgt, fresh = script(t)
        shown = nm.update(tgt, t, fresh=fresh, raw=tgt, **kw)
        out.append((t, shown, nm.mode))
    return nm, out


def yaw(shown):
    return float(shown.pose[0])


def test_follow_eases_in_and_out_within_limits():
    x, v = np.zeros(58), np.zeros(58)
    goal = np.zeros(58)
    goal[0] = 60.0
    xs = []
    for _ in range(40):
        x, v = follow(x, v, goal, GLIDE, 1 / FPS)
        xs.append(x[0])
    steps = np.diff([0.0] + xs)
    assert steps.max() <= GLIDE.v[0] / FPS + 1e-6               # never faster than the limit
    assert steps[0] < 2.0 and steps[1] > steps[0]                 # eases in
    assert abs(xs[-1] - 60.0) < 0.5 and xs[-1] <= 60.0 + 0.5      # arrives, no real overshoot
    peak = int(np.argmax(steps))
    assert steps[peak + 6] < steps[peak]                          # eases out


def test_healthy_stream_follows_about_30_ms_behind():
    # a 1 Hz, 20 degree head shake sent at 30 codes/s, drawn at 60 fps
    def script(t):
        tc = int(t * 30) / 30
        return code(tc, yaw=20 * np.sin(2 * np.pi * tc)), True
    _, out = run(script, 4.0, fps=60)
    shown = np.array([yaw(s) for _, s, _ in out])[60:]
    truth = np.array([20 * np.sin(2 * np.pi * t) for t, _, _ in out])[60:]
    errs = {lag: np.mean((shown[lag:] - truth[:len(truth) - lag]) ** 2) for lag in range(0, 8)}
    best_ms = min(errs, key=errs.get) * 1000 / 60
    assert 15 <= best_ms <= 50                                    # ~30 ms + the 33 ms code hold / 2
    assert errs[min(errs, key=errs.get)] < 0.5                    # and it is the same motion


def test_lost_face_is_held_alive_then_glides_back(monkeypatch):
    # turning left until 1 s, face lost until 4 s, found again looking right
    def script(t):
        if t < 1.0:
            return code(t, yaw=30 * t, jaw=0.3), True
        if t < 4.0:
            return code(t, no_face=True), True
        return code(t, yaw=-30), True
    nm, out = run(script, 6.0)
    held = [(t, s) for t, s, m in out if 1.5 < t < 4.0]
    yaws = [yaw(s) for _, s in held]
    assert min(yaws) > 26 and max(yaws) < 34                      # still looking left
    assert max(yaws) - min(yaws) > 0.3                            # ...and alive (sway, breathing)
    blinks = [float(s.blend[I["eyeBlinkLeft"]]) for _, s in held]
    assert max(blinks) > 0.8                                      # it blinks
    assert float(held[-1][1].blend[I["jawOpen"]]) < 0.06          # the mouth has relaxed shut

    back = [(t, yaw(s)) for t, s, _ in out if t >= 4.0 - 1e-9]
    steps = np.diff([y for _, y in back])
    assert steps.max() <= 0.0 + 1e-6                              # one way: left, middle, right
    assert np.abs(steps).max() <= GLIDE.v[0] / FPS + 1e-6         # never a jump
    frames = next(i for i, (_, y) in enumerate(back) if abs(y + 30) < 1.0)
    assert 8 <= frames <= 25                                      # a few hundred ms of glide
    mid = [y for _, y in back[:frames]]
    assert any(abs(y) < 5 for y in mid)                           # it passes through the middle
    assert nm.gaps == 1 and nm.longest_gap_s > 2.5


def test_short_gap_carries_the_motion_on():
    # turning at 60 deg/s; no new code from 1.0 s to 1.25 s
    def script(t):
        tc = t if not (1.0 <= t < 1.25) else 1.0 - 1 / FPS
        return code(tc, yaw=60 * tc), not (1.0 <= t < 1.25)
    _, out = run(script, 2.0)
    gap = [yaw(s) for t, s, _ in out if 1.0 <= t < 1.25]
    assert gap[-1] > gap[0] + 2.0                                 # kept turning, not frozen
    assert gap[-1] < 60 * 1.25                                    # but slowing down, behind the truth
    ys = [yaw(s) for _, s, _ in out]
    assert np.abs(np.diff(ys)).max() < LIVE.v[0] / FPS            # and no jump when codes resume


def test_voice_moves_the_mouth_while_held():
    nm = NaturalMotion(seed=1)
    nm.update(code(0.0), 0.0, fresh=True)
    jaws = []
    for k in range(1, 60):
        t = k / FPS
        voice = 0.8 if (k // 4) % 2 else 0.0                     # syllables
        jaws.append(float(nm.update(None, t, voice=voice).blend[I["jawOpen"]]))
    assert max(jaws[20:]) > 0.25 and min(jaws[20:]) < 0.15        # opens and closes with the voice


def test_camera_off_drifts_to_a_rest_pose_after_a_while():
    nm = NaturalMotion(seed=1)
    nm.update(code(0.0, yaw=35, pitch=-20), 0.0, fresh=True)
    ys = []
    for k in range(1, 14 * FPS):
        t = k / FPS
        ys.append((t, yaw(nm.update(code(t, yaw=35, pitch=-20), t, cam_off=True))))
    early = [y for t, y in ys if 1 < t < 4.5]
    late = [y for t, y in ys if t > 12]
    assert min(early) > 30                                        # held at first
    assert max(abs(y) for y in late) < 6                          # then at rest, facing the viewer


def test_first_face_is_shown_at_once_and_changed():
    nm = NaturalMotion(seed=1)
    assert nm.update(None, 0.0) is None and not nm.has_state
    first = nm.update(code(0.1, yaw=25), 0.1, fresh=True)
    assert abs(yaw(first) - 25) < 1e-4                            # no glide in from nowhere
    assert not changed(first, first) and changed(first, code(0.1, yaw=26)) and changed(first, None)


def test_receiver_draws_the_displayed_face():
    from semface.app.codec import ReceiverCodec, encode_packet, make_renderer
    rx = ReceiverCodec(make_renderer("stub"))
    rx.set_reference([np.full((64, 64, 3), 128, np.uint8)])
    rx.motion = NaturalMotion(seed=1)
    for k in range(10):
        rx.on_packet(encode_packet(code(k / 30, yaw=3 * k), seq=k))
    f1 = rx.frame_for(None, only_if_changed=True, now=0.0)
    assert f1 is not None and abs(float(rx.last_code.pose[0]) - 27) < 1e-3   # first face as it is
    rx.on_packet(encode_packet(code(10 / 30, yaw=60), seq=10))   # a 33 deg jump
    rx.frame_for(None, only_if_changed=True, now=1 / 30)
    assert 27 < float(rx.last_code.pose[0]) < 40                  # spread over frames
    rx.on_packet(encode_packet(code(11 / 30, no_face=True), seq=11))
    for k in range(2, 30):
        assert rx.frame_for(None, only_if_changed=False, now=k / 30) is not None   # held, drawn
    rx.motion = None                                              # off: as received, at once
    rx.on_packet(encode_packet(code(40 / 30, yaw=-30), seq=12))
    rx.frame_for(None, only_if_changed=True)
    assert abs(float(rx.last_code.pose[0]) + 30) < 1e-3


def test_network_simulator_drops_stalls_and_bursts():
    clock = [0.0]
    sim = NetworkSimulator(drop=0.2, stall_every_s=(1.0, 1.0), stall_s=(0.4, 0.4), seed=3,
                           clock=lambda: clock[0])
    got, when = [], []
    for k in range(300):                                          # 10 messages/s for 30 s
        clock[0] = k / 10
        for m in sim.push(k) + sim.poll():
            got.append(m)
            when.append(clock[0])
    assert 0.12 < sim.dropped / 300 < 0.28 and sim.stalls >= 20
    assert got == sorted(got) and len(set(got)) == len(got)      # in order, never twice
    bursts = sum(1 for i in range(1, len(when)) if when[i] == when[i - 1])
    assert bursts > 10                                            # held ones arrive together
    sim2 = NetworkSimulator(drop=0.0, stall_every_s=(0.0, 0.0), stall_s=(5.0, 5.0), clock=lambda: 0.0)
    assert sim2.push("a") == [] and sim2.flush() == ["a"]         # flush lets everything through
