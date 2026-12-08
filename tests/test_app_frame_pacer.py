import numpy as np
import pytest

from semface.app.media import FramePacer


def simulate(source_fps, cap, seconds=10.0, jitter_ms=2.0, work_ms=7.0, seed=0):
    """The capture loop against a source that delivers frames at source_fps
    (arrival jitter +-jitter_ms), with work_ms of tracking per sent frame.
    Returns the ids of the frames sent."""
    rng = np.random.default_rng(seed)
    n = int(seconds * source_fps)
    arrivals = np.arange(1, n + 1) / source_fps + rng.uniform(-jitter_ms, jitter_ms, n) / 1000
    arrivals = np.maximum.accumulate(arrivals)
    pacer, t, sent = FramePacer(cap), 0.0, []
    while t < arrivals[-1]:
        frame_id = int(np.searchsorted(arrivals, t, side="right"))     # frames arrived by t
        if frame_id == 0:
            t = arrivals[0]
            continue
        wait = pacer.wait_s(frame_id, t)
        if wait > 0:
            t += wait
            continue
        pacer.taken(frame_id, t)
        sent.append(frame_id)
        t += work_ms / 1000
    return np.array(sent), seconds


@pytest.mark.parametrize("fps", [30.0, 29.7, 25.0])
def test_a_source_at_or_below_the_cap_keeps_every_frame(fps):
    sent, secs = simulate(fps, cap=30)
    assert len(sent) >= 0.995 * fps * secs - 2
    assert len(np.unique(sent)) == len(sent)                         # no frame sent twice


def test_a_faster_source_is_thinned_evenly_to_the_cap():
    sent, secs = simulate(60.0, cap=30)
    assert abs(len(sent) / secs - 30) < 0.6
    assert set(np.diff(sent)) <= {1, 2, 3}

    sent, secs = simulate(30.0, cap=25)                               # the old default against a 30 fps camera
    assert abs(len(sent) / secs - 25) < 0.6
    assert np.diff(sent).max() <= 2


def test_a_source_without_frame_ids_is_read_once_per_period():
    pacer, t, reads = FramePacer(25), 0.0, 0
    while t < 4.0:
        wait = pacer.wait_s(None, t)
        if wait > 0:
            t += wait
            continue
        pacer.taken(None, t)
        reads += 1
        t += 0.005
    assert abs(reads / 4.0 - 25) < 0.6
