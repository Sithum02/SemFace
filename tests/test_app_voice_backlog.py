"""A live voice's queue is shed back to near-live after a network burst (media.shed_backlog)."""
import numpy as np

from semface.app.media import SpeakerMixer, shed_backlog

SR, BLOCK = 24000, 240


def test_short_queue_untouched():
    buf = np.ones(SR // 4, np.float32)               # 250 ms, keep 150 ms: under 2 x keep
    assert shed_backlog(buf, int(SR * 0.15), BLOCK) is buf


def test_pauses_go_first():
    speech = np.full(BLOCK * 20, 0.5, np.float32)    # 200 ms of loud "speech"
    pause = np.zeros(BLOCK * 60, np.float32)         # 600 ms pause
    buf = np.concatenate([speech, pause, speech])    # 1.0 s queued
    out = shed_backlog(buf, int(SR * 0.4), BLOCK)
    assert abs(out.size - SR * 0.4) <= BLOCK
    assert np.count_nonzero(out) == 2 * speech.size   # every speech sample survives


def test_continuous_speech_is_cut_to_keep_and_newest_kept():
    rng = np.random.default_rng(0)
    buf = (0.3 + 0.1 * rng.random(SR)).astype(np.float32)   # 1 s, no pauses
    buf[-BLOCK:] = 0.0                                       # the newest piece is quiet, still kept
    keep = int(SR * 0.15)
    out = shed_backlog(buf, keep, BLOCK)
    assert keep - BLOCK < out.size <= keep + BLOCK
    assert np.array_equal(out[-BLOCK:], buf[-BLOCK:])


class _NoDevice(SpeakerMixer):
    def _open(self, sample_rate, blocksize, device):
        return None


def test_push_keeps_a_live_voice_near_live():
    mix = _NoDevice(SR)
    chunk = np.full(480, 0.2, np.float32)            # 20 ms Opus frames
    for _ in range(60):                              # a 1.2 s burst arrives at once
        mix.push("p", chunk, keep_up_s=0.15)
    assert mix.backlog_ms("p") <= 300 + 1
    assert mix.shed_samples > 0
    for _ in range(60):                              # without keep_up_s the old behaviour: up to the 1.5 s cap
        mix.push("q", chunk)
    assert mix.backlog_ms("q") >= 1199
