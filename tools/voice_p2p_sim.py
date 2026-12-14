"""Offline check of the peer-to-peer voice (semface/app/voice_p2p.py): its receiver, the client's playout policy
(client._play_voice: start depth, grow in pauses, leave pause frames out when behind) and the SpeakerMixer's
shedding, under simulated network jitter, loss and stalls, on 60 s of real speech. 1 ms steps; the speaker drains
24 samples per ms. Prints the latency (capture to audible), concealed share, gaps and shed audio per network.

    python tools/voice_p2p_sim.py [speech.wav]

15 Dec 2026 (default speech: outputs/app_smoke/twoway_11dec/en.wav, public FLEURS sentences with pauses):
    LAN (3-6 ms)                          p50 106 / p95 106 ms, 0 % concealed, no gaps
    Wi-Fi (5 + exp 8 ms, 1 % loss)        p50 117 / p95 124 ms, 1.3 % concealed, no gaps
    bad hotspot (10 + exp 20, 3 %, spikes) p50 177 / p95 259 ms, 5.3 % concealed, no gaps
    0.4 s stall every 4 s, 5 % loss       p50 270 / p95 480 ms, 5.3 % concealed, gaps 3.8 % of the time
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semface.app import voice_p2p as V  # noqa: E402
from semface.app.media import shed_backlog  # noqa: E402
from semface.app.opus_codec import FRAME_SAMPLES, OpusEncoder  # noqa: E402

SR = 24000
# The client's constants (client.py VOICE_*): shed above allowance + 60 ms, leave pause frames out above allowance
# + one message + 10 ms, add silence in a pause below allowance - 10 ms.
SHED_EXTRA_MS, BEHIND_MS, GROW_MS = 60.0, 50.0, 10.0


def load_speech(path: str) -> np.ndarray:
    import soxr
    wav, sr = sf.read(path, dtype="float32")
    wav = wav if wav.ndim == 1 else wav.mean(1)
    return soxr.resample(wav, sr, SR)[: SR * 60]


def messages(speech: np.ndarray) -> list:
    enc = OpusEncoder(24)
    frames = [enc.encode(speech[i:i + FRAME_SAMPLES]) for i in range(0, speech.size - FRAME_SAMPLES, FRAME_SAMPLES)]
    return [(k, V.pack_voice(k, 20 * k, frames[k:k + 2])) for k in range(0, len(frames) - 1, 2)]


def run(msgs, name, delay_fn, loss, seed=0, stall=None):
    rng = np.random.default_rng(seed)
    events = []
    for k, data in msgs:
        sent = 20 * k + 40 + 2                                # after its second frame is captured and encoded
        if rng.random() < loss:
            continue
        arr = sent + delay_fn(rng)
        if stall:                                             # (every_ms, length_ms): held, then all at once
            every, length = stall
            ph = sent % every
            if ph < length:
                arr = max(arr, sent - ph + length)
        events.append((arr, data))
    events.sort()
    rx = V.VoiceReceiver()
    buf = np.zeros(0, np.float32)
    lat, under, shed, ei = [], 0, 0, 0
    T = int(events[-1][0]) + 500

    def play(items, now):
        nonlocal buf, shed
        keep = int(SR * (rx.target_ms + SHED_EXTRA_MS) / 1000)
        for t_ms, pcm in items:
            backlog = buf.size / SR * 1000
            short = rx.target_ms - backlog
            if -short > BEHIND_MS and V.is_quiet(pcm):
                continue
            if backlog <= 0 or (short > GROW_MS and V.is_quiet(pcm)):
                buf = np.concatenate([buf, np.zeros(int(SR * max(short, 0) / 1000), np.float32)])
            lat.append(now - t_ms + buf.size / SR * 1000)
            before = buf.size + pcm.size
            buf = shed_backlog(np.concatenate([buf, pcm]), keep, 240)
            shed += before - buf.size

    for now in range(T):
        while ei < len(events) and events[ei][0] <= now:
            play(rx.feed(events[ei][1], now, buf.size < 480), now)
            ei += 1
        if now % 10 == 0 and rx.pending:
            play(rx.drain(now, buf.size < 480), now)
        if buf.size >= 24:
            buf = buf[24:]
        elif now > 100 and ei < len(events):
            under += 1
    v = np.asarray(lat)
    st = rx.stats()
    print(f"{name:38s} latency p50 {np.percentile(v, 50):5.0f} p95 {np.percentile(v, 95):5.0f} "
          f"max {v.max():5.0f} ms | concealed {100 * st['concealed_share']:.1f} % | gaps {100 * under / T:.1f} % "
          f"of time | shed {shed / SR * 1000:.0f} ms | allowance {st['jitter_target_ms']:.0f} ms")


def main():
    wav = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "outputs" / "app_smoke" / "twoway_11dec" / "en.wav")
    msgs = messages(load_speech(wav))
    run(msgs, "LAN (3-6 ms)", lambda r: r.uniform(3, 6), 0.0)
    run(msgs, "Wi-Fi (5 + exp 8 ms, 1 % loss)", lambda r: 5 + r.exponential(8), 0.01)
    run(msgs, "bad hotspot (10 + exp 20, 3 %, spikes)",
        lambda r: 10 + r.exponential(20) + (150 if r.random() < 0.02 else 0), 0.03)
    run(msgs, "0.4 s stall every 4 s, 5 % loss", lambda r: 5 + r.exponential(8), 0.05, stall=(4000, 400))


if __name__ == "__main__":
    main()
