"""End to end through the hub with the CPU stand-in models, in real time (about 10 s):
speaker 'U' packets -> ASR/segmenter -> MT -> TTS -> constant-delay player -> listener receives
translated 'V' frames (flags 1, exact 20 ms Opus), captions and 'M' mouth packets.

Run: python -m pytest tests/test_server_pipeline.py   or   python tests/test_server_pipeline.py
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from semface.server import opus
from semface.server.config import ServerConfig
from semface.server.engine import Engine
from semface.server.hub import Hub
from semface.server.protocol import decode_mouth, diff_t_ms, pack_up, unpack_down, unpack_mouth_down

SR = 24_000
T0 = 4_294_960_000  # the sender's clock wraps during the test


class RecordingLink:
    rtc = False

    def __init__(self):
        self.items = []  # (wall, kind, payload)

    def send_binary(self, data):
        self.items.append((time.monotonic(), "bin", data))

    def send_json(self, msg):
        self.items.append((time.monotonic(), "json", msg))

    def close(self):
        pass


def _speech(bursts, total_s):
    """Voiced bursts (a buzzy 140 Hz tone with syllable rhythm) separated by silence."""
    wav = np.zeros(int(total_s * SR), np.float32)
    for a, b in bursts:
        t = np.arange(int((b - a) * SR)) / SR
        wav[int(a * SR):int(a * SR) + t.size] = (0.25 * np.sign(np.sin(2 * np.pi * 140 * t))
                                                * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)))
    return wav


def test_translated_stream_end_to_end():
    if opus.peek_available() is not None:
        print("skipped: no libopus")
        return
    delay = 1.5
    cfg = ServerConfig(fake_models=True, fake_rtf=0.1, log_dir=None, delay_s=delay, asr_step_s=0.3, pause_s=0.5,
                       max_unit_s=2.0, min_unit_s=0.6, enrol_min_s=1.0, enrol_seconds=4.0, idle_flush_s=0.6)
    engine = Engine.build(cfg, warm_up=False)
    bursts = [(0.3, 1.9), (2.7, 4.3)]
    wav = _speech(bursts, 5.0)

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        hub.start()
        speaker_link, listener, same = RecordingLink(), RecordingLink(), RecordingLink()
        speaker = hub.join("room", "spk", "Speaker", "en", None, speaker_link)
        hub.join("room", "lis", "Listener", "fr", "es", listener)
        hub.join("room", "eng", "English", "en", "en", same)
        enc = opus.OpusEncoder()
        sent_wall = {}
        t_start = time.monotonic()
        for k in range(wav.size // 480):
            t_ms = (T0 + 20 * k) % 2**32
            sent_wall[t_ms] = time.monotonic()
            hub.on_binary(speaker, pack_up(k, t_ms, enc.encode(wav[k * 480:(k + 1) * 480])))
            await asyncio.sleep(max(0.0, t_start + (k + 1) * 0.02 - time.monotonic()))
        await asyncio.sleep(delay + 4.0)  # the end of the speech goes out ~D later
        status = hub.status()
        await hub.close()
        return listener, same, sent_wall, status

    try:
        listener, same, sent_wall, status = asyncio.run(scenario())
    finally:
        engine.stop()

    # the English listener hears the original, untouched
    orig = [unpack_down(d) for _, k, d in same.items if k == "bin"]
    assert len(orig) == wav.size // 480 and not any(p.translated for p in orig)

    voices = [(w, unpack_down(d)) for w, k, d in listener.items if k == "bin" and d[:1] == b"V"]
    mouths = [(w, unpack_mouth_down(d)) for w, k, d in listener.items if k == "bin" and d[:1] == b"M"]
    captions = [m for _, k, m in listener.items if k == "json" and m["type"] in ("text", "utterance_end")]
    assert voices, status
    assert all(v.translated and v.peer_id == "spk" for _, v in voices)
    assert not any(not v.translated for _, v in voices)  # no original voice for a translated listener

    # every frame is one 20 ms Opus packet
    dec = opus.OpusDecoder()
    assert all(dec.decode(v.payload).size == 480 for _, v in voices)
    # 2 bursts of ~1.6 s -> each word ("w..") is 0.3 s of stub speech; clauses start inside the bursts
    rel = [diff_t_ms(v.t_ms, T0) / 1000 for _, v in voices]
    clause_starts = [rel[0]] + [rel[i] for i in range(1, len(rel)) if abs(rel[i] - rel[i - 1] - 0.02) > 1e-6]
    assert all(any(a - 0.05 <= s <= b for a, b in bursts) for s in clause_starts), clause_starts
    # constant delay: no frame is sent before (time its source was sent) + D - send lead
    for wall, v in voices:
        src = sent_wall.get(v.t_ms)
        if src is not None:
            assert wall >= src + delay - cfg.send_lead_s - 0.03, (wall - src, v.t_ms)
    firsts = [0] + [i for i in range(1, len(rel)) if abs(rel[i] - rel[i - 1] - 0.02) > 1e-6]
    start_delays = [voices[i][0] - sent_wall[voices[i][1].t_ms] for i in firsts if voices[i][1].t_ms in sent_wall]
    # D, plus waiting for the first voice enrolment and for each clause's end to be heard (D = 1.5 s
    # here is shorter than a clause, so the stand-in clauses start up to ~1 s late)
    assert start_delays and max(start_delays) < delay + 2.0, start_delays

    # captions: running text per utterance, then its end; the stub MT marks the language
    assert any(c["type"] == "text" for c in captions) and any(c["type"] == "utterance_end" for c in captions)
    assert all(c["speaker"] == "spk" and c["lang"] == "es" and c["target_text"].startswith("[es]") for c in captions)
    # mouth packets: same speaker, 25 fps, t_ms inside the translated audio
    assert mouths
    assert all(peer == "spk" for _, (peer, _) in mouths)
    m_t = [decode_mouth(p)[1] for _, (_, p) in mouths]
    v_t = sorted(diff_t_ms(v.t_ms, T0) for _, v in voices)
    assert all(v_t[0] <= diff_t_ms(t, T0) <= v_t[-1] + 40 for t in m_t)
    jaw = np.array([decode_mouth(p)[2][3] for _, (_, p) in mouths])  # jawOpen is channel 3
    assert jaw.max() > 0.2
    print(f"{len(voices)} translated frames, {len(mouths)} mouth packets, {len(captions)} captions, "
          f"clause start delays {np.round(start_delays, 2).tolist()} s")


def _harmonic_ratio(pcm):
    """Energy at 420 Hz against 140 Hz: the stand-in speech is a 140 Hz square wave (odd harmonics), the stand-in
    TTS a sine."""
    spec = np.abs(np.fft.rfft(pcm * np.hanning(pcm.size)))
    f = np.fft.rfftfreq(pcm.size, 1 / SR)
    band = lambda hz: spec[(f > hz - 15) & (f < hz + 15)].sum()  # noqa: E731
    return band(420) / (band(140) + 1e-9)


def test_other_language_reaches_listeners_as_said(monkeypatch):
    """Sinhala to a Spanish listener, and English from a Spanish speaker to an English one: their own voice, on the
    translated stream's delay, captioned with the language; a French listener still gets the translation."""
    if opus.peek_available() is not None:
        print("skipped: no libopus")
        return
    from semface.server import backends

    heard = {"lang": "si"}

    class Heard:  # the stand-in recogniser, with both language guesses saying heard["lang"]
        def __init__(self, asr, language):
            self.asr, self.language = asr, language

        def __call__(self, audio, start_s, prompt):
            return self.asr._words(np.asarray(audio, np.float32), start_s)

        def language_probabilities(self):
            return {heard["lang"]: 0.9, self.language: 0.02}

        language_id = language_probabilities

    recognizer = lambda self, language: Heard(self, language)  # noqa: E731
    monkeypatch.setattr(backends.EnergyASR, "recognizer", recognizer)
    delay = 1.5
    cfg = ServerConfig(fake_models=True, fake_rtf=0.1, log_dir=None, delay_s=delay, asr_step_s=0.3, pause_s=0.5,
                       max_unit_s=2.0, min_unit_s=0.6, enrol_min_s=1.0, enrol_seconds=4.0, idle_flush_s=0.6)
    engine = Engine.build(cfg, warm_up=False)
    wav = _speech([(0.3, 1.9), (2.7, 4.3)], 5.0)

    async def scenario(speaks, hears):
        hub = Hub(engine, asyncio.get_running_loop())
        hub.start()
        links = {h: RecordingLink() for h in hears}
        speaker = hub.join("room", "spk", "Speaker", speaks, None, RecordingLink())
        for h, link in links.items():
            hub.join("room", f"lis-{h}", h, "fr" if h != "fr" else "en", h, link)
        enc = opus.OpusEncoder()
        t_start = time.monotonic()
        for k in range(wav.size // 480):
            hub.on_binary(speaker, pack_up(k, (T0 + 20 * k) % 2**32, enc.encode(wav[k * 480:(k + 1) * 480])))
            await asyncio.sleep(max(0.0, t_start + (k + 1) * 0.02 - time.monotonic()))
        await asyncio.sleep(delay + 4.0)
        await hub.close()
        return links

    def heard_by(link):
        voices = [unpack_down(d) for _, k, d in link.items if k == "bin" and d[:1] == b"V"]
        captions = [m["target_text"] for _, k, m in link.items if k == "json" and m["type"] == "text"]
        dec = opus.OpusDecoder()
        pcm = np.concatenate([dec.decode(v.payload) for v in voices]) if voices else np.zeros(0, np.float32)
        return voices, captions, pcm

    try:
        sinhala = asyncio.run(scenario("en", ["es"]))
        heard["lang"] = "en"
        english = asyncio.run(scenario("es", ["en", "fr"]))
    finally:
        engine.stop()
    for link, name in ((sinhala["es"], "(Sinhala)"), (english["en"], "(English)")):
        voices, captions, pcm = heard_by(link)
        assert voices and all(v.translated for v in voices)        # in the translated stream, on its delay
        assert captions and all(set(c.split()) == {name} for c in captions), captions
        assert _harmonic_ratio(pcm) > 0.1, _harmonic_ratio(pcm)    # the speaker's own (square-wave) voice
        rel = sorted(diff_t_ms(v.t_ms, T0) / 1000 for v in voices)
        assert -0.35 <= rel[0] <= 1.0                               # stamped with the speech's own time
    voices, captions, pcm = heard_by(english["fr"])
    assert voices and captions and all(c.startswith("[fr]") for c in captions)
    assert _harmonic_ratio(pcm) < 0.05                              # the stand-in voice: translated


if __name__ == "__main__":
    test_translated_stream_end_to_end()
    print("ok   test_translated_stream_end_to_end")
