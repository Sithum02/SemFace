"""The lobby voice: saving and loading it, the recording checks, the relay preview end to end (the real relay
app with stand-in models on localhost), and the dialog's listen / keep / record-again flow (offscreen Qt).

Run: python -m pytest tests/test_app_voice_profile.py
"""
import asyncio
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from semface.app import voice_profile as vp

SR = vp.SAMPLE_RATE


def _voice(seconds=10.0, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 160 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t))).astype(np.float32)


def test_save_load_message(tmp_path):
    p = vp.VoiceProfile(vp.slug("Ann Lee"), "en", vp.PROMPTS["en"], _voice())
    p.save(tmp_path)
    assert vp.list_voices(tmp_path) == ["ann_lee"]
    q = vp.VoiceProfile.load("ann_lee", tmp_path)
    assert q.lang == "en" and q.text == vp.PROMPTS["en"] and abs(q.seconds - 10.0) < 0.01
    assert np.max(np.abs(q.wav - p.wav)) < 1e-3                      # 16-bit on disk
    m = q.message()
    assert m["type"] == "voice_profile" and m["sample_rate"] == SR and m["text"] == q.text
    assert vp.load_for("auto", "Ann Lee", tmp_path).name == "ann_lee"
    assert vp.load_for("none", "Ann Lee", tmp_path) is None
    assert vp.load_for("auto", "Bob", tmp_path) is None              # nothing saved: the relay enrols live


def test_recording_checks_and_prompts():
    assert vp.check_recording(_voice(3.0)).startswith("That was 3 s")
    assert "hardly hear" in vp.check_recording(_voice(12.0, amp=0.005))
    loud = np.clip(_voice(12.0, amp=3.0), -1, 1)
    assert "distorted" in vp.check_recording(loud)
    assert vp.check_recording(_voice(12.0)) is None
    assert vp.prompt_for("es")[0] == "es" and vp.prompt_for("si") == ("en", vp.PROMPTS["en"])
    out = vp.clean(_voice(12.0))
    assert out.shape == (12 * SR,) and out.dtype == np.float32


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_preview_through_the_relay():
    from aiohttp import web
    from semface.server.app import create_app
    from semface.server.config import ServerConfig
    from semface.server.engine import Engine

    cfg = ServerConfig(fake_models=True, log_dir=None)
    engine = Engine.build(cfg, warm_up=False)
    port, ready, stop = _free_port(), threading.Event(), threading.Event()

    def serve():
        async def main():
            runner = web.AppRunner(create_app(cfg, engine))
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            ready.set()
            while not stop.is_set():
                await asyncio.sleep(0.05)
            await runner.cleanup()
        asyncio.run(main())
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    assert ready.wait(20)
    try:
        prof = vp.VoiceProfile("ann", "en", vp.PROMPTS["en"], _voice())
        got = vp.preview(f"ws://127.0.0.1:{port}{cfg.path}", prof, ["es", "en"], timeout_s=30)
        assert set(got) == {"es", "en"}
        assert got["en"]["text"] == "Good morning, everyone!"
        for lang in ("es", "en"):
            assert got[lang]["wav"].size > 0 and got[lang]["sample_rate"] > 0
    finally:
        stop.set()
        th.join(10)
        engine.stop()


def test_dialog_listen_keep_and_record_again(tmp_path):
    from PySide6.QtWidgets import QApplication
    from semface.app.voice_wizard import VoiceWizard
    app = QApplication.instance() or QApplication([])
    calls = []

    def fake_preview(url, profile, targets, token=None):
        calls.append((url, profile.lang, tuple(targets)))
        return {t: {"text": f"hola {t}", "wav": _voice(1.0), "sample_rate": SR} for t in targets}

    w = VoiceWizard(name="Ann", speaks="en", relay_url="ws://relay", root=tmp_path, previewer=fake_preview)
    assert w.targets == ["es", "fr"]
    w._wav = vp.clean(_voice(12.0))
    w._go_listen()
    assert not w.keep_btn.isEnabled()
    t0 = time.monotonic()
    while w._preview_thread is not None and time.monotonic() - t0 < 5:
        app.processEvents()
        w._tick()
        time.sleep(0.02)
    assert calls == [("ws://relay", "en", ("es", "fr"))]
    assert w.keep_btn.isEnabled() and w.play_box.count() == 3       # my recording + two languages
    w._record_again()
    assert w.pages.currentIndex() == 0 and w._wav is None
    w._wav = vp.clean(_voice(12.0))
    w._go_listen()
    while w._preview_thread is not None and time.monotonic() - t0 < 10:
        app.processEvents()
        w._tick()
        time.sleep(0.02)
    w._keep()
    assert w.result is not None and vp.list_voices(tmp_path) == ["ann"]
