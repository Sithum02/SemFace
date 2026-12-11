"""The call app's newer features: layouts, signal bars, level meters, the
avatar gallery, expressiveness / eye contact, idle presence, smooth motion
(code interpolation) and the settings dialog. No GPU, camera or network."""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from semface.code.channels import ARKIT_INDEX as I
from semface.code.semantic_code import SemanticCode


def code(t_ms=0, **channels):
    blend = np.zeros(52, np.float32)
    for k, v in channels.items():
        blend[I[k]] = v
    return SemanticCode(t_ms, np.zeros(6, np.float32), blend)


# ── layout and badges ────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["grid", "spotlight", "sidebar"])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_layout_rects_fit_and_do_not_overlap(mode, n):
    from semface.app.callview import layout_rects
    w, h = 1280, 720
    rects = layout_rects(n, mode, w, h, focus=min(1, n - 1))
    assert len(rects) == n
    for x, y, a, b in rects:
        assert a == b and a >= 48                          # square tiles
        assert x >= 0 and y >= 0 and x + a <= w + 1e-6 and y + b <= h + 1e-6
    for i in range(n):
        for j in range(i + 1, n):
            xi, yi, si, _ = rects[i]
            xj, yj, sj, _ = rects[j]
            overlap = min(xi + si, xj + sj) - max(xi, xj) > 1e-6 and min(yi + si, yj + sj) - max(yi, yj) > 1e-6
            assert not overlap
    if mode != "grid" and n > 1:
        sizes = [r[2] for r in rects]
        assert sizes[1] == max(sizes) and sizes.count(max(sizes)) == 1    # the focus is the big one


def test_signal_bars():
    from semface.app.callview import signal_bars
    assert signal_bars(None, None, None) == 4
    assert signal_bars(0.0, 100, 25) == 4
    assert signal_bars(0.05, 100, 25) == 2
    assert signal_bars(0.2, 700, 5) == 0
    assert signal_bars(0.0, 100, 25, connected=False) == 0
    worse = [signal_bars(x, None, None) for x in (0.0, 0.02, 0.05, 0.2)]
    assert worse == sorted(worse, reverse=True)


def test_level_meter_rises_at_once_and_decays():
    from semface.app.client import LevelMeter
    m = LevelMeter(release_s=0.5)
    m.feed(0.8, now=10.0)
    assert m.value(10.0) == pytest.approx(0.8)
    assert m.value(10.5) == pytest.approx(0.8 * math.exp(-1), rel=1e-6)
    m.feed(0.1, now=10.5)                                   # falls back gently, not at once
    assert 0.1 < m.value(10.5) < 0.8


def test_voice_level_and_mouth_motion():
    from semface.app.client import mouth_motion, voice_level
    assert voice_level(np.zeros(480, np.float32)) == 0.0
    loud = 0.3 * np.sin(np.linspace(0, 200, 960)).astype(np.float32)
    assert voice_level(loud) == 1.0
    quiet = (10 ** (-40 / 20) * np.sqrt(2)) * np.sin(np.linspace(0, 200, 960)).astype(np.float32)
    assert 0.3 < voice_level(quiet) < 0.5                   # -40 dBFS sits in the middle
    a, b = code(jawOpen=0.0).blend, code(jawOpen=0.5).blend
    assert mouth_motion(None, a) == 0.0
    assert mouth_motion(a, b) > mouth_motion(a, a)


def test_find_avatars(tmp_path):
    from semface.app.avatars import avatar_label, find_avatars
    repo = tmp_path / "kit" / "repo"
    (repo / "weights" / "personal" / "zed").mkdir(parents=True)
    (repo / "weights" / "personal" / "amy").mkdir(parents=True)
    (repo / "weights" / "personal" / "empty").mkdir(parents=True)
    for d in ("zed", "amy"):
        (repo / "weights" / "personal" / d / "avatar.pt").write_bytes(b"x")
    (repo / "weights" / "personal" / "amy" / "refiner.pt").write_bytes(b"x")
    refs = tmp_path / "kit" / "refs"
    refs.mkdir()
    (refs / "s42_tracked.pt").write_bytes(b"x")
    (refs / "s42_refiner.pt").write_bytes(b"x")
    found = find_avatars(str(repo))
    assert [a.name for a in found] == ["amy", "zed", "s42"]
    assert found[0].refiner and not found[1].refiner and found[2].kind == "kit" and found[2].refiner
    assert avatar_label(found[0].tracked) == "amy" and avatar_label(found[2].tracked) == "s42"


# ── expression shaping ───────────────────────────────────────────────────────

def test_expressiveness_scales_expression_not_blinks_or_gaze():
    from semface.app.expression import ExpressionShaper
    sh = ExpressionShaper(gain=1.5, eye_contact=False)
    out = sh(code(mouthSmileLeft=0.4, jawOpen=0.8, eyeBlinkLeft=0.6, eyeLookDownLeft=0.3), 0.0)
    assert out.blend[I["mouthSmileLeft"]] == pytest.approx(0.6)
    assert out.blend[I["jawOpen"]] == 1.0                   # clipped
    assert out.blend[I["eyeBlinkLeft"]] == pytest.approx(0.6)
    assert out.blend[I["eyeLookDownLeft"]] == pytest.approx(0.3)
    assert ExpressionShaper(gain=1.0, eye_contact=False)(code(jawOpen=0.3), 0.0).blend[I["jawOpen"]] \
        == pytest.approx(0.3)


def test_eye_contact_recentres_a_steady_offset_and_keeps_glances():
    from semface.app.expression import ExpressionShaper
    sh = ExpressionShaper(gain=1.0, eye_contact=True, gaze_tau_s=2.0, deadzone=0.1)
    look = dict(eyeLookDownLeft=0.25, eyeLookDownRight=0.25, eyeLookOutLeft=0.08, eyeLookInRight=0.08)
    t = 0.0
    for _ in range(300):                                    # 10 s at 30 fps looking at the screen
        out = sh(code(**look), t)
        t += 1 / 30
    gaze = [I[f"eyeLook{d}{s}"] for s in ("Left", "Right") for d in ("Down", "Up", "In", "Out")]
    assert np.abs(out.blend[gaze]).max() < 0.02             # eyes on the viewer
    small = dict(look, eyeLookDownLeft=0.3, eyeLookDownRight=0.3)   # reading a line lower: held
    assert np.abs(sh(code(**small), t).blend[gaze]).max() < 0.02
    away = dict(look, eyeLookOutLeft=0.0, eyeLookInLeft=0.5, eyeLookInRight=0.0, eyeLookOutRight=0.5)
    out = sh(code(**away), t + 0.03)                        # a real glance to the side goes through
    assert out.blend[I["eyeLookInLeft"]] > 0.3 and out.blend[I["eyeLookOutRight"]] > 0.3


def test_eye_contact_ignores_blinks():
    from semface.app.expression import ExpressionShaper
    sh = ExpressionShaper(eye_contact=True, gaze_tau_s=0.5)
    t = 0.0
    for _ in range(60):
        sh(code(eyeLookDownLeft=0.2, eyeLookDownRight=0.2), t)
        t += 1 / 30
    before = sh._center.copy()
    for _ in range(30):                                     # a long blink drags the gaze channels down
        sh(code(eyeBlinkLeft=1.0, eyeBlinkRight=1.0, eyeLookDownLeft=0.8, eyeLookDownRight=0.8), t)
        t += 1 / 30
    assert np.allclose(sh._center, before)


# ── receiver: interpolation and idle presence ────────────────────────────────

def test_interpolate():
    from semface.app.expression import interpolate
    a, b = code(0, jawOpen=0.0), code(40, jawOpen=0.4)
    b.pose[0] = 10.0
    mid = interpolate(a, b, 0.5)
    assert mid.blend[I["jawOpen"]] == pytest.approx(0.2) and mid.pose[0] == pytest.approx(5.0)
    assert interpolate(a, b, 0.0).blend[I["jawOpen"]] == 0.0
    assert interpolate(a, b, 7.0).blend[I["jawOpen"]] == pytest.approx(0.4)
    blink_a, blink_b = code(0, eyeBlinkLeft=0.0, eyeBlinkRight=0.0), code(40, eyeBlinkLeft=1.0, eyeBlinkRight=1.0)
    assert interpolate(blink_a, blink_b, 0.4).blend[I["eyeBlinkLeft"]] == 0.0   # no half blink
    assert interpolate(blink_a, blink_b, 0.6).blend[I["eyeBlinkLeft"]] == 1.0


def test_idle_motion_blinks_and_stays_small():
    from semface.app.expression import IdleMotion
    idle = IdleMotion(seed=3)
    ts = np.arange(0, 12, 1 / 30)
    codes = [idle.code(t) for t in ts]
    blinks = np.array([c.blend[I["eyeBlinkLeft"]] for c in codes])
    closed = (blinks > 0.9).astype(int)
    assert 2 <= np.sum(np.diff(closed) == 1) <= 8           # a few blinks in 12 s
    poses = np.stack([c.pose for c in codes])
    assert np.abs(poses[:, :3]).max() < 6.0 and poses[:, :3].std() > 0.3
    again = IdleMotion(seed=3)
    assert np.allclose(again.code(1.0).pose, IdleMotion(seed=3).code(1.0).pose)


def test_jitter_peek_next():
    from semface.app.media import MotionJitterBuffer
    jb = MotionJitterBuffer()
    assert jb.peek_next() is None
    for t in (0, 40, 80):
        jb.put(code(t))
    assert jb.take_due(45, 0).t_ms == 40
    assert jb.peek_next().t_ms == 80 and len(jb) == 1


def test_receiver_draws_between_codes():
    from semface.app.codec import ReceiverCodec, make_renderer
    rx = ReceiverCodec(make_renderer("stub"))
    rx.set_reference([np.zeros((64, 64, 3), np.uint8)])
    rx.interpolate = True
    a, b = code(1000, jawOpen=0.0), code(1040, jawOpen=0.4)
    rx.jitter.put(a)
    rx.jitter.put(b)
    assert rx.frame_for(1020, 0.0) is not None
    assert rx.interp_alpha == pytest.approx(0.5)
    assert rx.last_code.blend[I["jawOpen"]] == pytest.approx(0.2)
    assert rx.frame_for(1021, 0.0, only_if_changed=True) is None        # same 1/60 s step
    assert rx.frame_for(1038, 0.0, only_if_changed=True) is not None    # the next step redraws
    rx.interpolate = False
    rx.frame_for(1039, 0.0)
    assert rx.last_code.blend[I["jawOpen"]] == 0.0
    idle = code(5, jawOpen=0.1)
    assert rx.render_code(idle) is not None and rx.last_code is idle


# ── settings dialog ──────────────────────────────────────────────────────────

def test_settings_dialog_reports_changes():
    from semface.app import ui
    from semface.app.settings import Field, SettingsDialog
    ui.ensure_app()
    got = []
    fields = [Field("cam", "Camera", "choice", 1, ((0, "A"), (1, "B")), section="Camera"),
              Field("lvl", "Level", "meter", section="Audio"),
              Field("test", "Test", "button", "Play", section="Audio"),
              Field("gain", "Expressiveness", "slider", 100, lo=50, hi=160, unit="%", section="Avatar"),
              Field("eyes", "Eye contact", "check", True, section="Avatar"),
              Field("n", "a note", "note")]
    dlg = SettingsDialog(fields, lambda k, v: got.append((k, v)), level=lambda: 0.5)
    w = dlg.widgets
    assert w["cam"].currentData() == 1
    w["cam"].setCurrentIndex(0)
    w["gain"].slider.setValue(130)
    w["eyes"].setChecked(False)
    w["test"].click()
    dlg._update_meters()
    assert w["lvl"].value() == 50
    assert got == [("cam", 0), ("gain", 130), ("eyes", False), ("test", None)]
    dlg.close()


def test_green_room_state_paints():
    from semface.app import callview as cv
    from semface.app import ui
    ui.ensure_app()
    img = np.full((96, 96, 3), 120, np.uint8)
    st = cv.CallState([cv.Tile("Me (you)", img, key="", is_self=True, view="avatar")],
                      [cv.Control("J", "Join now", "join", "video", "primary")],
                      green_room=True, waiting="Bob is in the call")
    win = cv.CallWindow("SemFace", "test", 256, lambda: st, lambda a: None)
    win.resize(900, 700)
    win._tick()
    assert not win.grab().isNull()
    assert any(a == "selfview:camera" for _, a in win.grid._hits)      # the tile's view switch
    win._closed = True
    win.close()


# ── studio backgrounds ───────────────────────────────────────────────────────

def test_backgrounds_are_deterministic_and_sized():
    from semface.app import backgrounds as B
    assert B.make("none") is None and B.make("nonsense") is None
    for name in B.names()[1:]:
        img = B.make(name, 128)
        assert img.shape == (128, 128, 3) and img.dtype == np.uint8
        assert np.array_equal(img, B._make.__wrapped__(name, 128))      # same on every machine
        assert B.label(name)
    assert not np.array_equal(B.make("studio", 64), B.make("blue", 64))


def test_receiver_draws_over_the_background():
    from semface.app import backgrounds as B
    from semface.app.codec import ReceiverCodec, make_renderer
    rx = ReceiverCodec(make_renderer("stub", overlay=False))
    rx.set_background(B.make("blue", 64))                   # before the avatar exists: kept for it
    rx.set_reference([np.full((64, 64, 3), 200, np.uint8)])
    c = code(0)
    c.pose[0] = 40.0                                        # turned: the stub leaves a strip uncovered
    rgb = rx.render_code(c)
    bg = rx.renderer.set_background.__self__ and rx.avatar.state["background"]
    uncovered = ~np.all(rgb == 200, axis=2)
    assert uncovered.any() and np.array_equal(rgb[uncovered], bg[uncovered])
    assert rx.set_background(None)
    assert not (~np.all(rx.render_code(c) == 200, axis=2) & np.all(rx.render_code(c) == bg, axis=2)).any()


# ── "Create my avatar" ───────────────────────────────────────────────────────

FAKE_PERSONALIZE = r'''
import argparse, json, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--reference", "--name", "--steps", "--lr", "--out-root"):
    ap.add_argument(a)
args = ap.parse_args()
out = Path(args.out_root) / args.name
assert (out / "photo.jpg").is_file() and Path(args.reference) == out / "photo.jpg"
print("tracked photo.jpg in 3 s", flush=True)
print("overall: {'student_psnr': 25.0}", flush=True)
for s in range(100, int(args.steps) + 1, 100):
    print(f"step {s:6d}  loss 0.1000  l1 0.0500", flush=True)
print("overall: {'student_psnr': 29.0}", flush=True)
(out / "avatar.pt").write_bytes(b"a")
(out / "refiner.pt").write_bytes(b"r")
(out / "report.json").write_text(json.dumps({"shared": {"student_psnr": 25.0, "student_csim": 0.85},
                                             "personal": {"student_psnr": 29.0, "student_csim": 0.93}}))
print(f"\n{args.name}: PSNR vs the teacher 25.00 -> 29.00 dB", flush=True)
print(f"call with: --avatar {out / 'avatar.pt'} --my-refiner {out / 'refiner.pt'}", flush=True)
'''


def test_wizard_progress_parser():
    from semface.app.wizard import ProgressParser, slug
    p = ProgressParser(steps=1000)
    assert p.fraction == 0.0
    p.feed("tracked me.jpg in 41 s")
    p.feed("overall: {...}")
    assert p.stage == "tracked"
    p.feed("step    500  loss 0.0300  l1 0.0100")
    assert p.stage == "train" and 0.14 < p.fraction < 0.93 and "500 of 1,000" in p.message
    p.feed("overall: {...}")
    assert p.stage == "check"
    p.feed("me: PSNR vs the teacher 25.04 -> 29.42 dB, SSIM ...")
    p.feed("call with: --avatar x --my-refiner y")
    assert p.fraction == 1.0 and p.result.startswith("25.04")
    assert slug(" Amal P. ") == "amal_p" and slug("!!") == "me"


def test_wizard_runs_the_maker_and_returns_the_avatar(tmp_path):
    import sys
    import time as _time
    from PySide6.QtWidgets import QApplication
    from semface.app import ui
    from semface.app.wizard import AvatarWizard
    ui.ensure_app()
    fake = tmp_path / "fake_personalize.py"
    fake.write_text(FAKE_PERSONALIZE)
    root = tmp_path / "personal"
    w = AvatarWizard(camera=-1, name="Tester", personal_root=root, command=[sys.executable, "-u", str(fake)])
    w._set_photo(np.full((120, 100, 3), 128, np.uint8))
    w.quality.button(0).setChecked(True)                    # quick: 800 steps
    w._start()
    deadline = _time.monotonic() + 30
    while w.result is None and w.proc is not None and _time.monotonic() < deadline:
        QApplication.processEvents()
        _time.sleep(0.02)
    QApplication.processEvents()
    assert w.result == (str(root / "tester" / "avatar.pt"), str(root / "tester" / "refiner.pt"))
    assert w.bar.value() == 1000 and "25.0 → 29.0 dB" in w.stage.text()
    w.done(0)


# ── chat, translation and the transcript ────────────────────────────────────

class _Relay:
    """Stands in for the audio relay's translation service."""

    def __init__(self):
        self.asked = []

    def request_translation(self, texts, source, target, callback, timeout_s=15.0):
        self.asked.append((tuple(texts), source, target))
        callback([f"[{target}] {t}" for t in texts])


def _chat_app(speaks="en", hear="", relay=None):
    """A ConferenceApp with only what chat needs (no camera, GPU or network)."""
    import argparse
    import itertools
    import queue
    from semface.app import client as C

    class App(C.ConferenceApp):
        def __init__(self):                          # skip the real constructor
            self.args = argparse.Namespace(name="Alice", room="demo", speaks=speaks, hear=hear)
            self.chat, self.transcript, self.panel = [], {}, ""
            self._panel_version = self._chat_unread = 0
            self._notices = queue.Queue()
            self._seq = itertools.count()
            self.relay, self.speaker, self.sounds_on = relay, None, True
            self.remotes = {}
            self.recorder = None
            self.natural_motion = True
            self.sent = []

        def _broadcast_ctrl(self, msg):
            self.sent.append(msg)

    app = App()
    bob = C.RemoteState.__new__(C.RemoteState)
    bob.peer_id, bob.name = "p1", "Bob"
    app.remotes["p1"] = bob
    return app, bob


def test_chat_send_and_receive_with_translation():
    relay = _Relay()
    app, bob = _chat_app(speaks="en", relay=relay)
    app.send_chat("  hello there  ")
    assert app.sent[-1]["type"] == "chat" and app.sent[-1]["text"] == "hello there"
    assert app.sent[-1]["lang"] == "en" and len(app.sent[-1]["id"]) == 10
    app.send_chat("   ")                                  # nothing to send
    assert len(app.sent) == 1 and app.chat[-1]["mine"]

    v = app._panel_version
    app._receive_chat(bob, {"type": "chat", "text": "ආයුබෝවන්", "lang": "si"})
    assert relay.asked == [(("ආයුබෝවන්",), "si", "en")]
    assert app.chat[-1]["translated"] == "[en] ආයුබෝවන්" and app._panel_version > v
    assert app._chat_unread == 1 and "Bob" in app._notices.get_nowait()
    app._receive_chat(bob, {"type": "chat", "text": "same language", "lang": "en"})
    assert len(relay.asked) == 1                          # no translation needed
    app._receive_chat(bob, {"type": "chat", "text": "", "lang": "en"})
    assert len(app.chat) == 3                             # empty messages are dropped

    lines = app._chat_lines()
    assert [ln.mine for ln in lines] == [True, False, False]
    assert lines[1].text == "[en] ආයුබෝවන්" and "ආයුබෝවන්" in lines[1].original

    app.set_panel("chat")                                 # opening the chat reads everything
    assert app._chat_unread == 0
    app._receive_chat(bob, {"type": "chat", "text": "seen at once", "lang": "en"})
    assert app._chat_unread == 0


def test_chat_button_shows_unread_badge():
    app, bob = _chat_app()
    app._receive_chat(bob, {"type": "chat", "text": "ping", "lang": "en"})
    app.mic_muted = app.cam_paused = app.hand_raised = app.captions_on = app.show_stats = False
    app.sender = app.source = None
    app._ref_changing = app._self_building = False
    app.joined, app.layout = True, "grid"
    chat = next(c for c in app._controls() if c.action == "panel:toggle-chat")
    assert chat.key == "T" and chat.badge == "1" and chat.kind == "default"
    app.set_panel("chat")
    chat = next(c for c in app._controls() if c.action == "panel:toggle-chat")
    assert chat.badge == "" and chat.kind == "on"
    more = next(c for c in app._controls() if c.action == "more:menu")
    assert any(m.action == "panel:transcript" for m in more.menu)


def test_transcript_merges_speech_and_chat_in_order(tmp_path):
    app, bob = _chat_app()
    from semface.app import client as C
    bob.captions = C.CaptionTrack()
    app._on_caption("p1", 1, "Good morning")
    app._on_caption("p1", 1, "Good morning everyone")      # the same sentence, grown
    app.send_chat("morning!")
    app._on_caption("p1", 2, "Shall we start?")
    rows = app._transcript_entries()
    assert [r[2] for r in rows] == ["Good morning everyone", "morning!", "Shall we start?"]
    assert [r[3] for r in rows] == ["speech", "chat", "speech"]
    md = app.transcript_markdown()
    assert md.startswith("# SemFace call: room 'demo'") and "Alice, Bob" in md
    assert "Bob**: Good morning everyone" in md and "Alice (you)** (chat): morning!" in md
    out = tmp_path / "t.md"
    assert app.export_transcript(str(out)) and out.read_text(encoding="utf-8") == md
    assert not app.export_transcript(str(tmp_path / "missing" / "t.md"))


def test_chat_panel_sends_and_renders():
    from semface.app import callview as cv
    from semface.app import ui
    ui.ensure_app()
    panel = cv.ChatPanel()
    got = []
    panel.action.connect(got.append)
    lines = (cv.ChatLine("Bob", "hi <b>you</b>", "Sinhala: ආයුබෝවන්", "10:02"),
             cv.ChatLine("Alice", "hello", "", "10:03", mine=True))
    panel.set_state(cv.CallState([], [], panel="chat", chat=lines, panel_version=1))
    html = panel.view.toHtml()
    assert "hi &lt;b&gt;you&lt;/b&gt;" in html and "You" in html and "Sinhala" in html
    panel.input.setText("  sent from the box ")
    panel._send()
    assert got == ["chat:sent from the box"] and panel.input.text() == ""
    panel._send()                                         # empty: nothing
    assert len(got) == 1
    panel.set_state(cv.CallState([], [], panel="transcript", panel_version=1))
    assert panel.input_row.isHidden() and not panel.export_btn.isHidden()
    panel.export_btn.click()
    assert got[-1] == "transcript:export"
    assert "No messages yet" in cv.panel_html((), "chat")


def test_dock_buttons_show_without_a_blank_frame():
    from semface.app import callview as cv
    from semface.app import ui
    ui.ensure_app()
    st = cv.CallState([], [cv.Control("M", "Mute", "mic", "mic")])
    win = cv.CallWindow("SemFace", "test", 256, lambda: st, lambda a: None)
    win.resize(900, 700)
    win.show()
    win._tick()
    win._set_controls((cv.Control("M", "Mute", "mic", "mic"),
                       cv.Control("T", "Chat", "panel:toggle-chat", "chat", group=1, badge="2")))
    buttons = [win._dock_lay.itemAt(i).widget() for i in range(win._dock_lay.count())]
    buttons = [b for b in buttons if isinstance(b, cv._DockButton)]
    assert len(buttons) == 2 and all(b.isVisible() and b.width() > 0 for b in buttons)
    win._closed = True
    win.close()


# ── light and dark theme ─────────────────────────────────────────────────────

def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_light_theme_text_is_readable():
    from semface.app import theme as th
    p = th.PALETTES["light"]
    pairs = [("TEXT", "BG"), ("TEXT", "SURFACE"), ("TEXT", "SURFACE_HI"), ("MUTED", "BG"), ("MUTED", "SURFACE"),
             ("ON_ACCENT", "ACCENT"), ("ON_GREEN", "GREEN"), ("ON_ACCENT", "RED"), ("CHIP_FG", "CHIP_BG"),
             ("REC_FG", "REC_BG"), ("BW_FG", "BW_BG"), ("AMBER", "SURFACE"), ("RED", "SURFACE"),
             ("GREEN", "SURFACE"), ("ACCENT", "SURFACE"), ("ON_ICON", "ON_BG"), ("OFF_ICON", "OFF_BG")]
    low = {f"{a} on {b}": round(_contrast(p[a], p[b]), 2) for a, b in pairs if _contrast(p[a], p[b]) < 4.5}
    assert not low                                        # WCAG AA for normal text
    assert set(th.PALETTES["light"]) == set(th.PALETTES["dark"])


def test_theme_switches_every_open_window():
    from semface.app import callview as cv
    from semface.app import theme as th
    from semface.app import ui
    app = ui.ensure_app()
    start = th.NAME
    win = None
    try:
        ui.apply_theme("light")
        img = np.full((96, 96, 3), 120, np.uint8)
        st = cv.CallState([cv.Tile("Bob", img, key="b"), cv.Tile("Me (you)", None, key="", is_self=True)],
                          [cv.Control("M", "Mute", "mic", "mic", "off")], panel="chat", panel_version=1,
                          chat=(cv.ChatLine("Bob", "hi", "", "10:02"),))
        win = cv.CallWindow("SemFace", "test", 256, lambda: st, lambda a: None)
        win.resize(900, 700)
        win.show()
        win._tick()
        assert th.PALETTES["light"]["TEXT"] in win.panel.view.toHtml()
        before = win._dock_lay.itemAt(0).widget()
        assert ui.apply_theme("dark") and not ui.apply_theme("dark")
        assert app.styleSheet() == th.stylesheet() and th.PALETTES["dark"]["BG"] in app.styleSheet()
        assert ui.GREEN == th.PALETTES["dark"]["GREEN"]           # ui.X follows the theme
        win._tick()
        assert th.PALETTES["dark"]["TEXT"] in win.panel.view.toHtml()
        assert win._dock_lay.itemAt(0).widget() is not before     # dock icons redrawn
        assert not win.grab().isNull()
    finally:
        ui.apply_theme(start or th.DEFAULT)
        if win is not None:
            win._closed = True
            win.close()


def test_theme_setting_applies_and_is_saved():
    from semface.app import client as C
    from semface.app import theme as th
    from semface.app import ui
    ui.ensure_app()
    start = th.NAME
    app, _ = _chat_app()
    app._pending_prefs = {}
    try:
        app._on_setting("theme", "dark")
        assert th.NAME == "dark" and app._pending_prefs == {"theme": "dark"}
        app._on_setting("theme", "light")
        assert th.NAME == "light" and app._pending_prefs == {"theme": "light"}
    finally:
        ui.apply_theme(start or th.DEFAULT)
    assert C.parse_args(["--theme", "dark"]).theme == "dark"
    assert C.parse_args([]).theme is None                         # the saved setting decides


def test_theme_toggles_from_the_lobby_and_the_call_menu(monkeypatch):
    from semface.app import theme as th
    from semface.app import ui
    ui.ensure_app()
    start = th.NAME
    saved = []
    monkeypatch.setattr(ui, "save_prefs", lambda **kw: saved.append(kw))
    try:
        ui.apply_theme("light")
        lobby = ui.LobbyDialog(name="Alice", camera=-1)
        assert lobby.theme_btn.toolTip() == "Dark mode"
        lobby.theme_btn.click()
        assert th.NAME == "dark" and saved[-1] == {"theme": "dark"}
        assert lobby.theme_btn.toolTip() == "Light mode"          # the button follows
        lobby.theme_btn.click()
        assert th.NAME == "light" and saved[-1] == {"theme": "light"}
        lobby.close()

        app, _ = _chat_app()
        app.mic_muted = app.cam_paused = app.hand_raised = app.captions_on = app.show_stats = False
        app.sender = app.source = None
        app._ref_changing = app._self_building = False
        app.joined, app.layout = True, "grid"
        more = next(c for c in app._controls() if c.action == "more:menu")
        entry = next(m for m in more.menu if m.action == "theme")
        assert entry.key == "B" and entry.label == "Dark mode" and entry.icon == "moon"
        app.set_theme("dark")
        assert th.NAME == "dark" and saved[-1] == {"theme": "dark"}
        more = next(c for c in app._controls() if c.action == "more:menu")
        assert next(m for m in more.menu if m.action == "theme").label == "Light mode"
    finally:
        ui.apply_theme(start or th.DEFAULT)


# ── echo cancellation in the call's audio path ──────────────────────────────

def test_echo_is_removed_between_the_speaker_and_the_relay(monkeypatch):
    """The speaker mixer's blocks reach the canceller (on_played) and the
    mic chunk is cleaned before it is metered and sent; the wire stamp moves
    back by the processing delay."""
    import threading
    from semface.app import client as C
    from semface.app import media
    from semface.app.dsp import VoiceProcessor

    rng = np.random.default_rng(3)
    mic_rate, far_rate, block = 48000, 24000, 480
    app = C.ConferenceApp.__new__(C.ConferenceApp)
    app.dsp = VoiceProcessor(mic_rate, far_rate)
    app._mic_level, app._my_voice = C.LevelMeter(), C.LevelMeter()
    app.mic_muted, app.joined, app.recorder = False, True, None
    app.mic = type("Mic", (), {"sample_rate": mic_rate})()
    sent = []
    app.relay = type("Relay", (), {"send_mic": lambda self, pcm, t: sent.append((pcm, t))})()

    mixer = media.SpeakerMixer.__new__(media.SpeakerMixer)   # no audio device
    mixer._lock, mixer._buffers, mixer.underruns = threading.Lock(), {}, 0
    mixer.on_played = app._on_played

    # far speech-like noise, echoed 60 ms later through a short decaying room
    far = (rng.standard_normal(far_rate * 6) * 0.1).astype(np.float32)
    up = np.repeat(far, 2)                                   # what the mic hears, at 48 kHz
    room = 0.5 * np.exp(-np.arange(2400) / 300.0).astype(np.float32) * rng.choice([-1, 1], 2400)
    echo = np.convolve(up, room)[: up.size]
    echo = np.concatenate([np.zeros(2880, np.float32), echo])[: up.size].astype(np.float32)
    monkeypatch.setattr(C, "capture_clock_ms", lambda: 100000.0)
    out = np.zeros((block, 1), np.float32)
    mixer._buffers["p"] = far.copy()
    for k in range(far.size // block):
        mixer._cb(out, block, None, None)                     # the speaker plays 20 ms...
        app._on_mic_chunk(echo[2 * k * block: 2 * (k + 1) * block].copy())   # ...the mic hears it
    got = np.concatenate([p for p, _ in sent])
    tail = slice(got.size - mic_rate, got.size)               # the last second
    erle = 10 * np.log10(np.mean(echo[tail] ** 2) / max(np.mean(got[tail] ** 2), 1e-12))
    assert erle > 20, erle
    assert app.dsp.delay_ms is not None and abs(app.dsp.delay_ms - 60) < 5
    assert "echo cut" in app._dsp_text()
    # the stamp marks when the first *sent* sample was captured: earlier by the DSP's delay
    assert sent[-1][1] == int(100000.0 - 20 - app.dsp.latency_ms) and app.dsp.latency_ms > 5


def test_wav_files_stand_in_for_the_microphone_and_the_speaker(tmp_path):
    import time

    import soundfile as sf

    from semface.app import media
    tone = np.sin(np.arange(16000 // 5) * 0.1).astype(np.float32) * 0.5          # 0.2 s at 16 kHz
    sf.write(tmp_path / "in.wav", tone, 16000)
    got = []
    mic = media.WavMic(got.append, 20, str(tmp_path / "in.wav"), start_after_s=0.04)
    spk = media.WavSpeaker(str(tmp_path / "out.wav"), 24000)
    played = []
    spk.on_played = played.append
    spk.push("a", np.full(4800, 0.25, np.float32))
    mic.start(); spk.start()
    time.sleep(0.6)
    mic.close(); spk.close()
    pcm = np.concatenate(got)
    assert mic.sample_rate == 16000 and all(len(g) == 320 for g in got)
    assert np.allclose(pcm[:640], 0) and np.allclose(pcm[640:640 + len(tone)], tone, atol=1e-3)   # silence, then the file
    assert 15 <= len(got) <= 40                                                  # real time, not all at once
    out, sr = sf.read(tmp_path / "out.wav")
    assert sr == 24000 and abs(int((out > 0.2).sum()) - 4800) <= 480 and len(played) > 10


def test_a_call_with_a_window_is_measured_too(tmp_path):
    import json
    import time
    from types import SimpleNamespace as NS
    from semface.app.headless import HeadlessRunner

    stats = tmp_path / "call_stats" / "Host.json"
    args = NS(name="Host", room="fyp", renderer="stub", fp16=True, bundle=3, no_bundle_delta=False, bundle_max_ms=0, fps=30,
              video=None, self_preview_fps=0, speaks="en", hear="es", frames_out=None, stats_every=0.02, warmup=0.0,
              stats_json=str(stats), duration=0)
    count = NS(total_packets=0, total_bytes=0)
    codec = NS(received=0, lost=0, dropped=0, ready=True)
    remote = NS(peer_id="p", name="Guest", codec=codec, renders=NS(total_packets=0))
    peer = NS(_channels_open=True, stats_tx=NS(motion=count), stats_rx=NS(motion=count), transport_counters=lambda: None)
    app = NS(frame_hook=None, peers={"p": peer}, remotes={"p": remote}, _tx_video=count, relay=object(), sender=None,
             self_preview=False, self_codec=None, source=NS(), bundler=NS(fmt="R"), running=True)
    finish = HeadlessRunner(app, args).watch()
    for i in range(30):
        codec.received += 3
        if i == 15:
            codec.received = 0                          # they reconnected: the counters begin again
        app.frame_hook("Guest", None, None, 120, 16.0)
        time.sleep(0.01)
    finish()
    out = json.loads(stats.read_text(encoding="utf-8"))
    assert out["hears"] == "es" and out["peers"]["Guest"]["rx_codes_per_s"] > 0
    assert out["peers"]["Guest"]["latency_ms"]["p50"] == 120
