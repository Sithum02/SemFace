"""End-to-end smoke test of the call window: a real two-client call on one
machine, with the window off screen and every dock action scripted.

    python tools/app_ui_smoke.py --out outputs/app_smoke/ui

Starts a signaling server and a headless peer ("Bob", stub renderer, synthetic
face), then runs "Alice" in-process with the real call window on Qt's
offscreen platform. A script presses the buttons (camera off/on, hand,
reactions, layouts, pin, stats, reset neutral face...), saves a screenshot after
each step and fails on any exception in the client. No camera, GPU or audio is
used. The PNGs show the window's layout (fonts may be missing offscreen).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PORT = 8799


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="outputs/bench/stub_laptop.mp4", help="any clip (the face is synthetic)")
    ap.add_argument("--out", default="outputs/app_smoke/ui")
    ap.add_argument("--onscreen", action="store_true", help="use the normal Qt platform (a window appears)")
    args = ap.parse_args(argv)
    if not args.onscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    sig = subprocess.Popen([py, "-m", "semface.app.signaling", "--host", "127.0.0.1", "--port", str(PORT)],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    common = ["--room", "uismoke", "--renderer", "stub", "--tracker", "synthetic", "--video", args.video,
              "--reference-from-video", "--no-audio", "--stun", "--signaling", f"ws://127.0.0.1:{PORT}/ws"]
    time.sleep(1.5)
    bob = subprocess.Popen([py, "-m", "semface.app.client", "--name", "Bob", *common, "--headless",
                            "--duration", "45"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors: list = []
    try:
        from semface.app import callview as cv
        from semface.app import client as C
        from semface.app import ui

        ui.ensure_app()
        a = C.parse_args(["--name", "Alice", *common])
        if C.complete_args(a):
            raise SystemExit("bad args")
        app = C.ConferenceApp(a)

        steps = [
            (4.0, None, "0_green_room"),
            (0.3, "!settings", None),               # screenshots the settings dialog itself
            (0.3, "!expressive", None),
            (0.3, "!background", None),
            (0.2, "join", None),
            (5.0, None, "1_joined"),
            (0.3, "record", "1b_recording"),
            (1.0, "camera", "2_camera_off"),
            (2.0, "camera", None),
            (1.0, "hand", "3_hand"),
            (0.5, "react:👍", None),
            (0.3, "react:🎉", "4_reactions"),
            (1.0, "layout:spotlight", "5_spotlight"),
            (1.0, "stats", "6_stats"),
            (2.5, "stats", None),
            (0.5, "layout:sidebar", "7_sidebar"),
            (0.5, "selfview:camera", "8_selfview_camera"),
            (1.5, "selfview:avatar", None),
            (0.5, "neutral", "9_neutral_countdown"),
            (4.5, None, "10_neutral_done"),
            (0.3, "!peer_cam_off", None),
            (1.5, None, "12_peer_camera_off_idle"),
            (0.3, "!peer_cam_on", None),
            (0.3, "!smooth_on", None),
            (2.0, None, "13_smooth"),
            (0.3, "!peer_chat", "14_chat_unread"),
            (0.5, "panel:toggle-chat", None),
            (0.3, "chat:Hello from the smoke test", "15_chat"),
            (0.5, "panel:transcript", "16_transcript"),
            (0.3, "!transcript", None),
            (0.3, "panel:", None),
            (0.5, "layout:grid", None),
            (0.5, "captions", None),
            (0.3, "!netsim_on", None),
            (3.0, None, "17_badnet_natural_on"),
            (0.3, "natural", None),
            (2.5, None, "18_badnet_natural_off"),
            (0.3, "natural", None),
            (0.3, "!netsim_off", None),
            (0.3, "!rec_stop", None),
            (0.5, "hand", "11_end"),
        ]
        orig = cv.CallWindow

        class Scripted(orig):
            def __init__(self, *a_, **k_):
                super().__init__(*a_, **k_)
                self.resize(1280, 800)
                threading.Thread(target=self._script, daemon=True).start()

            def _script(self):
                from PySide6.QtCore import QMetaObject, Qt
                try:
                    for delay, action, shot in steps:
                        time.sleep(delay)
                        if action:
                            self._pending = action
                            QMetaObject.invokeMethod(self, "_run_pending", Qt.BlockingQueuedConnection)
                        if shot:
                            self._shot = str(out / f"{shot}.png")
                            QMetaObject.invokeMethod(self, "_take_shot", Qt.BlockingQueuedConnection)
                    time.sleep(0.5)
                except Exception:
                    errors.append(traceback.format_exc())
                self._pending = "leave"
                QMetaObject.invokeMethod(self, "_run_pending", Qt.QueuedConnection)

        from PySide6.QtCore import Slot

        def _run_pending(self):
            try:
                if self._pending.startswith("!"):
                    special(self, self._pending[1:])
                else:
                    self._action(self._pending)
            except Exception:
                errors.append(traceback.format_exc())

        def special(win, what):
            """Things a person does outside the dock (or on the other laptop)."""
            if what == "settings":
                from semface.app.settings import SettingsDialog
                dlg = SettingsDialog(app._settings_fields(), app._on_setting, level=app._mic_level.value,
                                     parent=win)
                dlg.show()
                from PySide6.QtWidgets import QApplication
                for _ in range(5):
                    QApplication.processEvents()
                dlg.grab().save(str(out / "0b_settings.png"))
                print("  ", out / "0b_settings.png", flush=True)
                dlg.close()
            elif what == "expressive":
                app._on_setting("expressiveness", 130)
                app._on_setting("eye_contact", True)
                assert abs(app.shaper.gain - 1.3) < 1e-6
            elif what == "background":
                app._on_setting("background", "evening")
                assert app._state_msg()["bg"] == "evening"
            elif what == "peer_cam_off":
                for r in app.remotes.values():
                    r.cam_off = True
            elif what == "peer_cam_on":
                ran = [(r.codec.motion.mode if r.codec.motion is not None else r.idle is not None)
                       for r in app.remotes.values()]
                for r in app.remotes.values():
                    r.cam_off = False
                print("   idle presence ran:", ran, flush=True)
            elif what == "peer_chat":
                for r in list(app.remotes.values())[:1]:
                    app._receive_chat(r, {"type": "chat", "text": "Can you see my avatar?", "lang": "en"})
                assert app._chat_unread == 1
            elif what == "transcript":
                md = app.transcript_markdown()
                assert "Can you see my avatar?" in md and "Hello from the smoke test" in md, md
                (out / "transcript.md").write_text(md, encoding="utf-8")
            elif what == "rec_stop":
                from semface.app.recording import CallRecording
                path = app.stop_recording()
                rec = CallRecording.open(path)
                kinds = {}
                for r in rec.iter_records():
                    kinds[r.kind] = kinds.get(r.kind, 0) + 1
                names = sorted(p.name for p in rec.participants.values())
                print(f"   recording: {rec.duration_s:.1f} s, {os.path.getsize(path) / 1024:.0f} KiB, "
                      f"people {names}, records {kinds}", flush=True)
                assert rec.complete and names == ["Alice", "Bob"], names
                assert kinds.get("motion", 0) > 100 and kinds.get("reference", 0) >= 2, kinds
            elif what == "netsim_on":
                app._on_setting("netsim", True)
                assert app.netsim_on
            elif what == "netsim_off":
                stats = [(r.netsim.dropped, r.netsim.stalls) for r in app.remotes.values() if r.netsim]
                modes = [r.codec.motion.stats_text() for r in app.remotes.values() if r.codec.motion]
                print(f"   bad network: (dropped, stalls) {stats}; {modes}", flush=True)
                assert stats and stats[0][0] > 0
                app._on_setting("netsim", False)
            elif what == "smooth_on":
                app._on_setting("smooth", "on")
                for r in app.remotes.values():
                    r._renders_before = r.renders.pps()

        def _take_shot(self):
            self._tick()                            # show the state the action just set
            self.grab().save(self._shot)
            print("  ", self._shot, flush=True)

        Scripted._run_pending = Slot()(_run_pending)
        Scripted._take_shot = Slot()(_take_shot)
        cv.CallWindow = Scripted
        C.cv.CallWindow = Scripted

        def hook(exc_type, exc, tb):
            errors.append("".join(traceback.format_exception(exc_type, exc, tb)))
        sys.excepthook = hook
        app.run()
    except Exception:
        errors.append(traceback.format_exc())
    finally:
        bob.terminate()
        sig.terminate()
        try:
            _, err = bob.communicate(timeout=10)
        except Exception:
            err = b""
    if errors:
        print("FAILED:\n" + "\n".join(errors))
        return 1
    print("ok: every scripted action ran without an exception")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
