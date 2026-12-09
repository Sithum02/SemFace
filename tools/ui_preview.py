"""Screenshots of the call window with made-up participants, no call needed.

    python tools/ui_preview.py --tracked outputs/refiner/tracked_public --out outputs/ui_preview
    python tools/ui_preview.py --theme dark --out outputs/ui_preview/dark

Renders a few situations (grid with a speaker, spotlight with the stats panel,
alone with your own tile, sidebar with captions and reactions) to PNGs, so the
design can be checked without two laptops. Use public faces only: the images
end up in the PNGs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def faces(tracked_dir: str, n: int) -> list:
    from semface.app.codec import load_tracked_avatar
    out = []
    for f in sorted(Path(tracked_dir).glob("*.pt"))[: n * 2]:
        try:
            rgb = load_tracked_avatar(str(f))["image"]
        except Exception:
            continue
        out.append(np.ascontiguousarray(np.asarray(rgb)[..., 2::-1]))
        if len(out) == n:
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracked", default="outputs/refiner/tracked_public", help="public tracked avatars (*.pt)")
    ap.add_argument("--out", default="outputs/ui_preview")
    ap.add_argument("--size", type=int, nargs=2, default=(1280, 800))
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    args = ap.parse_args(argv)

    from semface.app import callview as cv
    from semface.app import ui
    from semface.app.client import REACTIONS

    app = ui.ensure_app()
    ui.apply_theme(args.theme)
    imgs = faces(args.tracked, 5)
    if len(imgs) < 4:
        raise SystemExit(f"need 4+ tracked faces in {args.tracked}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = time.monotonic()
    C = cv.Control

    def controls(layout="grid", stats=False, chat="", unread=""):
        return [C("M", "Mute", "mic", "mic"), C("C", "Stop camera", "camera", "video"),
                C("V", "Your tile shows: avatar", "selfview", "selfview", "on"),
                C("A", "Change avatar", "avatar", "avatar", group=1),
                C("E", "Reactions", "react:menu", "smile", group=1,
                  menu=tuple(C(str(i + 1), n, f"react:{e}", text=e) for i, (e, n) in enumerate(REACTIONS))),
                C("H", "Raise hand", "hand", "hand", group=1),
                C("K", "Hide captions", "captions", "captions", "on", group=1),
                C("T", "Chat", "panel:toggle-chat", "chat", "on" if chat else "default", group=1, badge=unread),
                C("L", "Layout", "layout:next", "layout" if layout == "grid" else "spotlight", group=2),
                C("", "More", "more:menu", "more", group=2,
                  menu=(C("D", "Statistics", "stats", "stats", "on" if stats else "default"),
                        C("Y", "Transcript", "panel:transcript", "captions"),
                        C("R", "Record the call", "record", "record"))),
                C("Q", "Leave call", "leave", "leave", "danger", group=3)]

    me = cv.Tile("Amal (you)", imgs[0], "30.0 fps sent   motion 1.10 kbps   track 18 ms", key="",
                 is_self=True, view="avatar", inset=imgs[0][::2, ::2].copy())
    stats_line = "motion 0.42 kbps   audio 24.1 kbps   29 fps   render 13 ms   latency 142 ms   lost 0"
    a = cv.Tile("Nimal", imgs[1], stats_line, key="a", speaking=0.9, signal=4)
    b = cv.Tile("Kasun", imgs[2], stats_line, key="b", muted=True, signal=3, hand=True)
    c = cv.Tile("Dilini", imgs[3], stats_line, key="c", signal=2, cam_off=True,
                reactions=(("👍", now - 0.6), ("🎉", now - 1.3)))
    d = cv.Tile("Guest", None, "", key="d", status="building avatar from 2 frames…", accent=ui.AMBER)
    series = lambda base, amp: tuple(base + amp * np.sin(np.arange(60) / 6.0) + np.random.rand(60) * amp)
    stats = [cv.StatsSection("You (sending)", ("30 codes/s in 10 messages/s of 14 B",
                                               "motion 1.10 kbps payload, ~9 kbps on the wire"),
                             (cv.Series("motion", series(1.1, 0.1), "kbps", ui.GREEN),
                              cv.Series("tracking", series(18, 3), "ms", ui.AMBER))),
             cv.StatsSection("Nimal", ("motion 0.42 kbps, audio 24.1 kbps · direct",
                                       "render 13 ms, latency 142 ms"),
                             (cv.Series("frames", series(29, 1), "fps", ui.ACCENT),
                              cv.Series("latency", series(140, 15), "ms", ui.AMBER)))]

    scenes = {
        "1_grid": cv.CallState([me, a, b, c], controls(unread="2"), timer="12:41", badge="Face 0.42 kbps · 2,857× less than HD video",
                               speaker="a"),
        "2_spotlight_stats": cv.CallState([me, a, b, c, d], controls("spotlight", True), timer="12:44",
                                          badge="Face 0.42 kbps · 2,857× less than HD video", layout="spotlight",
                                          speaker="a", stats=stats, show_stats=True, recording=True),
        "3_alone": cv.CallState([cv.Tile("Amal (you)", imgs[0], key="", is_self=True, view="camera",
                                         overlay="Relax your face and look at the screen", overlay_big="2")],
                                controls(), timer="00:07"),
        "4_sidebar_captions": cv.CallState(
            [me, cv.Tile("Nimal", imgs[1], key="a", speaking=0.7, signal=4,
                         caption="Hola a todos, ¿me escuchan bien? Empecemos con la demostración."),
             b, c], controls("sidebar"), timer="31:05", layout="sidebar", pinned="a", speaker="a"),
        "5_green_room": cv.CallState(
            [cv.Tile("Amal (you)", imgs[0], key="", is_self=True, view="avatar",
                     inset=imgs[0][::2, ::2].copy(), muted=True)],
            [C("M", "Unmute", "mic", "mic_off", "off"), C("C", "Stop camera", "camera", "video"),
             C("V", "Your tile shows: avatar", "selfview", "selfview", "on"),
             C("A", "Change avatar", "avatar", "avatar", group=1), C("P", "Settings", "settings", "gear", group=1),
             C("J", "Join now", "join", "video", "primary", group=2),
             C("Q", "Leave", "leave", "leave", "danger", group=2)],
            green_room=True, waiting="Nimal and Kasun are in the call"),
        "7_chat": cv.CallState(
            [me, a, b], controls(chat="on"), timer="14:02", speaker="a", recording=True,
            badge="Face 0.42 kbps · 2,857× less than HD video", panel="chat", panel_version=1,
            chat=(cv.ChatLine("Nimal", "Can everyone see the demo window?", "", "14:00"),
                  cv.ChatLine("Amal", "Yes, all clear on my side", "", "14:00", mine=True),
                  cv.ChatLine("Kasun", "Good afternoon! I'll share the results next.",
                              "Sinhala: සුභ දහවලක්! මම ඊළඟට ප්‍රතිඵල පෙන්වන්නම්.", "14:01"))),
        "8_transcript": cv.CallState(
            [me, a, b], controls(), timer="14:05", speaker="a", panel="transcript", panel_version=1,
            transcript=(cv.ChatLine("Nimal", "So this is the avatar, driven by about one kilobit a second.",
                                    "", "14:03:12", kind="speech"),
                        cv.ChatLine("Kasun", "The lips follow the translated voice too?", "", "14:03:20",
                                    kind="speech"),
                        cv.ChatLine("Amal", "Link to the report is in the drive", "", "14:03:41", mine=True),
                        cv.ChatLine("Nimal", "Yes, the mouth is re-timed to the synthesised speech.", "",
                                    "14:03:44", kind="speech"))),
    }
    state = {"s": None}
    win = cv.CallWindow("SemFace", "fyp", 384, lambda: state["s"], lambda a_: None)
    win.resize(*args.size)
    win.show()
    for name, st in scenes.items():
        state["s"] = st
        win._tick()
        for _ in range(5):
            app.processEvents()
            time.sleep(0.02)
        path = out / f"{name}.png"
        win.grab().save(str(path))
        print(path)
    win.close()

    from semface.app.settings import Field as F, SettingsDialog
    fields = [F("camera", "Camera", "choice", 0, ((0, "Integrated Webcam"), (1, "USB Camera")), section="Camera"),
              F("mic", "Microphone", "choice", None, ((None, "System default (Microphone Array)"),), section="Audio"),
              F("mic_level", "Input level", "meter", hint="Speak normally: the bar should reach about halfway.",
                section="Audio"),
              F("speaker", "Speaker", "choice", None, ((None, "System default (Speakers)"),), section="Audio"),
              F("test_sound", "Test", "button", "Play test sound", section="Audio"),
              F("aec", "Echo cancellation", "check", True,
                hint="Stops the others hearing themselves through your speakers. "
                     "You can turn it off when you wear headphones.", section="Audio"),
              F("noise_suppression", "Noise suppression", "check", True,
                hint="Turns down steady background noise like fans and hum.", section="Audio"),
              F("expressiveness", "Expressiveness", "slider", 115, lo=50, hi=160, unit="%",
                hint="How strongly your expressions show on your avatar; 100% is as tracked.", section="Your avatar"),
              F("eye_contact", "Eye contact: keep my gaze on the people I talk to", "check", True,
                hint="Holds the small eye movements of reading the screen on the viewer; looking away still shows.",
                section="Your avatar"),
              F("smooth", "Smooth motion", "choice", "auto", (("auto", "Auto: on when the GPU has time"),),
                hint="Draws in-between frames of the people you see.", section="Display"),
              F("idle_presence", "Keep faces alive when a camera is off (blinks, breathing)", "check", True,
                section="Display"),
              F("sounds", "Play a sound when people join, leave or raise a hand", "check", True, section="Display")]
    dlg = SettingsDialog(fields, lambda k, v: None, level=lambda: 0.42)
    dlg.show()
    for _ in range(8):
        app.processEvents()
        time.sleep(0.05)
    path = out / "6_settings.png"
    dlg.grab().save(str(path))
    print(path)
    dlg.close()

    # the lobby, with a public face as the chosen reference (no camera, no avatars of yours)
    import tempfile
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        ref = str(Path(tmp) / "reference.png")
        cv2.imwrite(ref, imgs[1])
        lobby = ui.LobbyDialog(name="Amal", room="", references=[ref], camera=-1)
        lobby.show()
        for _ in range(10):
            app.processEvents()
            time.sleep(0.05)
        path = out / "0_lobby.png"
        lobby.grab().save(str(path))
        print(path)
        lobby.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
