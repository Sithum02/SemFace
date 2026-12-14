"""Record ~2 minutes of you talking, for "learn your real mouth" (train/personal/real_face.py).

    .venv\\Scripts\\python.exe tools\\record_enroll.py --name me

A window shows your camera (mirrored, like a selfie) with what to do next: relax, read a short text aloud, vowels,
smile, talk freely, turn your head, blink and look around, talk freely again. The saved video is not mirrored and
has no text on it: outputs/personal_rec/<name>_<date>.mp4 (git-ignored; it is your face, keep it private).
Esc stops early and deletes the file.

Sit as you sit in a call, in the call's light, face the camera, mouth visible (no hand in front). The first five
seconds are your relaxed face: they become your avatar's photo and your neutral face.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

TEXT = ("Hello! I am testing a video call that sends only how my face moves. "
        "We talk about the weather, food, music and travel. Peter picked five purple plums. "
        "Should she sell sea shells by the shore? Very few people know how wide the world is. "
        "One, two, three, four, five, six, seven, eight, nine, ten. Thank you, see you soon!")

# (start s, end s, what to do, text shown under it)
STEPS = [
    (0, 5, "Relax your face. Look into the lens. Mouth closed.", ""),
    (5, 35, "Read this aloud, at your normal speed:", TEXT),
    (35, 50, "Say slowly:  aa - ee - ii - oo - uu   then   ma - pa - ba - fa - va - wa", ""),
    (50, 60, "Smile wide (show your teeth) ... relax ... smile again", ""),
    (60, 75, "Talk freely: what did you eat today?", ""),
    (75, 85, "Keep talking and turn your head slowly: left, right, up, down", ""),
    (85, 95, "Blink a few times. Look left, right, up, down with your eyes only", ""),
    (95, 120, "Talk freely, like in a call (laugh, frown, raise your eyebrows)", ""),
]
DURATION = STEPS[-1][1]


def open_camera(index: int, width: int, height: int, fps: float):
    """MSMF first, as the app (semface/app/media.CameraReader: 30 fps where DirectShow gave 16.7), else DirectShow."""
    import cv2
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        ok, f = cap.read()
        if ok and f is not None:
            return cap, f
        cap.release()
    raise SystemExit(f"camera {index} did not open")


def find_ffmpeg() -> str | None:
    for c in (os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if c and Path(c).exists():
            return c
    return None


class Writer:
    """H.264 (crf 14) through ffmpeg when there is one, else MJPG (quality 95) in an .avi."""

    def __init__(self, path: Path, w: int, h: int, fps: float):
        import cv2
        self.ff = find_ffmpeg()
        if self.ff:
            self.path = path.with_suffix(".mp4")
            self.proc = subprocess.Popen(
                [self.ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
                 "-pix_fmt", "yuv420p", str(self.path)], stdin=subprocess.PIPE)
            self.vw = None
        else:
            self.path = path.with_suffix(".avi")
            self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            self.vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
            self.proc = None

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.vw.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def overlay(img: np.ndarray, t: float, recording: bool) -> np.ndarray:
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    step = next((s for s in STEPS if s[0] <= t < s[1]), STEPS[-1])
    lines = wrap(step[2], 60) + ([""] + wrap(step[3], 64) if step[3] else [])
    box_h = 18 + 26 * len(lines)
    cv2.rectangle(out, (0, 0), (w, box_h), (255, 255, 255), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (12, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    if recording:
        frac = min(1.0, t / DURATION)
        cv2.rectangle(out, (0, h - 10), (int(w * frac), h), (60, 160, 60), -1)
        cv2.putText(out, f"REC  {int(DURATION - t)} s left", (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (40, 40, 220), 2, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> int:
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="me")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "personal_rec"))
    args = ap.parse_args(argv)
    cap, f = open_camera(args.camera, args.width, args.height, args.fps)
    h, w = f.shape[:2]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.name}_{time.strftime('%Y%m%d_%H%M')}"
    win = "Recording for your avatar (Esc = stop)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, int(960 * h / w))
    # 3 s countdown, preview only
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        ok, f = cap.read()
        if ok:
            pv = overlay(cv2.flip(f, 1), 0.0, False)
            cv2.putText(pv, f"starting in {int(t_end - time.monotonic()) + 1}", (w // 2 - 120, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 220), 3, cv2.LINE_AA)
            cv2.imshow(win, pv)
        if (cv2.waitKey(1) & 0xFF) == 27:
            return 1
    writer = Writer(path, w, h, args.fps)
    t0 = time.monotonic()
    written, grabbed, last = 0, 0, f
    aborted = False
    while True:
        ok, f = cap.read()
        now = time.monotonic() - t0
        if ok and f is not None and f.shape[:2] == (h, w):
            last = f
            grabbed += 1
        # keep the wall-clock timeline: as many frames as args.fps says by now (repeat or skip)
        while written < int(now * args.fps) and written < int(DURATION * args.fps):
            writer.write(last)
            written += 1
        cv2.imshow(win, overlay(cv2.flip(last, 1), now, True))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            aborted = True
            break
        if now >= DURATION:
            break
    writer.close()
    cap.release()
    cv2.destroyAllWindows()
    if aborted:
        writer.path.unlink(missing_ok=True)
        print("stopped: nothing saved")
        return 1
    print(f"saved {writer.path}  ({w}x{h}, camera delivered {grabbed / max(1e-6, DURATION):.1f} fps)")
    print("next: give this file to the training (tools/personal_real.py go --video ...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
