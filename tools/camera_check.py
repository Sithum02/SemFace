"""Before a call: does this laptop's camera, in this room's light, give the sender 30 faces a second?

    .venv\\Scripts\\python.exe tools\\camera_check.py            # 20 s, camera 0, as the call opens it
    .venv\\Scripts\\python.exe tools\\camera_check.py --seconds 30 --camera 1

Sit as you will in the call. Every 5 s it prints how many frames the camera delivered, how many of them the
tracker found your face in (only those become codes), the picture's brightness and the tracking time. Nothing
is saved or sent. Made after the first two-laptop call (11 Dec 2026), whose host sent 19 codes a second while
the same laptop sends 30 from a video file, window and avatars on, for 15 minutes.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from semface.app.codec import make_tracker  # noqa: E402
from semface.app.media import CameraReader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--backend", default="auto", choices=("auto", "msmf", "dshow", "any"))
    a = ap.parse_args()
    cam = CameraReader(a.camera, 640, 480, fps=30, backend=a.backend)
    tracker = make_tracker("mediapipe")
    print(f"{cam.name}: sit as in the call, for {a.seconds:.0f} s\n")
    print("   s   camera fps   face found   codes/s   brightness   tracking ms")
    t0 = time.perf_counter()
    last_id, rows = cam.frame_id, []
    win = dict(t=t0, frames=0, faces=0, bright=[], ms=[])
    total = dict(frames=0, faces=0)
    while time.perf_counter() - t0 < a.seconds:
        frame, _, fid = cam.read_stamped()
        if frame is None or fid == last_id:
            time.sleep(0.002)
            continue
        last_id = fid
        t = time.perf_counter()
        code = tracker.track(np.ascontiguousarray(frame[..., ::-1]), int(t * 1000))
        win["ms"].append((time.perf_counter() - t) * 1000)
        face = code is not None and not code.no_face
        win["frames"] += 1
        win["faces"] += face
        win["bright"].append(float(frame.mean()))
        now = time.perf_counter()
        if now - win["t"] >= 5.0:
            dt = now - win["t"]
            rows.append((win["frames"] / dt, win["faces"] / max(win["frames"], 1)))
            print(f"{now - t0:4.0f}   {win['frames'] / dt:10.1f}   {100 * win['faces'] / max(win['frames'], 1):9.0f}%"
                  f"   {win['faces'] / dt:7.1f}   {np.mean(win['bright']):10.0f}   {np.median(win['ms']):11.0f}")
            total["frames"] += win["frames"]
            total["faces"] += win["faces"]
            win = dict(t=now, frames=0, faces=0, bright=[], ms=[])
    cam.close()
    if not rows:
        print("no frames came from the camera")
        return 1
    fps = float(np.mean([r[0] for r in rows]))
    found = total["faces"] / max(total["frames"], 1)
    print(f"\ncamera {fps:.1f} fps, face found in {100 * found:.0f}% -> about {fps * found:.0f} codes a second")
    if fps < 27:
        print("The camera itself is slow: usually too little light (it exposes longer). Turn on a light in front of you.")
    if found < 0.95:
        print("The face is lost on some frames: more light on your face, and keep all of it in the picture.")
    if fps >= 27 and found >= 0.95:
        print("Good: the camera gives the call its full 30 a second.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
