"""Run the SemFace avatar renderer in a three-panel webcam window.

Run from the repository with its Python environment:
    python tools/webcam_realtime.py --reference portrait.jpg
    python tools/webcam_realtime.py --avatar weights/personal/friend/avatar.pt --model original

The window shows the driving camera, the identity reference, and the rendered
avatar. Press 1 for the distilled refiner or 2 for the original GAGAvatar
refiner. Press C with a relaxed face to calibrate. Press Q or Esc to exit.
Use the renderer setup in setup/README.md.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WINDOW = "SemFace (GAGAvatar) Realtime"
SAMPLE_PORTRAIT = ROOT / "presentation" / "assets" / "photos" / "avatar_B_source.jpg"
STUDENT = ROOT / "weights" / "refiner" / "student_base.pt"
LOG = logging.getLogger("semface.webcam_realtime")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--reference", type=Path, help="Source portrait (defaults to the project demo portrait)")
    identity.add_argument("--avatar", type=Path, help="Pretracked SemFace identity (.pt, .pth or .npz)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    source.add_argument("--video", type=Path, help="Drive the avatar with a looping video for repeatable comparisons")
    parser.add_argument("--camera-backend", choices=("auto", "msmf", "dshow", "any"), default="auto")
    parser.add_argument("--camera-fps", type=float, default=0,
                        help="Request a camera FPS (default: use the driver's native rate)")
    parser.add_argument("--model", choices=("distilled", "original"), default="distilled",
                        help="Starting refiner (default: distilled). Press 1 or 2 to switch in the window.")
    parser.add_argument("--refiner-ckpt", type=Path, default=STUDENT, help="Distilled refiner checkpoint")
    parser.add_argument("--device", default="cuda", help="Renderer device (e.g. cuda:0)")
    parser.add_argument("--panel-size", type=int, default=512, help="Width and height of each display panel (default: 512)")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("--camera must be a nonnegative index")
    if not math.isfinite(args.camera_fps) or args.camera_fps < 0:
        parser.error("--camera-fps must be finite and nonnegative")
    if args.video is not None and args.camera_fps:
        parser.error("--camera-fps applies only to a webcam")
    if args.panel_size < 256:
        parser.error("--panel-size must be at least 256")
    if args.avatar is not None and args.avatar.suffix.lower() not in (".pt", ".pth", ".npz"):
        parser.error("--avatar must be a .pt, .pth or .npz file")
    if args.avatar is None and args.reference is None:
        args.reference = SAMPLE_PORTRAIT
    for option in ("reference", "avatar", "video"):
        file = getattr(args, option)
        if file is not None and not file.is_file():
            parser.error(f"--{option.replace('_', '-')} file not found: {file}")
    if args.model == "distilled" and not args.refiner_ckpt.is_file():
        parser.error(f"--refiner-ckpt file not found: {args.refiner_ckpt}")
    return args


def fit_panel(image, size: int):
    """Scale to fit the square panel without distorting a webcam frame."""
    import cv2
    import numpy as np

    panel = np.zeros((size, size, 3), dtype=np.uint8)
    if image is not None:
        height, width = image.shape[:2]
        scale = size / max(width, height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x, y = (size - width) // 2, (size - height) // 2
        panel[y:y + height, x:x + width] = resized
    return panel


def put_label(panel, text: str, x: int, y: int, color: tuple[int, int, int], scale: float):
    import cv2

    cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def compose_window(driving, reference_panel, output, fps: float, status: str, source_name: str, size: int,
                   model: str, camera_fps: float | None):
    import cv2
    import numpy as np

    driving_panel = fit_panel(driving, size)
    result_panel = fit_panel(output, size)
    scale = min(0.68, size / 680)
    green = (80, 240, 100)
    put_label(driving_panel, source_name, 10, 24, green, scale)
    put_label(result_panel, "Animated result", 10, 24, green, scale)
    for panel, label, rate in ((driving_panel, "Camera FPS", camera_fps), (result_panel, "Render FPS", fps)):
        if rate is not None:
            text = f"{label}: {rate:.1f}"
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            put_label(panel, text, size - width - 10, 24, (40, 220, 255), scale)
    modes = "[1: Distilled]   2: Original" if model == "distilled" else "1: Distilled   [2: Original]"
    put_label(result_panel, modes, 10, size - 14, (245, 245, 245), scale * 0.87)
    put_label(driving_panel, status, 10, size - 14, (245, 245, 245), scale * 0.87)
    return np.hstack((driving_panel, reference_panel, result_panel))


def preview(args: argparse.Namespace) -> None:
    # The repository includes a local DINOv2 cache on machines set up for GAGAvatar.
    torch_cache = ROOT / "third_party" / "torch_home"
    if (torch_cache / "hub").is_dir():
        os.environ.setdefault("TORCH_HOME", str(torch_cache))

    import cv2
    from semface.app.codec import SenderCodec, load_reference_rgb, load_tracked_avatar, to_display_bgr
    from semface.app.media import CameraReader, VideoFileReader
    from semface.code.calibration import NeutralCalibration
    from semface.code.lip_refine import LipRefiner
    from semface.code.packet import decode
    from semface.render.gagavatar import GAGAvatarRenderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker

    from semface.render.fast_refiner import load_student

    model = args.model
    checkpoint = args.refiner_ckpt if model == "distilled" else None
    # Use the same original-refiner autocast and FP32 fallback as the call app.
    renderer = GAGAvatarRenderer(device=args.device, fp16=args.device.startswith("cuda"), refiner_ckpt=checkpoint)
    identity = args.avatar or args.reference
    LOG.info("Building avatar from %s (%s refiner)", identity, model)
    if args.avatar is not None:
        tracked = load_tracked_avatar(str(args.avatar))
        avatar = renderer.build_from_tracked(tracked)
        reference = avatar.reference
    else:
        reference = load_reference_rgb(str(args.reference))
        avatar = renderer.build([reference])
    student = renderer.student

    size = args.panel_size
    reference_panel = fit_panel(to_display_bgr(reference), size)
    put_label(reference_panel, "Source portrait", 10, 24, (80, 240, 100), min(0.68, size / 680))
    times: deque[float] = deque(maxlen=90)
    last_id = submitted_id = 0
    last_frame_at = time.perf_counter()
    last_face = False
    driving = output = None
    controls = "C: Calibrate   Q / Esc: Quit"
    status = "Waiting for input..."

    with ExitStack() as stack:
        tracker = MediaPipeTracker()
        stack.callback(tracker.close)
        sender = SenderCodec(tracker, lip_refiner=LipRefiner.default())
        camera = None
        if args.video is None:
            # A zero request leaves CAP_PROP_FPS alone. CameraReader keeps
            # grabbing at the device rate and drops stale frames when rendering lags.
            camera = CameraReader(args.camera, fps=args.camera_fps, backend=args.camera_backend)
            source = camera
            source_name = "Webcam (driving)"
            LOG.info("Using %s (%s)", camera.name,
                     f"requested {args.camera_fps:g} FPS" if args.camera_fps else "camera's native FPS")
        else:
            source = VideoFileReader(str(args.video))
            source_name = "Video (driving)"
        stack.callback(source.close)
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="semface-render"))
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        stack.callback(cv2.destroyAllWindows)
        cv2.resizeWindow(WINDOW, 3 * size, size)

        def show(fps: float) -> None:
            camera_fps = None if camera is None else (
                camera.delivered_fps if time.perf_counter() - last_frame_at <= 2 else 0.0)
            cv2.imshow(WINDOW, compose_window(driving, reference_panel, output, fps, status, source_name, size,
                                              model, camera_fps))

        def infer(frame, captured_at):
            packet = sender.encode_frame(frame, int(captured_at * 1000))
            if packet is None or not sender.face_present:
                return None, sender.face_present
            # Run the normal quantized motion code locally without network playout.
            _, code = decode(packet)
            return to_display_bgr(renderer.render(avatar, code)), True

        show(0)
        pending = None
        requested = model
        calibrate = False
        while True:
            redraw = False
            if source.frame_id != last_id:
                driving, last_frame_at, last_id = source.read_stamped()
                redraw = True

            if pending is not None and pending.done():
                rendered, last_face = pending.result()
                pending = None
                if rendered is not None:
                    output = rendered
                    finished_at = time.perf_counter()
                    times.append(finished_at)
                    while len(times) > 1 and finished_at - times[0] > 1.5:
                        times.popleft()
                elif not last_face:
                    times.clear()
                status = controls if last_face else "Face not detected"
                redraw = True
            if time.perf_counter() - last_frame_at > 2 and status != "Waiting for input...":
                times.clear()
                last_face = False
                status = "Waiting for input..."
                redraw = True

            # Switch only between inferences. The displayed mode then matches
            # every rendered frame, and the avatar is reused across both modes.
            if pending is None and requested != model:
                if requested == "distilled" and student is None:
                    try:
                        student = load_student(args.refiner_ckpt, device=renderer.device, half=True)
                    except (OSError, RuntimeError, ValueError) as exc:
                        status = "Could not load distilled refiner"
                        show(0.0)
                        LOG.error("%s", exc)
                        requested = model
                        continue
                renderer.student = student if requested == "distilled" else None
                model = requested
                output = None
                times.clear()
                redraw = True
                LOG.info("Using %s refiner", model)

            if pending is None:
                if calibrate:
                    if last_face and sender.last_raw is not None:
                        sender.calibration = NeutralCalibration.from_frames(sender.last_raw.blend[None], [sender.last_lips])
                        sender.request_keyframe()
                        LOG.info("Calibrated neutral expression from the driving face")
                    calibrate = False
                if driving is not None and last_id != submitted_id:
                    submitted_id = last_id
                    pending = worker.submit(infer, driving, last_frame_at)

            if redraw:
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                show(fps)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")) or not window_is_open(cv2):
                break
            if key == ord("1"):
                requested = "distilled"
            elif key == ord("2"):
                requested = "original"
            elif key in (ord("c"), ord("C")):
                calibrate = True


def window_is_open(cv2) -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False   # Some HighGUI backends raise once the window has been closed.


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        preview(args)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
