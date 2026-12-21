"""Run the SemFace avatar preview as a standalone Windows webcam."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish a SemFace avatar to OBS Virtual Camera on Windows.")
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--avatar", type=Path, help="A pre-tracked SemFace avatar (.pt, .pth or .npz)")
    identity.add_argument("--reference", nargs="+", type=Path, help="Portrait images, neutral pose first")
    identity.add_argument("--reference-from-video", action="store_true", help="Use frames from --video as the reference")
    parser.add_argument("--camera", type=int, default=0, help="Physical camera index (default: 0)")
    parser.add_argument("--video", type=Path, help="Use a looping video instead of a physical camera")
    parser.add_argument("--renderer", choices=("gagavatar", "lam", "stub"), default="gagavatar")
    parser.add_argument("--tracker", choices=("mediapipe", "synthetic"), default="mediapipe")
    parser.add_argument("--model", choices=("full", "distilled"),
                        help="GAGAvatar refiner to start with (default: distilled when a checkpoint is available)")
    parser.add_argument("--refiner-ckpt", type=Path, help="Override the GAGAvatar student checkpoint")
    parser.add_argument("--my-refiner", type=Path, help="A refiner trained for your tracked avatar")
    audio = parser.add_argument_group("Voice conversion")
    audio.add_argument("--audio-input", type=int, help="Microphone index (default: Windows default microphone)")
    audio.add_argument("--audio-output", type=int, help="Output device index (default: VB-CABLE's CABLE Input)")
    audio.add_argument("--list-audio-devices", action="store_true", help="List microphone and output indices and exit")
    audio.add_argument("--elevenlabs-delay-ms", type=int, default=2500, help="ElevenLabs audio/video playout delay")
    audio.add_argument("--video-offset-ms", type=int, default=0, help="Extra video delay for A/V calibration")
    opts = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.error("OBS virtual camera output requires Windows")
    if opts.camera < 0 and not opts.video:
        parser.error("Choose a physical camera or pass --video")
    if opts.reference_from_video and not opts.video:
        parser.error("--reference-from-video requires --video")
    if opts.model and opts.renderer != "gagavatar":
        parser.error("--model requires the GAGAvatar renderer")
    if opts.list_audio_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    from PySide6.QtWidgets import QFileDialog
    from semface.app import client, ui
    from tools.virtual_camera.models import ModelSelection
    from tools.virtual_camera.output import VirtualCamera, run_window
    from tools.virtual_camera.voice import VoiceStream

    if not (1500 <= opts.elevenlabs_delay_ms <= 5000
            and 0 <= opts.elevenlabs_delay_ms + opts.video_offset_ms <= 5000):
        parser.error("The ElevenLabs playout delay must be between 1500 and 5000 ms, with a video delay of up to 5000 ms.")
    voice = VoiceStream()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ui.ensure_app()
    avatar_exts = (".pt", ".pth", ".npz")
    if not (opts.avatar or opts.reference or opts.reference_from_video):
        picked, _ = QFileDialog.getOpenFileName(
            None, "Choose a SemFace avatar or portrait", str(ROOT / "weights" / "personal"),
            "Avatars and portraits (*.pt *.pth *.npz *.jpg *.jpeg *.png *.webp *.bmp)")
        if not picked:
            return 0
        path = Path(picked)
        if path.suffix.lower() in avatar_exts:
            opts.avatar = path
        else:
            opts.reference = [path]
    if opts.avatar and (not opts.avatar.is_file() or opts.avatar.suffix.lower() not in avatar_exts):
        parser.error("--avatar must be an existing .pt, .pth or .npz file")

    # Reuse the existing local capture and avatar preview. Start only those workers.
    args = client.parse_args(["--no-audio", "--preview-self", "--no-send-tracked", "--stun"])
    args.avatar = str(opts.avatar) if opts.avatar else None
    args.reference = [str(path) for path in opts.reference or []]
    args.reference_from_video = opts.reference_from_video
    args.video = str(opts.video) if opts.video else None
    args.camera = opts.camera
    args.renderer, args.tracker = opts.renderer, opts.tracker
    if opts.renderer == "gagavatar":
        student = opts.refiner_ckpt or ROOT / "weights" / "refiner" / "student_base.pt"
        personal = opts.my_refiner
        if personal is None and opts.avatar and opts.avatar.name == "avatar.pt":
            sibling = opts.avatar.with_name("refiner.pt")
            personal = sibling if sibling.is_file() else None
        for path in (opts.refiner_ckpt, opts.my_refiner):
            if path is not None and not path.is_file():
                parser.error(f"Refiner checkpoint {path} could not be found")
        if opts.model == "distilled" and not (student.is_file() or personal):
            parser.error(f"Distilled mode needs a refiner checkpoint at {student} or --refiner-ckpt")
        if opts.model != "full":
            args.refiner_ckpt = str(student) if student.is_file() else None
            args.my_refiner = str(personal) if personal else None
    if error := client.complete_args(args):
        return error

    app = None
    camera = VirtualCamera()
    workers = []
    try:
        app = ui.run_with_loading("SemFace Virtual Camera", f"Loading {args.renderer}…",
                                  "Preparing your avatar preview", lambda: client.ConferenceApp(args))
        if not app.self_preview or app.self_codec is None:
            raise RuntimeError("Could not build the avatar. Check your reference and renderer setup.")
        models = ModelSelection(app.self_codec, student, personal) if opts.renderer == "gagavatar" else None

        def publish(who, frame_bgr, code, _latency, _render_time):
            if who == "self":
                camera.offer(frame_bgr, code.t_ms)

        app.frame_hook = publish
        # Keep handles so the standalone tool can finish native camera and
        # GPU work before closing its devices and the interpreter.
        for target in (app._capture_loop, app._render_loop):
            worker = threading.Thread(target=target)
            worker.start()
            workers.append(worker)
        camera.start()
        run_window(camera, app, models, voice, opts.elevenlabs_delay_ms / 1000,
                   opts.audio_input, opts.audio_output, opts.video_offset_ms / 1000)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logging.exception("Could not run the virtual camera")
        ui.show_error("Virtual Camera", str(exc))
        return 1
    finally:
        if app is not None:
            app.running = False
        camera.stop()
        voice.close()
        camera.close()
        for worker in workers:
            worker.join()
        if app is not None and app.source is not None:
            app.source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
