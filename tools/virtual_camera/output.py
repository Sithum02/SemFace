"""Publish the local avatar to the OBS virtual webcam on Windows."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

from semface.app.codec import load_reference_rgb
from semface.app.media import LatestSlot, clock_ms_at
from semface.app.protocol import diff_t_ms
from tools.virtual_camera.elevenlabs_voice import ElevenLabsAPI, ElevenLabsSettings, validate_api_key
from tools.virtual_camera.models import ModelSelection
from tools.virtual_camera.voice import VoiceStream, find_cable_output

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 1280, 720, 30
REFERENCE_VOICES = Path(__file__).resolve().with_name("reference_voices")


def _fit_frame(frame: np.ndarray, output: np.ndarray) -> None:
    """Center the BGR avatar in the camera frame, preserving its aspect ratio."""
    height, width = frame.shape[:2]
    out_height, out_width = output.shape[:2]
    scale = min(out_width / width, out_height / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (out_width - w) // 2, (out_height - h) // 2
    output.fill(0)
    output[y:y + h, x:x + w] = cv2.resize(frame, (w, h))


class VirtualCamera:
    """Send the newest rendered frame at a fixed rate on a separate thread."""

    def __init__(self, video_delay_s: float = 0) -> None:
        self._delay = None
        self.set_delay(video_delay_s)
        self._frames = LatestSlot()
        self.published = LatestSlot()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self.device: str | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def set_delay(self, seconds: float) -> None:
        current = self._delay
        if seconds != (current[0] if current is not None else 0):
            self._delay = (seconds, DelayedFrames(max(90, int(seconds * FPS) + FPS))) if seconds else None

    def offer(self, frame_bgr: np.ndarray, capture_ms: int | None = None) -> None:
        # The renderer replaces its cached frame rather than modifying it.
        self._frames.put(frame_bgr)
        delay = self._delay
        if delay is not None:
            seconds, frames = delay
            now = time.perf_counter()
            age = diff_t_ms(clock_ms_at(now), capture_ms) if capture_ms is not None else 0
            frames.offer(now - age / 1000 + seconds, frame_bgr)

    def start(self) -> None:
        if self.running:
            return
        delay = self._delay
        if delay is not None:
            delay[1].clear()
        self.published.put(None)
        self.error = None
        self._stop.clear()
        self._worker = threading.Thread(target=self._publish, name="virtual-camera", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.stop()
        if self._worker is not None:
            self._worker.join(timeout=2)

    def _publish(self) -> None:
        try:
            import pyvirtualcam
        except ImportError:
            self.error = "Install pyvirtualcam in SemFace's Python environment and try again."
            return
        try:
            with pyvirtualcam.Camera(width=WIDTH, height=HEIGHT, fps=FPS,
                                     fmt=pyvirtualcam.PixelFormat.BGR, backend="obs") as camera:
                self.device = camera.device
                frame_sent = None
                output = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                while not self._stop.is_set():
                    delay = self._delay
                    frame = (self._frames.peek() if delay is None
                             else delay[1].take_due(time.perf_counter()))
                    if frame is not None and frame is not frame_sent:
                        _fit_frame(frame, output)
                        frame_sent = frame
                        self.published.put(frame)
                    camera.send(output)
                    camera.sleep_until_next_frame()
        except Exception as exc:
            log.warning("virtual camera failed: %s", exc)
            self.error = ("Couldn't publish to OBS Virtual Camera. Check that OBS Studio's "
                          "virtual camera is installed and that OBS has stopped publishing to it. "
                          f"\n{exc}")
        finally:
            self.device = None


class DelayedFrames:
    """Select the newest frame whose presentation time has arrived."""

    def __init__(self, capacity: int = 90) -> None:
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def offer(self, due: float, frame: np.ndarray) -> None:
        with self._lock:
            if self._frames:
                previous_due = self._frames[-1][0]
                if due < previous_due:
                    return
                # Keep at most one frame per virtual webcam frame interval.
                if int(due * FPS) == int(previous_due * FPS):
                    self._frames[-1] = due, frame
                    return
            self._frames.append((due, frame))

    def take_due(self, now: float) -> np.ndarray | None:
        frame = None
        with self._lock:
            while self._frames and self._frames[0][0] <= now:
                _, frame = self._frames.popleft()
        return frame


def _prepare_portrait(app, path: str):
    """Build the replacement before handing it to the active preview."""
    reference = load_reference_rgb(path)
    codec = app._new_codec()
    codec.background = app.self_codec.background
    codec.set_reference([reference])
    return codec


def _pick_voice_output(window) -> int | None:
    import sounddevice as sd
    from PySide6.QtWidgets import QInputDialog

    hosts = sd.query_hostapis()
    outputs = {
        f"{index} · {info['name']} ({hosts[info['hostapi']]['name']})": index
        for index, info in enumerate(sd.query_devices()) if info["max_output_channels"]
    }
    if not outputs:
        raise RuntimeError("Windows has no available audio output devices.")
    selected, accepted = QInputDialog.getItem(
        window, "Voice output", "Choose a virtual cable or headphones for the converted voice.",
        list(outputs), 0, False,
    )
    return outputs[selected] if accepted else None


def _pick_voice_reference(window, active: Path | None = None) -> Path | None:
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    presets = {path.stem: path for path in sorted(REFERENCE_VOICES.glob("*.flac")) if path.is_file()}
    if presets:
        browse = "Browse for an audio file…"
        choices = [*presets, browse]
        default = 0
        if active is not None:
            default = next((i for i, path in enumerate(presets.values()) if path == active), len(presets))
        selected, accepted = QInputDialog.getItem(
            window, "Voice Reference", "Choose a bundled voice or browse for a recording.",
            choices, default, False)
        if not accepted:
            return None
        if selected != browse:
            return presets[selected]

    initial = str(active.parent) if active is not None else ""
    path, _ = QFileDialog.getOpenFileName(window, "Choose a voice recording", initial,
                                          "Audio recordings (*.wav *.flac *.mp3 *.m4a)")
    return Path(path).resolve() if path else None


def _pick_elevenlabs_voice(window, active: ElevenLabsSettings | None) -> tuple[str, str, Path | None] | None:
    from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout,
                                   QLabel, QLineEdit, QPushButton)

    dialog = QDialog(window)
    dialog.setWindowTitle("ElevenLabs Voice")
    dialog.resize(450, 0)
    form = QFormLayout(dialog)
    note = QLabel("ElevenLabs receives microphone audio while the virtual camera is running. "
                  "Conversion uses credits. Creating a clone uploads the selected recording.")
    note.setWordWrap(True)
    form.addRow(note)
    key = QLineEdit(active.api_key if active else os.getenv("ELEVENLABS_API_KEY", ""))
    key.setEchoMode(QLineEdit.Password)
    form.addRow("API key", key)
    voice_id = QLineEdit(active.voice_id if active else "")
    voice_id.setPlaceholderText("Paste an existing Voice ID")
    form.addRow("Voice ID", voice_id)
    sample = QPushButton("Choose Recording…")
    form.addRow("New clone", sample)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    save = buttons.button(QDialogButtonBox.Ok)
    save.setText("Use Voice")
    save.setEnabled(bool(voice_id.text()))
    form.addRow(buttons)
    reference = None

    def choose_recording() -> None:
        nonlocal reference
        path = _pick_voice_reference(dialog, reference)
        if path is not None:
            reference = path
            voice_id.clear()
            sample.setText(reference.stem)
            save.setText("Upload and Clone")
            save.setEnabled(True)

    def use_voice_id(value: str) -> None:
        nonlocal reference
        reference = None
        sample.setText("Choose Recording…")
        save.setText("Use Voice")
        save.setEnabled(bool(value.strip()))

    sample.clicked.connect(choose_recording)
    voice_id.textEdited.connect(use_voice_id)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    if dialog.exec():
        return key.text().strip(), voice_id.text().strip(), reference
    return None


def run_window(camera: VirtualCamera, app, models: ModelSelection | None = None,
               voice: VoiceStream | None = None, elevenlabs_delay_s: float = 2.5,
               input_device: int | None = None, output_device: int | None = None,
               video_offset_s: float = 0) -> None:
    """Show the local preview and output controls without joining a room."""
    from PySide6.QtCore import QSignalBlocker, Qt, QTimer
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout,
                                   QLabel, QMessageBox, QSizePolicy, QVBoxLayout)

    from semface.app import ui

    window = QDialog()
    window.setWindowTitle("SemFace — Virtual Camera")
    window.resize(680, 600)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(20, 16, 20, 16)
    layout.addWidget(ui._label("Virtual Camera", "h1"))
    preview = QLabel("Waiting for the avatar…")
    preview.setAlignment(Qt.AlignCenter)
    preview.setMinimumSize(400, 300)
    preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
    layout.addWidget(preview, 1)
    model_picker = None
    if models is not None:
        model_row = QHBoxLayout()
        model_label = ui._label("Render model")
        model_picker = QComboBox()
        model_label.setBuddy(model_picker)
        model_picker.addItem("Full (GAGAvatar)", "full")
        model_picker.addItem("Distilled (FastRefiner)", "distilled")
        model_picker.setCurrentIndex(model_picker.findData(models.mode))
        model_row.addWidget(model_label)
        model_row.addWidget(model_picker, 1)
        layout.addLayout(model_row)
    from semface.render.wardrobe import list_outfits
    outfit_row = QHBoxLayout()
    outfit_label = ui._label("Outfit")
    outfit_picker = QComboBox()
    outfit_picker.setObjectName("outfit")
    outfit_label.setBuddy(outfit_picker)
    outfit_picker.addItem("My own clothes", "own")
    for name in list_outfits():
        outfit_picker.addItem(name, name)
    outfit_row.addWidget(outfit_label)
    outfit_row.addWidget(outfit_picker, 1)
    layout.addLayout(outfit_row)
    status = ui._label("", "muted")
    status.setTextFormat(Qt.PlainText)
    status.setWordWrap(True)
    layout.addWidget(status)
    voice_status = None
    voice_button = None
    voice_picker = None
    if voice is not None:
        voice_picker = QComboBox()
        voice_picker.addItem("ElevenLabs (cloud)", "elevenlabs")
        voice_picker.addItem("Off", "off")
        voice_button = ui._button("")
        voice_row = QHBoxLayout()
        voice_label = ui._label("Voice provider")
        voice_label.setBuddy(voice_picker)
        voice_row.addWidget(voice_label)
        voice_row.addWidget(voice_picker, 1)
        voice_row.addWidget(voice_button)
        layout.addLayout(voice_row)
        voice_status = ui._label("", "muted")
        voice_status.setTextFormat(Qt.PlainText)
        voice_status.setWordWrap(True)
        layout.addWidget(voice_status)
    change_status = ui._label("", "muted")
    change_status.setTextFormat(Qt.PlainText)
    change_status.setWordWrap(True)
    change_status.hide()
    layout.addWidget(change_status)
    controls = QHBoxLayout()
    change = ui._button("Change Portrait")
    toggle = ui._button("Start Virtual Camera", "primary")
    controls.addWidget(change)
    controls.addWidget(toggle, 1)
    layout.addLayout(controls)

    def toggle_output() -> None:
        if camera.running:
            camera.stop()
        else:
            camera.start()

    shown = None
    shown_size = None
    last_directory = ""
    pending: Future | None = None
    pending_portrait: str | None = None
    pending_outfit: str | None = None
    voice_started = False
    elevenlabs_settings = None
    cloud_request: Future | None = None

    def set_busy(busy: bool) -> None:
        change.setEnabled(not busy)
        outfit_picker.setEnabled(not busy)
        if model_picker is not None:
            model_picker.setEnabled(not busy)

    def prepare_change(message, prepare) -> None:
        nonlocal pending
        set_busy(True)
        change_status.setText(message)
        change_status.show()
        result = pending = Future()

        def work() -> None:
            try:
                result.set_result(prepare())
            except Exception as exc:
                result.set_exception(exc)

        # Let portrait preparation finish any tracker cache write on exit.
        threading.Thread(target=work, name="virtual-camera-prepare").start()

    def choose_portrait() -> None:
        nonlocal last_directory, pending_portrait
        path, _ = QFileDialog.getOpenFileName(
            window, "Choose a new portrait", last_directory,
            "Portrait images (*.jpg *.jpeg *.png *.webp *.bmp)")
        if not path:
            return
        last_directory = str(Path(path).parent)
        pending_portrait = Path(path).name
        prepare_change(f"Preparing {pending_portrait}…", lambda: _prepare_portrait(app, path))

    def choose_model(index: int) -> None:
        mode = model_picker.itemData(index)
        if mode != models.mode:
            prepare_change(f"Switching to {model_picker.itemText(index)}…",
                           lambda: models.switch(app.self_codec, mode))

    def choose_outfit(index: int) -> None:
        nonlocal pending_outfit
        name = outfit_picker.itemData(index)
        if name == app.outfit:
            return

        def change() -> None:
            if error := app._change_outfit(name):
                raise RuntimeError(error)
            if models is not None:
                models.reapply(app.self_codec)

        pending_outfit = outfit_picker.itemText(index)
        prepare_change(f"Changing to {pending_outfit}…", change)

    def apply_audio_delay() -> None:
        nonlocal voice_started
        voice_started = False
        settings = voice.settings
        camera.set_delay(settings.video_delay_s if settings is not None and settings.target_name else 0)

    def choose_voice_provider() -> None:
        provider = voice_picker.currentData()
        voice.configure(elevenlabs_settings if provider == "elevenlabs" else None)
        apply_audio_delay()
        update_voice_controls()

    def update_voice_controls() -> None:
        provider = voice_picker.currentData()
        voice_button.setVisible(provider != "off")
        voice_button.setText("Change ElevenLabs Voice…" if elevenlabs_settings else "Set Up ElevenLabs…")

    def resolve_voice_output() -> int | None:
        device_index = output_device if output_device is not None else find_cable_output()
        return device_index if device_index is not None else _pick_voice_output(window)

    def use_elevenlabs(settings: ElevenLabsSettings) -> None:
        nonlocal elevenlabs_settings, output_device
        elevenlabs_settings = settings
        output_device = settings.output_device
        voice.configure(settings)
        apply_audio_delay()
        update_voice_controls()

    def choose_voice() -> None:
        nonlocal cloud_request
        selected = _pick_elevenlabs_voice(window, elevenlabs_settings)
        if selected is None:
            return
        key, voice_id, reference = selected
        try:
            validate_api_key(key)
            device_index = resolve_voice_output()
            if device_index is None:
                return
            args = (input_device, device_index, elevenlabs_delay_s, video_offset_s)
            if reference is None:
                use_elevenlabs(ElevenLabsSettings(key, voice_id, voice_id, *args))
                return
            if not reference.is_file() or not reference.stat().st_size:
                raise ValueError("Choose a recording that contains audio.")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(window, "ElevenLabs Voice", str(exc))
            return

        result = cloud_request = Future()
        voice_picker.setEnabled(False)
        voice_button.setEnabled(False)

        def clone() -> None:
            try:
                with ElevenLabsAPI(key) as api:
                    new_id, name = api.clone(reference)
                result.set_result(ElevenLabsSettings(key, new_id, name, *args))
            except Exception as exc:
                result.set_exception(exc)

        threading.Thread(target=clone, name="virtual-camera-clone").start()

    def refresh() -> None:
        nonlocal pending, pending_portrait, pending_outfit, shown, shown_size, voice_started, cloud_request
        if pending is not None and pending.done():
            try:
                replacement = pending.result()
            except Exception as exc:
                message = (f"Couldn't load {pending_portrait}." if pending_portrait
                           else f"Couldn't change to {pending_outfit}." if pending_outfit
                           else "Couldn't change the render model.")
                log.warning("%s %s", message, exc)
                change_status.setText(f"{message} {exc}")
            else:
                if pending_portrait:
                    app.self_codec = replacement
                    # outfits now dress the new face
                    app.reference_rgb = replacement.reference_frames
                    app.tracked_avatar = app.my_refiner = app.my_map = None
                    app.outfit, app._undressed = "own", None
                    app.sender.request_keyframe()
                    if models is not None:
                        models.portrait_replaced()
                    change_status.setText(f"Using {pending_portrait}")
                else:
                    change_status.hide()
            if model_picker is not None:
                with QSignalBlocker(model_picker):
                    model_picker.setCurrentIndex(model_picker.findData(models.mode))
            with QSignalBlocker(outfit_picker):
                outfit_picker.setCurrentIndex(outfit_picker.findData(app.outfit))
            pending = None
            pending_portrait = pending_outfit = None
            set_busy(False)
        running = camera.running
        stopping = running and camera.stopping
        device, error = camera.device, camera.error
        if cloud_request is not None and cloud_request.done():
            result, cloud_request = cloud_request, None
            voice_picker.setEnabled(True)
            voice_button.setEnabled(True)
            try:
                use_elevenlabs(result.result())
            except Exception as exc:
                QMessageBox.warning(window, "ElevenLabs Voice", str(exc))
        settings = voice.settings if voice is not None else None
        target = settings.target_name if settings is not None else ""
        if voice_status is not None:
            active_output = bool(device and not stopping)
            if target and active_output and not voice_started:
                voice_started = voice.start()
            elif not active_output and voice_started:
                voice.stop()
                voice_started = False
            if cloud_request is not None:
                voice_status.setText("Uploading the recording and creating your ElevenLabs voice…")
            elif not target:
                if voice_picker.currentData() == "elevenlabs":
                    voice_status.setText("Use an existing Voice ID or clone a voice from a recording.")
                else:
                    voice_status.setText("Voice conversion off.")
            elif active_output:
                if voice.error:
                    voice_status.setText(f"Voice conversion stopped. {voice.error}")
                elif voice_started and voice.ready:
                    detail = " · Some cloud audio arrived late" if voice.cloud_late else ""
                    voice_status.setText(f"ElevenLabs · {target} · {voice.output_name} · "
                                         f"{settings.delay_s * 1000:.0f} ms playout delay{detail}")
                else:
                    voice_status.setText(f"Preparing ElevenLabs with {target}…")
            else:
                voice_status.setText(f"{target} · voice output paused")
        frame = camera.published.peek() if target and device else app.self_codec.last_frame_bgr
        size = preview.size()
        if frame is not None and (frame is not shown or size != shown_size):
            preview.setPixmap(QPixmap.fromImage(ui.to_qimage(frame)).scaled(
                size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            shown, shown_size = frame, size
        toggle.setEnabled(not stopping)
        toggle.setText("Stopping…" if stopping else
                       "Stop Virtual Camera" if running else "Start Virtual Camera")
        if error:
            message = error
        elif stopping:
            message = "Stopping video output…"
        elif device:
            message = f"Select {device} as your camera in Zoom or Teams."
            if not target:
                message += " Choose your microphone there."
        elif running:
            message = "Opening OBS Virtual Camera…"
        else:
            message = "Virtual camera off. Close this window to release your physical camera."
        status.setText(message)

    change.clicked.connect(choose_portrait)
    if voice_button is not None:
        voice_button.clicked.connect(choose_voice)
        voice_picker.currentIndexChanged.connect(choose_voice_provider)
        update_voice_controls()
    if model_picker is not None:
        model_picker.currentIndexChanged.connect(choose_model)
    outfit_picker.currentIndexChanged.connect(choose_outfit)
    toggle.clicked.connect(toggle_output)
    timer = QTimer(window)
    timer.timeout.connect(refresh)
    timer.start(33)
    refresh()
    window.exec()
    timer.stop()
