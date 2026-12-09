# coding: utf-8
""""Create my avatar": a photo of you becomes a personal avatar, with its own
refiner, in one dialog.

  1. Photo: take one with the webcam (a 3 s countdown) or choose a file.
  2. Make it: runs train/refiner/personalize.py in a separate process (so the
     app stays responsive and a crash cannot take it down), with a progress
     bar read from its output: tracking, measuring the shared refiner,
     fine-tuning step by step, measuring the personal one.
  3. Done: the before/after numbers, and "Use it now".

Everything stays on this machine: the photo is saved next to the avatar in
weights/personal/NAME/ (git-ignored), and the training uses the local GPU.
It takes the GPU for 5-15 minutes, so it is meant for before a call; during
one the dialog says so first.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QDialog, QHBoxLayout, QLineEdit, QProgressBar, QRadioButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import theme as th
from .ui import (_ask_image_paths, _button, _label, _Preview, imread_any)

ROOT = Path(__file__).resolve().parents[2]
PERSONAL = ROOT / "weights" / "personal"
TRACKER_DIR = ROOT / "third_party" / "GAGAvatar" / "gagavatar" / "libs" / "GAGAvatar_track"

QUALITIES = (("quick", "Quick", 800, 1e-4, "about 5 minutes"),
             ("best", "Best", 2500, 2e-4, "about 15 minutes"))
COUNTDOWN_S = 3.0

# what personalize.py prints, in order, and where each stage sits on the bar
_TRACKED = re.compile(r"^tracked .* in (\d+) s")
_STEP = re.compile(r"^step\s+(\d+)\s+loss")
_EVAL = re.compile(r"^overall:")
STAGES = {"start": (0.0, "Loading the tracker…"), "tracked": (0.08, "Measuring the shared refiner on your face…"),
          "train": (0.14, "Teaching the refiner your face…"), "check": (0.93, "Measuring your personal refiner…"),
          "done": (1.0, "Done")}


def tracker_available() -> bool:
    """Can this machine turn a photo into an avatar (GAGAvatar_track and its
    resources)? The 4060 kit, for one, has no tracker."""
    return (TRACKER_DIR / "engines").is_dir() and any((TRACKER_DIR / "assets" / "flame").glob("*"))


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", name.strip().lower()).strip("_")
    return s[:32] or "me"


class ProgressParser:
    """personalize.py's output -> (fraction 0..1, message). Pure, so tested."""

    def __init__(self, steps: int):
        self.steps = max(1, int(steps))
        self.stage = "start"
        self.step = 0
        self.evals = 0
        self.result = ""

    def feed(self, line: str) -> None:
        line = line.strip()
        if _TRACKED.match(line):
            self.stage = "tracked"
        elif _STEP.match(line):
            self.stage = "train"
            self.step = int(_STEP.match(line).group(1))
        elif _EVAL.match(line):
            self.evals += 1
            if self.evals >= 2 or self.stage == "train":
                self.stage = "check"
        elif line.startswith("call with:"):
            self.stage = "done"
        elif "PSNR vs the teacher" in line:
            self.result = line.split("PSNR vs the teacher", 1)[1].strip()    # "25.04 -> 29.42 dB, ..."

    @property
    def fraction(self) -> float:
        if self.stage == "train":
            a, b = STAGES["train"][0], STAGES["check"][0]
            return a + (b - a) * min(1.0, self.step / self.steps)
        return STAGES[self.stage][0]

    @property
    def message(self) -> str:
        if self.stage == "train":
            return f"Teaching the refiner your face… step {self.step:,} of {self.steps:,}"
        return STAGES[self.stage][1]


class AvatarWizard(QDialog):
    """`run()` returns (tracked .pt, refiner .pt) of the new avatar, or None."""

    def __init__(self, parent=None, *, camera: int = 0, name: str = "me", in_call: bool = False,
                 python: Optional[str] = None, personal_root: Optional[Path] = None,
                 command: Optional[list] = None):
        super().__init__(parent)
        self.setWindowTitle("Create my avatar")
        self.setObjectName("root")
        self.camera_index = camera
        self.in_call = in_call
        self.python = python or sys.executable
        self.personal_root = Path(personal_root or PERSONAL)
        # what runs: personalize.py (tests substitute a stand-in that prints the same lines)
        self.command = command or [self.python, "-u", "-m", "train.refiner.personalize"]
        self.photo: Optional[np.ndarray] = None          # BGR
        self.cam = None
        self.countdown_end: Optional[float] = None
        self.proc: Optional[QProcess] = None
        self.parser: Optional[ProgressParser] = None
        self.result: Optional[tuple] = None
        self._cancelled = False
        self._t0 = 0.0
        self._log: list = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 18)
        lay.setSpacing(10)
        lay.addWidget(_label("Create my avatar", "h2"))
        self.pages = QStackedWidget()
        self.pages.addWidget(self._photo_page(name))
        self.pages.addWidget(self._work_page())
        lay.addWidget(self.pages, 1)

        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._camera_tick)
        self._tick = QTimer(self)
        self._tick.timeout.connect(self._update_eta)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._space)
        self.resize(560, 640)
        self._refresh()

    # ── page 1: the photo ────────────────────────────────────────────────────

    def _photo_page(self, name: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(_label("One photo of you: facing the camera, a relaxed face, even light, hair off "
                             "your face. Your avatar and its own refiner are made from it on this "
                             "computer; nothing is uploaded.", "muted"))
        self.preview = _Preview(300)
        lay.addWidget(self.preview, 0, Qt.AlignHCenter)
        row = QHBoxLayout()
        self.camera_btn = _button("Take a photo")
        self.camera_btn.clicked.connect(self._camera_button)
        self.camera_btn.setEnabled(self.camera_index >= 0)
        files = _button("Choose a file…")
        files.clicked.connect(self._choose_file)
        row.addWidget(self.camera_btn)
        row.addWidget(files)
        lay.addLayout(row)

        lay.addWidget(_label("Name", "field"))
        self.name_edit = QLineEdit(slug(name))
        self.name_edit.setMaxLength(32)
        self.name_edit.textChanged.connect(self._refresh)
        lay.addWidget(self.name_edit)
        lay.addWidget(_label("Quality", "field"))
        qrow = QHBoxLayout()
        self.quality = QButtonGroup(self)
        for i, (key, label, steps, _, time_s) in enumerate(QUALITIES):
            b = QRadioButton(f"{label}  ({time_s})")
            b.setProperty("key", key)
            b.setChecked(key == "best")
            self.quality.addButton(b, i)
            qrow.addWidget(b)
        qrow.addStretch(1)
        lay.addLayout(qrow)
        self.note = _label("", "muted")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        lay.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = _button("Cancel", "ghost")
        cancel.clicked.connect(self.reject)
        self.make_btn = _button("Make my avatar", "primary")
        self.make_btn.clicked.connect(self._start)
        buttons.addWidget(cancel)
        buttons.addWidget(self.make_btn)
        lay.addLayout(buttons)
        return w

    def _refresh(self, *_):
        problem = ""
        if not tracker_available():
            problem = ("This computer has no face tracker (GAGAvatar_track), so it can't make an avatar "
                       "from a photo. Make it on a computer that has one and copy weights/personal/NAME/.")
        elif self.photo is None:
            problem = "Take or choose a photo first."
        elif not self.name_edit.text().strip():
            problem = "Give it a name."
        existing = self.personal_root / slug(self.name_edit.text())
        warn = ""
        if not problem and (existing / "avatar.pt").exists():
            warn = f"'{slug(self.name_edit.text())}' exists and will be replaced."
        if not problem and self.in_call:
            warn = ("You're in a call: this uses your GPU for several minutes and the call will stutter. "
                    + warn).strip()
        self.make_btn.setEnabled(not problem and self.cam is None)
        self.note.setText(problem or warn)
        self.note.setStyleSheet(f"color: {th.RED if problem and self.photo is not None else th.AMBER if warn else th.MUTED};")

    def _choose_file(self):
        paths = _ask_image_paths(self, str(Path.home()))
        if not paths:
            return
        img = imread_any(paths[0])
        if img is None:
            self.note.setText(f"Couldn't read {os.path.basename(paths[0])}")
            return
        self._stop_camera()
        self._set_photo(img)

    def _set_photo(self, bgr: np.ndarray):
        self.photo = bgr
        from .ui import to_qimage
        self.preview.image = to_qimage(bgr)
        self.preview.update()
        self._refresh()

    def _camera_button(self):
        if self.cam is None:
            self._start_camera()
        elif self.countdown_end is None:
            self.countdown_end = time.monotonic() + COUNTDOWN_S

    def _space(self):
        if self.cam is not None and self.countdown_end is None:
            self.countdown_end = time.monotonic() + COUNTDOWN_S

    def _start_camera(self):
        from .media import CameraReader
        try:
            self.cam = CameraReader(self.camera_index, 1280, 720)
        except Exception as exc:
            self.cam = None
            self.note.setText(f"Camera unavailable: {exc}")
            return
        self.preview.camera_on = True
        self.preview.prompt = "Look at the camera · relaxed face"
        self.camera_btn.setText("Capture  (Space)")
        self._cam_timer.start(33)
        self._refresh()

    def _stop_camera(self):
        self._cam_timer.stop()
        if self.cam is not None:
            self.cam.close()
            self.cam = None
        self.countdown_end = None
        self.preview.camera_on = False
        self.preview.countdown = None
        self.preview.prompt = ""
        self.camera_btn.setText("Retake photo" if self.photo is not None else "Take a photo")
        self.preview.update()

    def _camera_tick(self):
        frame = self.cam.read() if self.cam is not None else None
        if frame is not None:
            self.preview.live = cv2.flip(frame, 1)
        if self.countdown_end is not None:
            left = self.countdown_end - time.monotonic()
            if left <= 0 and frame is not None:
                self.preview.flash_until = time.monotonic() + 0.25
                self._stop_camera()
                self._set_photo(frame)               # unmirrored, as the camera sees you
                return
            self.preview.countdown = max(1, int(np.ceil(left)))
        self.preview.update()

    # ── page 2: making it ────────────────────────────────────────────────────

    def _work_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.work_title = _label("Making your avatar", "h2")
        lay.addWidget(self.work_title)
        self.work_preview = _Preview(220)
        lay.addWidget(self.work_preview, 0, Qt.AlignHCenter)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        lay.addWidget(self.bar)
        self.stage = _label("", "muted")
        self.stage.setWordWrap(True)
        lay.addWidget(self.stage)
        self.eta = _label("", "muted")
        lay.addWidget(self.eta)
        lay.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.stop_btn = _button("Cancel", "ghost")
        self.stop_btn.clicked.connect(self._cancel)
        self.use_btn = _button("Use it now", "primary")
        self.use_btn.clicked.connect(self.accept)
        self.use_btn.hide()
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.use_btn)
        lay.addLayout(buttons)
        return w

    def _quality(self) -> tuple:
        b = self.quality.checkedButton()
        key = b.property("key") if b is not None else "best"
        return next(q for q in QUALITIES if q[0] == key)

    def _start(self):
        if self.photo is None:
            return
        name = slug(self.name_edit.text())
        out = self.personal_root / name
        out.mkdir(parents=True, exist_ok=True)
        photo_path = out / "photo.jpg"
        ok, buf = cv2.imencode(".jpg", self.photo, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            self.note.setText("Couldn't save the photo")
            return
        buf.tofile(str(photo_path))
        _, _, steps, lr, _ = self._quality()
        self.name = name
        self.parser = ProgressParser(steps)
        self.work_preview.image = self.preview.image
        self.pages.setCurrentIndex(1)
        self.stage.setText(STAGES["start"][1])

        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("HF_HUB_OFFLINE", "1")                 # as the app: no downloads
        env.insert("HTTPS_PROXY", "http://127.0.0.1:9")
        env.insert("HTTP_PROXY", "http://127.0.0.1:9")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._t0 = time.monotonic()
        self.proc.start(self.command[0], [*self.command[1:], "--reference", str(photo_path), "--name", name,
                                          "--steps", str(steps), "--lr", str(lr),
                                          "--out-root", str(self.personal_root)])
        self._tick.start(500)

    def _read(self):
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in data.splitlines():
            self._log.append(line)
            self.parser.feed(line)
        self._log = self._log[-200:]
        self.bar.setValue(int(self.parser.fraction * 1000))
        self.stage.setText(self.parser.message)

    def _update_eta(self):
        if self.parser is None:
            return
        f = self.parser.fraction
        spent = time.monotonic() - self._t0
        if f > 0.16:
            left = spent * (1 - f) / f
            self.eta.setText(f"{int(spent // 60)}:{int(spent % 60):02d} so far · about "
                             f"{max(1, int(round(left / 60)))} min left")
        else:
            self.eta.setText(f"{int(spent // 60)}:{int(spent % 60):02d} so far")

    def _finished(self, code: int, _status):
        self._tick.stop()
        out = self.personal_root / self.name
        if code == 0 and (out / "avatar.pt").exists() and (out / "refiner.pt").exists():
            self.bar.setValue(1000)
            self.work_title.setText("Your avatar is ready")
            report = self._report(out)
            self.stage.setText(report or "Done.")
            self.stage.setStyleSheet(f"color: {th.GREEN};")
            self.eta.setText(f"Saved in {out} · made in "
                             f"{(time.monotonic() - self._t0) / 60:.0f} min")
            self.result = (str(out / "avatar.pt"), str(out / "refiner.pt"))
            self.use_btn.show()
            self.stop_btn.setText("Close")
        else:
            tail = "\n".join(l for l in self._log[-6:] if l.strip())
            self.work_title.setText("It didn't work")
            self.stage.setText(("Cancelled." if self._cancelled else
                                f"personalize.py stopped (exit {code}).") + (f"\n{tail}" if tail else ""))
            self.stage.setStyleSheet(f"color: {th.RED};")
            self.stop_btn.setText("Close")
        self.proc = None

    @staticmethod
    def _report(out: Path) -> str:
        try:
            r = json.loads((out / "report.json").read_text())
            b, a = r.get("shared") or {}, r.get("personal") or {}
            if b and a:
                return (f"Sharper than the shared refiner on your face: {b['student_psnr']:.1f} → "
                        f"{a['student_psnr']:.1f} dB, likeness {b.get('student_csim', float('nan')):.2f} → "
                        f"{a.get('student_csim', float('nan')):.2f}.")
        except Exception:
            pass
        return ""

    def _cancel(self):
        if self.proc is not None:
            self._cancelled = True
            self.proc.kill()
            self.proc.waitForFinished(3000)
            return
        self.reject()

    def done(self, code: int):
        self._stop_camera()
        if self.proc is not None:
            self._cancelled = True
            self.proc.kill()
            self.proc.waitForFinished(3000)
        super().done(code)

    def run(self) -> Optional[tuple]:
        return self.result if self.exec() == QDialog.Accepted else None


__all__ = ["AvatarWizard", "ProgressParser", "slug", "tracker_available"]
