# coding: utf-8
"""The settings dialog: devices (camera, microphone with a live level meter,
speaker with a test sound) and how your avatar looks and sounds.

The dialog knows nothing about the call. The client describes what to show
as a list of `Field`s and gets every change back at once through
`on_change(key, value)`, so settings apply while the call keeps running.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .ui import _button, _label


@dataclass
class Field:
    key: str
    label: str
    kind: str                        # choice | check | slider | meter | button | note
    value: object = None
    choices: tuple = ()              # choice: ((value, label), ...)
    lo: int = 0                      # slider range, in `unit`s
    hi: int = 100
    unit: str = ""                   # slider: shown after the number ("%")
    hint: str = ""                   # a muted line under the control
    enabled: bool = True
    section: str = ""


class SettingsDialog(QDialog):
    """Fields grouped by section. `level()` (0..1) drives any "meter" field."""

    def __init__(self, fields: list, on_change: Callable[[str, object], None],
                 level: Optional[Callable[[], float]] = None, parent=None, title: str = "Settings"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setObjectName("root")
        self._on_change = on_change
        self._level = level
        self._meters: list = []
        self.widgets: dict = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 18)
        lay.setSpacing(10)
        lay.addWidget(_label(title, "h2"))

        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 0, 8, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnMinimumWidth(0, 150)
        grid.setColumnStretch(1, 1)
        row, section = 0, None
        for f in fields:
            if f.section and f.section != section:
                section = f.section
                head = _label(section, "field")
                head.setStyleSheet("font-size: 13px; font-weight: 700; letter-spacing: 0.5px;")
                if row:
                    grid.setRowMinimumHeight(row, 10)
                    row += 1
                grid.addWidget(head, row, 0, 1, 2)
                row += 1
            w = self._widget(f)
            if f.kind in ("note", "check"):
                grid.addWidget(w, row, 0, 1, 2)
            else:
                lab = QLabel(f.label)
                lab.setEnabled(f.enabled)
                grid.addWidget(lab, row, 0, Qt.AlignLeft | Qt.AlignVCenter)
                grid.addWidget(w, row, 1)
            row += 1
            if f.hint and f.kind != "note":
                hint = _label(f.hint, "muted")
                hint.setWordWrap(True)
                hint.setStyleSheet("font-size: 12px;"
                                   + (" margin-left: 28px;" if f.kind == "check" else ""))
                if f.kind == "check":
                    grid.addWidget(hint, row, 0, 1, 2)
                else:
                    grid.addWidget(hint, row, 1)
                row += 1
        grid.setRowStretch(row, 1)

        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        lay.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        done = _button("Done", "primary")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        buttons.addWidget(done)
        lay.addLayout(buttons)

        if self._meters and self._level is not None:
            self._meter_timer = QTimer(self)
            self._meter_timer.timeout.connect(self._update_meters)
            self._meter_timer.start(40)
        self.resize(560, min(720, 150 + 44 * max(1, row)))

    def _widget(self, f: Field) -> QWidget:
        if f.kind == "choice":
            w = QComboBox()
            for value, label in f.choices:
                w.addItem(label, value)
            i = next((k for k, (value, _) in enumerate(f.choices) if value == f.value), 0)
            w.setCurrentIndex(i)
            w.currentIndexChanged.connect(lambda i, w=w, k=f.key: self._on_change(k, w.itemData(i)))
        elif f.kind == "check":
            w = QCheckBox(f.label)
            w.setChecked(bool(f.value))
            w.setCursor(Qt.PointingHandCursor)
            w.toggled.connect(lambda on, k=f.key: self._on_change(k, bool(on)))
        elif f.kind == "slider":
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            s = QSlider(Qt.Horizontal)
            s.setRange(f.lo, f.hi)
            s.setValue(int(f.value if f.value is not None else f.lo))
            num = QLabel(f"{s.value()}{f.unit}")
            num.setMinimumWidth(48)
            num.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            def moved(v, k=f.key, num=num, unit=f.unit):
                num.setText(f"{v}{unit}")
                self._on_change(k, int(v))
            s.valueChanged.connect(moved)
            h.addWidget(s, 1)
            h.addWidget(num)
            w.slider = s
        elif f.kind == "meter":
            w = QProgressBar()
            w.setRange(0, 100)
            w.setTextVisible(False)
            w.setFixedHeight(8)
            self._meters.append(w)
        elif f.kind == "button":
            w = QPushButton(f.value or f.label)
            w.setCursor(Qt.PointingHandCursor)
            w.clicked.connect(lambda _=False, k=f.key: self._on_change(k, None))
        else:                                       # note
            w = _label(f.label, "muted")
            w.setWordWrap(True)
        w.setEnabled(f.enabled)
        self.widgets[f.key] = w
        return w

    def _update_meters(self):
        try:
            v = float(self._level())
        except Exception:
            v = 0.0
        for m in self._meters:
            m.setValue(int(max(0.0, min(1.0, v)) * 100))


# ── devices ──────────────────────────────────────────────────────────────────

def audio_devices(kind: str) -> list:
    """[(device index or None, label)] for "input" or "output": the system
    default first, then the devices of the default host API (Windows lists
    each device once per API: MME, DirectSound, WASAPI...)."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        default = sd.default.device[0 if kind == "input" else 1]
        default = int(default) if default is not None and int(default) >= 0 else None
    except Exception:
        return [(None, "System default")]
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    api = devices[default]["hostapi"] if default is not None else None
    out = [(None, f"System default ({devices[default]['name']})" if default is not None else "System default")]
    for i, d in enumerate(devices):
        if d[key] > 0 and (api is None or d["hostapi"] == api):
            out.append((i, d["name"]))
    return out


def camera_devices(current: int = 0) -> list:
    """[(index, name)] of the cameras, in the order OpenCV numbers them on
    Windows (Media Foundation's). Names come from Qt Multimedia when present."""
    names = []
    try:
        from PySide6.QtMultimedia import QMediaDevices
        names = [d.description() for d in QMediaDevices.videoInputs()]
    except Exception:
        pass
    out = list(enumerate(names)) if names else [(i, f"Camera {i}") for i in range(3)]
    if current >= 0 and current not in [i for i, _ in out]:
        out.append((current, f"Camera {current}"))
    return out


__all__ = ["Field", "SettingsDialog", "audio_devices", "camera_devices"]
