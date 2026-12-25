# coding: utf-8
""""My voice": record your voice once by reading the text shown, hear it in your languages, keep it or record again.

  1. Read: the text appears in the language you speak; Record, read it at your usual pace (~30 s), Stop.
     A level meter shows the microphone is working; a recording that is too short, too quiet or distorted is
     refused with a reason.
  2. Listen: the relay speaks the first sentence you read, translated, in each language your listeners may hear,
     with the voice it made from your recording. Play each, and your own recording.
     "Record again" goes back to 1; "Use this voice" saves it (weights/voices/NAME, private).

The preview needs the relay (it runs the voice model); without it the recording can still be kept.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QStackedWidget, QVBoxLayout,
                               QWidget)

from .audio_relay import lang_name
from .ui import _button, _label
from .voice_profile import (MAX_S, SAMPLE_RATE, VOICES, VoiceProfile, check_recording, clean, preview, prompt_for,
                            slug)


class VoiceWizard(QDialog):
    """`run()` returns the saved VoiceProfile, or None."""

    def __init__(self, parent=None, *, name: str = "me", speaks: str = "en", targets: Optional[list] = None,
                 relay_url: str = "", token: Optional[str] = None, input_device=None, root=VOICES,
                 previewer=None):
        super().__init__(parent)
        self.setWindowTitle("My voice")
        self.setObjectName("root")
        self.name, self.root = slug(name or "me"), root
        self.lang, self.text = prompt_for(speaks or "en")
        wanted = [t for t in (targets or []) if t]
        self.targets = list(dict.fromkeys(wanted or [t for t in ("en", "es", "fr") if t != self.lang]))[:3]
        self.relay_url, self.token, self.input_device = relay_url, token, input_device
        self.previewer = previewer or preview            # tests substitute a stand-in
        self.result: Optional[VoiceProfile] = None
        self._chunks: list = []
        self._level = 0.0
        self._stream = None
        self._t0 = 0.0
        self._wav: Optional[np.ndarray] = None
        self._previews: Optional[dict] = None
        self._preview_error: Optional[str] = None
        self._preview_thread: Optional[threading.Thread] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 18)
        lay.setSpacing(10)
        lay.addWidget(_label("My voice", "h2"))
        self.pages = QStackedWidget()
        self.pages.addWidget(self._record_page())
        self.pages.addWidget(self._listen_page())
        lay.addWidget(self.pages, 1)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.resize(600, 560)

    # ── page 1: read and record ──────────────────────────────────────────────

    def _record_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        note = _label(f"Press Record and read this aloud in {lang_name(self.lang)}, at your usual pace "
                      "(about 30 seconds). Then you will hear how you sound in other languages.", "muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        box = QFrame()
        box.setObjectName("card")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(16, 14, 16, 14)
        self.prompt_label = QLabel(self.text)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setStyleSheet("font-size: 17px; line-height: 150%;")
        bl.addWidget(self.prompt_label)
        lay.addWidget(box, 1)
        meter_row = QHBoxLayout()
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(8)
        self.time_label = _label("0 s", "muted")
        meter_row.addWidget(self.meter, 1)
        meter_row.addWidget(self.time_label)
        lay.addLayout(meter_row)
        self.record_msg = _label("", "muted")
        self.record_msg.setWordWrap(True)
        lay.addWidget(self.record_msg)
        row = QHBoxLayout()
        cancel = _button("Cancel")
        cancel.clicked.connect(self.reject)
        self.record_btn = _button("Record", "primary")
        self.record_btn.clicked.connect(self._toggle_record)
        row.addWidget(cancel)
        row.addStretch(1)
        row.addWidget(self.record_btn)
        lay.addLayout(row)
        return w

    def _toggle_record(self):
        if self._stream is None:
            self._start_record()
        else:
            self._stop_record()

    def _start_record(self):
        import sounddevice as sd
        self._chunks, self._level = [], 0.0
        self.record_msg.setText("")

        def callback(indata, _frames, _time, _status):
            x = indata[:, 0].copy()
            self._chunks.append(x)
            self._level = max(self._level * 0.8, float(np.max(np.abs(x))) if x.size else 0.0)
        try:
            self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=self.input_device,
                                          callback=callback, blocksize=SAMPLE_RATE // 50)
            self._stream.start()
        except Exception as exc:
            self._stream = None
            self.record_msg.setText(f"Could not open the microphone: {exc}")
            return
        self._t0 = time.monotonic()
        self.record_btn.setText("Stop")
        self._timer.start(50)

    def _stop_record(self):
        stream, self._stream = self._stream, None
        self._timer.stop()
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self.record_btn.setText("Record")
        self.meter.setValue(0)
        wav = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        problem = check_recording(wav)
        if problem:
            self.record_msg.setText(problem)
            return
        self._wav = clean(wav)
        self._go_listen()

    def _tick(self):
        if self._stream is not None:
            secs = time.monotonic() - self._t0
            self.time_label.setText(f"{secs:.0f} s")
            self.meter.setValue(int(min(100, 140 * self._level)))
            if secs >= MAX_S:
                self._stop_record()
        elif self._preview_thread is not None and not self._preview_thread.is_alive():
            self._preview_thread = None
            self._timer.stop()
            self._show_previews()

    # ── page 2: listen, keep or record again ─────────────────────────────────

    def _listen_page(self) -> QWidget:
        w = QWidget()
        self.listen_lay = QVBoxLayout(w)
        self.listen_lay.setContentsMargins(0, 0, 0, 0)
        self.listen_lay.setSpacing(10)
        self.listen_status = _label("", "muted")
        self.listen_status.setWordWrap(True)
        self.listen_lay.addWidget(self.listen_status)
        self.play_box = QVBoxLayout()
        self.play_box.setSpacing(8)
        self.listen_lay.addLayout(self.play_box)
        self.listen_lay.addStretch(1)
        row = QHBoxLayout()
        again = _button("Record again")
        again.clicked.connect(self._record_again)
        self.keep_btn = _button("Use this voice", "primary")
        self.keep_btn.clicked.connect(self._keep)
        row.addWidget(again)
        row.addStretch(1)
        row.addWidget(self.keep_btn)
        self.listen_lay.addLayout(row)
        return w

    def _profile(self) -> VoiceProfile:
        return VoiceProfile(self.name, self.lang, self.text, self._wav, time.time())

    def _go_listen(self):
        self.pages.setCurrentIndex(1)
        self._clear_plays()
        self._add_play(f"My recording ({len(self._wav) / SAMPLE_RATE:.0f} s)", self._wav, SAMPLE_RATE)
        if not self.relay_url:
            self.listen_status.setText("No voice server is set, so the preview is not available. You can still keep "
                                       "this recording; calls with translation will use it.")
            return
        langs = ", ".join(lang_name(t) for t in self.targets)
        self.listen_status.setText(f"Making your voice in {langs}… (10-30 seconds)")
        self.keep_btn.setEnabled(False)
        profile = self._profile()
        self._previews, self._preview_error = None, None

        def work():
            try:
                self._previews = self.previewer(self.relay_url, profile, self.targets, token=self.token)
            except Exception as exc:                # shown on the page; never takes the lobby down
                self._preview_error = str(exc) or type(exc).__name__
        self._preview_thread = threading.Thread(target=work, daemon=True)
        self._preview_thread.start()
        self._timer.start(100)

    def _show_previews(self):
        self.keep_btn.setEnabled(True)
        if self._preview_error or not self._previews:
            self.listen_status.setText(f"The voice server could not make a preview ({self._preview_error or 'no answer'}). "
                                       "You can still keep this recording, or record again.")
            return
        self.listen_status.setText("Is this you? Play each one. If it does not sound like you, record again "
                                   "(a quieter room and your usual pace help).")
        for lang in self.targets:
            got = self._previews.get(lang) or {"error": "no answer"}
            if got.get("error"):
                self.play_box.addWidget(_label(f"{lang_name(lang)}: not available ({got['error']})", "muted"))
            else:
                self._add_play(f"{lang_name(lang)}: “{got.get('text', '')}”", got["wav"], got["sample_rate"])
        if self._previews and self.targets:
            first = self._previews.get(self.targets[0]) or {}
            if "wav" in first:
                _play(first["wav"], first["sample_rate"])

    def _add_play(self, title: str, wav: np.ndarray, sr: int):
        b = _button("▶  " + title)
        b.setStyleSheet("text-align: left;")
        b.clicked.connect(lambda _=False, w=wav, r=sr: _play(w, r))
        self.play_box.addWidget(b)

    def _clear_plays(self):
        while self.play_box.count():
            item = self.play_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

    def _record_again(self):
        _stop_playback()
        self._wav = None
        self.time_label.setText("0 s")
        self.pages.setCurrentIndex(0)

    def _keep(self):
        _stop_playback()
        profile = self._profile()
        try:
            profile.save(self.root)
        except Exception as exc:
            self.listen_status.setText(f"Could not save the voice: {exc}")
            return
        self.result = profile
        self.accept()

    def done(self, code: int):
        if self._stream is not None:
            self._stop_record()
        _stop_playback()
        super().done(code)

    def run(self) -> Optional[VoiceProfile]:
        self.exec()
        return self.result


def _play(wav: np.ndarray, sr: int) -> None:
    try:
        import sounddevice as sd
        sd.stop()
        sd.play(np.asarray(wav, np.float32), sr)
    except Exception:
        pass


def _stop_playback() -> None:
    try:
        import sounddevice as sd
        sd.stop()
    except Exception:
        pass
