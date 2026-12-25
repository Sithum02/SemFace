# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""PySide6 front end for the conference: a pre-join lobby and the call window.

LobbyDialog — capture 3–5 reference frames with on-screen prompts (neutral,
              smile, turn left, turn right, optional "aah"), or load image
              files; a display name; languages; create or join a room.
The call window itself (tiles, layouts, dock, stats) is in callview.py.

Qt owns the main thread. The client never touches widgets from its workers:
the call window polls a `refresh()` callback on a timer and gets plain `Tile`
records back, so everything Qt-side runs on the GUI thread.
"""

import json
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

# opencv-python wheels on Linux bundle their own Qt and point Qt's plugin path
# at it on import; PySide6 would then load those plugins and abort.
if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")

from PySide6.QtCore import (QEventLoop, QPointF, QRectF, QRegularExpression, QSize, Qt,
                            QTimer, QUrl, Signal)
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QIcon, QImage, QKeySequence,
                           QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap,
                           QRegularExpressionValidator, QShortcut, QTextLayout,
                           QTextOption)
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)

from . import theme as th
from .audio_relay import LANG_NAMES

# ── palette ──────────────────────────────────────────────────────────────────

# The colours live in theme.py (light and dark) and are read when drawing.
# `ui.GREEN` etc. still work and give the current theme's colour.
_PALETTE_NAMES = frozenset(k for k in th.PALETTES[th.DEFAULT]) | {"STYLESHEET"}


def __getattr__(name):
    if name == "STYLESHEET":
        return th.stylesheet()
    if name in _PALETTE_NAMES:
        return getattr(th, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".semface_app")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Enrollment: one neutral photo. The face models build the 3D head from one
# photo (gagavatar.build uses reference_frames[0] only), and the neutral
# calibration reads that same photo, so further poses were sent but never used
# (14 Dec 2026). The step machinery below still takes a longer list.
ENROLL_STEPS = (
    ("neutral", "Neutral face, look into the lens"),
)
REQUIRED_STEPS = 1
MIN_REFERENCES = 1           # "Done" is offered from this many photos on
MAX_REFERENCES = 1
COUNTDOWN_S = 3.0
POSE_PAUSE_S = 0.8           # breather between one capture and the next countdown

# ── application ──────────────────────────────────────────────────────────────

_interrupted = False


def ensure_app() -> QApplication:
    """Create (once) the QApplication with the saved theme (light unless set
    otherwise; SEMFACE_THEME=dark|light overrides) and Ctrl+C handling."""
    app = QApplication.instance()
    if app is not None:
        return app
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SemFace")
    app.setStyle("Fusion")
    th.use(os.environ.get("SEMFACE_THEME") or load_prefs().get("theme") or th.DEFAULT)
    _style(app)
    # Every window here runs its own local event loop and ends it explicitly.
    app.setQuitOnLastWindowClosed(False)

    # Qt's event loop never returns to Python on its own, so Ctrl+C would sit
    # unhandled until the next callback. A no-op timer gives the interpreter a
    # chance to run the handler, which closes every window like a click would.
    def on_sigint(*_):
        global _interrupted
        _interrupted = True
        QApplication.closeAllWindows()
    signal.signal(signal.SIGINT, on_sigint)
    wake = QTimer(app)
    wake.timeout.connect(lambda: None)
    wake.start(200)
    app._wake_timer = wake
    return app


def _style(app: QApplication):
    pal = QPalette()
    for role, color in ((QPalette.Window, th.BG), (QPalette.WindowText, th.TEXT),
                        (QPalette.Base, th.FIELD), (QPalette.AlternateBase, th.SURFACE_HI),
                        (QPalette.Text, th.TEXT), (QPalette.Button, th.BUTTON),
                        (QPalette.ButtonText, th.TEXT), (QPalette.Highlight, th.ACCENT),
                        (QPalette.HighlightedText, th.ON_ACCENT), (QPalette.ToolTipBase, th.SURFACE),
                        (QPalette.ToolTipText, th.TEXT), (QPalette.PlaceholderText, th.MUTED),
                        (QPalette.Light, th.SURFACE), (QPalette.Mid, th.BORDER), (QPalette.Dark, th.BORDER)):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setStyleSheet(th.stylesheet())


def apply_theme(name: str) -> bool:
    """Switch every open window to the light or dark theme now (True if it
    changed). Windows with a `retheme()` method redo what they drew once."""
    if not th.use(name):
        return False
    app = QApplication.instance()
    if app is not None:
        _style(app)
        for w in QApplication.topLevelWidgets():
            fn = getattr(w, "retheme", None)
            if callable(fn):
                fn()
            w.update()
    return True


def interrupted() -> bool:
    return _interrupted


def exec_window(window: QWidget):
    """Show `window` and block, processing events, until it closes."""
    loop = QEventLoop()
    window.closed.connect(loop.quit)
    window.show()
    loop.exec()


def show_error(title: str, text: str):
    ensure_app()
    QMessageBox.critical(None, title, text)


# ── helpers ──────────────────────────────────────────────────────────────────

def _font(px: float, bold: bool = False) -> QFont:
    f = QFont(QApplication.font())
    f.setPixelSize(int(px))
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


def _mix(a, b, t: float) -> QColor:
    a, b = QColor(a), QColor(b)
    return QColor(int(a.red() * (1 - t) + b.red() * t),
                  int(a.green() * (1 - t) + b.green() * t),
                  int(a.blue() * (1 - t) + b.blue() * t))


def _alpha(color, a: int) -> QColor:
    c = QColor(color)
    c.setAlpha(a)
    return c


def to_qimage(bgr: np.ndarray) -> QImage:
    """BGR (or grey) uint8 array -> QImage that owns its own copy of the pixels."""
    arr = np.ascontiguousarray(bgr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format_Grayscale8).copy()
    if arr.shape[2] == 4:
        arr = np.ascontiguousarray(arr[..., :3])
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format_BGR888).copy()


def _draw_cover(p: QPainter, target: QRectF, img, radius: float = 0.0):
    """Fill `target` with `img` (QImage or BGR array), centre-cropped, no bars."""
    if isinstance(img, np.ndarray):
        img = to_qimage(img)
    if img.isNull():
        return
    iw, ih = img.width(), img.height()
    scale = max(target.width() / iw, target.height() / ih)
    sw, sh = target.width() / scale, target.height() / scale
    src = QRectF((iw - sw) / 2, (ih - sh) / 2, sw, sh)
    if radius:
        p.save()
        path = QPainterPath()
        path.addRoundedRect(target, radius, radius)
        p.setClipPath(path, Qt.IntersectClip)
    p.drawImage(target, img, src)
    if radius:
        p.restore()


def _text(p: QPainter, rect: QRectF, text: str, font: QFont, color, flags,
          shadow: bool = False):
    p.setFont(font)
    if shadow:
        p.setPen(QColor(0, 0, 0, 210))
        p.drawText(rect.translated(1, 1), flags, text)
    p.setPen(QColor(color))
    p.drawText(rect, flags, text)


def _spinner(p: QPainter, center: QPointF, radius: float, color, width: float = 3.0):
    start = (time.monotonic() * 300) % 360
    pen = QPen(QColor(color), width)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawArc(QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius),
              int(-start * 16), int(-100 * 16))


def _bottom_shade(p: QPainter, r: QRectF, height: float, alpha: int):
    grad = QLinearGradient(0, r.bottom() - height, 0, r.bottom())
    grad.setColorAt(0.0, QColor(0, 0, 0, 0))
    grad.setColorAt(1.0, QColor(0, 0, 0, alpha))
    p.fillRect(QRectF(r.left(), r.bottom() - height, r.width(), height), grad)


def _initials(name: str) -> str:
    name = re.sub(r"\(.*?\)", "", name).strip()
    parts = [x for x in re.split(r"[\s_\-.]+", name) if x]
    if not parts:
        return "?"
    return (parts[0][0] + (parts[1][0] if len(parts) > 1 else "")).upper()


def _wrap_stats(subtitle: str, fm: QFontMetrics, max_w: float, max_lines: int = 3):
    chunks = [c for c in re.split(r"\s{2,}", subtitle.strip()) if c]
    lines, cur = [], ""
    for chunk in chunks:
        cand = f"{cur}  ·  {chunk}" if cur else chunk
        if cur and fm.horizontalAdvance(cand) > max_w:
            lines.append(cur)
            cur = chunk
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return [fm.elidedText(line, Qt.ElideRight, int(max_w)) for line in lines[:max_lines]]


def _label(text: str, role: str = "") -> QLabel:
    lab = QLabel(text)
    if role:
        lab.setProperty("role", role)
    return lab


def _ask_image_paths(parent: QWidget, start_dir: str) -> list:
    """Pick one or more reference images (neutral face first)."""
    patterns = " ".join(f"*{e}" for e in IMAGE_EXTS)
    paths, _ = QFileDialog.getOpenFileNames(
        parent, "Choose a photo of your face (neutral, looking into the lens)",
        start_dir, f"Images ({patterns});;All files (*)")
    return list(paths)


def _button(text: str, kind: str = "default") -> QPushButton:
    b = QPushButton(text)
    b.setProperty("kind", kind)
    b.setCursor(Qt.PointingHandCursor)
    return b


# ── loading ──────────────────────────────────────────────────────────────────

class _Spinner(QWidget):
    def __init__(self, size: int = 64):
        super().__init__()
        self.setFixedSize(size, size)
        t = QTimer(self)
        t.timeout.connect(self.update)
        t.start(16)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c, r = QPointF(self.width() / 2, self.height() / 2), self.width() / 2 - 6
        p.setPen(QPen(QColor(th.SURFACE_HI), 4))
        p.drawEllipse(c, r, r)
        _spinner(p, c, r, th.ACCENT, 4)
        p.end()


class LoadingWindow(QWidget):
    closed = Signal()

    def __init__(self, window_title: str, title: str, detail: str = ""):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle(window_title)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 40, 40, 40)
        lay.setSpacing(14)
        lay.addStretch(1)
        lay.addWidget(_Spinner(), 0, Qt.AlignHCenter)
        t = _label(title)
        t.setStyleSheet("font-size: 20px; font-weight: 600;")
        lay.addWidget(t, 0, Qt.AlignHCenter)
        if detail:
            lay.addWidget(_label(detail, "muted"), 0, Qt.AlignHCenter)
        lay.addStretch(1)
        self.resize(560, 320)

    def closeEvent(self, event):
        self.closed.emit()
        event.accept()


def run_with_loading(window_title: str, title: str, detail: str, fn: Callable):
    """Run `fn()` on a worker thread behind a loading window; return its result.

    Keeps the GUI responsive through multi-second model loads. Re-raises the
    worker's exception, or KeyboardInterrupt if the user closed the window or
    pressed Ctrl+C first (the worker is a daemon thread and is abandoned).
    """
    ensure_app()
    win = LoadingWindow(window_title, title, detail)
    box: dict = {}
    abandoned = []

    def work():
        try:
            box["result"] = fn()
        except BaseException as exc:                # re-raised on the GUI thread
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if not worker.is_alive() else None)
    win.closed.connect(lambda: (abandoned.append(True), loop.quit()))
    poll.start(50)
    win.show()
    loop.exec()
    poll.stop()
    if abandoned and worker.is_alive():
        win.deleteLater()
        raise KeyboardInterrupt
    win.hide()
    win.deleteLater()
    if "error" in box:
        raise box["error"]
    return box["result"]


# ── lobby helpers ────────────────────────────────────────────────────────────

ROOM_RE = r"[A-Za-z0-9_.\-]{0,40}"
_ADJ = ["amber", "brisk", "calm", "clever", "cosmic", "dusky", "eager", "fuzzy",
        "gentle", "golden", "jolly", "lucky", "mellow", "misty", "nimble", "quiet",
        "rapid", "silver", "sunny", "witty"]
_NOUN = ["badger", "comet", "falcon", "fern", "harbor", "lagoon", "lynx", "maple",
         "meadow", "otter", "panda", "pebble", "quartz", "raven", "river", "sparrow",
         "tiger", "tulip", "walrus", "willow"]


def random_room_code() -> str:
    return f"{random.choice(_ADJ)}-{random.choice(_NOUN)}-{random.randint(10, 99)}"


def rooms_url(signaling_url: str) -> str:
    """ws://host:port/ws -> http://host:port/rooms (wss -> https)."""
    p = urllib.parse.urlparse(signaling_url)
    scheme = "https" if p.scheme in ("wss", "https") else "http"
    path = p.path[:-3] if p.path.endswith("/ws") else p.path.rstrip("/")
    return f"{scheme}://{p.netloc}{path}/rooms"


def load_prefs() -> dict:
    try:
        with open(os.path.join(CONFIG_DIR, "lobby.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_prefs(**prefs):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        merged = {**load_prefs(), **prefs}
        with open(os.path.join(CONFIG_DIR, "lobby.json"), "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
    except OSError:
        pass


def imread_any(path: str) -> Optional[np.ndarray]:
    """cv2.imread that also copes with non-ASCII paths on Windows."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def bitrate_label(kbps: float) -> str:
    return f"{kbps:.1f} kbps" if kbps < 1000 else f"{kbps / 1000:.2f} Mbps"


def h264_reference_kbps(width: int = 640, height: int = 480, fps: int = 25) -> float:
    """Rough bitrate a conventional codec would need for the same tile.

    Not a measurement — a yardstick for the HUD, at the low end of what
    conferencing encoders are typically configured for at this resolution.
    """
    return 0.06 * width * height * fps / 1000


@dataclass
class LobbyResult:
    name: str
    room: str
    references: list                     # 1–5 image paths, neutral first
    signaling: str
    created: bool                        # True: "create room", False: "join room"
    preview_self: bool = True            # render your own avatar during the call
    translate_server: str = ""           # relay (voice/translation) server endpoint
    speaks: str = "en"                   # language you speak
    hear: str = ""                       # language you hear; "" = original voices
    avatar: str = ""                     # a pre-tracked avatar (.pt) instead of references
    refiner: str = ""                    # its personal refiner, if it has one


# ── lobby ────────────────────────────────────────────────────────────────────

class _Preview(QWidget):
    """The big square: chosen reference, live camera with prompt and countdown,
    or empty."""

    def __init__(self, size: int = 280):
        super().__init__()
        self.setFixedSize(size, size)
        self.image: Optional[QImage] = None
        self.live: Optional[np.ndarray] = None
        self.camera_on = False
        self.countdown: Optional[int] = None
        self.prompt = ""                    # the pose asked for, shown over the camera
        self.flash_until = 0.0

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(th.BG))
        if self.camera_on and self.live is not None:
            _draw_cover(p, r, self.live, 14)
            c = r.center() - QPointF(0, 10)
            p.setPen(QPen(QColor(255, 255, 255, 200), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, 78, 102)
            live = QRectF(10, 10, 56, 24)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(th.RED))
            p.drawRoundedRect(live, 12, 12)
            _text(p, live, "LIVE", _font(12, True), th.MEDIA_TEXT, Qt.AlignCenter)
            if self.countdown is not None:
                p.setBrush(QColor(0, 0, 0, 170))
                p.drawEllipse(c, 46, 46)
                _text(p, QRectF(c.x() - 46, c.y() - 46, 92, 92), str(self.countdown),
                      _font(48, True), th.MEDIA_TEXT, Qt.AlignCenter)
            if self.prompt:
                f = _font(13, True)
                text = QFontMetrics(f).elidedText(self.prompt, Qt.ElideRight, int(r.width() - 36))
                banner = QRectF(r.left() + 10, r.bottom() - 44, r.width() - 20, 34)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 175))
                p.drawRoundedRect(banner, 10, 10)
                _text(p, banner, text, f, th.MEDIA_TEXT, Qt.AlignCenter)
        elif self.camera_on:
            _spinner(p, r.center(), 22, th.ACCENT)
        elif self.image is not None:
            _draw_cover(p, r, self.image, 14)
        else:
            c = r.center() - QPointF(0, 20)
            p.setPen(QPen(QColor(th.BORDER), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c - QPointF(0, 18), 34, 34)
            p.drawArc(QRectF(c.x() - 60, c.y() + 24, 120, 76), 0, 180 * 16)
            _text(p, QRectF(r.left(), r.bottom() - 60, r.width(), 30),
                  "No reference frames yet", _font(14), th.MUTED, Qt.AlignCenter)
        now = time.monotonic()
        if now < self.flash_until:
            p.fillPath(path, QColor(255, 255, 255, int(255 * (self.flash_until - now) / 0.25)))
        p.setPen(QPen(QColor(th.BORDER), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.end()


class _RoomRow(QPushButton):
    """One live room: green dot, name, and who is in it, right-aligned."""

    def __init__(self, room: str, people: list, clickable: bool):
        super().__init__()
        self.room = room
        self.setProperty("kind", "room")
        self.setFixedHeight(36)
        self.setCheckable(clickable)
        self.setEnabled(clickable)
        self.setFocusPolicy(Qt.NoFocus)
        if clickable:
            self.setCursor(Qt.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 12, 0)
        lay.setSpacing(8)
        names = ", ".join(str(x.get("name", "?")) for x in people)
        parts = ((f"<span style='color:{th.GREEN}'>●</span>", "font-size: 10px;"),
                 (room, "font-size: 14px; font-weight: 600;"),
                 (None, ""),
                 (f"{len(people)} · {names}", f"color: {th.MUTED}; font-size: 12px;"))
        for text, style in parts:
            if text is None:
                lay.addStretch(1)
                continue
            lab = QLabel(text)
            lab.setStyleSheet(style + " background: transparent;")
            lab.setAttribute(Qt.WA_TransparentForMouseEvents)
            lay.addWidget(lab)


class LobbyDialog(QDialog):
    """Pre-join screen. `result_value` holds a LobbyResult once accepted."""

    def __init__(self, name: str = "", room: str = "", references: Optional[list] = None,
                 signaling: str = "ws://127.0.0.1:8765/ws", camera: int = 0,
                 video: Optional[str] = None,
                 examples_dir: Optional[str] = None, capture_dir: Optional[str] = None,
                 preview_self: bool = True, translate_server: str = "",
                 speaks: str = "en", hear: str = "",
                 avatars: Optional[list] = None, avatar: str = ""):
        super().__init__()
        self.setWindowTitle("SemFace — Lobby")
        self.camera_index = camera
        self.video_path = video                     # capture poses from this file instead
        self.capture_dir = capture_dir or os.path.join(CONFIG_DIR, "captures")
        self.reference_paths: list = []
        self.avatars = list(avatars or [])          # avatars.AvatarChoice, pre-tracked faces
        self.avatar_choice = None                   # the one chosen (wins over references)
        self.avatar_buttons: list = []
        self.result_value: Optional[LobbyResult] = None
        self.mode = "join" if room else "create"
        self._codes = {"create": random_room_code(), "join": room}
        self.cam = None                             # CameraReader / VideoFileReader while capturing
        self.countdown_end: Optional[float] = None
        self.session: list = []                     # poses captured in this camera session
        self.step = 0                               # index into ENROLL_STEPS
        self._token = 0                             # invalidates timers of an ended session
        self._stamp = ""
        self.rooms: dict = {}
        self.rooms_error: Optional[str] = None
        self.rooms_server = ""
        self._reply: Optional[QNetworkReply] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 14)
        outer.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(_label("SemFace", "h1"))
        top.addStretch(1)
        self.theme_btn = QToolButton()
        self.theme_btn.setObjectName("headerIcon")
        self.theme_btn.setIconSize(QSize(20, 20))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setFocusPolicy(Qt.NoFocus)
        self.theme_btn.clicked.connect(self._toggle_theme)
        top.addWidget(self.theme_btn, 0, Qt.AlignTop)
        outer.addLayout(top)
        self._show_theme_button()
        sub = _label("Choose how you look and what to call you, then create or join a room.", "muted")
        sub.setStyleSheet("font-size: 14px;")
        outer.addWidget(sub)
        outer.addSpacing(12)
        cards = QHBoxLayout()
        cards.setSpacing(24)
        cards.addWidget(self._build_reference_card(examples_dir, preview_self), 1)
        cards.addWidget(self._build_room_card(name, signaling, translate_server,
                                              speaks, hear), 1)
        outer.addLayout(cards, 1)
        # Only once the button sits inside the dialog does setDefault register it
        # as the button Enter presses.
        self.submit_btn.setDefault(True)
        outer.addWidget(_label("Tab  next field     Enter  start     Esc  quit", "muted"),
                        0, Qt.AlignHCenter)

        self._net = QNetworkAccessManager(self)
        self._fetch_timer = QTimer(self)
        self._fetch_timer.timeout.connect(self._fetch_rooms)
        self._fetch_timer.start(4000)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._fetch_rooms)
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._camera_tick)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._space)

        self._set_mode(self.mode)
        existing = [p for p in (references or []) if os.path.isfile(p)]
        if existing:
            self._set_references(existing)
        chosen = next((a for a in self.avatars if avatar and a.tracked
                       and os.path.normcase(os.path.abspath(a.tracked)) == os.path.normcase(os.path.abspath(avatar))),
                      None)
        if chosen is not None:
            self._pick_avatar(chosen)
        (self.room_edit if name else self.name_edit).setFocus()
        QTimer.singleShot(0, self._fetch_rooms)
        self.resize(1040, 720)

    # ── construction ────────────────────────────────────────────────────────

    def _card(self) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(6)
        return card, lay

    def _build_reference_card(self, examples_dir, preview_self) -> QFrame:
        card, lay = self._card()
        lay.addWidget(_label("Your face", "h2"))
        lay.addWidget(_label("3–5 pictures of you, or one of your avatars, sent once. Everyone "
                             "else in the room draws you from it.", "muted"))
        lay.addSpacing(8)
        self.preview = _Preview()
        lay.addWidget(self.preview, 0, Qt.AlignHCenter)

        # The current set (or the poses captured so far), small; click to view.
        thumbs = QWidget()
        thumbs.setFixedHeight(58)
        self.thumb_row = QHBoxLayout(thumbs)
        self.thumb_row.setContentsMargins(0, 4, 0, 4)
        self.thumb_row.setSpacing(6)
        lay.addWidget(thumbs)

        row = QHBoxLayout()
        row.setSpacing(12)
        self.browse_btn = _button("Choose photo…")
        self.camera_btn = _button("")
        self.camera_btn.setEnabled(self.camera_index >= 0 or bool(self.video_path))
        if not self.camera_btn.isEnabled():
            self.camera_btn.setToolTip("No camera (--camera -1): choose image files instead")
        self.browse_btn.clicked.connect(self._on_left_button)
        self.camera_btn.clicked.connect(self._on_right_button)
        row.addWidget(self.browse_btn)
        row.addWidget(self.camera_btn)
        lay.addLayout(row)

        self.message = _label("", "muted")
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(22)
        lay.addWidget(self.message)

        from .wizard import tracker_available
        self._can_create = tracker_available()
        if self.avatars or self._can_create:
            lay.addWidget(_label("Or appear as one of your avatars  (✦ has its own refiner: sharpest)"
                                 if self.avatars else "Or make a personal avatar from one photo", "field"))
            self.av_row = QHBoxLayout()
            self.av_row.setSpacing(8)
            self.av_row.addStretch(1)
            for choice in self.avatars[:6]:
                self._add_avatar_button(choice)
            if self._can_create:
                make = QToolButton()
                make.setProperty("kind", "thumb")
                make.setCursor(Qt.PointingHandCursor)
                make.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                make.setText("Create…")
                make.setToolTip("Create my avatar: one photo -> a personal avatar with its own refiner "
                                "(5-15 min on this GPU)")
                from . import icons
                make.setIcon(icons.icon("sparkle", 52, th.MUTED))
                self._make_btn = make
                make.setIconSize(QSize(52, 52))
                make.clicked.connect(self._create_avatar)
                self.av_row.addWidget(make)
            self.av_row.addStretch(1)
            lay.addLayout(self.av_row)

        self.example_buttons = []
        if examples_dir and os.path.isdir(examples_dir):
            files = [f for f in sorted(os.listdir(examples_dir))
                     if f.lower().endswith(IMAGE_EXTS)][:6]
            if files:
                lay.addWidget(_label("Or pick an example (one frame)", "field"))
                ex_row = QHBoxLayout()
                ex_row.setSpacing(8)
                ex_row.addStretch(1)
                for fn in files:
                    path = os.path.abspath(os.path.join(examples_dir, fn))
                    pix = QPixmap(path)
                    if pix.isNull():
                        continue
                    b = QToolButton()
                    b.setProperty("kind", "thumb")
                    b.setCheckable(True)
                    b.setCursor(Qt.PointingHandCursor)
                    b.setToolTip(fn)
                    b.setIcon(QIcon(_rounded_thumb(pix, 48)))
                    b.setIconSize(QSize(48, 48))
                    b.clicked.connect(lambda _=False, p=path: self._pick_example(p))
                    self.example_buttons.append((path, b))
                    ex_row.addWidget(b)
                ex_row.addStretch(1)
                lay.addLayout(ex_row)
        lay.addStretch(1)

        self.preview_check = QCheckBox("Show my generated avatar during the call")
        self.preview_check.setChecked(preview_self)
        self.preview_check.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.preview_check)
        note = _label("uses one extra render per frame · switch anytime with V", "muted")
        note.setContentsMargins(30, 0, 0, 0)
        lay.addWidget(note)
        self._update_camera_buttons()
        return card

    def _build_room_card(self, name: str, signaling: str, translate_server: str,
                         speaks: str, hear: str) -> QFrame:
        card, lay = self._card()
        lay.addWidget(_label("Your name", "field"))
        self.name_edit = QLineEdit(name)
        self.name_edit.setPlaceholderText("e.g. Alice")
        self.name_edit.setMaxLength(32)
        lay.addWidget(self.name_edit)
        lay.addSpacing(6)

        languages = sorted(LANG_NAMES.items(), key=lambda kv: kv[1])
        lang_row = QHBoxLayout()
        lang_row.setSpacing(12)
        self.speaks_box = _language_box(languages, speaks)
        self.hear_box = _language_box([("", "Original voices")] + languages, hear)
        for title, box in (("I speak", self.speaks_box),
                           ("I want to hear", self.hear_box)):
            column = QVBoxLayout()
            column.setSpacing(6)
            column.addWidget(_label(title, "field"))
            column.addWidget(box)
            lang_row.addLayout(column, 1)
        lay.addLayout(lang_row)
        voice_row = QHBoxLayout()
        voice_row.setSpacing(10)
        self.voice_btn = _button("My voice…")
        self.voice_btn.setToolTip("Read a short text aloud once: translations then speak in your voice from the first "
                                  "word. You hear it in each language first, and can record again.")
        self.voice_btn.clicked.connect(self._record_voice)
        self.voice_note = _label("", "muted")
        self.voice_note.setWordWrap(True)
        voice_row.addWidget(self.voice_btn)
        voice_row.addWidget(self.voice_note, 1)
        lay.addLayout(voice_row)
        self.name_edit.textChanged.connect(self._refresh_voice_note)
        self._refresh_voice_note()
        lay.addSpacing(8)

        seg = QFrame()
        seg.setObjectName("segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for mode, label in (("create", "Create room"), ("join", "Join room")):
            b = _button(label, "segment")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, m=mode: self._set_mode(m))
            self.mode_group.addButton(b)
            self.mode_buttons[mode] = b
            sl.addWidget(b)
        lay.addWidget(seg)
        self.mode_hint = _label("", "muted")
        lay.addWidget(self.mode_hint)
        lay.addSpacing(10)

        lay.addWidget(_label("Room code", "field"))
        code_row = QHBoxLayout()
        code_row.setSpacing(12)
        self.room_edit = QLineEdit()
        self.room_edit.setMaxLength(40)
        self.room_edit.setValidator(
            QRegularExpressionValidator(QRegularExpression(ROOM_RE), self))
        self.new_code_btn = _button("New code")
        self.new_code_btn.clicked.connect(
            lambda: self.room_edit.setText(random_room_code()))
        code_row.addWidget(self.room_edit, 1)
        code_row.addWidget(self.new_code_btn)
        lay.addLayout(code_row)
        lay.addSpacing(10)

        head = QHBoxLayout()
        self.rooms_title = _label("", "field")
        head.addWidget(self.rooms_title)
        head.addStretch(1)
        refresh = _button("Refresh", "ghost")
        refresh.clicked.connect(self._fetch_rooms)
        head.addWidget(refresh)
        lay.addLayout(head)
        self.rooms_box = QVBoxLayout()
        self.rooms_box.setSpacing(4)
        self.room_rows: list = []
        lay.addLayout(self.rooms_box)
        self.rooms_status = _label("", "muted")
        self.rooms_status.setWordWrap(True)
        lay.addWidget(self.rooms_status)
        lay.addStretch(1)

        lay.addWidget(_label("Signaling server", "field"))
        self.server_edit = QLineEdit(signaling)
        self.server_edit.setMaxLength(200)
        lay.addWidget(self.server_edit)
        lay.addSpacing(6)
        lay.addWidget(_label("Relay server (voice, translation, mouth)", "field"))
        self.translate_edit = QLineEdit(translate_server)
        self.translate_edit.setMaxLength(200)
        self.translate_edit.setPlaceholderText("ws://host:8770/v1/conf")
        lay.addWidget(self.translate_edit)
        lay.addSpacing(6)
        self.note = _label("", "muted")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(20)
        lay.addWidget(self.note)
        self.submit_btn = _button("", "primary")
        self.submit_btn.setMinimumHeight(46)
        self.submit_btn.clicked.connect(self._submit)
        lay.addWidget(self.submit_btn)

        self.name_edit.textChanged.connect(self._refresh_state)
        self.room_edit.textChanged.connect(self._room_edited)
        self.server_edit.textChanged.connect(self._server_edited)
        self.translate_edit.textChanged.connect(self._refresh_state)
        return card

    # ── state ────────────────────────────────────────────────────────────────

    def _set_mode(self, mode: str):
        if self.room_edit.text() or mode != self.mode:
            self._codes[self.mode] = self.room_edit.text()
        self.mode = mode
        self.mode_buttons[mode].setChecked(True)
        self.room_edit.blockSignals(True)
        self.room_edit.setText(self._codes.get(mode, ""))
        self.room_edit.blockSignals(False)
        create = mode == "create"
        self.room_edit.setPlaceholderText("" if create else "type a code or pick a live room")
        self.new_code_btn.setVisible(create)
        self.mode_hint.setText(
            "Start a fresh room, then share its code with the people you invite."
            if create else "Type the code you were given, or pick one of the live rooms below.")
        self.submit_btn.setText("Create room && join" if create else "Join room")
        self._populate_rooms()
        self._refresh_state()

    def _room_edited(self, text: str):
        self._codes[self.mode] = text
        self._sync_room_selection()
        self._refresh_state()

    def _server_edited(self, _text: str):
        self._debounce.start(800)
        self._refresh_state()

    def _show_theme_button(self):
        from . import icons
        dark = th.is_dark()
        self.theme_btn.setIcon(icons.icon("sun" if dark else "moon", 20, th.MUTED))
        self.theme_btn.setToolTip("Light mode" if dark else "Dark mode")

    def _toggle_theme(self):
        apply_theme("light" if th.is_dark() else "dark")
        save_prefs(theme=th.NAME)

    def retheme(self):
        """The theme changed: redo the colours set once."""
        from . import icons
        self._show_theme_button()
        if getattr(self, "_make_btn", None) is not None:
            self._make_btn.setIcon(icons.icon("sparkle", 52, th.MUTED))
        old = th.PALETTES["dark" if th.NAME == "light" else "light"]
        for label in (self.message, self.note):              # same meaning, new theme's colour
            sheet = label.styleSheet()
            for key in ("RED", "AMBER", "GREEN", "MUTED"):
                if old[key] in sheet:
                    label.setStyleSheet(sheet.replace(old[key], getattr(th, key)))
                    break
        self._populate_rooms()

    def _msg(self, text: str, color: str = ""):
        self.message.setText(text)
        self.message.setStyleSheet(f"color: {color or th.MUTED};")

    def validate(self) -> str:
        if not self.reference_paths and self.avatar_choice is None:
            return "Add your face: take a photo, choose one, or pick one of your avatars."
        if self.cam is not None:
            return "Finish taking your photo first (or Esc)."
        if not self.name_edit.text().strip():
            return "Enter your name."
        if not self.room_edit.text().strip():
            return "Enter a room code." if self.mode == "join" else "Pick a room code."
        if not self.server_edit.text().strip().startswith(("ws://", "wss://")):
            return "Signaling server must start with ws:// or wss://"
        if not self.translate_edit.text().strip().startswith(("ws://", "wss://")):
            return "Relay server must start with ws:// or wss://"
        return ""

    def room_note(self) -> str:
        room = self.room_edit.text().strip()
        if not room or self.rooms_error or self.rooms_server != self.server_edit.text().strip():
            return ""
        people = self.rooms.get(room)
        if self.mode == "create" and people:
            return f"'{room}' already has {len(people)} people — you will join them."
        if self.mode == "join" and not people:
            return f"Nobody is in '{room}' yet — you will be the first one there."
        return ""

    def _refresh_state(self, *_):
        problem = self.validate()
        self.submit_btn.setEnabled(not problem)
        note, color = self.room_note(), th.AMBER
        if not note and problem:
            note, color = problem, th.MUTED
        self.note.setText(note)
        self.note.setStyleSheet(f"color: {color};")

    def _submit(self):
        if self.validate():
            return
        av = self.avatar_choice
        self.result_value = LobbyResult(
            name=self.name_edit.text().strip(),
            room=self.room_edit.text().strip(),
            references=[] if av is not None else list(self.reference_paths),
            signaling=self.server_edit.text().strip(),
            created=self.mode == "create",
            preview_self=self.preview_check.isChecked(),
            translate_server=self.translate_edit.text().strip(),
            speaks=self.speaks_box.currentData(),
            hear=self.hear_box.currentData(),
            avatar=(av.tracked or "") if av is not None else "",
            refiner=(av.refiner or "") if av is not None else "")
        self.accept()

    # ── avatars ──────────────────────────────────────────────────────────────

    def _add_avatar_button(self, choice, index: Optional[int] = None):
        from .avatars import thumbnail_bgr
        img = thumbnail_bgr(choice)
        if img is None:
            return None
        b = QToolButton()
        b.setProperty("kind", "thumb")
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setText(choice.name[:10] + (" ✦" if choice.refiner else ""))
        b.setToolTip(choice.tracked + ("\nwith its personal refiner" if choice.refiner else ""))
        b.setIcon(QIcon(_rounded_thumb(QPixmap.fromImage(to_qimage(img)), 52)))
        b.setIconSize(QSize(52, 52))
        b.clicked.connect(lambda _=False, c=choice: self._pick_avatar(c))
        self.avatar_buttons.append((choice, b))
        if index is None:
            self.av_row.addWidget(b)
        else:
            self.av_row.insertWidget(index, b)
        return b

    # ── voice ────────────────────────────────────────────────────────────────

    def _refresh_voice_note(self, *_):
        import json as _json
        from .voice_profile import VOICES, slug
        meta = VOICES / slug(self.name_edit.text() or "me") / "voice.json"
        try:
            m = _json.loads(meta.read_text(encoding="utf-8"))
            self.voice_note.setText(f"Recorded ({m.get('seconds', 0):.0f} s): translations speak in your voice "
                                    "from the first word")
            self.voice_btn.setText("My voice ✓")
        except (OSError, ValueError):
            self.voice_note.setText("Not recorded: translations learn your voice from your first seconds")
            self.voice_btn.setText("My voice…")

    def _record_voice(self):
        from .voice_wizard import VoiceWizard
        self._stop_camera()
        VoiceWizard(self, name=self.name_edit.text() or "me", speaks=self.speaks_box.currentData() or "en",
                    relay_url=self.translate_edit.text().strip()).run()
        self._refresh_voice_note()

    def _create_avatar(self):
        """The wizard; the new avatar joins the row, chosen."""
        from .avatars import AvatarChoice
        from .wizard import AvatarWizard, slug
        self._stop_camera()
        made = AvatarWizard(self, camera=self.camera_index if not self.video_path else -1,
                            name=self.name_edit.text() or "me").run()
        if not made:
            return
        tracked, refiner = made
        choice = AvatarChoice(slug(os.path.basename(os.path.dirname(tracked))), tracked, refiner,
                              kind="personal")
        from .avatars import _THUMBS
        _THUMBS.pop(tracked, None)                  # a re-made avatar has a new face
        for c, b in list(self.avatar_buttons):
            if c.tracked and os.path.normcase(c.tracked) == os.path.normcase(tracked):
                self.avatar_buttons.remove((c, b))
                b.hide()
                b.deleteLater()
        self.avatars.append(choice)
        self._add_avatar_button(choice, index=1)
        self._pick_avatar(choice)

    def _pick_avatar(self, choice):
        """Appear as a pre-tracked avatar: no reference frames needed, and a
        personal one brings its own refiner."""
        from .avatars import thumbnail_bgr
        self._stop_camera()
        self.avatar_choice = choice
        img = thumbnail_bgr(choice)
        self.preview.image = to_qimage(img) if img is not None else None
        self.preview.update()
        for c, b in self.avatar_buttons:
            b.setChecked(c == choice)
        for _, b in self.example_buttons:
            b.setChecked(False)
        self._msg(f"You appear as '{choice.name}'"
                  + (", drawn with its personal refiner" if choice.refiner else "")
                  + ". Your camera still drives it.", th.GREEN)
        self._refresh_thumbs()
        self._refresh_state()

    # ── reference frames ─────────────────────────────────────────────────────

    def _set_references(self, paths: list) -> bool:
        good, bad = [], []
        for p in paths:
            ok = os.path.isfile(p) and not QImage(p).isNull()
            (good if ok else bad).append(os.path.abspath(p))
        if not good:
            self._msg("Could not read " + ", ".join(os.path.basename(b) for b in bad), th.RED)
            return False
        self.avatar_choice = None                   # frames replace a chosen avatar
        for _, b in self.avatar_buttons:
            b.setChecked(False)
        self.reference_paths = good[:MAX_REFERENCES]
        self.preview.image = QImage(self.reference_paths[0])
        self.preview.update()
        note = f" · skipped {len(bad)} unreadable" if bad else ""
        self._msg(self._summary() + note, th.AMBER if bad else th.MUTED)
        for p, b in self.example_buttons:
            b.setChecked(self.reference_paths == [p])
        self._refresh_thumbs()
        self._refresh_state()
        return True

    def _summary(self) -> str:
        n = len(self.reference_paths)
        if n == 0:
            return ""
        if n == 1:
            return f"Your photo: {os.path.basename(self.reference_paths[0])}"
        return f"{n} reference frames"

    def _refresh_thumbs(self):
        """Show the current set, or the poses captured so far while capturing."""
        capturing = self.cam is not None
        paths = self.session if capturing else ([] if self.avatar_choice is not None else self.reference_paths)
        while self.thumb_row.count():
            item = self.thumb_row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.thumb_row.addStretch(1)
        for i, path in enumerate(paths):
            pix = QPixmap(path)
            if pix.isNull():
                continue
            b = QToolButton()
            b.setProperty("kind", "thumb")
            b.setCursor(Qt.PointingHandCursor)
            label = ENROLL_STEPS[i][1] if capturing and i < len(ENROLL_STEPS) else os.path.basename(path)
            b.setToolTip(f"{i + 1}. {label}")
            b.setIcon(QIcon(_rounded_thumb(pix, 44)))
            b.setIconSize(QSize(44, 44))
            b.clicked.connect(lambda _=False, p=path: self._show_reference(p))
            self.thumb_row.addWidget(b)
        self.thumb_row.addStretch(1)

    def _show_reference(self, path: str):
        if self.cam is None:
            self.preview.image = QImage(path)
            self.preview.update()

    def _on_left_button(self):
        if self.cam is None:
            self._browse()
        else:
            self._start_countdown()

    def _on_right_button(self):
        if self.cam is None:
            self._start_camera()
        else:
            self._end_capture()

    def _browse(self):
        start = os.path.dirname(self.reference_paths[0]) if self.reference_paths else os.getcwd()
        paths = _ask_image_paths(self, start)
        if not paths:
            return
        if len(paths) > MAX_REFERENCES:
            paths = paths[:MAX_REFERENCES]
        if self._set_references(paths) and len(paths) == MAX_REFERENCES:
            self._msg(f"{self._summary()} (at most {MAX_REFERENCES} are used)")

    def _pick_example(self, path: str):
        self._stop_camera()
        self._set_references([path])

    def _open_source(self):
        from .media import CameraReader, VideoFileReader
        if self.video_path:
            return VideoFileReader(self.video_path)
        if self.camera_index < 0:
            raise RuntimeError("no camera (--camera -1)")
        return CameraReader(self.camera_index, 640, 480)

    def _start_camera(self):
        try:
            self.cam = self._open_source()
        except Exception as exc:
            self.cam = None
            self._msg(f"Camera unavailable: {exc}", th.RED)
            return
        self.session = []
        self.step = 0
        self._token += 1
        self._stamp = time.strftime("%Y%m%d_%H%M%S")
        self.preview.camera_on = True
        self.preview.live = None
        self._show_step()
        self._cam_timer.start(33)
        self._update_camera_buttons()
        self._refresh_thumbs()
        self._refresh_state()

    def _show_step(self):
        _, text = ENROLL_STEPS[self.step]
        self.preview.prompt = f"{self.step + 1}/{len(ENROLL_STEPS)} · {text}"
        if self.step == 0:
            self._msg("Centre your face, relax it and look into the lens. Press Capture (Space).")
        elif self.step >= REQUIRED_STEPS:
            self._msg("Optional last pose: press Capture (Space), or Done to finish.")
        else:
            self._msg(f"Captured {len(self.session)}. Next: {text}")

    def _start_countdown(self, token: Optional[int] = None):
        if token is not None and token != self._token:
            return                                  # from a capture session that ended
        if self.cam is not None and self.countdown_end is None:
            self.countdown_end = time.monotonic() + COUNTDOWN_S
            self._update_camera_buttons()

    def _end_capture(self):
        """Done / Esc: keep this session's poses if there are enough, else cancel."""
        if len(self.session) >= MIN_REFERENCES:
            self._finish_capture()
            return
        self._stop_camera()
        self._refresh_thumbs()
        self._msg(self._summary())

    def _finish_capture(self):
        paths = list(self.session)
        self._stop_camera()
        if self._set_references(paths):
            self._msg(f"Photo taken → {self.capture_dir}", th.GREEN)

    def _stop_camera(self):
        self._cam_timer.stop()
        self._token += 1
        if self.cam is not None:
            self.cam.close()
            self.cam = None
        self.countdown_end = None
        self.preview.camera_on = False
        self.preview.countdown = None
        self.preview.live = None
        self.preview.prompt = ""
        self.preview.update()
        self._update_camera_buttons()
        self._refresh_state()

    def _update_camera_buttons(self):
        if self.cam is None:
            self.browse_btn.setText("Choose photo…")
            self.browse_btn.setProperty("kind", "default")
            self.browse_btn.setEnabled(True)
            self.camera_btn.setText("Capture from video" if self.video_path
                                    else "Take photo")
        else:
            counting = self.countdown_end is not None
            optional = self.step >= REQUIRED_STEPS
            self.browse_btn.setText("Counting down…" if counting else
                                    "Capture “aah”  (Space)" if optional else "Capture  (Space)")
            self.browse_btn.setProperty("kind", "primary")
            self.browse_btn.setEnabled(not counting)
            self.camera_btn.setText("Done" if len(self.session) >= MIN_REFERENCES
                                    else "Cancel  (Esc)")
        self.browse_btn.style().unpolish(self.browse_btn)
        self.browse_btn.style().polish(self.browse_btn)

    def _space(self):
        if self.cam is not None:
            self._start_countdown()

    def _camera_tick(self):
        frame = self.cam.read() if self.cam is not None else None
        if frame is not None:
            self.preview.live = cv2.flip(frame, 1)      # mirrored, like a selfie
        if self.countdown_end is not None:
            left = self.countdown_end - time.monotonic()
            if left <= 0:
                self._snap()
                return
            self.preview.countdown = int(np.ceil(left))
        self.preview.update()

    def _snap(self):
        frame = self.cam.read() if self.cam is not None else None
        self.countdown_end = None
        self.preview.countdown = None
        if frame is None:
            self._update_camera_buttons()
            self._msg("No frame from the camera yet: try again.", th.RED)
            return
        os.makedirs(self.capture_dir, exist_ok=True)
        key = ENROLL_STEPS[self.step][0]
        path = os.path.join(self.capture_dir, f"enroll_{self._stamp}_{self.step + 1}_{key}.jpg")
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            self._update_camera_buttons()
            self._msg("Failed to encode the capture.", th.RED)
            return
        buf.tofile(path)                            # saved unmirrored, as the camera sees you
        self.session.append(path)
        self.preview.flash_until = time.monotonic() + 0.25
        for delay in (0, 60, 120, 180, 260):
            QTimer.singleShot(delay, self.preview.update)
        self.step += 1
        self._refresh_thumbs()
        if self.step >= len(ENROLL_STEPS):
            self._finish_capture()
            return
        self._show_step()
        self._update_camera_buttons()
        if self.step < REQUIRED_STEPS:              # the required poses run hands-free
            token = self._token
            QTimer.singleShot(int(POSE_PAUSE_S * 1000), lambda: self._start_countdown(token))

    # ── rooms ────────────────────────────────────────────────────────────────

    def _fetch_rooms(self):
        server = self.server_edit.text().strip()
        if not server.startswith(("ws://", "wss://")):
            return
        if self._reply is not None and self._reply.isRunning():
            return
        req = QNetworkRequest(QUrl(rooms_url(server)))
        req.setTransferTimeout(2000)
        reply = self._net.get(req)
        reply.setProperty("server", server)
        reply.finished.connect(lambda r=reply: self._rooms_arrived(r))
        self._reply = reply

    def _rooms_arrived(self, reply: QNetworkReply):
        server = reply.property("server")
        if reply.error() == QNetworkReply.NoError:
            try:
                data = json.loads(bytes(reply.readAll()).decode("utf-8"))
                self.rooms = data if isinstance(data, dict) else {}
                self.rooms_error = None
            except ValueError as exc:
                self.rooms, self.rooms_error = {}, f"bad response ({exc})"
        else:
            self.rooms, self.rooms_error = {}, reply.errorString()
        self.rooms_server = server
        if self._reply is reply:
            self._reply = None
        reply.deleteLater()
        self._populate_rooms()
        self._refresh_state()

    MAX_ROOM_ROWS = 2

    def _populate_rooms(self):
        live = sorted(self.rooms.items(), key=lambda kv: -len(kv[1]))
        title = "Live rooms" if self.mode == "join" else "Rooms on this server"
        self.rooms_title.setText(f"{title} ({len(live)})" if live else title)
        for row in self.room_rows:
            self.rooms_box.removeWidget(row)
            row.deleteLater()
        self.room_rows = []
        for room, people in live[:self.MAX_ROOM_ROWS]:
            row = _RoomRow(room, people, clickable=self.mode == "join")
            row.clicked.connect(lambda _=False, r=room: self.room_edit.setText(r))
            self.rooms_box.addWidget(row)
            self.room_rows.append(row)
        if self.rooms_error:
            self.rooms_status.setText(
                f"<span style='color:{th.RED}'>Server unreachable: {self.rooms_error}</span><br>"
                "Start it with:&nbsp; <code>python -m semface.app.signaling</code>")
        elif not live:
            self.rooms_status.setText("Checking…" if not self.rooms_server
                                      else "No one is online yet.")
        elif len(live) > self.MAX_ROOM_ROWS:
            self.rooms_status.setText(f"+{len(live) - self.MAX_ROOM_ROWS} more — type the "
                                      "code to join one of those")
        else:
            self.rooms_status.setText("")
        self.rooms_status.setVisible(bool(self.rooms_status.text()))
        self._sync_room_selection()

    def _sync_room_selection(self):
        code = self.room_edit.text()
        for row in self.room_rows:
            row.setChecked(self.mode == "join" and row.room == code)

    # ── closing ──────────────────────────────────────────────────────────────

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.cam is not None:
            self._end_capture()                     # Esc leaves the camera first
            return
        super().keyPressEvent(event)

    def done(self, code: int):
        self._stop_camera()
        self._fetch_timer.stop()
        super().done(code)


def _language_box(items: list, selected: str) -> QComboBox:
    """A drop-down of (code, name) pairs with `selected` chosen. A code that is
    not listed (typed on the command line) is added rather than silently lost."""
    box = QComboBox()
    for code, name in items:
        box.addItem(name, code)
    if box.findData(selected) < 0:
        box.addItem(selected, selected)
    box.setCurrentIndex(box.findData(selected))
    box.setMaxVisibleItems(12)
    return box


def _rounded_thumb(pix: QPixmap, size: int) -> QPixmap:
    scaled = pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    x, y = (scaled.width() - size) // 2, (scaled.height() - size) // 2
    out = QPixmap(size, size)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), 10, 10)
    p.setClipPath(path)
    p.drawPixmap(0, 0, scaled, x, y, size, size)
    p.end()
    return out


def run_lobby(**kwargs) -> Optional[LobbyResult]:
    """Show the lobby and block; returns the choices, or None if it was closed."""
    ensure_app()
    dlg = LobbyDialog(**kwargs)
    dlg.exec()
    result = dlg.result_value
    dlg.deleteLater()
    return result
