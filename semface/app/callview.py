# coding: utf-8
"""The call window: tiles, layouts, the floating self view, the control dock
and the stats panel.

The client never touches widgets from its worker threads. The window polls a
`refresh()` callback about 30 times a second and gets back a plain CallState
(tiles, controls, header values, stats); everything Qt-side runs on the GUI
thread. Buttons, keys, clicks on tiles and menu entries all arrive at
`on_action(name)`.

Layouts (L): grid (equal tiles), spotlight (one large face, the rest in a strip
below) and sidebar (one large face, the rest in a column). The large face is
the pinned one (double-click a tile) or else whoever is speaking. With anyone
else in the call your own tile floats as a picture-in-picture you can drag to
any corner; alone, it fills the window.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QFontMetrics, QGuiApplication, QIcon, QPainter,
                           QPainterPath, QPen)
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QSizePolicy,
                               QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from . import icons
from . import theme as th
from .ui import (_alpha, _ask_image_paths, _bottom_shade, _draw_cover, _font, _initials, _label, _mix,
                 _spinner, _text, _wrap_stats, ensure_app)

LAYOUTS = ("grid", "spotlight", "sidebar")
LAYOUT_NAMES = {"grid": "Grid", "spotlight": "Spotlight", "sidebar": "Sidebar"}
REACTION_S = 3.0             # how long a reaction floats up a tile
EMOJI_FONT = "Segoe UI Emoji"


@dataclass
class Tile:
    title: str
    image: Optional[np.ndarray]          # BGR, any size
    subtitle: str = ""                   # detailed stats: shown with the stats overlay only
    status: str = ""                     # shown centred when `image` is None
    accent: str = ""                     # ring and initials colour; "" = the theme's green
    inset: Optional[np.ndarray] = None   # picture-in-picture, top-right corner
    inset_label: str = ""
    badge: str = ""                      # chip in the top-left corner
    badge_color: str = ""                # "" = the theme's accent
    caption: str = ""                    # translated speech, above the name
    warning: str = ""                    # authenticity: a red banner across the tile (authenticity.py)
    key: str = ""                        # stable id: "" for you, else the peer id
    is_self: bool = False
    muted: bool = False                  # their microphone is off
    cam_off: bool = False                # their camera is paused
    hand: bool = False                   # hand raised
    recording: bool = False              # they are recording the call
    speaking: float = 0.0                # 0..1 voice (or mouth) activity
    signal: int = -1                     # connection quality 0..4 bars, -1 = not shown
    reactions: tuple = ()                # ((emoji, time.monotonic() when sent), ...)
    overlay: str = ""                    # a message over the whole tile (e.g. a countdown)
    overlay_big: str = ""                # ...with a large line above it ("3")
    view: str = ""                       # your own tile: "camera" | "avatar" (draws the switch)


@dataclass(frozen=True)
class Control:
    key: str                             # shortcut letter or digit ("" = none)
    label: str                           # tooltip / menu text
    action: str
    icon: str = ""
    kind: str = "default"                # default | on | off (a muted state) | danger | primary (labelled)
    menu: tuple = ()                     # sub-controls, shown in a popup menu
    group: int = 0                       # dock section; sections are spaced apart
    text: str = ""                       # menu entries: an emoji instead of an icon
    badge: str = ""                      # a small count on the button (unread messages)


@dataclass(frozen=True)
class ChatLine:
    """One line of the side panel: a chat message, or a sentence someone said
    (the transcript, from the live captions)."""
    name: str
    text: str                            # shown (the translation, when there is one)
    original: str = ""                   # the original, when `text` is a translation
    when: str = ""                       # "21:40"
    mine: bool = False
    kind: str = "chat"                   # chat | speech


@dataclass
class Series:
    label: str
    values: tuple                        # oldest first
    unit: str = ""
    color: str = ""                       # "" = the theme's accent


@dataclass
class StatsSection:
    title: str
    lines: tuple = ()
    series: tuple = ()                   # Series, drawn as sparklines


@dataclass
class CallState:
    """What the call window shows on one refresh."""
    tiles: list
    controls: list = field(default_factory=list)
    timer: str = ""                      # call duration
    recording: bool = False              # someone (you included) is recording
    badge: str = ""                      # the bandwidth chip in the header
    badge_tip: str = ""
    stats: list = field(default_factory=list)   # StatsSection
    show_stats: bool = False
    layout: str = "grid"
    pinned: Optional[str] = None         # tile key shown large
    speaker: Optional[str] = None        # tile key of the active speaker
    green_room: bool = False             # not joined yet: your own tile, big, and "Join now"
    waiting: str = ""                    # green room: who is already in the call
    panel: str = ""                      # side panel: "" | "chat" | "transcript"
    chat: tuple = ()                     # ChatLine, oldest first
    transcript: tuple = ()               # ChatLine (speech and chat), oldest first
    panel_version: int = 0               # bumps whenever chat or transcript change


# ── geometry ─────────────────────────────────────────────────────────────────

def grid_shape(n: int) -> tuple[int, int]:
    n = max(1, n)
    cols = int(math.ceil(math.sqrt(n)))
    return cols, int(math.ceil(n / cols))


def layout_rects(n: int, mode: str, w: float, h: float, focus: int = 0,
                 margin: float = 16, gap: float = 12) -> list[tuple[float, float, float, float]]:
    """Square tiles for `n` faces in a w x h area: (x, y, size, size) each, in
    input order. In spotlight / sidebar the face at index `focus` is the large
    one and the others share the strip."""
    if n <= 0:
        return []
    aw, ah = max(w - 2 * margin, 1.0), max(h - 2 * margin, 1.0)
    if mode == "grid" or n == 1:
        cols, rows = grid_shape(n)
        size = max(48.0, min((aw - (cols - 1) * gap) / cols, (ah - (rows - 1) * gap) / rows))
        gw, gh = cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap
        x0, y0 = margin + (aw - gw) / 2, margin + (ah - gh) / 2
        out = []
        for i in range(n):
            r, c = divmod(i, cols)
            if r == rows - 1:                        # centre a short last row
                in_row = n - r * cols
                x_row = margin + (aw - (in_row * size + (in_row - 1) * gap)) / 2
                out.append((x_row + c * (size + gap), y0 + r * (size + gap), size, size))
            else:
                out.append((x0 + c * (size + gap), y0 + r * (size + gap), size, size))
        return out
    others = n - 1
    focus = min(max(focus, 0), n - 1)
    if mode == "spotlight":
        strip = min(ah * 0.24, (aw - (others - 1) * gap) / others)
        big = max(48.0, min(aw, ah - strip - gap))
        y_big = margin + (ah - (big + gap + strip)) / 2
        main = (margin + (aw - big) / 2, y_big, big, big)
        row_w = others * strip + (others - 1) * gap
        xs = margin + (aw - row_w) / 2
        small = [(xs + i * (strip + gap), y_big + big + gap, strip, strip) for i in range(others)]
    else:                                            # sidebar
        side = min(aw * 0.22, (ah - (others - 1) * gap) / others)
        big = max(48.0, min(aw - side - gap, ah))
        x_big = margin + (aw - (big + gap + side)) / 2
        main = (x_big, margin + (ah - big) / 2, big, big)
        col_h = others * side + (others - 1) * gap
        ys = margin + (ah - col_h) / 2
        small = [(x_big + big + gap, ys + i * (side + gap), side, side) for i in range(others)]
    out, k = [], 0
    for i in range(n):
        if i == focus:
            out.append(main)
        else:
            out.append(small[k])
            k += 1
    return out


def signal_bars(lost_ratio: Optional[float], latency_ms: Optional[float], fps: Optional[float],
                expected_fps: float = 25.0, connected: bool = True) -> int:
    """Connection quality as 0-4 bars from packet loss, motion-to-photon latency
    and the rendered frame rate (None = not known yet, no penalty)."""
    if not connected:
        return 0
    bars = 4
    if lost_ratio is not None:
        bars -= 3 if lost_ratio > 0.10 else 2 if lost_ratio > 0.04 else 1 if lost_ratio > 0.01 else 0
    if latency_ms is not None:
        bars -= 2 if latency_ms > 600 else 1 if latency_ms > 300 else 0
    if fps is not None and expected_fps > 0:
        ratio = fps / expected_fps
        bars -= 2 if ratio < 0.3 else 1 if ratio < 0.6 else 0
    return max(0, min(4, bars))


# ── painting one tile ────────────────────────────────────────────────────────

def _caption_lines(text: str, font: QFont, width: float, max_lines: int) -> list:
    from PySide6.QtGui import QTextLayout, QTextOption
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    units = text.encode("utf-16-le")                # Qt counts in UTF-16 units
    lines = []
    layout.beginLayout()
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(width)
        start, end = line.textStart(), line.textStart() + line.textLength()
        lines.append(units[2 * start:2 * end].decode("utf-16-le", "ignore").strip())
    layout.endLayout()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
        lines[0] = "…" + lines[0]
    return lines


def _paint_caption(p: QPainter, text: str, r: QRectF, bottom: float):
    s = r.width()
    font = _font(15 if s >= 300 else 13, True)
    fm = QFontMetrics(font)
    lines = _caption_lines(text, font, s - 56, 3 if s >= 300 else 2)
    if not lines:
        return
    line_h = fm.height() + 2
    w = min(s - 24, max(fm.horizontalAdvance(x) for x in lines) + 24)
    box = QRectF(r.center().x() - w / 2, bottom - line_h * len(lines) - 10, w, line_h * len(lines) + 10)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 185))
    p.drawRoundedRect(box, 8, 8)
    for i, line in enumerate(lines):
        _text(p, QRectF(box.left() + 4, box.top() + 5 + i * line_h, box.width() - 8, line_h),
              line, font, th.MEDIA_TEXT, Qt.AlignCenter)


def _paint_warning(p: QPainter, text: str, r: QRectF):
    """Authenticity warning: a red banner across the top of the tile, on top of everything."""
    k = max(0.6, min(1.4, r.width() / 640.0))
    h = 54 * k
    band = QRectF(r.left() + 10 * k, r.top() + 10 * k, r.width() - 20 * k, h)
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(th.RED, 235))
    p.drawRoundedRect(band, 10 * k, 10 * k)
    f = QFont(p.font())
    f.setPixelSize(max(11, int(15 * k)))
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor("#ffffff"))
    p.drawText(band.adjusted(10 * k, 0, -10 * k, 0), Qt.AlignCenter | Qt.TextWordWrap, text)
    p.restore()


def _paint_signal(p: QPainter, bars: int, right: float, top: float, scale: float = 1.0):
    color = QColor(th.MEDIA_GREEN if bars >= 3 else th.MEDIA_AMBER if bars == 2 else th.MEDIA_RED)
    w, gap = 4 * scale, 2.5 * scale
    box = QRectF(right - 4 * w - 3 * gap - 12 * scale, top, 4 * w + 3 * gap + 12 * scale, 22 * scale)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 120))
    p.drawRoundedRect(box, 11 * scale, 11 * scale)
    for i in range(4):
        hgt = (5 + 3.5 * i) * scale
        x = box.left() + 6 * scale + i * (w + gap)
        y = box.bottom() - 5 * scale - hgt
        p.setBrush(color if i < bars else QColor(255, 255, 255, 60))
        p.drawRoundedRect(QRectF(x, y, w, hgt), 1.2 * scale, 1.2 * scale)


def _chip(p: QPainter, x: float, y: float, h: float, color, text: str = "", icon: str = "",
          font: Optional[QFont] = None, dot: bool = False) -> float:
    """A rounded chip at (x, y); returns its width."""
    font = font or _font(max(10, h * 0.5), True)
    fm = QFontMetrics(font)
    pad = h * 0.42
    iw = h * 0.62 if (icon or dot) else 0.0
    tw = fm.horizontalAdvance(text) if text else 0
    w = pad * 2 + iw + (h * 0.22 if icon and text or dot and text else 0) + tw
    rect = QRectF(x, y, w, h)
    p.setPen(Qt.NoPen)
    p.setBrush(_alpha(color, 225))
    p.drawRoundedRect(rect, h / 2, h / 2)
    cx = x + pad
    if dot:
        p.setBrush(QColor(th.MEDIA_TEXT))
        p.drawEllipse(QPointF(cx + iw / 2, y + h / 2), h * 0.17, h * 0.17)
    elif icon:
        icons.paint_icon(p, icon, QRectF(cx, y + (h - iw) / 2, iw, iw), th.MEDIA_TEXT, 2.2)
    if text:
        _text(p, QRectF(cx + iw + (h * 0.22 if iw else 0), y, tw + 2, h), text, font, th.MEDIA_TEXT,
              Qt.AlignLeft | Qt.AlignVCenter)
    return w


def _on_dark(color) -> QColor:
    """`color`, light enough to read on a dark scrim."""
    return QColor(color) if th.is_dark() else _mix(color, "#ffffff", 0.4)


def paint_tile(p: QPainter, t: Tile, r: QRectF, *, show_stats: bool = False,
               hits: Optional[list] = None, compact: bool = False) -> None:
    """One participant. `hits` collects (rect, action) for clickable parts.
    `compact`: the small floating self view (fewer decorations)."""
    s = r.width()
    k = max(0.8 if compact else 0.6, min(1.0, s / 300))   # decoration scale
    radius = max(10.0, s / 20)
    path = QPainterPath()
    path.addRoundedRect(r, radius, radius)
    stats = []
    stats_font = _font(12)
    if show_stats and t.subtitle and not compact:
        stats = _wrap_stats(t.subtitle, QFontMetrics(stats_font), s - 28, max_lines=4)

    p.save()
    p.setClipPath(path)
    if t.image is not None:
        _draw_cover(p, r, t.image)
        _bottom_shade(p, r, 70 * k + 17 * len(stats), 170)
    else:
        p.fillRect(r, QColor(th.SURFACE))
        accent = QColor(t.accent or th.GREEN)
        center = QPointF(r.center().x(), r.top() + s * 0.42)
        rad = s * 0.16
        p.setPen(Qt.NoPen)
        p.setBrush(_mix(th.SURFACE, accent, 0.22))
        p.drawEllipse(center, rad, rad)
        _text(p, QRectF(center.x() - rad, center.y() - rad, 2 * rad, 2 * rad),
              _initials(t.title), _font(max(14, rad * 0.8), True), accent, Qt.AlignCenter)
        status = t.status or "waiting…"
        if status.endswith(("…", "...")):
            _spinner(p, center, rad + 8, accent)
        if not compact:
            f = _font(14)
            status = QFontMetrics(f).elidedText(status, Qt.ElideRight, int(s - 32))
            _text(p, QRectF(r.left() + 16, center.y() + rad + 14, s - 32, 26), status, f, th.MUTED,
                  Qt.AlignCenter)

    if t.overlay or t.overlay_big:                  # e.g. the neutral-face countdown
        p.fillRect(r, QColor(0, 0, 0, 150))
        y = r.center().y() - (30 * k if t.overlay_big else 0)
        if t.overlay_big:
            _text(p, QRectF(r.left(), y - 50 * k, s, 90 * k), t.overlay_big, _font(64 * k, True),
                  th.MEDIA_TEXT, Qt.AlignCenter)
        if t.overlay:
            f = _font(15 * k + 2, True)
            _text(p, QRectF(r.left() + 16, y + 40 * k, s - 32, 60 * k), t.overlay, f, th.MEDIA_TEXT,
                  Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap)
    p.restore()

    # border: a green glow while speaking
    if t.speaking > 0.06:
        a = min(1.0, 0.35 + t.speaking)
        for wid, alpha in ((9, 40), (5, 90), (2.5, 255)):
            p.setPen(QPen(_alpha(th.GREEN, int(alpha * a)), wid))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
    else:
        p.setPen(QPen(QColor(th.BORDER), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    # top-left chips: REC, hand, badge
    chip_h = 24 * k
    x = r.left() + 10 * k
    y = r.top() + 10 * k
    if t.recording and not compact:
        x += _chip(p, x, y, chip_h, th.RED, "REC", dot=True) + 6 * k
    if t.hand:
        x += _chip(p, x, y, chip_h, "#b7791f", "" if compact else "Hand raised", icon="hand") + 6 * k
    inset_w = 0.0
    if t.inset is not None and not compact:
        inset_w = max(48.0, s * 0.28)
        ih = inset_w * 3 / 4 if t.inset.shape[1] > t.inset.shape[0] * 1.1 else inset_w
        ir = QRectF(r.right() - 10 - inset_w, r.top() + 10, inset_w, ih)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 200))
        p.drawRoundedRect(ir.adjusted(-2, -2, 2, 2), radius / 2 + 2, radius / 2 + 2)
        _draw_cover(p, ir, t.inset, radius / 2)
        if t.inset_label:
            _text(p, QRectF(ir.left(), ir.bottom() - 22, ir.width(), 18), t.inset_label,
                  _font(11, True), th.MEDIA_TEXT, Qt.AlignCenter, shadow=True)
    if t.badge and not compact:
        f = _font(12 * k + 1, True)
        label = QFontMetrics(f).elidedText(t.badge, Qt.ElideRight, int(max(40, r.right() - x - inset_w - 60)))
        _chip(p, x, y, chip_h, _mix("#000000", t.badge_color or th.ACCENT, 0.7).name(), label, font=f)
    if t.signal >= 0 and t.inset is None:
        _paint_signal(p, t.signal, r.right() - 10 * k, r.top() + 10 * k, k)

    # name pill, bottom-left: [mic state] name
    name_font = _font(14 * k + 1, True)
    fm = QFontMetrics(name_font)
    pill_h = 28 * k
    name_y = r.bottom() - 12 * k - 17 * len(stats) - pill_h
    icon_names = (["mic_off"] if t.muted else []) + (["video_off"] if t.cam_off else [])
    iw = pill_h * 0.62
    max_name = s * (0.55 if t.view else 0.8) - len(icon_names) * (iw + 4)
    name = fm.elidedText(t.title, Qt.ElideRight, int(max(30, max_name)))
    pw = 12 * k + len(icon_names) * (iw + 5 * k) + fm.horizontalAdvance(name) + 14 * k
    if not icon_names:
        pw += iw * 0.6
    pill = QRectF(r.left() + 10 * k, name_y, pw, pill_h)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 150))
    p.drawRoundedRect(pill, pill_h / 2, pill_h / 2)
    cx = pill.left() + 10 * k
    if icon_names:
        for nm in icon_names:
            ir = QRectF(cx, pill.top() + (pill_h - iw) / 2, iw, iw)
            p.setBrush(_alpha(th.RED, 230))
            p.drawEllipse(ir.adjusted(-2.5, -2.5, 2.5, 2.5))
            icons.paint_icon(p, nm, ir.adjusted(1.5, 1.5, -1.5, -1.5), th.MEDIA_TEXT, 2.6)
            cx += iw + 5 * k
    else:
        p.setBrush(QColor(th.MEDIA_GREEN) if t.speaking > 0.06 else _on_dark(t.accent or th.GREEN))
        p.drawEllipse(QPointF(cx + iw * 0.25, pill.center().y()), 4 * k, 4 * k)
        cx += iw * 0.6
    _text(p, QRectF(cx + 2, pill.top(), pill.right() - cx, pill_h), name, name_font, th.MEDIA_TEXT,
          Qt.AlignLeft | Qt.AlignVCenter)

    # the self-view switch (your own tile): [camera | avatar]
    if t.view in ("camera", "avatar"):
        seg = 28 if compact else 34 * k
        sw_ = QRectF(r.right() - 10 * k - 2 * seg - 4, r.bottom() - 10 * k - seg - 4, 2 * seg + 4, seg + 4)
        if not compact:
            sw_.moveTop(name_y + (pill_h - sw_.height()) / 2)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 160))
        p.drawRoundedRect(sw_, sw_.height() / 2, sw_.height() / 2)
        for i, (mode, nm, tip) in enumerate((("camera", "video", "Camera"), ("avatar", "avatar", "Avatar"))):
            cell = QRectF(sw_.left() + 2 + i * seg, sw_.top() + 2, seg, seg)
            if t.view == mode:
                p.setBrush(QColor(th.ACCENT))
                p.drawRoundedRect(cell, seg / 2, seg / 2)
            icons.paint_icon(p, nm, cell.adjusted(seg * 0.24, seg * 0.24, -seg * 0.24, -seg * 0.24),
                             th.MEDIA_TEXT if t.view == mode else th.MEDIA_MUTED, 2.2)
            if hits is not None:
                hits.append((cell, f"selfview:{mode}"))

    if t.caption and not compact:
        _paint_caption(p, t.caption, r, pill.top() - 8)
    if t.warning:
        _paint_warning(p, t.warning, r)
    for i, line in enumerate(stats):
        _text(p, QRectF(r.left() + 14, name_y + pill_h + 4 + 17 * i, s - 28, 17), line, stats_font,
              th.MEDIA_AMBER, Qt.AlignLeft | Qt.AlignVCenter, shadow=True)

    # reactions float up from the bottom
    now = time.monotonic()
    for emoji, t0 in t.reactions:
        age = now - t0
        if not 0 <= age < REACTION_S:
            continue
        u = age / REACTION_S
        size = (s * 0.13 if not compact else s * 0.2) * (0.8 + 0.4 * min(1.0, u * 4))
        wobble = math.sin(age * 5 + (hash(emoji) % 7)) * s * 0.03
        cx = r.left() + s * (0.5 + 0.18 * (((int(t0 * 1000) % 5) - 2) / 2)) + wobble
        cy = r.bottom() - s * 0.12 - u * s * 0.62
        alpha = 255 if u < 0.7 else int(255 * (1 - (u - 0.7) / 0.3))
        f = QFont(EMOJI_FONT)
        f.setPixelSize(int(size))
        p.save()
        p.setOpacity(alpha / 255)
        p.setFont(f)
        p.drawText(QRectF(cx - size, cy - size, 2 * size, 2 * size), Qt.AlignCenter, emoji)
        p.restore()


# ── the tile area ────────────────────────────────────────────────────────────

def _sparkline(p: QPainter, rect: QRectF, values, color):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    n = len(values)
    path = QPainterPath()
    started = False
    for i, v in enumerate(values):
        if v is None:
            continue
        x = rect.left() + rect.width() * i / max(1, n - 1)
        y = rect.bottom() - (v - lo) / (hi - lo) * rect.height()
        if not started:
            path.moveTo(x, y)
            started = True
        else:
            path.lineTo(x, y)
    p.setPen(QPen(QColor(color), 1.6))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)


def _fmt(v: float, unit: str) -> str:
    if v is None:
        return "–"
    return f"{v:.2f} {unit}" if abs(v) < 10 else f"{v:.0f} {unit}"


class TileGrid(QWidget):
    """Lays the tiles out, floats your own tile, draws the stats panel and
    the toast, and turns clicks into actions."""

    action = Signal(str)

    MARGIN, GAP = 16, 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state: Optional[CallState] = None
        self._toast = ("", 0.0, 0.0)
        self._hits: list = []                       # (rect, action) from the last paint
        self._tile_rects: list = []                 # (rect, key)
        self._pip_rect: Optional[QRectF] = None
        self._pip_corner = 3                        # 0 tl, 1 tr, 2 bl, 3 br
        self._drag: Optional[tuple] = None          # (grab offset, current top-left)
        self._press: Optional[QPointF] = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)

    def set_state(self, state: CallState):
        self.state = state
        self.update()

    def toast(self, message: str, seconds: float = 2.5):
        now = time.monotonic()
        self._toast = (message, now, now + seconds)
        self.update()

    # geometry

    def _pip_size(self) -> float:
        return float(np.clip(min(self.width(), self.height()) * 0.26, 110, 280))

    def _pip_at(self, corner: int) -> QRectF:
        s, m = self._pip_size(), 18
        x = m if corner in (0, 2) else self.width() - m - s
        y = m if corner in (0, 1) else self.height() - m - s
        return QRectF(x, y, s, s)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        self._hits, self._tile_rects = [], []
        st = self.state
        if st is not None and st.green_room:
            self._paint_green_room(p, st)
        elif st is not None:
            mine = [t for t in st.tiles if t.is_self]
            others = [t for t in st.tiles if not t.is_self]
            me = mine[0] if mine else None
            main = others if others else ([me] if me else [])
            focus_key = st.pinned if any(t.key == st.pinned for t in others) else st.speaker
            focus = next((i for i, t in enumerate(main) if t.key == focus_key), 0)
            mode = st.layout if st.layout in LAYOUTS else "grid"
            rects = layout_rects(len(main), mode, self.width(), self.height(), focus, self.MARGIN, self.GAP)
            if me is not None and others:
                pr = self._pip_at(self._pip_corner)
                if any(QRectF(*r_).intersects(pr) for r_ in rects):
                    # the faces would sit under your floating tile: lay them out beside it
                    cut = pr.width() + self.GAP
                    rects = layout_rects(len(main), mode, self.width() - cut, self.height(), focus,
                                         self.MARGIN, self.GAP)
                    if self._pip_corner in (0, 2):
                        rects = [(x + cut, y, w, h) for x, y, w, h in rects]
            for t, (x, y, w, h) in zip(main, rects):
                rect = QRectF(x, y, w, h)
                paint_tile(p, t, rect, hits=self._hits)
                self._tile_rects.append((rect, t.key))
                if st.pinned is not None and t.key == st.pinned and len(main) > 1:
                    _chip(p, rect.right() - 92, rect.bottom() - 36, 24, th.ACCENT, "Pinned")
            self._pip_rect = None
            if me is not None and others:
                pr = self._pip_at(self._pip_corner)
                if self._drag is not None:
                    pr.moveTopLeft(self._drag[1])
                self._pip_rect = pr
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, th.SHADOW))
                p.drawRoundedRect(pr.adjusted(-3, 2, 3, 6), 16, 16)
                paint_tile(p, me, pr, hits=self._hits, compact=True)
            if st.show_stats and st.stats:
                self._paint_stats(p, st.stats)
        self._paint_toast(p)
        p.end()

    def _paint_green_room(self, p: QPainter, st: CallState):
        """Before joining: your own tile, big and centred, with who is waiting."""
        me = next((t for t in st.tiles if t.is_self), None)
        text_h = 76
        s = max(120.0, min(self.width() - 2 * self.MARGIN, self.height() - 2 * self.MARGIN - text_h, 620.0))
        rect = QRectF((self.width() - s) / 2, self.MARGIN, s, s)
        if me is not None:
            paint_tile(p, me, rect, hits=self._hits)
        y = rect.bottom() + 12
        _text(p, QRectF(0, y, self.width(), 30), "Ready to join?", _font(20, True), th.TEXT, Qt.AlignHCenter | Qt.AlignVCenter)
        if st.waiting:
            _text(p, QRectF(0, y + 32, self.width(), 22), st.waiting, _font(13), th.MUTED,
                  Qt.AlignHCenter | Qt.AlignVCenter)
        self._pip_rect = None

    def _paint_stats(self, p: QPainter, sections: list):
        w = min(380.0, self.width() * 0.45)
        line_h, spark_h = 17, 34
        h = 16
        for sec in sections:
            h += 26 + line_h * len(sec.lines) + spark_h * len(sec.series) + 8
        h = min(h, self.height() - 32)
        box = QRectF(self.width() - w - 16, 16, w, h)
        p.setPen(QPen(QColor(th.BORDER), 1))
        p.setBrush(QColor(*th.STATS_BG))
        p.drawRoundedRect(box, 14, 14)
        y = box.top() + 12
        f_title, f_line, f_small = _font(13, True), _font(12), _font(11)
        for sec in sections:
            if y > box.bottom() - 30:
                break
            _text(p, QRectF(box.left() + 14, y, w - 28, 22), sec.title, f_title, th.TEXT, Qt.AlignLeft | Qt.AlignVCenter)
            y += 24
            for line in sec.lines:
                _text(p, QRectF(box.left() + 14, y, w - 28, line_h), line, f_line, th.MUTED,
                      Qt.AlignLeft | Qt.AlignVCenter)
                y += line_h
            for ser in sec.series:
                vals = list(ser.values)
                cur = next((v for v in reversed(vals) if v is not None), None)
                _text(p, QRectF(box.left() + 14, y + 2, 120, 16), ser.label, f_small, th.MUTED,
                      Qt.AlignLeft | Qt.AlignVCenter)
                _text(p, QRectF(box.left() + 14, y + 16, 120, 16), _fmt(cur, ser.unit), f_line, th.TEXT,
                      Qt.AlignLeft | Qt.AlignVCenter)
                _sparkline(p, QRectF(box.left() + 140, y + 4, w - 160, spark_h - 10), vals, ser.color or th.ACCENT)
                y += spark_h
            y += 8

    def _paint_toast(self, p: QPainter):
        msg, t0, t1 = self._toast
        now = time.monotonic()
        if msg and now < t1:
            a = max(0.0, min(1.0, (t1 - now) / 0.4, (now - t0) / 0.15))
            f = _font(14, True)
            w = QFontMetrics(f).horizontalAdvance(msg) + 40
            tr = QRectF((self.width() - w) / 2, 24, w, 38)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 12, 12, int(220 * a)))
            p.drawRoundedRect(tr, 19, 19)
            _text(p, tr, msg, f, _alpha(th.MEDIA_TEXT, int(255 * a)), Qt.AlignCenter)

    # mouse

    def mousePressEvent(self, event):
        pos = event.position()
        for rect, action in reversed(self._hits):
            if rect.contains(pos):
                self.action.emit(action)
                return
        if self._pip_rect is not None and self._pip_rect.contains(pos):
            self._drag = (pos - self._pip_rect.topLeft(), self._pip_rect.topLeft())
            self._press = pos
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._drag is not None:
            off = self._drag[0]
            s = self._pip_size()
            x = float(np.clip(pos.x() - off.x(), 0, self.width() - s))
            y = float(np.clip(pos.y() - off.y(), 0, self.height() - s))
            self._drag = (off, QPointF(x, y))
            self.update()
        elif self._pip_rect is not None and self._pip_rect.contains(pos) \
                and not any(r.contains(pos) for r, _ in self._hits):
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            tl = self._drag[1]
            s = self._pip_size()
            cx, cy = tl.x() + s / 2, tl.y() + s / 2
            self._pip_corner = (0 if cy < self.height() / 2 else 2) + (0 if cx < self.width() / 2 else 1)
            self._drag = None
            self.setCursor(Qt.OpenHandCursor)
            self.update()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        pos = event.position()
        if self._pip_rect is not None and self._pip_rect.contains(pos):
            return
        for rect, key in self._tile_rects:
            if rect.contains(pos) and key:
                self.action.emit(f"pin:{key}")
                return
        super().mouseDoubleClickEvent(event)


# ── the side panel: chat and transcript ─────────────────────────────────────

def _esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("\n", "<br>"))


def panel_html(lines, tab: str) -> str:
    """The panel's message list as HTML (QTextBrowser's subset)."""
    if not lines:
        empty = ("No messages yet. Say hello: everyone in the call sees it, translated into the "
                 "language they hear." if tab == "chat" else
                 "What people say appears here as they speak (needs the relay's captions), "
                 "with the chat. Export saves it as a Markdown file.")
        return f"<p style='color:{th.MUTED}; margin-top:12px'>{_esc(empty)}</p>"
    out = []
    for ln in lines:
        who = "You" if ln.mine else ln.name
        colour = th.ACCENT if ln.mine else th.TEXT
        mark = "💬 " if tab == "transcript" and ln.kind == "chat" else ""     # typed, not said
        head = (f"<span style='color:{colour}; font-weight:600'>{mark}{_esc(who)}</span>"
                f"&nbsp;&nbsp;<span style='color:{th.MUTED}; font-size:11px'>{_esc(ln.when)}</span>")
        # Flat paragraphs: QTextBrowser ignores the margins of nested divs.
        out.append(f"<p style='margin: {14 if out else 4}px 0 0 0'>{head}</p>"
                   f"<p style='margin: 3px 0 0 0; color:{th.TEXT}'>{_esc(ln.text)}</p>")
        if ln.original:
            out.append(f"<p style='margin: 2px 0 0 0; color:{th.MUTED}; font-size:11px'>{_esc(ln.original)}</p>")
    return "".join(out)


class ChatPanel(QFrame):
    """Chat (with a box to type in) and the call's transcript, beside the tiles."""

    action = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setFixedWidth(340)
        self._version, self._tab = -1, ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.tabs = {}
        for key, label in (("chat", "Chat"), ("transcript", "Transcript")):
            b = QToolButton()
            b.setText(label)
            b.setProperty("kind", "tab")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(f"panel:{k}"))
            self.tabs[key] = b
            head.addWidget(b)
        head.addStretch(1)
        self.export_btn = QToolButton()
        self.export_btn.setText("Export…")
        self.export_btn.setProperty("kind", "tab")
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setFocusPolicy(Qt.NoFocus)
        self.export_btn.clicked.connect(lambda: self.action.emit("transcript:export"))
        head.addWidget(self.export_btn)
        close = self._close = QToolButton()
        close.setObjectName("headerIcon")
        close.setIcon(icons.icon("close", 16, th.MUTED))
        close.setToolTip("Close the panel")
        close.setCursor(Qt.PointingHandCursor)
        close.setFocusPolicy(Qt.NoFocus)
        close.clicked.connect(lambda: self.action.emit("panel:"))
        head.addWidget(close)
        lay.addLayout(head)

        self.view = QTextBrowser()
        self.view.setObjectName("chatView")
        self.view.setOpenLinks(False)
        self.view.setFocusPolicy(Qt.NoFocus)
        lay.addWidget(self.view, 1)

        self.input_row = QWidget()
        row = QHBoxLayout(self.input_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Message everyone…")
        self.input.setMaxLength(2000)
        self.input.returnPressed.connect(self._send)
        send = self._send_btn = QToolButton()
        send.setObjectName("sendButton")
        send.setIcon(icons.icon("send", 18, th.ON_ACCENT))
        send.setToolTip("Send (Enter)")
        send.setCursor(Qt.PointingHandCursor)
        send.setFocusPolicy(Qt.NoFocus)
        send.clicked.connect(self._send)
        row.addWidget(self.input, 1)
        row.addWidget(send)
        lay.addWidget(self.input_row)

    def retheme(self):
        self._close.setIcon(icons.icon("close", 16, th.MUTED))
        self._send_btn.setIcon(icons.icon("send", 18, th.ON_ACCENT))
        self._version = -1                          # the messages again, in the new colours

    def _send(self):
        text = self.input.text().strip()
        if text:
            self.input.clear()
            self.action.emit("chat:" + text)

    def set_state(self, st: CallState):
        tab = st.panel or "chat"
        if tab != self._tab:
            for k, b in self.tabs.items():
                b.setChecked(k == tab)
            self.input_row.setVisible(tab == "chat")
            self.export_btn.setVisible(tab == "transcript")
            if tab == "chat":
                self.input.setFocus()
        if st.panel_version == self._version and tab == self._tab:
            return
        self._version, self._tab = st.panel_version, tab
        bar = self.view.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.view.setHtml(panel_html(st.chat if tab == "chat" else st.transcript, tab))
        if at_end:
            bar.setValue(bar.maximum())


# ── the call window ──────────────────────────────────────────────────────────

class _DockButton(QToolButton):
    def __init__(self, ctl: Control, on_action: Callable[[str], None]):
        super().__init__()
        self.setProperty("dock", "1")
        self.setProperty("kind", ctl.kind)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)             # keys belong to the window
        self.setIcon(icons.icon(ctl.icon or "more", 22, th.dock_icon(ctl.kind)))
        self.setIconSize(QSize(22, 22))
        if ctl.kind == "primary":
            self.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            self.setText(" " + ctl.label)
            self.setFixedSize(QSize(max(150, 30 + 9 * len(ctl.label) + 40), 48))
        else:
            self.setFixedSize(QSize(68 if ctl.kind == "danger" else 48, 48))
        self.setToolTip(f"{ctl.label}  ({ctl.key})" if ctl.key else ctl.label)
        if ctl.badge:
            b = QLabel(ctl.badge, self)
            b.setObjectName("dockBadge")
            b.setAlignment(Qt.AlignCenter)
            b.setFixedSize(max(18, 8 * len(ctl.badge) + 8), 18)
            b.move(self.width() - b.width() + 2, -1)
        if ctl.menu:
            menu = QMenu(self)
            for sub in ctl.menu:
                text = f"{sub.text}   {sub.label}" if sub.text else sub.label
                ic = icons.icon(sub.icon, 18, th.TEXT) if sub.icon and not sub.text else QIcon()
                act = QAction(ic, text, menu)
                if sub.key:
                    act.setShortcutVisibleInContextMenu(True)
                    act.setText(f"{text}\t{sub.key}")
                if sub.kind == "on":
                    act.setCheckable(True)
                    act.setChecked(True)
                act.triggered.connect(lambda _=False, a=sub.action: on_action(a))
                menu.addAction(act)
            self.setMenu(menu)
            self.setPopupMode(QToolButton.InstantPopup)
        else:
            self.clicked.connect(lambda _=False, a=ctl.action: on_action(a))


class CallWindow(QWidget):
    """The call window: header, tiles, dock.

    `refresh()` runs on the GUI thread about 30 times a second and returns a
    CallState (or None to keep the current one). Buttons, keys, menu entries
    and tile clicks arrive at `on_action(name)`; closing the window sends
    "leave". F (or the menu) toggles full screen here, without the client."""

    closed = Signal()

    def __init__(self, title: str, room: str, tile_size: int,
                 refresh: Callable[[], Optional[CallState]],
                 on_action: Callable[[str], None], fps: int = 30, invite: str = ""):
        super().__init__()
        ensure_app()
        self.setObjectName("root")
        self.setWindowTitle(f"{title} — {room}")
        self._refresh, self._client_action = refresh, on_action
        self._controls: tuple = ()
        self._count = -1
        self._tile_size = tile_size
        self._closed = False
        self._invite = invite or room

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget()
        top = QHBoxLayout(header)
        top.setContentsMargins(22, 12, 22, 2)
        top.setSpacing(10)
        top.addWidget(_label(title, "title"))
        chip = QLabel(f"# {room}")
        chip.setObjectName("roomChip")
        top.addWidget(chip)
        copy = self._copy_btn = QToolButton()
        copy.setObjectName("headerIcon")
        copy.setIcon(icons.icon("copy", 16, th.MUTED))
        copy.setToolTip("Copy the invite")
        copy.setCursor(Qt.PointingHandCursor)
        copy.setFocusPolicy(Qt.NoFocus)
        copy.clicked.connect(self._copy_invite)
        top.addWidget(copy)
        self._rec_label = QLabel(" ● REC ")
        self._rec_label.setObjectName("recChip")
        self._rec_label.setToolTip("This call is being recorded")
        self._rec_label.hide()
        top.addWidget(self._rec_label)
        top.addStretch(1)
        self._badge = QLabel("")
        self._badge.setObjectName("bwChip")
        self._badge.hide()
        top.addWidget(self._badge)
        self._timer_label = _label("", "muted")
        self._timer_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        top.addWidget(self._timer_label)
        self._count_label = _label("", "muted")
        self._count_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        top.addWidget(self._count_label)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.grid = TileGrid()
        self.grid.action.connect(self._action)
        body.addWidget(self.grid, 1)
        self.panel = ChatPanel()
        self.panel.action.connect(self._action)
        self.panel.hide()
        body.addWidget(self.panel)
        root.addLayout(body, 1)

        footer = QWidget()
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(16, 2, 16, 14)
        fl.addStretch(1)
        self._dock = QFrame()
        self._dock.setObjectName("dock")
        self._dock_lay = QHBoxLayout(self._dock)
        self._dock_lay.setContentsMargins(10, 8, 10, 8)
        self._dock_lay.setSpacing(8)
        fl.addWidget(self._dock)
        fl.addStretch(1)
        root.addWidget(footer)

        self.resize(*self._size_for(1))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(int(1000 / fps))

    def _size_for(self, n: int) -> tuple[int, int]:
        cols, rows = grid_shape(n)
        g, m = TileGrid.GAP, TileGrid.MARGIN
        w = max(860, cols * self._tile_size + (cols - 1) * g + 2 * m)
        h = rows * self._tile_size + (rows - 1) * g + 2 * m + 52 + 80
        screen = self.screen().availableGeometry() if self.screen() else None
        if screen is not None:
            w, h = min(w, int(screen.width() * 0.95)), min(h, int(screen.height() * 0.9))
        return w, h

    def _tick(self):
        state = self._refresh()
        if state is None or self._closed:
            return
        self.grid.set_state(state)
        if state.panel and not state.green_room:
            if not self.panel.isVisible():
                self.panel.show()
                self.panel._tab = ""                # just opened: focus the message box again
            self.panel.set_state(state)
        elif self.panel.isVisible():
            self.panel.hide()
            self.setFocus()                         # the dock's keys work again
        self._timer_label.setText(state.timer)
        self._rec_label.setVisible(state.recording)
        self._badge.setVisible(bool(state.badge))
        self._badge.setText(state.badge)
        self._badge.setToolTip(state.badge_tip)
        n = len(state.tiles)
        if state.green_room:
            if self._count != -2:
                self._count_label.setText("Not in the call yet")
                self._count = -2
        elif n != self._count:
            self._count_label.setText(f"<span style='color:{th.GREEN}'>●</span> {n} in call")
            shown = max(1, n - 1)
            if n > 1 and not (self.isMaximized() or self.isFullScreen()):
                w, h = self._size_for(shown)
                self.resize(max(w, self.width()), max(h, self.height()))
            self._count = n
        controls = tuple(state.controls)
        if controls != self._controls:
            self._set_controls(controls)

    def _set_controls(self, controls: tuple):
        self._controls = controls
        while self._dock_lay.count():
            item = self._dock_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()                # gone now, not at the next event loop turn
                item.widget().deleteLater()
        group = None
        for ctl in controls:
            if group is not None and ctl.group != group:
                sep = QFrame()
                sep.setObjectName("dockSep")
                sep.setFixedSize(1, 28)
                self._dock_lay.addSpacing(4)
                self._dock_lay.addWidget(sep)
                self._dock_lay.addSpacing(4)
                sep.show()
            group = ctl.group
            btn = _DockButton(ctl, self._action)
            self._dock_lay.addWidget(btn)
            btn.show()                              # now: a layout shows new children a turn later,
        self._dock_lay.activate()                   # which left the dock blank for a frame

    def retheme(self):
        """The theme changed (ui.apply_theme): redo what was drawn once."""
        self._copy_btn.setIcon(icons.icon("copy", 16, th.MUTED))
        self.panel.retheme()
        self._count = -1                            # the coloured dot of "n in call"
        if self._controls:
            self._set_controls(self._controls)      # dock icons
        self.grid.update()

    def _action(self, action: str):
        if action == "fullscreen":
            self.toggle_fullscreen()
        else:
            self._client_action(action)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _copy_invite(self):
        QGuiApplication.clipboard().setText(self._invite)
        self.toast("Invite copied")

    def toast(self, message: str, seconds: float = 2.5):
        self.grid.toast(message, seconds)

    def snapshot(self, path: str) -> bool:
        return self.grab().save(path)

    def ask_save_path(self, title: str, default: str, filters: str = "Markdown (*.md);;Text (*.txt)") -> str:
        """A file name to save to ("" if cancelled)."""
        path, _ = QFileDialog.getSaveFileName(self, title, default, filters)
        return path

    def choose_images(self, start_dir: str) -> list:
        """Ask for a new reference set; [] if the user cancels. The call keeps
        running behind the dialog."""
        return _ask_image_paths(self, start_dir)

    def _all_controls(self):
        for ctl in self._controls:
            yield ctl
            yield from ctl.menu

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            if self.panel.input.hasFocus():
                self.setFocus()                     # out of the message box: the dock's keys again
            elif self.isFullScreen():
                self.showNormal()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            primary = next((c for c in self._controls if c.kind == "primary"), None)
            if primary is not None:
                self._action(primary.action)
                return
        key = event.text().upper()
        if key == "F":
            self.toggle_fullscreen()
            return
        for ctl in self._all_controls():
            if key and ctl.key and key == ctl.key.upper() and not ctl.menu:
                self._action(ctl.action)
                return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if not self._closed:
            self._closed = True
            self._timer.stop()
            self._client_action("leave")
            self.closed.emit()
        event.accept()
