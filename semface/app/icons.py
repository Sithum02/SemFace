# coding: utf-8
"""Line icons for the call window, drawn with QPainter (no image files).

Every icon is designed on a 24 x 24 grid with round 2-unit strokes, like the
common open icon sets, and scaled to the size asked for. `icon()` gives a
cached QIcon for buttons; `paint_icon()` draws straight into a painter (tile
badges)."""

from __future__ import annotations

import math
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

_DRAW: dict[str, Callable[[QPainter], None]] = {}


def _icon(name: str):
    def deco(fn):
        _DRAW[name] = fn
        return fn
    return deco


def _rrect(p: QPainter, x, y, w, h, r):
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def _line(p: QPainter, *pts):
    path = QPainterPath(QPointF(*pts[0]))
    for pt in pts[1:]:
        path.lineTo(QPointF(*pt))
    p.drawPath(path)


def _dot(p: QPainter, x, y, r):
    pen = p.pen()
    p.setPen(Qt.NoPen)
    p.setBrush(pen.color())
    p.drawEllipse(QPointF(x, y), r, r)
    p.setBrush(Qt.NoBrush)
    p.setPen(pen)


def _slash(p: QPainter):
    _line(p, (3, 3), (21, 21))


@_icon("sun")
def _sun(p):
    p.drawEllipse(QPointF(12, 12), 4, 4)
    for k in range(8):
        a = k * math.pi / 4
        _line(p, (12 + 7.2 * math.cos(a), 12 + 7.2 * math.sin(a)),
              (12 + 9.6 * math.cos(a), 12 + 9.6 * math.sin(a)))


@_icon("moon")
def _moon(p):
    disc, bite = QPainterPath(), QPainterPath()
    disc.addEllipse(QPointF(11.5, 12.5), 8.5, 8.5)
    bite.addEllipse(QPointF(17, 7.5), 7, 7)
    p.drawPath(disc.subtracted(bite))


@_icon("mic")
def _mic(p):
    _rrect(p, 9, 2, 6, 12, 3)
    path = QPainterPath(QPointF(5, 10))
    path.arcTo(QRectF(5, 3, 14, 14), 180, 180)
    p.drawPath(path)
    _line(p, (12, 17), (12, 21))
    _line(p, (8.5, 21), (15.5, 21))


@_icon("mic_off")
def _mic_off(p):
    _mic(p)
    _slash(p)


@_icon("video")
def _video(p):
    _rrect(p, 2, 6, 14, 12, 2.5)
    _line(p, (16, 10.5), (22, 7), (22, 17), (16, 13.5))


@_icon("video_off")
def _video_off(p):
    _video(p)
    _slash(p)


@_icon("selfview")
def _selfview(p):
    _rrect(p, 3, 3, 18, 18, 3)
    p.drawEllipse(QPointF(12, 10), 3, 3)
    path = QPainterPath(QPointF(6.5, 21))
    path.arcTo(QRectF(6.5, 14, 11, 11), 180, -180)
    p.drawPath(path)


@_icon("avatar")
def _avatar(p):
    p.drawEllipse(QPointF(11, 8), 4, 4)
    path = QPainterPath(QPointF(3, 21))
    path.arcTo(QRectF(3, 13.5, 16, 15), 180, -180)
    p.drawPath(path)
    _star(p, 19.5, 4.5, 3.2)


def _star(p: QPainter, cx, cy, r):
    path = QPainterPath(QPointF(cx, cy - r))
    for i in range(1, 9):
        a = math.pi / 2 - i * math.pi / 4
        rr = r if i % 2 == 0 else r * 0.32
        path.lineTo(QPointF(cx + rr * math.cos(a), cy - rr * math.sin(a)))
    path.closeSubpath()
    pen = p.pen()
    p.setBrush(pen.color())
    p.setPen(Qt.NoPen)
    p.drawPath(path)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)


@_icon("sparkle")
def _sparkle(p):
    _star(p, 10, 13, 8)
    _star(p, 19, 5, 3.5)


@_icon("shirt")
def _shirt(p):
    _line(p, (9, 3), (3, 6), (5, 11), (7.5, 10), (7.5, 21), (16.5, 21), (16.5, 10), (19, 11), (21, 6), (15, 3))
    path = QPainterPath(QPointF(9, 3))
    path.quadTo(QPointF(12, 8.5), QPointF(15, 3))
    p.drawPath(path)


@_icon("smile")
def _smile(p):
    p.drawEllipse(QPointF(12, 12), 9.5, 9.5)
    path = QPainterPath(QPointF(8, 14))
    path.quadTo(QPointF(12, 18.5), QPointF(16, 14))
    p.drawPath(path)
    _dot(p, 9, 9.5, 1.3)
    _dot(p, 15, 9.5, 1.3)


@_icon("hand")
def _hand(p):
    pen = p.pen()
    for x, top in ((7.5, 6), (10.5, 3.5), (13.5, 3.5), (16.5, 6)):
        _line(p, (x, 12), (x, top))
    path = QPainterPath(QPointF(6, 11))
    path.lineTo(6, 15)
    path.quadTo(QPointF(6, 21.5), QPointF(12.5, 21.5))
    path.quadTo(QPointF(18, 21.5), QPointF(18, 15))
    path.lineTo(18, 10.5)
    p.drawPath(path)
    _line(p, (18, 13), (20.5, 9.5))
    p.setPen(pen)


@_icon("captions")
def _captions(p):
    _rrect(p, 2, 5, 20, 14, 3)
    for x in (6, 13):
        path = QPainterPath()
        path.arcMoveTo(QRectF(x, 9.25, 5.5, 5.5), 45)
        path.arcTo(QRectF(x, 9.25, 5.5, 5.5), 45, 270)
        p.drawPath(path)


@_icon("chat")
def _chat(p):
    path = QPainterPath(QPointF(6, 4))
    path.lineTo(18, 4)
    path.quadTo(QPointF(21, 4), QPointF(21, 7))
    path.lineTo(21, 13)
    path.quadTo(QPointF(21, 16), QPointF(18, 16))
    path.lineTo(11, 16)
    path.lineTo(6, 20.5)
    path.lineTo(6.5, 16)
    path.quadTo(QPointF(3, 16), QPointF(3, 13))
    path.lineTo(3, 7)
    path.quadTo(QPointF(3, 4), QPointF(6, 4))
    p.drawPath(path)


@_icon("motion")
def _motion(p):
    """Natural motion: a head (dot) gliding along a smooth path, a fading trail behind."""
    path = QPainterPath(QPointF(3, 19))
    path.cubicTo(QPointF(9, 19), QPointF(11, 7), QPointF(17.5, 7))
    p.drawPath(path)
    _dot(p, 19.5, 7, 2.6)
    pen = p.pen()
    c = QColor(pen.color())
    for (x, y, r, a) in ((12.2, 11.8, 1.5, 0.55), (7.4, 17.2, 1.2, 0.3)):
        c.setAlphaF(a)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(x, y + 3.2), r, r)
    p.setBrush(Qt.NoBrush)
    p.setPen(pen)


@_icon("layout")
def _layout(p):
    for x, y in ((3, 3), (13, 3), (3, 13), (13, 13)):
        _rrect(p, x, y, 8, 8, 2)


@_icon("spotlight")
def _spotlight(p):
    _rrect(p, 3, 3, 18, 12, 2)
    for x in (3, 10, 17):
        _rrect(p, x, 17.5, 4, 3.5, 1)


@_icon("record")
def _record(p):
    p.drawEllipse(QPointF(12, 12), 9, 9)
    _dot(p, 12, 12, 4.5)


@_icon("gear")
def _gear(p):
    path = QPainterPath()
    n = 8
    for i in range(2 * n):
        a0 = (i - 0.5) * math.pi / n
        a1 = (i + 0.5) * math.pi / n
        r = 9.5 if i % 2 == 0 else 7.2
        p0 = QPointF(12 + r * math.cos(a0 + 0.12 * (1 if i % 2 else -1)),
                     12 + r * math.sin(a0 + 0.12 * (1 if i % 2 else -1)))
        p1 = QPointF(12 + r * math.cos(a1 - 0.12 * (1 if i % 2 else -1)),
                     12 + r * math.sin(a1 - 0.12 * (1 if i % 2 else -1)))
        if i == 0:
            path.moveTo(p0)
        else:
            path.lineTo(p0)
        path.lineTo(p1)
    path.closeSubpath()
    p.drawPath(path)
    p.drawEllipse(QPointF(12, 12), 3, 3)


@_icon("more")
def _more(p):
    for x in (5.5, 12, 18.5):
        _dot(p, x, 12, 1.8)


@_icon("leave")
def _leave(p):
    path = QPainterPath(QPointF(2.5, 15.5))
    path.lineTo(2.5, 13.5)
    path.quadTo(QPointF(12, 5.5), QPointF(21.5, 13.5))
    path.lineTo(21.5, 15.5)
    path.lineTo(17, 16.5)
    path.lineTo(16, 13)
    path.quadTo(QPointF(12, 11.5), QPointF(8, 13))
    path.lineTo(7, 16.5)
    path.closeSubpath()
    pen = p.pen()
    p.setBrush(pen.color())
    p.drawPath(path)
    p.setBrush(Qt.NoBrush)


@_icon("fullscreen")
def _fullscreen(p):
    for pts in (((3, 8.5), (3, 3), (8.5, 3)), ((15.5, 3), (21, 3), (21, 8.5)),
                ((21, 15.5), (21, 21), (15.5, 21)), ((8.5, 21), (3, 21), (3, 15.5))):
        _line(p, *pts)


@_icon("stats")
def _stats(p):
    for x, top in ((5, 13), (10, 7), (15, 10), (20, 4)):
        _line(p, (x, 20), (x, top))


@_icon("camera")
def _camera(p):
    path = QPainterPath(QPointF(4.5, 7))
    path.lineTo(8, 7)
    path.lineTo(9.5, 4)
    path.lineTo(14.5, 4)
    path.lineTo(16, 7)
    path.lineTo(19.5, 7)
    path.quadTo(QPointF(22, 7), QPointF(22, 9.5))
    path.lineTo(22, 17.5)
    path.quadTo(QPointF(22, 20), QPointF(19.5, 20))
    path.lineTo(4.5, 20)
    path.quadTo(QPointF(2, 20), QPointF(2, 17.5))
    path.lineTo(2, 9.5)
    path.quadTo(QPointF(2, 7), QPointF(4.5, 7))
    p.drawPath(path)
    p.drawEllipse(QPointF(12, 13.5), 3.5, 3.5)


@_icon("neutral")
def _neutral(p):
    path = QPainterPath()
    path.arcMoveTo(QRectF(3, 3, 18, 18), 70)
    path.arcTo(QRectF(3, 3, 18, 18), 70, 290)
    p.drawPath(path)
    _line(p, (12.5, 1.2), (15.6, 3.6), (12.8, 6.4))
    _dot(p, 9.5, 10.5, 1.2)
    _dot(p, 14.5, 10.5, 1.2)
    _line(p, (9, 15), (15, 15))


@_icon("copy")
def _copy(p):
    _rrect(p, 8, 8, 13, 13, 2.5)
    _line(p, (5, 16), (4.5, 16), (3, 14.5), (3, 4.5), (4.5, 3), (14.5, 3), (16, 4.5), (16, 5))


@_icon("eye")
def _eye(p):
    path = QPainterPath(QPointF(2, 12))
    path.quadTo(QPointF(12, 2), QPointF(22, 12))
    path.quadTo(QPointF(12, 22), QPointF(2, 12))
    p.drawPath(path)
    p.drawEllipse(QPointF(12, 12), 3, 3)


@_icon("image")
def _image(p):
    _rrect(p, 3, 4, 18, 16, 2.5)
    _dot(p, 8.5, 9.5, 1.6)
    _line(p, (3.5, 18), (9.5, 12.5), (13, 15.5), (16, 12.5), (20.5, 17))


@_icon("check")
def _check(p):
    _line(p, (4.5, 12.5), (9.5, 17.5), (19.5, 6.5))


@_icon("close")
def _close(p):
    _line(p, (6, 6), (18, 18))
    _line(p, (18, 6), (6, 18))


@_icon("send")
def _send(p):
    path = QPainterPath(QPointF(3, 11))
    path.lineTo(21, 3)
    path.lineTo(13, 21)
    path.lineTo(11, 13)
    path.closeSubpath()
    p.drawPath(path)


def paint_icon(p: QPainter, name: str, rect: QRectF, color, width: float = 2.0) -> None:
    """Draw icon `name` into `rect` (kept square, centred) with `color`."""
    draw = _DRAW.get(name)
    if draw is None:
        return
    s = min(rect.width(), rect.height())
    p.save()
    p.translate(rect.center().x() - s / 2, rect.center().y() - s / 2)
    p.scale(s / 24.0, s / 24.0)
    pen = QPen(QColor(color), width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    draw(p)
    p.restore()


_CACHE: dict = {}


def icon(name: str, size: int = 22, color: str = "#ebeef2") -> QIcon:
    """A QIcon of `name` at `size` px (drawn at 2x for high-DPI screens)."""
    key = (name, size, color)
    if key not in _CACHE:
        pm = QPixmap(size * 2, size * 2)
        pm.setDevicePixelRatio(2.0)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        paint_icon(p, name, QRectF(0, 0, size, size), color)
        p.end()
        _CACHE[key] = QIcon(pm)
    return _CACHE[key]


def names() -> list[str]:
    return sorted(_DRAW)
