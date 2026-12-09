# coding: utf-8
"""The avatar gallery: which faces you can appear as, and a dialog to pick one.

Sources, in order:
  * your personal avatars, weights/personal/NAME/avatar.pt (+ refiner.pt: the
    student fine-tuned on that face, train/refiner/personalize.py);
  * the 4060 kit's faces, <kit>/refs/NAME_tracked.pt (+ NAME_refiner.pt), when
    the repo sits in a kit as <kit>/repo;
  * example photos (assets/examples), and any image files you choose, which
    are tracked on this machine as before.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QToolButton,
                               QVBoxLayout, QWidget)

from .ui import IMAGE_EXTS, _ask_image_paths, _button, _label, _rounded_thumb, imread_any, to_qimage

THUMB = 116


@dataclass(frozen=True)
class AvatarChoice:
    name: str
    tracked: Optional[str] = None        # a pre-tracked avatar (.pt)
    refiner: Optional[str] = None        # its personal refiner, if any
    images: tuple = ()                   # or reference image files
    kind: str = "personal"               # personal | kit | example | files | create (the wizard)


def find_avatars(repo_root: str) -> list[AvatarChoice]:
    """Pre-tracked avatars on this machine (personal first, then the kit's)."""
    out = []
    personal = Path(repo_root) / "weights" / "personal"
    if personal.is_dir():
        for d in sorted(personal.iterdir(), key=lambda x: x.name.lower()):
            a = d / "avatar.pt"
            if a.is_file():
                r = d / "refiner.pt"
                out.append(AvatarChoice(d.name, str(a), str(r) if r.is_file() else None, kind="personal"))
    refs = Path(repo_root).parent / "refs"
    if refs.is_dir():
        for f in sorted(refs.glob("*_tracked.pt")):
            stem = f.name[:-len("_tracked.pt")]
            r = refs / f"{stem}_refiner.pt"
            out.append(AvatarChoice(stem, str(f), str(r) if r.is_file() else None, kind="kit"))
    return out


def find_examples(examples_dir: Optional[str]) -> list[AvatarChoice]:
    if not examples_dir or not os.path.isdir(examples_dir):
        return []
    files = sorted(f for f in os.listdir(examples_dir) if f.lower().endswith(IMAGE_EXTS))
    return [AvatarChoice(os.path.splitext(f)[0], images=(os.path.join(examples_dir, f),), kind="example")
            for f in files]


_THUMBS: dict = {}


def thumbnail_bgr(choice: AvatarChoice) -> Optional[np.ndarray]:
    """The face a choice shows (BGR), cached; None if it can't be read."""
    key = choice.tracked or (choice.images[0] if choice.images else None)
    if key is None:
        return None
    if key not in _THUMBS:
        img = None
        try:
            if choice.tracked:
                from .codec import load_tracked_avatar
                rgb = load_tracked_avatar(choice.tracked)["image"]
                img = np.ascontiguousarray(np.asarray(rgb)[..., 2::-1])
            else:
                img = imread_any(choice.images[0])
        except Exception:
            img = None
        _THUMBS[key] = img
    return _THUMBS[key]


class AvatarDialog(QDialog):
    """Pick the face you appear as. `choose()` returns an AvatarChoice or None."""

    def __init__(self, avatars: list, examples_dir: Optional[str] = None, current: str = "",
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose your avatar")
        self.setObjectName("root")
        self._choice: Optional[AvatarChoice] = None
        self._start_dir = examples_dir or os.getcwd()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)
        lay.addWidget(_label("Choose your avatar", "h2"))
        lay.addWidget(_label("Everyone in the call sees you as this face, moving with your expressions. "
                             "Personal avatars carry their own refiner, so they look sharpest.", "muted"))

        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(10)
        personal = [a for a in avatars if a.kind in ("personal", "kit")]
        if personal:
            bl.addWidget(_label("Your avatars", "field"))
            bl.addWidget(self._grid(personal, current))
        examples = find_examples(examples_dir)
        if examples:
            bl.addWidget(_label("Examples (tracked on this machine when chosen)", "field"))
            bl.addWidget(self._grid(examples, current))
        if not personal and not examples:
            bl.addWidget(_label("No avatars found. Make one with train/refiner/personalize.py, "
                                "or choose image files.", "muted"))
        bl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        lay.addWidget(scroll, 1)

        row = QHBoxLayout()
        create = _button("Create my avatar…")
        create.setToolTip("Make a personal avatar, with its own refiner, from one photo (5-15 min on this GPU)")
        create.clicked.connect(lambda: self._pick(AvatarChoice("", kind="create")))
        row.addWidget(create)
        files = _button("Choose image files…")
        files.clicked.connect(self._files)
        row.addWidget(files)
        row.addStretch(1)
        cancel = _button("Cancel", "ghost")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        lay.addLayout(row)
        self.resize(640, 560)

    def _grid(self, items: list, current: str) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(10)
        cols = 4
        for i, choice in enumerate(items):
            b = QToolButton()
            b.setProperty("kind", "thumb")
            b.setCheckable(True)
            b.setChecked(bool(current) and current in (choice.tracked or "", *choice.images))
            b.setCursor(Qt.PointingHandCursor)
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            img = thumbnail_bgr(choice)
            if img is not None:
                b.setIcon(QIcon(_rounded_thumb(QPixmap.fromImage(to_qimage(img)), THUMB)))
            b.setIconSize(QSize(THUMB, THUMB))
            label = choice.name + (" ✦" if choice.refiner else "")
            b.setText(label)
            tip = choice.tracked or (choice.images[0] if choice.images else "")
            if choice.refiner:
                tip += "\nwith its personal refiner"
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, c=choice: self._pick(c))
            g.addWidget(b, i // cols, i % cols)
        return w

    def _pick(self, choice: AvatarChoice):
        self._choice = choice
        self.accept()

    def _files(self):
        paths = _ask_image_paths(self, self._start_dir)
        if paths:
            self._pick(AvatarChoice(os.path.basename(paths[0]), images=tuple(paths), kind="files"))

    def choose(self) -> Optional[AvatarChoice]:
        return self._choice if self.exec() == QDialog.Accepted else None


def avatar_label(path: str) -> str:
    """weights/personal/me/avatar.pt -> "me"; refs/s42_tracked.pt -> "s42"."""
    p = Path(path)
    if p.name == "avatar.pt":
        return p.parent.name
    return p.name[:-len("_tracked.pt")] if p.name.endswith("_tracked.pt") else p.stem


__all__ = ["AvatarChoice", "AvatarDialog", "avatar_label", "find_avatars", "find_examples", "thumbnail_bgr"]
