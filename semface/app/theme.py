# coding: utf-8
"""Colours of the app: a light theme (the default) and a dark one.

Every window reads the current colours from this module when it draws
(`theme.TEXT`, `theme.ACCENT`, ...), so `ui.apply_theme()` can switch them
while a call runs. The MEDIA_* colours never change: they are for text and
marks drawn over video (names, captions, chips, countdowns), always light on
a dark scrim, whatever the theme.
"""

from __future__ import annotations

import os
import tempfile

DEFAULT = "light"
NAMES = {"light": "Light", "dark": "Dark"}

# drawn over video, in both themes
MEDIA_TEXT = "#f5f7fa"
MEDIA_MUTED = "#aeb5bf"
MEDIA_GREEN = "#6ed778"
MEDIA_AMBER = "#ffbe3c"
MEDIA_RED = "#eb5555"

_LIGHT = dict(
    BG="#f3f5f8",               # window background, the stage behind the tiles
    SURFACE="#ffffff",          # cards, panels, menus, empty tiles
    SURFACE_HI="#edf0f4",       # tabs, hovers, dock buttons, tracks
    BORDER="#d8dde4",
    TEXT="#1c2026",
    MUTED="#5c6570",
    ACCENT="#1a73e8",
    GREEN="#188038",
    AMBER="#b45d00",
    GREY="#7b828c",
    RED="#d93025",
    ON_ACCENT="#ffffff",        # text and icons on ACCENT / RED fills
    ON_GREEN="#ffffff",         # ...and on GREEN ("Join now")
    CARD_BORDER="#e2e6ec",
    FIELD="#ffffff", FIELD_BORDER="#cbd2db",
    BUTTON="#ffffff", BUTTON_BORDER="#cbd2db", BUTTON_HOVER="#f0f3f7", BUTTON_DISABLED="#f3f5f8",
    PRIMARY_HOVER="#1765cc", PRIMARY_DISABLED="#e1e7ef", PRIMARY_DISABLED_TEXT="#8b95a3",
    DANGER_HOVER="#b3261e",
    TOGGLE_ON="#e6f4ea", TOGGLE_ON_BORDER="#a8d5b5", TOGGLE_ON_HOVER="#d7eedf",
    SELECTED="#e8f0fe", POPUP="#ffffff",
    SEGMENT="#edf0f4", SEGMENT_HOVER="#e1e5eb",
    CHIP_BG="#e8f0fe", CHIP_FG="#174ea6",
    KEY_BG="#e6e9ee",
    DOCK_BG="rgba(255, 255, 255, 250)", DOCK_BORDER="#dde1e7",
    DOCK_BTN="#edf0f4", DOCK_HOVER="#e1e5eb", DOCK_PRESSED="#d4dae2",
    ICON="#3a414b",
    OFF_BG="#fce8e6", OFF_HOVER="#f9d7d3", OFF_ICON="#c5221f",
    ON_BG="#d3e3fd", ON_HOVER="#c2d6fa", ON_ICON="#0b57d0",
    DANGER_ICON="#ffffff",
    GREEN_HOVER="#137333",
    REC_BG="#fce8e6", REC_FG="#c5221f",
    BW_BG="#e6f4ea", BW_FG="#137333",
    SLIDER_GROOVE="#dde2e8", SLIDER_HANDLE="#1a73e8",
    CHECK_BORDER="#8a939e", SCROLL="#c4cad3", SCROLL_HOVER="#a9b1bc",
    STATS_BG=(255, 255, 255, 246),
    SHADOW=34,                  # alpha of the floating self view's shadow
)

_DARK = dict(
    BG="#101216",
    SURFACE="#1d2026",
    SURFACE_HI="#282c34",
    BORDER="#39404a",
    TEXT="#ebeef2",
    MUTED="#8c949e",
    ACCENT="#4691fa",
    GREEN="#6ed778",
    AMBER="#ffbe3c",
    GREY="#969696",
    RED="#eb5555",
    ON_ACCENT="#ebeef2",
    ON_GREEN="#08130c",
    CARD_BORDER="#1d2026",
    FIELD="#282c34", FIELD_BORDER="#39404a",
    BUTTON="#282c34", BUTTON_BORDER="#39404a", BUTTON_HOVER="#333842", BUTTON_DISABLED="#22262d",
    PRIMARY_HOVER="#5aa0ff", PRIMARY_DISABLED="#2a3f5e", PRIMARY_DISABLED_TEXT="#9aa7b8",
    DANGER_HOVER="#f06a6a",
    TOGGLE_ON="#2f5a3a", TOGGLE_ON_BORDER="#3f7a4c", TOGGLE_ON_HOVER="#386b45",
    SELECTED="#1f3550", POPUP="#282c34",
    SEGMENT="#101216", SEGMENT_HOVER="#282c34",
    CHIP_BG="#1d3456", CHIP_FG="#ebeef2",
    KEY_BG="rgba(0, 0, 0, 80)",
    DOCK_BG="rgba(29, 32, 38, 240)", DOCK_BORDER="#39404a",
    DOCK_BTN="#282c34", DOCK_HOVER="#3a414c", DOCK_PRESSED="#454d5a",
    ICON="#ebeef2",
    OFF_BG="#6b2629", OFF_HOVER="#82302f", OFF_ICON="#ebeef2",
    ON_BG="#1f467a", ON_HOVER="#285894", ON_ICON="#ebeef2",
    DANGER_ICON="#ebeef2",
    GREEN_HOVER="#5fdc8c",
    REC_BG="#5a1d20", REC_FG="#ff8a8a",
    BW_BG="#173a2a", BW_FG="#8ee0a0",
    SLIDER_GROOVE="#282c34", SLIDER_HANDLE="#ebeef2",
    CHECK_BORDER="#5b636e", SCROLL="#454c57", SCROLL_HOVER="#5b636e",
    STATS_BG=(16, 18, 22, 232),
    SHADOW=90,
)

PALETTES = {"light": _LIGHT, "dark": _DARK}
assert set(_LIGHT) == set(_DARK)

NAME = ""
# Filled in by use(); declared for readers and linters.
BG = SURFACE = SURFACE_HI = BORDER = TEXT = MUTED = ACCENT = GREEN = AMBER = GREY = RED = ""
ON_ACCENT = ON_GREEN = CARD_BORDER = FIELD = FIELD_BORDER = ""
BUTTON = BUTTON_BORDER = BUTTON_HOVER = BUTTON_DISABLED = ""
PRIMARY_HOVER = PRIMARY_DISABLED = PRIMARY_DISABLED_TEXT = DANGER_HOVER = ""
TOGGLE_ON = TOGGLE_ON_BORDER = TOGGLE_ON_HOVER = SELECTED = POPUP = SEGMENT = SEGMENT_HOVER = CHIP_BG = CHIP_FG = KEY_BG = ""
DOCK_BG = DOCK_BORDER = DOCK_BTN = DOCK_HOVER = DOCK_PRESSED = ICON = ""
OFF_BG = OFF_HOVER = OFF_ICON = ON_BG = ON_HOVER = ON_ICON = DANGER_ICON = GREEN_HOVER = ""
REC_BG = REC_FG = BW_BG = BW_FG = SLIDER_GROOVE = SLIDER_HANDLE = CHECK_BORDER = SCROLL = SCROLL_HOVER = ""
STATS_BG: tuple = ()
SHADOW = 0


def valid(name) -> str:
    """`name` if it is a theme, else the default."""
    return name if name in PALETTES else DEFAULT


def use(name: str) -> bool:
    """Make `name` the current theme; True if that changed anything."""
    global NAME
    name = valid(name)
    if name == NAME:
        return False
    globals().update(PALETTES[name])
    NAME = name
    return True


def is_dark() -> bool:
    return NAME == "dark"


def dock_icon(kind: str) -> str:
    """Icon colour of a dock button of this kind."""
    return {"primary": ON_GREEN, "danger": DANGER_ICON, "off": OFF_ICON, "on": ON_ICON}.get(kind, ICON)


_SVG = {
    "chevron": '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
               '<path d="M2.5 4.5 L6 8 L9.5 4.5" fill="none" stroke="{c}" stroke-width="1.7" '
               'stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
             '<path d="M3.2 7.3 L5.9 10 L10.9 4.3" fill="none" stroke="{c}" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round"/></svg>',
}


def _asset(name: str, color: str) -> str:
    """A small SVG for the style sheet (Qt draws images only from files)."""
    folder = os.path.join(tempfile.gettempdir(), "semface_theme")
    path = os.path.join(folder, f"{name}_{color.lstrip('#')}.svg")
    if not os.path.isfile(path):
        try:
            os.makedirs(folder, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(_SVG[name].replace("{c}", color))
        except OSError:
            return ""
    return path.replace(os.sep, "/")


def stylesheet() -> str:
    chevron, check = _asset("chevron", MUTED), _asset("check", ON_ACCENT)
    return f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QDialog, QWidget#root {{ background: {BG}; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {CARD_BORDER}; border-radius: 16px; }}
QLabel[role="h1"] {{ font-size: 26px; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 17px; font-weight: 600; }}
QLabel[role="title"] {{ font-size: 18px; font-weight: 600; }}
QLabel[role="muted"] {{ color: {MUTED}; font-size: 12px; }}
QLabel[role="field"] {{ color: {MUTED}; font-size: 12px; font-weight: 600; }}
QLabel[role="key"] {{ background: {KEY_BG}; border-radius: 5px;
                      padding: 1px 6px; font-size: 11px; font-weight: 700; }}
QLabel#roomChip {{ background: {CHIP_BG}; color: {CHIP_FG}; border-radius: 11px; padding: 3px 10px;
                   font-size: 13px; font-weight: 600; }}
QLineEdit {{ background: {FIELD}; border: 1px solid {FIELD_BORDER}; border-radius: 10px;
             padding: 8px 12px; font-size: 15px; selection-background-color: {ACCENT};
             selection-color: {ON_ACCENT}; }}
QLineEdit:focus {{ border: 2px solid {ACCENT}; padding: 7px 11px; }}
QPushButton {{ background: {BUTTON}; border: 1px solid {BUTTON_BORDER}; border-radius: 10px;
               padding: 9px 16px; font-weight: 600; }}
QPushButton:hover {{ background: {BUTTON_HOVER}; }}
QPushButton:disabled {{ color: {MUTED}; background: {BUTTON_DISABLED}; }}
QPushButton[kind="primary"] {{ background: {ACCENT}; color: {ON_ACCENT}; border: none; font-size: 15px; }}
QPushButton[kind="primary"]:hover {{ background: {PRIMARY_HOVER}; }}
QPushButton[kind="primary"]:disabled {{ background: {PRIMARY_DISABLED}; color: {PRIMARY_DISABLED_TEXT}; }}
QPushButton[kind="danger"] {{ background: {RED}; color: {ON_ACCENT}; border: none; }}
QPushButton[kind="danger"]:hover {{ background: {DANGER_HOVER}; }}
QPushButton[kind="toggle_on"] {{ background: {TOGGLE_ON}; border: 1px solid {TOGGLE_ON_BORDER}; }}
QPushButton[kind="toggle_on"]:hover {{ background: {TOGGLE_ON_HOVER}; }}
QPushButton[kind="ghost"] {{ background: transparent; padding: 4px 12px; font-size: 12px; }}
QPushButton[kind="ghost"]:hover {{ background: {SURFACE_HI}; }}
QComboBox {{ background: {FIELD}; border: 1px solid {FIELD_BORDER}; border-radius: 10px;
             padding: 7px 12px; font-size: 15px; }}
QComboBox:focus {{ border: 2px solid {ACCENT}; padding: 6px 11px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 26px; border: none; }}
QComboBox::down-arrow {{ image: url({chevron}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {POPUP}; border: 1px solid {BORDER};
                               selection-background-color: {ACCENT}; selection-color: {ON_ACCENT}; }}
QFrame#segment {{ background: {SEGMENT}; border-radius: 12px; }}
QPushButton[kind="segment"] {{ background: transparent; border: none; color: {MUTED};
                               border-radius: 9px; padding: 8px; }}
QPushButton[kind="segment"]:hover {{ background: {SEGMENT_HOVER}; color: {TEXT}; }}
QPushButton[kind="segment"]:checked {{ background: {ACCENT}; color: {ON_ACCENT}; }}
QPushButton[kind="room"] {{ background: {BG}; border: none; border-radius: 9px;
                            padding: 0px; text-align: left; }}
QPushButton[kind="room"]:hover {{ background: {SURFACE_HI}; }}
QPushButton[kind="room"]:checked {{ background: {SELECTED}; }}
QPushButton[kind="room"]:disabled {{ background: {BG}; }}
QToolButton[kind="thumb"] {{ border: 2px solid transparent; border-radius: 12px;
                             padding: 1px; background: transparent; }}
QToolButton[kind="thumb"]:hover {{ border-color: {MUTED}; }}
QToolButton[kind="thumb"]:checked {{ border-color: {ACCENT}; }}
QCheckBox {{ spacing: 10px; font-weight: 600; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 2px solid {CHECK_BORDER}; border-radius: 5px;
                        background: {FIELD}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({check}); }}
QCheckBox::indicator:disabled {{ background: {BUTTON_DISABLED}; border-color: {BORDER}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {SCROLL}; border-radius: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {SCROLL_HOVER}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMessageBox {{ background: {SURFACE}; }}
QFrame#dock {{ background: {DOCK_BG}; border: 1px solid {DOCK_BORDER}; border-radius: 32px; }}
QFrame#dockSep {{ background: {DOCK_BORDER}; }}
QToolButton[dock="1"] {{ background: {DOCK_BTN}; border: none; border-radius: 24px; }}
QToolButton[dock="1"]:hover {{ background: {DOCK_HOVER}; }}
QToolButton[dock="1"]:pressed {{ background: {DOCK_PRESSED}; }}
QToolButton[kind="off"] {{ background: {OFF_BG}; }}
QToolButton[kind="off"]:hover {{ background: {OFF_HOVER}; }}
QToolButton[kind="on"] {{ background: {ON_BG}; }}
QToolButton[kind="on"]:hover {{ background: {ON_HOVER}; }}
QToolButton[kind="danger"] {{ background: {RED}; }}
QToolButton[kind="danger"]:hover {{ background: {DANGER_HOVER}; }}
QToolButton[kind="primary"] {{ background: {GREEN}; color: {ON_GREEN}; font-size: 15px; font-weight: 700;
                               border-radius: 24px; padding: 0 14px; }}
QToolButton[kind="primary"]:hover {{ background: {GREEN_HOVER}; }}
QLabel#dockBadge {{ background: {RED}; color: white; border-radius: 9px; font-size: 11px; font-weight: 700; }}
QFrame#panel {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px; margin: 6px 16px 6px 0; }}
QTextBrowser#chatView {{ background: transparent; border: none; font-size: 13px; }}
QToolButton[kind="tab"] {{ background: transparent; border: none; border-radius: 8px; padding: 5px 10px;
                           color: {MUTED}; font-weight: 600; font-size: 13px; }}
QToolButton[kind="tab"]:checked {{ background: {SURFACE_HI}; color: {TEXT}; }}
QToolButton[kind="tab"]:hover {{ color: {TEXT}; }}
QToolButton#sendButton {{ background: {ACCENT}; border: none; border-radius: 10px; padding: 7px; }}
QToolButton#sendButton:hover {{ background: {PRIMARY_HOVER}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; }}
QToolButton#headerIcon {{ background: transparent; border: none; border-radius: 8px; padding: 4px; }}
QToolButton#headerIcon:hover {{ background: {SURFACE_HI}; }}
QLabel#recChip {{ background: {REC_BG}; color: {REC_FG}; border-radius: 10px; padding: 2px 6px;
                  font-size: 12px; font-weight: 700; }}
QLabel#bwChip {{ background: {BW_BG}; color: {BW_FG}; border-radius: 11px; padding: 3px 12px;
                 font-size: 12px; font-weight: 600; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 7px 26px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE_HI}; color: {TEXT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
QToolTip {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 6px;
            padding: 5px 8px; }}
QSlider::groove:horizontal {{ height: 6px; background: {SLIDER_GROOVE}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {SLIDER_HANDLE}; width: 16px; margin: -6px 0; border-radius: 8px; }}
QProgressBar {{ background: {SLIDER_GROOVE}; border: none; border-radius: 4px; height: 8px; }}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 4px; }}
"""


use(DEFAULT)
