"""
Visual theme: palette, fonts, colour helpers and the global Qt stylesheet.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from PyQt6.QtGui import QColor, QFont

BG_DEEP = QColor(4, 7, 16)
BG_PANEL = QColor(10, 16, 32)
TEXT = QColor(222, 236, 255)
TEXT_DIM = QColor(130, 152, 186)
TEXT_FAINT = QColor(80, 98, 128)
HUD_CYAN = QColor(80, 220, 255)

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"
UI_FAMILIES = ["Segoe UI", "Inter", "SF Pro Display", "Helvetica Neue", "Roboto", "Noto Sans", "DejaVu Sans"]
MONO_FAMILIES = ["JetBrains Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Monospace"]


def ui_font(size: float = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(UI_FAMILIES)
    font.setPointSizeF(size)
    font.setWeight(weight)
    return font


def mono_font(size: float = 9, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(MONO_FAMILIES)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSizeF(size)
    font.setWeight(weight)
    return font


def qcolor(rgb: Sequence[float], alpha: float = 255) -> QColor:
    """Build a QColor from float RGB (0..255) and alpha (0..255), clamped."""
    r, g, b = (int(max(0, min(255, c))) for c in rgb[:3])
    return QColor(r, g, b, int(max(0, min(255, alpha))))


def lighten(rgb: Sequence[float], amount: float) -> Tuple[float, float, float]:
    return tuple(c + (255 - c) * amount for c in rgb[:3])  # type: ignore[return-value]


def darken(rgb: Sequence[float], amount: float) -> Tuple[float, float, float]:
    return tuple(c * (1 - amount) for c in rgb[:3])  # type: ignore[return-value]


def mix(a: Sequence[float], b: Sequence[float], t: float) -> Tuple[float, float, float]:
    return tuple(x + (y - x) * t for x, y in zip(a[:3], b[:3]))  # type: ignore[return-value]


def css_rgba(rgb: Sequence[float], alpha: float) -> str:
    r, g, b = (int(max(0, min(255, c))) for c in rgb[:3])
    return f"rgba({r},{g},{b},{alpha:.3f})"


STYLESHEET = """
QWidget {
    color: #DEECFF;
    font-family: "Segoe UI", "Inter", "Helvetica Neue", "Roboto", "Noto Sans", "DejaVu Sans";
    font-size: 10pt;
}
QMainWindow, QDialog { background: #040710; }
QToolTip {
    background: rgba(10, 18, 36, 235); color: #DEECFF;
    border: 1px solid rgba(80, 220, 255, 120); padding: 6px; border-radius: 6px;
}
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: rgba(120, 170, 255, 60); border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: rgba(120, 200, 255, 120); }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { height: 0; }
QTextBrowser { background: transparent; border: none; selection-background-color: rgba(80,220,255,90); }
QListWidget {
    background: rgba(0, 0, 0, 40); border: 1px solid rgba(255,255,255,18);
    border-radius: 8px; padding: 4px; outline: none;
}
QListWidget::item { padding: 3px 4px; border-radius: 4px; }
QListWidget::item:selected { background: rgba(80, 220, 255, 40); }
QTabWidget::pane { border: none; background: transparent; top: -1px; }
QTabBar::tab {
    background: transparent; color: #8298BA; padding: 6px 10px; margin-right: 2px;
    border-bottom: 2px solid transparent; font-weight: 600; letter-spacing: 1px;
}
QTabBar::tab:selected { color: #DEECFF; border-bottom: 2px solid rgba(80, 220, 255, 220); }
QTabBar::tab:hover { color: #DEECFF; }
QPushButton#HudButton {
    background: rgba(255, 255, 255, 10); border: 1px solid rgba(120, 200, 255, 60);
    border-radius: 7px; padding: 5px 10px; color: #CFE6FF; font-weight: 600; letter-spacing: 0.5px;
}
QPushButton#HudButton[compact="true"] { padding: 5px 6px; letter-spacing: 0px; }
QPushButton#HudButton:hover { background: rgba(80, 220, 255, 35); border-color: rgba(80, 220, 255, 170); }
QPushButton#HudButton:checked { background: rgba(80, 220, 255, 55); border-color: rgba(120, 240, 255, 230); color: #FFFFFF; }
QPushButton#HudButton:disabled { color: #50627F; border-color: rgba(255,255,255,20); }
QSlider::groove:horizontal { height: 4px; background: rgba(255,255,255,30); border-radius: 2px; }
QSlider::sub-page:horizontal { background: rgba(80, 220, 255, 180); border-radius: 2px; }
QSlider::handle:horizontal { background: #DEECFF; width: 12px; margin: -5px 0; border-radius: 6px; }
QLabel#Dim { color: #8298BA; }
QLabel#Faint { color: #50627F; font-size: 8pt; }
QLabel#SectionTitle { color: #8298BA; font-size: 8pt; font-weight: 700; letter-spacing: 2px; }
"""
