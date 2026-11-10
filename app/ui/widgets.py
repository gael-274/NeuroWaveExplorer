"""
Reusable custom-painted widgets: glassmorphism cards, gradient title, wave
selection buttons, animated bars and toast notifications.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
                         QPixmap, QRadialGradient)
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.models.brainwave import WaveState
from app.ui import theme


class FlexHeight:
    """Mixin for widgets: a preferred height plus a smaller minimum it may shrink to.

    Layouts give every widget its preferred height whenever the window has room,
    so the design is unchanged on roomy screens; on short screens they compress
    towards the minimum instead of squeezing widgets past it and overlapping them.
    List the mixin before the Qt base class.
    """

    _preferred_h = 0

    def set_flex_height(self, preferred: int, minimum: int) -> None:
        self._preferred_h = preferred
        self.setMinimumHeight(minimum)
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        hint = super().sizeHint()
        return QSize(max(hint.width(), self.minimumWidth()), max(hint.height(), self._preferred_h))


class WrapLabel(QLabel):
    """Word-wrapped label whose wrapped height is an ordinary minimum height.

    A plain word-wrapped QLabel reports height-for-width, which makes every
    enclosing layout treat its card's *preferred* height as fixed: cards can then
    neither compress on short windows nor count the label in their minimum, and
    the label ends up overlapping its neighbours.  The side panels have a fixed
    width, so the wrapped height is known after each resize or text change.
    """

    def __init__(self, text: str = "", parent: Optional[QWidget] = None, min_height: int = 0) -> None:
        super().__init__(text, parent)
        self._floor = min_height
        self.setWordWrap(True)
        policy = self.sizePolicy()
        policy.setHeightForWidth(False)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return False

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        # QLabel guesses a wrap width for its hint; the real wrapped height is exact.
        return QSize(super().sizeHint().width(), self.minimumHeight())

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        super().setText(text)
        self._sync_height()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_height()

    def _sync_height(self) -> None:
        h = max(self._floor, super().heightForWidth(max(1, self.width())) if self.text() else 0)
        if h != self.minimumHeight():
            self.setMinimumHeight(h)


class GlassCard(QFrame):
    """Translucent rounded panel with frosted gradient, accent border and title."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None, accent=(80, 220, 255)) -> None:
        super().__init__(parent)
        self._title = title.upper()
        self._accent = tuple(accent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.body = QVBoxLayout(self)
        top = 34 if title else 12
        self.body.setContentsMargins(14, top, 14, 12)
        self.body.setSpacing(8)
        self._cache: Optional[QPixmap] = None
        self._cache_key = None

    def set_accent(self, rgb: Sequence[float]) -> None:
        rgb = tuple(int(c) for c in rgb[:3])
        if rgb != self._accent:
            self._accent = rgb
            self.update()

    def paintEvent(self, _event) -> None:
        # Cards repaint whenever a child animates; the frosted panel itself only
        # changes with size/accent, so it is rendered once into a cached pixmap.
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, tuple(c // 4 for c in self._accent))
        if self._cache is None or self._cache_key != key:
            self._cache = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            self._cache.setDevicePixelRatio(dpr)
            self._cache.fill(QColor(0, 0, 0, 0))
            cp = QPainter(self._cache)
            self._render(cp)
            cp.end()
            self._cache_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        p.end()

    def _render(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)

        fill = QLinearGradient(r.topLeft(), r.bottomRight())
        fill.setColorAt(0.0, QColor(255, 255, 255, 22))
        fill.setColorAt(0.45, QColor(140, 180, 255, 10))
        fill.setColorAt(1.0, theme.qcolor(self._accent, 14))
        p.fillPath(path, QColor(8, 13, 28, 150))
        p.fillPath(path, fill)

        border = QLinearGradient(r.topLeft(), r.bottomLeft())
        border.setColorAt(0.0, theme.qcolor(self._accent, 120))
        border.setColorAt(1.0, QColor(255, 255, 255, 18))
        p.setPen(QPen(QBrush(border), 1.0))
        p.drawPath(path)

        # Top specular highlight
        p.setPen(QPen(QColor(255, 255, 255, 40), 1))
        p.drawLine(QPointF(r.left() + 16, r.top() + 1), QPointF(r.right() - 16, r.top() + 1))

        if self._title:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qcolor(self._accent, 230))
            p.drawRoundedRect(QRectF(r.left() + 14, r.top() + 14, 3, 12), 1.5, 1.5)
            p.setPen(theme.TEXT_DIM)
            font = theme.ui_font(8, QFont.Weight.Bold)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.0)
            p.setFont(font)
            p.drawText(QRectF(r.left() + 24, r.top() + 10, r.width() - 40, 20),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._title)
            # HUD corner ticks
            p.setPen(QPen(theme.qcolor(self._accent, 150), 1.2))
            x2, y1 = r.right() - 10, r.top() + 10
            p.drawLine(QPointF(x2 - 10, y1), QPointF(x2, y1))
            p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + 10))


class GradientTitle(QWidget):
    """Branded application title with animated gradient text and glow."""

    def __init__(self, text: str, subtitle: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._text = text
        self._subtitle = subtitle
        self._primary = (29, 233, 182)
        self._secondary = (0, 229, 255)
        self._phase = 0.0
        self._since = 0.0
        self.setMinimumHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        font = theme.ui_font(19, QFont.Weight.Black)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
        self._path = QPainterPath()
        self._path.addText(QPointF(2, 32), font, self._text)
        # The window repaints every frame, so both layers are cached: the glow and
        # subtitle change only with the palette, the gradient fill at ~20 Hz.
        self._base: Optional[QPixmap] = None
        self._base_key = None
        self._fill: Optional[QPixmap] = None
        self._fill_key = None
        self._fill_phase = 0.0

    def advance(self, dt: float, primary, secondary) -> None:
        self._phase = (self._phase + dt * 0.25) % 1.0
        self._primary, self._secondary = primary, secondary
        self._since += dt
        if self._since >= 1 / 20:      # the slow gradient drift needs only ~20 FPS
            self._since = 0.0
            self._fill_phase = self._phase
            self.update()

    def _pixmap(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(0, 0, 0, 0))
        return pm

    def paintEvent(self, _event) -> None:
        size = (self.width(), self.height(), self.devicePixelRatioF())
        base_key = size + (tuple(int(c) // 3 for c in self._secondary),)
        if self._base is None or self._base_key != base_key:
            self._base, self._base_key = self._pixmap(), base_key
            bp = QPainter(self._base)
            self._render_base(bp)
            bp.end()
        fill_key = size + (self._fill_phase, tuple(int(c) // 3 for c in (*self._primary, *self._secondary)))
        if self._fill is None or self._fill_key != fill_key:
            self._fill, self._fill_key = self._pixmap(), fill_key
            fp = QPainter(self._fill)
            self._render_fill(fp)
            fp.end()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._base)
        p.drawPixmap(0, 0, self._fill)
        p.end()

    def _render_fill(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        grad = QLinearGradient(QPointF(0, 0), QPointF(w, 0))
        shift = self._fill_phase
        grad.setSpread(QLinearGradient.Spread.ReflectSpread)
        grad.setColorAt(0.0, theme.qcolor(theme.lighten(self._primary, 0.15)))
        grad.setColorAt(0.5, theme.qcolor(theme.lighten(self._secondary, 0.35)))
        grad.setColorAt(1.0, theme.qcolor(theme.lighten(self._primary, 0.05)))
        grad.setStart(QPointF(-w * shift, 0))
        grad.setFinalStop(QPointF(w * (1 - shift), 0))
        p.fillPath(self._path, QBrush(grad))

    def _render_base(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        # Glow pass
        for width, alpha in ((5, 26),):
            p.setPen(QPen(theme.qcolor(self._secondary, alpha), width, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(self._path)

        if self._subtitle:
            sub = theme.ui_font(7.5, QFont.Weight.DemiBold)
            sub.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.4)
            p.setFont(sub)
            p.setPen(theme.TEXT_DIM)
            p.drawText(QRectF(2, 40, w, 18), Qt.AlignmentFlag.AlignLeft, self._subtitle.upper())


class WaveButton(FlexHeight, QWidget):
    """Large selectable button representing one brainwave mode."""

    clicked = pyqtSignal(int)

    def __init__(self, wave: WaveState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.wave = wave
        self._active = False
        self._hover = False
        self._glow = 0.0
        self._phase = 0.0
        self.set_flex_height(52, 42)  # the 36 px badge and both label lines still fit
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(f"{wave.name} waves · {wave.range_label} · press {wave.key}")
        self._body: Optional[QPixmap] = None  # everything except the moving mini waveform
        self._body_key = None

    def set_active(self, active: bool) -> None:
        self._active = active
        self.update()

    def advance(self, dt: float) -> None:
        target = 1.0 if self._active else (0.35 if self._hover else 0.0)
        self._glow += (target - self._glow) * min(1.0, dt * 8)
        self._phase += dt * self.wave.speed * 2.5
        if self._glow > 0.01 or self._active:
            self.update()

    def enterEvent(self, _e) -> None:
        self._hover = True

    def leaveEvent(self, _e) -> None:
        self._hover = False

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.wave.index)

    def paintEvent(self, _event) -> None:
        # The body only changes with the hover/active glow, which settles quickly,
        # so it is cached; only the mini waveform is drawn every frame.
        dpr = self.devicePixelRatioF()
        g = round(self._glow, 2)
        key = (self.width(), self.height(), dpr, g)
        if self._body is None or self._body_key != key:
            self._body = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            self._body.setDevicePixelRatio(dpr)
            self._body.fill(QColor(0, 0, 0, 0))
            bp = QPainter(self._body)
            self._render_body(bp, g)
            bp.end()
            self._body_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._body)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        # Mini waveform preview
        wx0, wx1 = r.right() - 96, r.right() - 36
        cy = r.center().y()
        wave_path = QPainterPath()
        cycles = 1.0 + self.wave.index * 1.1
        for i in range(41):
            t = i / 40
            y = cy + math.sin(t * cycles * 2 * math.pi + self._phase) * 7
            pt = QPointF(wx0 + (wx1 - wx0) * t, y)
            wave_path.moveTo(pt) if i == 0 else wave_path.lineTo(pt)
        p.setPen(QPen(theme.qcolor(self.wave.secondary_rgb, 90 + 165 * g), 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(wave_path)
        p.end()

    def _render_body(self, p: QPainter, g: float) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        prim, sec = self.wave.primary_rgb, self.wave.secondary_rgb
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        bg = QLinearGradient(r.topLeft(), r.topRight())
        bg.setColorAt(0, theme.qcolor(prim, 30 + 90 * g))
        bg.setColorAt(1, theme.qcolor(sec, 8 + 40 * g))
        p.fillPath(path, QColor(255, 255, 255, 8))
        p.fillPath(path, bg)
        p.setPen(QPen(theme.qcolor(sec, 40 + 200 * g), 1.0 + g))
        p.drawPath(path)

        # Symbol badge
        badge = QRectF(r.left() + 8, r.top() + (r.height() - 36) / 2, 36, 36)
        rg = QRadialGradient(badge.center(), 22)
        rg.setColorAt(0, theme.qcolor(theme.lighten(sec, 0.3), 220))
        rg.setColorAt(1, theme.qcolor(prim, 120))
        p.setBrush(rg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(badge)
        p.setPen(QColor(255, 255, 255))
        p.setFont(theme.ui_font(15, QFont.Weight.Bold))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, self.wave.symbol)

        # Labels
        x = badge.right() + 10
        p.setPen(theme.TEXT)
        p.setFont(theme.ui_font(10.5, QFont.Weight.Bold))
        p.drawText(QRectF(x, r.top() + 7, 140, 20), Qt.AlignmentFlag.AlignLeft, self.wave.name)
        p.setPen(theme.TEXT_DIM)
        p.setFont(theme.mono_font(8))
        p.drawText(QRectF(x, r.top() + 26, 160, 18), Qt.AlignmentFlag.AlignLeft, self.wave.range_label)

        # Key badge
        cy = r.center().y()
        key_r = QRectF(r.right() - 28, cy - 11, 22, 22)
        p.setPen(QPen(theme.qcolor(sec, 120 + 120 * g), 1))
        p.setBrush(QColor(0, 0, 0, 70))
        p.drawRoundedRect(key_r, 5, 5)
        p.setPen(theme.TEXT)
        p.setFont(theme.mono_font(9, QFont.Weight.Bold))
        p.drawText(key_r, Qt.AlignmentFlag.AlignCenter, self.wave.key)


class AnimatedBar(FlexHeight, QWidget):
    """Labelled horizontal bar whose value eases towards its target."""

    def __init__(self, label: str, parent: Optional[QWidget] = None, show_percent: bool = True) -> None:
        super().__init__(parent)
        self.label = label
        self._value = 0.0
        self._target = 0.0
        self._color_a = (80, 220, 255)
        self._color_b = (140, 120, 255)
        self._show_percent = show_percent
        self._highlight = False
        self.set_flex_height(22, 17)
        self.setMaximumHeight(24)

    def set_target(self, value: float, color_a=None, color_b=None, highlight: bool = False) -> None:
        self._target = max(0.0, min(1.0, value))
        if color_a is not None:
            self._color_a = color_a
        if color_b is not None:
            self._color_b = color_b
        self._highlight = highlight

    def advance(self, dt: float) -> None:
        prev = self._value
        self._value += (self._target - self._value) * min(1.0, dt * 5)
        if abs(prev - self._value) > 1e-4 or self._highlight:
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        label_w = min(128, int(w * 0.42))
        p.setFont(theme.ui_font(8.5, QFont.Weight.DemiBold if self._highlight else QFont.Weight.Normal))
        p.setPen(theme.TEXT if self._highlight else theme.TEXT_DIM)
        p.drawText(QRectF(0, 0, label_w, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.label)
        pct_w = 40 if self._show_percent else 0
        track = QRectF(label_w + 4, h / 2 - 3.5, w - label_w - 8 - pct_w, 7)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawRoundedRect(track, 3.5, 3.5)
        fill = QRectF(track.left(), track.top(), max(2.0, track.width() * self._value), track.height())
        grad = QLinearGradient(fill.topLeft(), fill.topRight())
        grad.setColorAt(0, theme.qcolor(self._color_a, 200))
        grad.setColorAt(1, theme.qcolor(theme.lighten(self._color_b, 0.25), 255))
        p.setBrush(grad)
        p.drawRoundedRect(fill, 3.5, 3.5)
        # glowing tip
        p.setBrush(theme.qcolor(theme.lighten(self._color_b, 0.6), 220))
        p.drawEllipse(QPointF(fill.right() - 2, fill.center().y()), 3, 3)
        if self._show_percent:
            p.setPen(theme.TEXT)
            p.setFont(theme.mono_font(8.5))
            p.drawText(QRectF(w - pct_w, 0, pct_w, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       f"{self._value * 100:4.0f}%")
        p.end()


class Toast(QLabel):
    """Transient notification bubble anchored to the bottom of its parent."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "QLabel { background: rgba(8, 16, 34, 230); color: #DEECFF; border: 1px solid "
            "rgba(80, 220, 255, 160); border-radius: 10px; padding: 10px 18px; font-weight: 600; }")
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, msec: int = 2800) -> None:
        self.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        if parent is not None:
            self.move((parent.width() - self.width()) // 2, parent.height() - self.height() - 36)
        self.raise_()
        self.show()
        self._timer.start(msec)
