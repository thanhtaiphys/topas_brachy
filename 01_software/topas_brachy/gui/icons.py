"""Vector QPainter / SVG icons for topas_brachy v2.0 PySide6 Qt6 Workstation.

Pure vector drawing (no external bitmap dependencies, crisp on HiDPI 100%-200% displays).
# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def make_vector_icon(kind: str, color_hex: str = "#22D3EE", size: int = 20) -> QIcon:
    """Render a crisp vector icon (`import`, `demo`, `crosshair`, `probe`, `ruler`, `play`, `pause`,
    `run`, `stop`, `export`, `theme`, `reset`, `cube3d`, `max`, `layers`, `check`) at 2x HiDPI."""
    scale = 2
    px = size * scale
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    pen = QPen(col, 2.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)

    m = 5.0
    w = float(px)
    c = w / 2.0

    if kind == "import":
        p.drawRoundedRect(QRectF(m, m + 5, w - 2 * m, w - 2 * m - 5), 3, 3)
        p.drawLine(QPointF(m, m + 9), QPointF(c - 2, m + 9))
        p.drawLine(QPointF(m + 2, m + 5), QPointF(m + 6, m + 1))
        p.drawLine(QPointF(m + 6, m + 1), QPointF(c, m + 1))
        p.drawLine(QPointF(c, m + 1), QPointF(c + 3, m + 5))
    elif kind == "demo":
        p.drawEllipse(QPointF(c, c), c - m, c - m)
        p.drawEllipse(QPointF(c, c), 4.0, 4.0)
        p.drawLine(QPointF(c, m), QPointF(c, m + 4))
        p.drawLine(QPointF(c, w - m - 4), QPointF(c, w - m))
    elif kind == "crosshair":
        p.drawLine(QPointF(c, m), QPointF(c, c - 4))
        p.drawLine(QPointF(c, c + 4), QPointF(c, w - m))
        p.drawLine(QPointF(m, c), QPointF(c - 4, c))
        p.drawLine(QPointF(c + 4, c), QPointF(w - m, c))
        p.drawEllipse(QPointF(c, c), 3.0, 3.0)
    elif kind == "probe":
        p.drawEllipse(QPointF(c - 2, c - 2), 9.0, 9.0)
        p.drawLine(QPointF(c + 5, c + 5), QPointF(w - m, w - m))
        p.drawLine(QPointF(c - 5, c - 2), QPointF(c + 1, c - 2))
        p.drawLine(QPointF(c - 2, c - 5), QPointF(c - 2, c + 1))
    elif kind == "ruler":
        p.drawLine(QPointF(m, w - m), QPointF(w - m, m))
        p.drawLine(QPointF(m, w - m - 5), QPointF(m + 5, w - m))
        p.drawLine(QPointF(w - m - 5, m), QPointF(w - m, m + 5))
        p.drawLine(QPointF(c - 2, c - 2), QPointF(c + 2, c + 2))
    elif kind == "run" or kind == "play":
        path = QPainterPath()
        path.moveTo(m + 4, m + 2)
        path.lineTo(w - m - 2, c)
        path.lineTo(m + 4, w - m - 2)
        path.closeSubpath()
        p.fillPath(path, col)
    elif kind == "pause":
        p.fillRect(QRectF(m + 4, m + 3, 6, w - 2 * m - 6), col)
        p.fillRect(QRectF(w - m - 10, m + 3, 6, w - 2 * m - 6), col)
    elif kind == "stop":
        p.fillRect(QRectF(m + 4, m + 4, w - 2 * m - 8, w - 2 * m - 8), col)
    elif kind == "export":
        p.drawLine(QPointF(c, m + 2), QPointF(c, w - m - 8))
        p.drawLine(QPointF(c - 6, m + 8), QPointF(c, m + 2))
        p.drawLine(QPointF(c + 6, m + 8), QPointF(c, m + 2))
        p.drawLine(QPointF(m + 2, w - m - 4), QPointF(m + 2, w - m))
        p.drawLine(QPointF(m + 2, w - m), QPointF(w - m - 2, w - m))
        p.drawLine(QPointF(w - m - 2, w - m), QPointF(w - m - 2, w - m - 4))
    elif kind == "theme":
        p.drawEllipse(QPointF(c, c), 9.0, 9.0)
        path = QPainterPath()
        path.moveTo(c, c - 9.0)
        path.arcTo(QRectF(c - 9.0, c - 9.0, 18.0, 18.0), 90, 180)
        path.closeSubpath()
        p.fillPath(path, col)
    elif kind == "reset":
        p.drawArc(QRectF(m + 2, m + 2, w - 2 * m - 4, w - 2 * m - 4), 40 * 16, 285 * 16)
        p.drawLine(QPointF(w - m - 3, m + 4), QPointF(w - m - 2, m + 12))
        p.drawLine(QPointF(w - m - 10, m + 10), QPointF(w - m - 2, m + 12))
    elif kind == "cube3d":
        top = QPointF(c, m + 1)
        left = QPointF(m + 2, c - 4)
        right = QPointF(w - m - 2, c - 4)
        mid = QPointF(c, c + 2)
        bl = QPointF(m + 2, w - m - 5)
        br = QPointF(w - m - 2, w - m - 5)
        bot = QPointF(c, w - m)
        for a, b in [(top, left), (top, right), (left, mid), (right, mid), (left, bl), (right, br), (mid, bot), (bl, bot), (br, bot)]:
            p.drawLine(a, b)
    elif kind == "max":
        p.drawRect(QRectF(m + 2, m + 2, w - 2 * m - 4, w - 2 * m - 4))
        p.drawLine(QPointF(m + 2, m + 8), QPointF(w - m - 2, m + 8))
    else:
        p.drawEllipse(QPointF(c, c), 8.0, 8.0)

    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)
