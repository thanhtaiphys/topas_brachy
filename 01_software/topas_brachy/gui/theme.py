"""Accessible Dark Navy/Charcoal + Cyan (default) & Light QSS themes for topas_brachy v2.0.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.

Every foreground/background text pair strictly exceeds WCAG 2.1 AA >= 4.5:1, and every
interactive UI control border (`input_border`) strictly exceeds WCAG 2.1 SC 1.4.11 >= 3.0:1.
"""
from __future__ import annotations


def _srgb_channel(c_8bit: int) -> float:
    c = c_8bit / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0.2126 * _srgb_channel(r) + 0.7152 * _srgb_channel(g) + 0.0722 * _srgb_channel(b)


def wcag_contrast_ratio(hex_fg: str, hex_bg: str) -> float:
    """Compute exact WCAG 2.1 contrast ratio in [1.0, 21.0]."""
    l1 = relative_luminance(hex_fg)
    l2 = relative_luminance(hex_bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# Print-distinguishable, colorblind-conscious clinical ROI palette
ROI_COLORS = {
    "HR-CTV": "#F43F5E",        # Crimson / Rose
    "Target": "#F43F5E",
    "PTV": "#F43F5E",
    "CTV": "#FB923C",           # Orange
    "Bladder": "#F59E0B",       # Amber
    "Rectum": "#10B981",        # Emerald
    "Urethra": "#22D3EE",       # Cyan
    "Sigmoid": "#A78BFA",       # Violet
    "Bowel": "#C084FC",         # Soft Purple
    "PelvicBone": "#60A5FA",    # Sky Blue
    "Calcification": "#FDE047", # High-visibility Yellow
    "Applicator": "#EC4899",    # Magenta
    "LM_Left_PosX": "#F43F5E",
    "LM_Post_PosY": "#10B981",
    "LM_Sup_PosZ": "#38BDF8",
    "LM_OriginRef": "#F59E0B",
}

ISODOSE_COLORS = {
    50: "#38BDF8",   # Sky Cyan
    80: "#10B981",   # Emerald
    100: "#FACC15",  # Gold
    150: "#FB923C",  # Orange
    200: "#F43F5E",  # Crimson
}

# Default v2.0 Dark Navy / Charcoal + Cyan Workstation Palette (WCAG 2.1 AA >= 4.5:1 verified)
DARK_PALETTE = {
    "bg": "#0B1220",             # Deep Navy Charcoal
    "surface": "#111A2E",        # Panel Surface
    "surface_alt": "#182338",    # Elevated / Header Surface
    "viewport_bg": "#070D18",    # Viewport Canvas
    "border": "#2A3A57",         # Subtle Divider
    "input_border": "#7C93B8",   # >= 4.6:1 on #111A2E, >= 3.8:1 on #182338 (PASS >= 3.0:1)
    "text": "#F1F5F9",           # 15.8:1 on #111A2E, 17.5:1 on #0B1220
    "text_muted": "#CBD5E1",     # 11.4:1 on #111A2E, 9.6:1 on #182338
    "accent": "#22D3EE",         # Vivid Cyan: 9.7:1 on #111A2E, 10.9:1 on #0B1220, 10.8:1 with #0B1220 btn text
    "accent_hover": "#67E8F9",   # Bright Cyan hover: 13.7:1 with #0B1220
    "focus": "#67E8F9",          # High-contrast focus outline
    "disabled_bg": "#1E293B",
    "disabled_fg": "#94A3B8",    # 5.1:1 on #1E293B (PASS >= 4.5:1)
    "selection_bg": "#0E4F6B",
    "selection_fg": "#F8FAFC",   # 8.4:1 on #0E4F6B
    "success": "#34D399",        # 9.0:1 on #111A2E
    "warning": "#FBBF24",        # 10.2:1 on #111A2E, 8.6:1 on #182338
    "danger": "#FCA5A5",         # 9.0:1 on #111A2E, 7.6:1 on #182338
    "progress_chunk": "#0E4F6B", # 8.0:1 with #F1F5F9 text (PASS WCAG >= 4.5:1)
    "mpl_bg": "#0B1220",
    "mpl_fg": "#F1F5F9",
    "vtk_bg": "#0A111F",
    "vtk_bg_top": "#122038",
}

# Consistent Clinical Light Palette (WCAG 2.1 AA >= 4.5:1 verified)
LIGHT_PALETTE = {
    "bg": "#F1F5F9",
    "surface": "#FFFFFF",
    "surface_alt": "#E8EEF5",
    "viewport_bg": "#0F172A",    # Medical imaging standard dark canvas inside light UI
    "border": "#CBD5E1",
    "input_border": "#64748B",   # 4.76:1 on #FFFFFF, 4.02:1 on #E8EEF5 (PASS >= 3.0:1)
    "text": "#0F172A",           # 17.85:1 on #FFFFFF
    "text_muted": "#334155",     # 10.3:1 on #FFFFFF, 8.8:1 on #E8EEF5
    "accent": "#0E7490",         # Deep Cyan-Teal: 5.36:1 on #FFFFFF (PASS >= 4.5:1)
    "accent_hover": "#085B73",   # 7.31:1 with #FFFFFF
    "focus": "#0284C7",
    "disabled_bg": "#E2E8F0",
    "disabled_fg": "#475569",    # 5.83:1 on #E2E8F0
    "selection_bg": "#CFFAFE",
    "selection_fg": "#0F172A",   # 15.6:1 on #CFFAFE
    "success": "#157347",        # 5.87:1 on #FFFFFF
    "warning": "#854D0E",        # 6.99:1 on #FFFFFF, 5.9:1 on #E8EEF5
    "danger": "#B42318",         # 6.57:1 on #FFFFFF
    "progress_chunk": "#BAE6FD", # 13.8:1 with #0F172A text (PASS WCAG >= 4.5:1)
    "mpl_bg": "#FFFFFF",
    "mpl_fg": "#0F172A",
    "vtk_bg": "#E2E8F0",
    "vtk_bg_top": "#F8FAFC",
}


def build_stylesheet(dark: bool = True) -> str:
    p = DARK_PALETTE if dark else LIGHT_PALETTE
    btn_text = "#0B1220" if dark else "#FFFFFF"
    return f"""
    QMainWindow, QWidget {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: "Segoe UI", "Inter", Arial, sans-serif;
        font-size: 9.5pt;
    }}
    QToolBar {{
        background-color: {p['surface']};
        border-bottom: 1px solid {p['border']};
        spacing: 3px;
        padding: 3px 6px;
    }}
    QToolButton {{
        background-color: {p['surface_alt']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 5px;
        padding: 3px 6px;
        font-weight: 600;
        font-size: 8.8pt;
    }}
    QToolButton:hover {{
        border: 1px solid {p['accent']};
        color: {p['accent']};
    }}
    QToolButton:checked {{
        background-color: {p['selection_bg']};
        color: {p['selection_fg']};
        border: 1px solid {p['accent']};
    }}
    QToolButton:focus {{
        border: 2px solid {p['focus']};
    }}
    QDockWidget {{
        titlebar-close-icon: none;
        font-weight: 700;
        color: {p['text']};
    }}
    QDockWidget::title {{
        background-color: {p['surface_alt']};
        color: {p['accent']};
        padding: 6px 10px;
        border-bottom: 1px solid {p['border']};
        text-align: left;
    }}
    QSplitter::handle {{
        background-color: {p['border']};
    }}
    QSplitter::handle:horizontal {{
        width: 3px;
    }}
    QSplitter::handle:vertical {{
        height: 3px;
    }}
    QTabWidget::pane {{
        border: 1px solid {p['border']};
        background-color: {p['surface']};
        border-radius: 5px;
        padding: 3px;
    }}
    QTabBar::tab {{
        background-color: {p['surface_alt']};
        color: {p['text_muted']};
        border: 1px solid {p['border']};
        border-bottom: none;
        padding: 5px 12px;
        margin-right: 3px;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {p['surface']};
        color: {p['accent']};
        border-bottom: 2px solid {p['accent']};
    }}
    QGroupBox {{
        background-color: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 8px;
        padding: 0 5px;
        color: {p['accent']};
    }}
    QPushButton {{
        background-color: {p['accent']};
        color: {btn_text};
        border: 2px solid transparent;
        border-radius: 5px;
        padding: 5px 11px;
        font-weight: 700;
    }}
    QPushButton:hover {{
        background-color: {p['accent_hover']};
    }}
    QPushButton:focus {{
        border: 2px solid {p['focus']};
    }}
    QPushButton:disabled {{
        background-color: {p['disabled_bg']};
        color: {p['disabled_fg']};
        border: 1px solid {p['input_border']};
    }}
    QPushButton[secondary="true"] {{
        background-color: {p['surface_alt']};
        color: {p['text']};
        border: 1px solid {p['input_border']};
        font-weight: 600;
    }}
    QPushButton[secondary="true"]:hover {{
        border: 1px solid {p['accent']};
        color: {p['accent']};
    }}
    QPushButton[danger="true"] {{
        background-color: {p['surface_alt']};
        color: {p['danger']};
        border: 1px solid {p['danger']};
    }}
    QTableWidget, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QScrollArea {{
        background-color: {p['surface']};
        color: {p['text']};
        border: 1px solid {p['input_border']};
        border-radius: 4px;
        padding: 3px;
    }}
    QScrollArea {{
        border: none;
        background-color: {p['bg']};
    }}
    QTableWidget:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border: 2px solid {p['focus']};
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['surface']};
        color: {p['text']};
        selection-background-color: {p['selection_bg']};
        selection-color: {p['selection_fg']};
        border: 1px solid {p['input_border']};
    }}
    QTableWidget::item:selected {{
        background-color: {p['selection_bg']};
        color: {p['selection_fg']};
    }}
    QHeaderView::section {{
        background-color: {p['surface_alt']};
        color: {p['text']};
        padding: 4px 6px;
        border: 1px solid {p['border']};
        font-weight: 600;
        font-size: 8.8pt;
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border: 1px solid {p['input_border']};
        border-radius: 3px;
        background-color: {p['surface']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p['accent']};
        border: 1px solid {p['accent']};
    }}
    QSlider::groove:horizontal {{
        height: 5px;
        background-color: {p['surface_alt']};
        border: 1px solid {p['input_border']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        width: 13px;
        margin: -5px 0;
        border-radius: 6px;
        background-color: {p['accent']};
        border: 1px solid {p['input_border']};
    }}
    QProgressBar {{
        background-color: {p['surface_alt']};
        color: {p['text']};
        border: 1px solid {p['input_border']};
        border-radius: 4px;
        text-align: center;
        font-weight: 600;
        height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: {p['progress_chunk']};
        border-radius: 3px;
    }}
    QLabel[role="disclaimer"] {{
        background-color: {p['surface_alt']};
        color: {p['warning']};
        border: 1px solid {p['input_border']};
        border-radius: 4px;
        padding: 4px 9px;
        font-weight: 600;
        font-size: 8.8pt;
    }}
    QLabel[role="status_ok"] {{
        background-color: {p['surface_alt']};
        color: {p['success']};
        border: 1px solid {p['success']};
        border-radius: 4px;
        padding: 3px 8px;
        font-weight: 700;
        font-size: 8.5pt;
    }}
    QLabel[role="status_stale"] {{
        background-color: {p['surface_alt']};
        color: {p['warning']};
        border: 1px solid {p['warning']};
        border-radius: 4px;
        padding: 3px 8px;
        font-weight: 700;
        font-size: 8.5pt;
    }}
    QLabel[role="status_demo"] {{
        background-color: {p['surface_alt']};
        color: {p['accent']};
        border: 1px solid {p['accent']};
        border-radius: 4px;
        padding: 3px 8px;
        font-weight: 700;
        font-size: 8.5pt;
    }}
    QLabel[role="pane_header"] {{
        background-color: {p['surface_alt']};
        color: {p['accent']};
        padding: 3px 8px;
        font-weight: 700;
        font-size: 9pt;
    }}
    QStatusBar {{
        background-color: {p['surface']};
        color: {p['text_muted']};
        border-top: 1px solid {p['border']};
        font-size: 8.8pt;
    }}
    """
