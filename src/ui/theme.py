# =====================================================================
# theme.py
# ---------------------------------------------------------------------
# Uygulama genelinde tek bir koyu/profesyonel gorunum -- renkler burada
# sabit, sayfalar kendi QSS'ini yazmiyor. QPushButton'larda "variant"
# dinamik ozelligi (primary/danger/ghost) ile farkli stiller secilir:
#   button.setProperty("variant", "danger")
# =====================================================================

BG_APP = "#0f1216"
BG_SIDEBAR = "#14181f"
BG_PANEL = "#1a1f28"
BG_PANEL_ALT = "#20262f"
BG_INPUT = "#232a35"
BORDER = "#2a313d"
TEXT_PRIMARY = "#e8eaed"
TEXT_SECONDARY = "#8b93a1"
TEXT_MUTED = "#5f6773"
ACCENT = "#5b8cff"
ACCENT_HOVER = "#4677f0"
ACCENT_TEXT = "#0b0f14"
SUCCESS = "#3ecf8e"
WARNING = "#f5a623"
DANGER = "#e5484d"
DANGER_HOVER = "#c93f44"

STYLESHEET = f"""
* {{
    font-family: "Segoe UI", "Inter", sans-serif;
    outline: none;
}}

QWidget {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    font-size: 13px;
}}

QMainWindow, #sidebar {{
    background-color: {BG_SIDEBAR};
}}

QLabel[role="h1"] {{
    font-size: 20px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
QLabel[role="h2"] {{
    font-size: 14px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
QLabel[role="subtle"] {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}
QLabel[role="muted"] {{
    color: {TEXT_MUTED};
    font-size: 11px;
}}

/* --- Sidebar nav butonlari --- */
QPushButton[variant="nav"] {{
    text-align: left;
    padding: 10px 14px;
    border: none;
    border-radius: 8px;
    background: transparent;
    color: {TEXT_SECONDARY};
    font-size: 13px;
    font-weight: 500;
}}
QPushButton[variant="nav"]:hover {{
    background-color: {BG_PANEL_ALT};
    color: {TEXT_PRIMARY};
}}
QPushButton[variant="nav"]:checked {{
    background-color: {ACCENT};
    color: {ACCENT_TEXT};
    font-weight: 600;
}}

/* --- Genel butonlar --- */
QPushButton {{
    padding: 8px 16px;
    border-radius: 6px;
    border: 1px solid {BORDER};
    background-color: {BG_PANEL_ALT};
    color: {TEXT_PRIMARY};
}}
QPushButton:hover {{
    background-color: {BG_INPUT};
    border-color: {ACCENT};
}}
QPushButton:disabled {{
    color: {TEXT_MUTED};
    background-color: {BG_PANEL};
    border-color: {BORDER};
}}

QPushButton[variant="primary"] {{
    background-color: {ACCENT};
    border-color: {ACCENT};
    color: {ACCENT_TEXT};
    font-weight: 600;
}}
QPushButton[variant="primary"]:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton[variant="primary"]:disabled {{
    background-color: {BG_PANEL_ALT};
    border-color: {BORDER};
    color: {TEXT_MUTED};
}}

QPushButton[variant="danger"] {{
    background-color: transparent;
    border-color: {DANGER};
    color: {DANGER};
}}
QPushButton[variant="danger"]:hover {{
    background-color: {DANGER};
    color: white;
}}
QPushButton[variant="danger"]:disabled {{
    border-color: {BORDER};
    color: {TEXT_MUTED};
}}

/* --- Kartlar / paneller --- */
QFrame[role="card"] {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame[role="statcard"] {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

/* --- Girdi alanlari --- */
QLineEdit, QComboBox, QSpinBox {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    color: {TEXT_PRIMARY};
}}
QLineEdit:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
    outline: none;
}}

QCheckBox {{
    spacing: 8px;
    color: {TEXT_PRIMARY};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background-color: {BG_INPUT};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}

/* --- Tablo --- */
QTableWidget {{
    background-color: {BG_PANEL};
    alternate-background-color: {BG_PANEL_ALT};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 8px;
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
}}
QHeaderView::section {{
    background-color: {BG_SIDEBAR};
    color: {TEXT_SECONDARY};
    padding: 8px;
    border: none;
    border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}
QTableWidget::item {{
    padding: 4px;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {TEXT_MUTED};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QPlainTextEdit, QTextEdit {{
    background-color: #0b0e12;
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_SECONDARY};
    font-family: Consolas, monospace;
    font-size: 12px;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    top: -1px;
    background-color: {BG_PANEL};
}}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_SECONDARY};
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {TEXT_PRIMARY};
    background-color: {BG_PANEL_ALT};
}}
QTabBar::tab:selected {{
    color: {ACCENT_TEXT};
    background-color: {ACCENT};
    font-weight: 600;
}}

QToolTip {{
    background-color: {BG_PANEL_ALT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    padding: 4px 8px;
}}
"""
