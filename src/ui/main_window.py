# =====================================================================
# main_window.py
# ---------------------------------------------------------------------
# Sol sidebar (nav) + sag QStackedWidget (sayfalar). Canli izleme
# calisirken diger sayfalarin veritabanina yazan aksiyonlarinin devre
# disi kalmasi burada koordine edilir (bkz. live_view.capturing_changed).
#
# Onay Bekleyenler/Kayıtlı Kişiler/Veritabanı ARTIK ayri sidebar girisleri
# DEGIL -- kullanici geri bildirimiyle (hepsi "veritabani isleri") tek bir
# "Veritabanı" sayfasi altinda sekmelere toplandi (bkz. database_hub.py).
# =====================================================================

from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from src.core.config import ConfigLoader
from src.ui.pages.database_hub import DatabaseHubPage
from src.ui.pages.live_view import LiveViewPage
from src.ui.pages.settings_page import SettingsPage

NAV_ITEMS = [
    ("Canlı İzleme", LiveViewPage),
    ("Veritabanı", DatabaseHubPage),
    ("Ayarlar", SettingsPage),
]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Person-ID Kişi Takip Sistemi")
        self.resize(1320, 840)

        self.config = ConfigLoader()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.stack = QStackedWidget()
        layout.addWidget(self._build_sidebar())
        layout.addWidget(self.stack, stretch=1)

        self.pages = {}
        for label, page_cls in NAV_ITEMS:
            page = page_cls(self.config)
            self.pages[label] = page
            self.stack.addWidget(page)

        self.pages["Canlı İzleme"].capturing_changed.connect(self._on_capturing_changed)
        self.nav_buttons[0].setChecked(True)

    def _build_sidebar(self):
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(230)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 24, 16, 20)
        layout.setSpacing(4)

        title = QLabel("PERSON-ID")
        title.setProperty("role", "h1")
        layout.addWidget(title)
        subtitle = QLabel("Kişi Takip Sistemi")
        subtitle.setProperty("role", "muted")
        layout.addWidget(subtitle)
        layout.addSpacing(24)

        self.nav_buttons = []
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for i, (label, _) in enumerate(NAV_ITEMS):
            btn = QPushButton(label)
            btn.setProperty("variant", "nav")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, idx=i: self.stack.setCurrentIndex(idx))
            layout.addWidget(btn)
            self.nav_group.addButton(btn)
            self.nav_buttons.append(btn)

        layout.addStretch()
        return sidebar

    def _on_capturing_changed(self, capturing):
        self.pages["Veritabanı"].set_capturing(capturing)

    def closeEvent(self, event):
        live_view = self.pages["Canlı İzleme"]
        if live_view.worker is not None:
            live_view.worker.stop()
            live_view.worker.wait(5000)
        event.accept()
