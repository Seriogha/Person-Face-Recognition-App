# =====================================================================
# database_hub.py
# ---------------------------------------------------------------------
# Eskiden 4 ayri sidebar sayfasi olan (Onay Bekleyenler/Kayıtlı Kişiler/
# Veritabanı/-- artik + Yeni Kişi Ekle) hepsini TEK bir "Veritabanı"
# sayfasi altinda sekmeler halinde toplar -- kullanici geri bildirimi:
# ayri sidebar girisleri gereksiz kalabalikti, hepsi "veritabani isleri".
# Alt sayfalarin KENDI SINIFLARINA dokunulmadi, sadece bir QTabWidget
# icine yerlestirildi.
# =====================================================================

from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from src.ui.pages.add_person import AddPersonPage
from src.ui.pages.database_page import DatabasePage
from src.ui.pages.enrolled_people import EnrolledPeoplePage
from src.ui.pages.pending_review import PendingReviewPage


class DatabaseHubPage(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        header = QLabel("Veritabanı")
        header.setProperty("role", "h1")
        root.addWidget(header)

        self.tabs = QTabWidget()

        self.pending_page = PendingReviewPage(config)
        self.enrolled_page = EnrolledPeoplePage(config)
        self.add_person_page = AddPersonPage(config, on_added=self._on_person_added)
        self.maintenance_page = DatabasePage(config)

        self.tabs.addTab(self.pending_page, "Onay Bekleyenler")
        self.tabs.addTab(self.enrolled_page, "Kayıtlı Kişiler")
        self.tabs.addTab(self.add_person_page, "Yeni Kişi Ekle")
        self.tabs.addTab(self.maintenance_page, "Bakım")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        root.addWidget(self.tabs, stretch=1)

        self._capturing = False

    def _on_tab_changed(self, index):
        # Sekmeler arasi gecince veri tazelensin -- ör. Onay Bekleyenler'de
        # bir kaydi isimlendirip Kayıtlı Kişiler'e gecince liste guncel olsun.
        widget = self.tabs.widget(index)
        if hasattr(widget, "refresh"):
            widget.refresh()

    def _on_person_added(self):
        self.enrolled_page.refresh()

    def set_capturing(self, capturing):
        self._capturing = capturing
        self.pending_page.set_capturing(capturing)
        self.enrolled_page.set_capturing(capturing)
        self.maintenance_page.set_capturing(capturing)
        self.add_person_page.setEnabled(not capturing)
