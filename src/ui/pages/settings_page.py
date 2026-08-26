# =====================================================================
# settings_page.py
# ---------------------------------------------------------------------
# app_config.yaml'daki 4 deneysel acma/kapama bayragi icin toggle'lar.
# YAML dosyasi satir-bazli, hedefli bir regex ile yamanir (tam yaml.dump
# YAPILMAZ) -- aksi halde dosyadaki tum Turkce aciklama satirlari
# (bkz. app_config.yaml) sessizce silinirdi. Kaydedince ayni anda
# ConfigLoader'in bellekteki sozlugu de guncellenir, uygulamayi yeniden
# baslatmadan bir sonraki "Baslat" yeni degeri kullanir.
# =====================================================================

import re
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QFrame, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

TOGGLES = [
    ("video", "face_recognition", "Yüz Tanıma",
     "InsightFace ile galerideki kişileri tanır. Kapatılırsa kimse isimle tanınmaz."),
    ("video", "appearance_memory", "Görünüm Hafızası (Gövde-ReID)",
     "Yüz görünmeden, kıyafet/gövde görünümünden aynı kişiyi hatırlamayı dener."),
    ("video", "appearance_named_matching", "İsimli Gövde Eşleştirme (Riskli)",
     "Görünüm hafızasının isimli kişilerin gövdesini de öğrenip yüz görülmeden "
     "gerçek kimliğe bağlamasını sağlar. Yanlış eşleşmenin bedeli daha yüksektir "
     "(başka birinin kaydına yanlış görünüm yazılabilir) -- dikkatli kullanın."),
    ("face", "auto_enroll", "Otomatik Kayıt",
     "Galeride eşleşmeyen ama kaliteli bir yüz görülünce onay beklemeden "
     "otomatik \"Kişi_NNN\" olarak kaydeder (sonra Onay Bekleyenler'den isimlendirilir)."),
]


class SettingsPage(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self._checkboxes = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        header = QLabel("Ayarlar")
        header.setProperty("role", "h1")
        root.addWidget(header)

        subtitle = QLabel("Değişiklikler kaydettikten sonraki \"Başlat\"ta geçerli olur.")
        subtitle.setProperty("role", "subtle")
        root.addWidget(subtitle)

        for section, key, title, description in TOGGLES:
            root.addWidget(self._make_toggle_row(section, key, title, description))

        save_btn = QPushButton("Kaydet")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self._save)
        root.addWidget(save_btn)
        root.addStretch()

    def _make_toggle_row(self, section, key, title, description):
        card = QFrame()
        card.setProperty("role", "card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        checkbox = QCheckBox(title)
        checkbox.setChecked(bool(self.config.get(f"{section}.{key}", False)))
        self._checkboxes[(section, key)] = checkbox
        layout.addWidget(checkbox)

        desc_label = QLabel(description)
        desc_label.setProperty("role", "subtle")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)

        return card

    def _save(self):
        path = Path(self.config.config_path)
        text = path.read_text(encoding="utf-8")

        for (section, key), checkbox in self._checkboxes.items():
            value = "true" if checkbox.isChecked() else "false"
            pattern = re.compile(rf"^(\s*{re.escape(key)}:\s*)(true|false)\b", re.MULTILINE)
            text, count = pattern.subn(rf"\g<1>{value}", text, count=1)
            if count == 0:
                QMessageBox.warning(self, "Uyarı", f"'{key}' ayarı dosyada bulunamadı, atlandı.")
                continue
            self.config.config.setdefault(section, {})[key] = checkbox.isChecked()

        path.write_text(text, encoding="utf-8")
        QMessageBox.information(self, "Kaydedildi", "Ayarlar kaydedildi.")
