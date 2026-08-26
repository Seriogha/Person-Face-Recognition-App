import yaml
from pathlib import Path

class ConfigLoader:
    def __init__(self, config_path="configs/app_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        if not Path(self.config_path).exists():
            raise FileNotFoundError(f"Ayar dosyası bulunamadı: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)

    def get(self, key, default=None):
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default
        return value