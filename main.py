from src.core.config import ConfigLoader
from src.pipeline.tracking_pipeline import TrackingPipeline

def main():
    # Ayarları Yükle
    config = ConfigLoader()
    
    # Akışı Başlat
    pipeline = TrackingPipeline(config)
    pipeline.run()

if __name__ == "__main__":
    main()