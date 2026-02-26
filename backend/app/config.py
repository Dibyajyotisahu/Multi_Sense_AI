import os
from pydantic import BaseModel

def env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")

class Settings(BaseModel):
    # toggles
    enable_yolo: bool = env_bool("ENABLE_YOLO", "0")
    enable_trocr: bool = env_bool("ENABLE_TROCR", "0")
    enable_whisper: bool = env_bool("ENABLE_WHISPER", "0")
    enable_beats: bool = env_bool("ENABLE_BEATS", "0")
    enable_imagebind: bool = env_bool("ENABLE_IMAGEBIND", "0")

    # paths
    sound_model_path: str = os.getenv("SOUND_MODEL_PATH", "./models/sound_event.pt")

    # performance
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

settings = Settings()