from app.config import settings
from app.models.vision.vlm_internvl import VLMInternVL
from app.models.vision.detector_yolo import DetectorYOLO
from app.models.vision.ocr_trocr import OCRTrOCR

from app.models.audio.asr_whisper import ASRWhisper
from app.models.audio.sound_beats import SoundBEATs

class ModelManager:
    """
    Lazy-load model wrappers. Each wrapper decides whether to load real models
    based on settings flags. This prevents crashes on laptops.
    """
    def __init__(self):
        # Vision
        self.vlm = VLMInternVL(settings)
        self.detector = DetectorYOLO(settings)
        self.ocr = OCRTrOCR(settings)

        # Audio
        self.asr = ASRWhisper(settings)
        self.sound = SoundBEATs(settings)