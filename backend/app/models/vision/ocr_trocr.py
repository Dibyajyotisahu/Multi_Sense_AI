from app.utils.logger import get_logger

log = get_logger("ocr")

class OCRTrOCR:
    """
    Optional TrOCR model.
    Loads only if ENABLE_TROCR=1.
    """

    def __init__(self, settings):
        self.settings = settings
        self.processor = None
        self.model = None

    def _lazy_load(self):
        if self.model is None and self.settings.enable_trocr:
            try:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
                self.model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
                log.info("TrOCR loaded successfully.")
            except Exception as e:
                log.warning(f"TrOCR failed to load: {e}")
                self.model = None

    def read(self, image):
        self._lazy_load()

        if not image or not self.model:
            return None, None

        import torch
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        with torch.no_grad():
            generated_ids = self.model.generate(pixel_values)

        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        confidence = 0.75 if text.strip() else 0.0
        return text.strip(), confidence