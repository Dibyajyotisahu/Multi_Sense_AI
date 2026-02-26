from app.utils.logger import get_logger
import os

log = get_logger("sound")

class SoundBEATs:
    """
    Loads trained ESC-50 classifier from training script.
    """

    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.labels = None

    def _lazy_load(self):
        if self.model is None:
            if os.path.exists(self.settings.sound_model_path):
                import torch
                checkpoint = torch.load(self.settings.sound_model_path, map_location="cpu")
                self.model = checkpoint["model"]
                self.model.eval()
                self.labels = checkpoint.get("labels", [])
                log.info("Sound classifier loaded.")
            else:
                self.model = None

    def detect(self, audio):
        self._lazy_load()

        if not audio or not self.model:
            return None, None

        import torch
        from app.models.audio.features import wav_bytes_to_logmelspec

        x = wav_bytes_to_logmelspec(audio["bytes"])
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)[0]
            conf, idx = torch.max(probs, dim=-1)

        label = self.labels[int(idx)] if self.labels else str(int(idx))
        return label, float(conf)