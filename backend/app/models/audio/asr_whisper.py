from app.utils.logger import get_logger

log = get_logger("whisper")

class ASRWhisper:
    """
    Optional Whisper ASR.
    Requires: pip install faster-whisper
    """

    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def _lazy_load(self):
        if self.model is None and self.settings.enable_whisper:
            try:
                from faster_whisper import WhisperModel
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self.model = WhisperModel("small", device=device, compute_type="int8")
                log.info("Whisper loaded successfully.")
            except Exception as e:
                log.warning(f"Whisper failed to load: {e}")
                self.model = None

    def transcribe(self, audio):
        self._lazy_load()

        if not audio or not self.model:
            return ""

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio["bytes"])
            temp_path = f.name

        segments, _ = self.model.transcribe(temp_path)
        text = " ".join([seg.text.strip() for seg in segments])
        return text.strip()