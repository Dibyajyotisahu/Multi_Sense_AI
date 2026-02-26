from app.utils.logger import get_logger

log = get_logger("vlm")

class VLMInternVL:
    """
    Hook for InternVL or any Vision-Language model.
    Currently stubbed for safe laptop execution.
    """
    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def describe(self, image, question: str) -> str:
        # You can integrate InternVL later here
        return ""