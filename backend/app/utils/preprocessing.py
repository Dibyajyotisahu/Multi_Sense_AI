from PIL import Image
import io

def load_image_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")

def load_audio_bytes(b: bytes, filename: str | None):
    # Keep raw bytes; decoding happens in audio modules
    return {"bytes": b, "filename": filename or "audio.wav"}