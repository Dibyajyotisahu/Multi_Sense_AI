import os
import time

class TTSEngine:
    """
    Offline-safe TTS:
    writes the answer to a text file so demo never fails.
    Later you can replace with Edge-TTS/Coqui to output real audio.
    """

    def __init__(self, out_dir: str = "./tts_out"):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def speak_to_file(self, text: str) -> str:
        fname = f"tts_{int(time.time() * 1000)}.txt"
        path = os.path.join(self.out_dir, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path