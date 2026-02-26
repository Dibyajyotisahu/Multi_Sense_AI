def build_response(answer: str, confidence: float, evidence, tts_path: str | None, debug: dict):
    return {
        "answer": answer,
        "confidence": confidence,
        "evidence": evidence,
        "tts_audio_path": tts_path,
        "debug": debug
    }