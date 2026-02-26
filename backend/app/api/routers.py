import time
from fastapi import APIRouter, UploadFile, File, Form
from app.api.schemas import AnalyzeResponse, Evidence, EvidenceObject

from app.models.model_manager import ModelManager
from app.fusion.fusion_engine import FusionEngine
from app.reasoning.llm_engine import LLMEngine
from app.output.tts_engine import TTSEngine

from app.utils.preprocessing import load_image_bytes, load_audio_bytes

router = APIRouter()

models = ModelManager()
fusion = FusionEngine(models)
llm = LLMEngine(models)
tts = TTSEngine()

@router.get("/health")
def health():
    return {"ok": True}

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    mode: str = Form("blind"),  # blind | deaf | student
    question: str = Form(""),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
):
    t0 = time.time()
    timings = {}

    img = load_image_bytes(await image.read()) if image else None
    aud = load_audio_bytes(await audio.read(), audio.filename if audio else None) if audio else None

    # -------- Vision evidence --------
    t = time.time()
    objects = models.detector.detect(img) if img else []
    ocr_text, ocr_conf = models.ocr.read(img) if img else (None, None)
    timings["vision_ms"] = (time.time() - t) * 1000

    # -------- Audio evidence --------
    t = time.time()
    asr_text = models.asr.transcribe(aud) if aud else ""
    sound_event, sound_conf = models.sound.detect(aud) if aud else (None, None)
    timings["audio_ms"] = (time.time() - t) * 1000

    # choose question
    q = (question or "").strip() or (asr_text or "").strip()
    if not q:
        q = "Describe what you detect."

    # -------- Fusion --------
    t = time.time()
    fused = fusion.fuse(img, aud, q)
    timings["fusion_ms"] = (time.time() - t) * 1000

    evidence = Evidence(
        objects=[EvidenceObject(**o) for o in objects],
        ocr_text=ocr_text,
        ocr_confidence=ocr_conf,
        asr_text=asr_text,
        sound_event=sound_event,
        sound_confidence=sound_conf,
        timings_ms=timings,
    )

    # -------- Reasoning --------
    t = time.time()
    answer, conf, debug = llm.generate_answer(mode=mode, question=q, evidence=evidence, fused=fused)
    timings["llm_ms"] = (time.time() - t) * 1000

    # -------- TTS (local) --------
    tts_path = None
    if mode in ("blind", "student") and answer:
        t = time.time()
        tts_path = tts.speak_to_file(answer)
        timings["tts_ms"] = (time.time() - t) * 1000

    timings["total_ms"] = (time.time() - t0) * 1000
    evidence.timings_ms = timings

    return AnalyzeResponse(
        mode=mode,
        question=q,
        answer=answer,
        confidence=float(conf),
        evidence=evidence,
        tts_audio_path=tts_path,
        debug=debug,
    )