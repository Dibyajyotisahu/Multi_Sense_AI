from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class EvidenceObject(BaseModel):
    label: str
    confidence: float
    bbox: Optional[List[float]] = None  # [x1,y1,x2,y2] if available

class Evidence(BaseModel):
    objects: List[EvidenceObject] = Field(default_factory=list)
    ocr_text: Optional[str] = None
    ocr_confidence: Optional[float] = None
    sound_event: Optional[str] = None
    sound_confidence: Optional[float] = None
    asr_text: Optional[str] = None
    timings_ms: Dict[str, float] = Field(default_factory=dict)

class AnalyzeResponse(BaseModel):
    mode: str
    question: str
    answer: str
    confidence: float
    evidence: Evidence
    tts_audio_path: Optional[str] = None
    debug: Dict[str, Any] = Field(default_factory=dict)