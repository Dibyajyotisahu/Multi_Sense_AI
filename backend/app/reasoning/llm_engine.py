from app.reasoning.prompt_templates import grounded_prompt

class LLMEngine:
    """
    Offline local reasoning:
    Creates a grounded answer directly from evidence.
    (Hackathon-safe, no paid API, no internet dependency.)
    """

    def __init__(self, models):
        self.models = models

    def _confidence(self, evidence) -> float:
        score = 0.5
        if evidence.objects:
            score += 0.2
        if evidence.ocr_text:
            score += 0.15
        if evidence.sound_event:
            score += 0.15
        return min(score, 0.95)

    def generate_answer(self, mode: str, question: str, evidence, fused):
        objs = [o.label for o in evidence.objects]

        # Deaf Assist
        if mode == "deaf":
            if evidence.sound_event:
                answer = f"⚠️ Alert: Detected sound **{evidence.sound_event}** (confidence {evidence.sound_confidence:.2f})."
            else:
                answer = "No strong environmental sound detected. Try a clearer audio sample."
            conf = self._confidence(evidence)
            dbg = {"prompt_preview": grounded_prompt(mode, question, objs, evidence.ocr_text, evidence.sound_event, evidence.asr_text)}
            return answer, conf, dbg

        # Blind / Student Assist
        parts = []

        if objs:
            parts.append(f"I can see: {', '.join(objs[:6])}.")
        if evidence.ocr_text:
            parts.append(f"Text I can read: “{evidence.ocr_text}”.")
        if evidence.sound_event:
            parts.append(f"I hear: {evidence.sound_event}.")

        if not parts:
            parts.append("I need an image and/or audio to analyze.")

        answer = " ".join(parts)
        conf = self._confidence(evidence)
        dbg = {
            "prompt_preview": grounded_prompt(mode, question, objs, evidence.ocr_text, evidence.sound_event, evidence.asr_text),
            "fusion_shape": list(getattr(fused, "shape", []))
        }
        return answer, conf, dbg