from app.fusion.imagebind_adapter import ImageBindAdapter
from app.fusion.cross_attention import CrossAttentionFusion

class FusionEngine:
    def __init__(self, models, dim: int = 512):
        self.models = models
        self.adapter = ImageBindAdapter(dim=dim)
        self.fuser = CrossAttentionFusion(dim=dim, heads=8)

    def fuse(self, image, audio, question: str):
        embs = self.adapter.embed_all(image, audio, question)
        fused = self.fuser(embs["text"], embs["image"], embs["audio"])
        return fused.detach()