from backend.app.fusion.imagebind_adapter import ImageBindAdapter
from backend.app.fusion.cross_attention import CrossAttentionFusion
import torch

def test_fusion_shapes():
    adapter = ImageBindAdapter(dim=512)
    fuser = CrossAttentionFusion(dim=512)

    embs = adapter.embed_all(None, None, "hello")
    fused = fuser(embs["text"], embs["image"], embs["audio"])
    assert fused.shape[-1] == 512