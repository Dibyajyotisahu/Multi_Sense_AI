import torch.nn as nn

class CrossAttentionFusion(nn.Module):
    """
    Text attends to image and audio embeddings.
    """

    def __init__(self, dim: int = 512, heads: int = 8):
        super().__init__()
        self.attn_img = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.attn_aud = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, text_tok, img_tok, aud_tok):
        # 1) text attends to image
        x1, _ = self.attn_img(text_tok, img_tok, img_tok)
        x1 = self.norm(x1 + text_tok)

        # 2) text attends to audio
        x2, _ = self.attn_aud(x1, aud_tok, aud_tok)
        x2 = self.norm(x2 + x1)

        # 3) feed-forward
        y = self.ff(x2)
        return self.norm(y + x2)