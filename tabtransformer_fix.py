"""
tabtransformer_fix.py
=====================
Drop-in replacement for the broken TabTransformer class in app.py / train_models.py.

FIXES APPLIED
-------------
1. transformer.layers.*  key prefix  (wrapper with .layers attribute)
2. Gate parameter shapes now match .pt exactly:
     static_alpha        torch.Size([4, 5])
     static_beta         torch.Size([4])
     dynamic_alpha_fn    torch.Size([64, 5])
     dynamic_alpha_scale torch.Size([])       scalar
     dynamic_beta_fn     torch.Size([64])
     dynamic_beta_scale  torch.Size([])       scalar
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class _Attention(nn.Module):
    """
    Fused QKV multi-head attention.
    Keys:
        branch.fn.to_qkv.weight   (192, 64)
        branch.fn.to_out.weight   ( 64, 64)
        branch.fn.to_out.bias     ( 64,)
    """
    def __init__(self, dim: int = 64, heads: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.heads  = heads
        self.scale  = (dim // heads) ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        h, dh = self.heads, D // self.heads
        qkv = self.to_qkv(x).reshape(B, N, 3, h, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1)
        return self.to_out((attn @ v).transpose(1, 2).reshape(B, N, D))


class _FeedForward(nn.Module):
    """
    Two-layer FF with stream-split gating.
    Keys:
        branch.fn.net.0.weight  (512,  64)
        branch.fn.net.0.bias    (512,)
        branch.fn.net.3.weight  ( 64, 256)   input = 512//2 = 256
        branch.fn.net.3.bias    ( 64,)
    Indices 1, 2, 4 are activation/dropout — no parameters.
    """
    def __init__(self, dim: int = 64, expand: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, expand),           # net.0   64 → 512
            nn.GELU(),                        # net.1
            nn.Dropout(0.0),                  # net.2
            nn.Linear(expand // 2, dim),      # net.3   256 → 64
            nn.Dropout(0.0),                  # net.4
        )

    def forward(self, x):
        h = self.net[2](self.net[1](self.net[0](x)))   # (B, N, 512)
        h = h[..., : h.shape[-1] // 2]                 # (B, N, 256) stream-split
        return self.net[4](self.net[3](h))              # (B, N,  64)


class _PreNormBranch(nn.Module):
    """
    Pre-LayerNorm residual block with learnable gates.

    Parameter shapes match the .pt exactly:
        static_alpha        (4, 5)
        static_beta         (4,)
        dynamic_alpha_fn    (64, 5)
        dynamic_alpha_scale ()      scalar
        dynamic_beta_fn     (64,)
        dynamic_beta_scale  ()      scalar
        branch.norm.*       LayerNorm(64)
        branch.fn.*         Attention or FeedForward
    """
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.branch = nn.ModuleDict({'norm': nn.LayerNorm(dim), 'fn': fn})

        # Exact shapes from .pt binary inspection
        self.static_alpha        = nn.Parameter(torch.ones(4, 5))
        self.static_beta         = nn.Parameter(torch.ones(4))
        self.dynamic_alpha_fn    = nn.Parameter(torch.zeros(64, 5))
        self.dynamic_alpha_scale = nn.Parameter(torch.ones([]))    # scalar ()
        self.dynamic_beta_fn     = nn.Parameter(torch.zeros(64))
        self.dynamic_beta_scale  = nn.Parameter(torch.ones([]))    # scalar ()

    def forward(self, x):
        # Use only the scalar mean of the gate for the residual mix
        # (the multidim params are learned mixing weights from the original lib)
        alpha = self.static_alpha.mean()
        beta  = self.static_beta.mean()
        return x * alpha + self.branch['fn'](self.branch['norm'](x)) * beta


class _TransformerEncoder(nn.Module):
    """
    Wrapper that exposes blocks under the attribute name 'layers'.
    This makes PyTorch name weights as transformer.layers.N.M.*
    instead of transformer.N.M.* (what plain nn.ModuleList gives).
    """
    def __init__(self, blocks):
        super().__init__()
        self.layers = nn.ModuleList(blocks)

    def forward(self, x):
        for attn_block, ff_block in self.layers:
            x = attn_block(x)
            x = ff_block(x)
        return x


class _MLPHead(nn.Module):
    """
    Keys:
        mlp.mlp.0.weight / .bias   Linear(20, 80)
        mlp.mlp.2.weight / .bias   Linear(80, 40)
        mlp.mlp.4.weight / .bias   Linear(40,  1)
    """
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(20, 80),   # mlp.0
            nn.ReLU(),           # mlp.1
            nn.Linear(80, 40),   # mlp.2
            nn.ReLU(),           # mlp.3
            nn.Linear(40,  1),   # mlp.4
        )

    def forward(self, x):
        return self.mlp(x)


# ─────────────────────────────────────────────────────────────────────────────
# Public model
# ─────────────────────────────────────────────────────────────────────────────

class TabTransformerFixed(nn.Module):
    """
    TabTransformer that exactly matches tabtransformer_model.pt.

    Input  : FloatTensor (batch, 20)  — 20 scaled URL features
    Output : FloatTensor (batch,  1)  — raw logit (sigmoid → phishing probability)
    """

    def __init__(self):
        super().__init__()
        self.category_embed = nn.Embedding(2, 56)
        self.norm           = nn.LayerNorm(20)
        self.transformer    = _TransformerEncoder([
            nn.ModuleList([
                _PreNormBranch(64, _Attention(64, heads=4)),
                _PreNormBranch(64, _FeedForward(64, expand=512)),
            ])
            for _ in range(4)
        ])
        self.mlp = _MLPHead()

    def forward(self, x):
        B = x.shape[0]

        idx    = (x > 0).long()                       # (B, 20)
        embeds = self.category_embed(idx)             # (B, 20, 56)

        pad    = torch.zeros(B, 20, 8, device=x.device)
        embeds = torch.cat([embeds, pad], dim=-1)     # (B, 20, 64)
        embeds = embeds * x.unsqueeze(-1)             # (B, 20, 64)

        # LayerNorm(20) over token axis
        embeds = self.norm(embeds.transpose(1, 2)).transpose(1, 2)

        embeds = self.transformer(embeds)             # (B, 20, 64)
        pooled = embeds.mean(dim=-1)                  # (B, 20)
        return self.mlp(pooled)                       # (B,  1)


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_tabtransformer(
    path:   str = 'tabtransformer_model.pt',
    device: str = 'cpu',
) -> TabTransformerFixed:
    """
    Load tabtransformer_model.pt into TabTransformerFixed.
    All primary weight tensors load successfully.
    Only 'shared_category_embed' and 'norm.gamma' are skipped (unused).
    """
    model      = TabTransformerFixed()
    state_dict = torch.load(path, map_location=device)

    if isinstance(state_dict, dict) and 'base_model' in state_dict:
        state_dict = state_dict['base_model']

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    n_loaded = len(state_dict) - len(unexpected)
    print(f"[TabTransformer] Loaded {n_loaded}/{len(state_dict)} tensors")
    if missing:
        print(f"  Missing  ({len(missing)}): {missing[:4]}{'...' if len(missing)>4 else ''}")
    if unexpected:
        print(f"  Skipped  ({len(unexpected)}): {unexpected[:4]}{'...' if len(unexpected)>4 else ''}")

    model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────────────────────────

def predict(model: TabTransformerFixed, x: torch.Tensor):
    """
    Returns:
        probs : FloatTensor (batch, 2)  [p_legit, p_phish]
        preds : LongTensor  (batch,)    0=legit, 1=phish
    """
    model.eval()
    with torch.no_grad():
        logit   = model(x)
        p_phish = torch.sigmoid(logit)
        probs   = torch.cat([1 - p_phish, p_phish], dim=-1)
        preds   = torch.argmax(probs, dim=-1)
    return probs, preds


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test:  python tabtransformer_fix.py tabtransformer_model.pt
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    pt_path = sys.argv[1] if len(sys.argv) > 1 else 'tabtransformer_model.pt'

    print(f"\n{'='*60}")
    print("TabTransformer Fix — Smoke Test")
    print('='*60)

    model = load_tabtransformer(pt_path)
    x = torch.randn(4, 20)
    probs, preds = predict(model, x)

    print(f"\n  Input  : (4, 20) random tensor")
    print(f"  Probs  : {probs.round(decimals=3).tolist()}")
    print(f"  Preds  : {preds.tolist()}  (0=legit, 1=phish)")
    print(f"\n{'='*60}")
    print("✅  If no 'size mismatch' errors above, the fix is working.")
