"""
model.py — UTAE: U-Net with Temporal Attention Encoder

Reference: Garnot & Landrieu, ICCV 2021 — https://arxiv.org/abs/2107.07458
Adapted for bi-weekly Sentinel-1 time series and binary deforestation segmentation.

Input:  x [B, T, 3, H, W], doys [B, T]
Output: logits [B, 1, H, W]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNGELU(nn.Module):
    """Conv 3x3 -> BN -> GELU, repeated twice."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),  # bias=False: BN has its own beta
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    """ConvTranspose2d x2 -> cat(x, skip) -> ConvBNGELU."""

    def __init__(self, in_c: int, skip_c: int, out_c: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_c, in_c, kernel_size=2, stride=2)
        self.conv = ConvBNGELU(in_c + skip_c, out_c)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            # handles odd spatial dims (uncommon with patch_size=128 but possible on small tiles)
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class PositionalEncoding(nn.Module):
    """Learned day-of-year embedding. doys [B, T] -> [B, T, d_model]."""

    def __init__(self, d_model: int, max_doy: int = 366):
        super().__init__()
        # index 0 reserved as padding; valid DOYs are 1-366
        self.emb = nn.Embedding(max_doy + 1, d_model, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, doys: torch.Tensor) -> torch.Tensor:
        return self.emb(doys)   # [B, T] -> [B, T, d_model]


class LTAE2d(nn.Module):
    """
    Lightweight Temporal Attention Encoder (Garnot & Landrieu 2021).

    Keys are derived from the spatial average of features, so attention weights
    [B, T, n_heads] are shared across all H x W positions — O(T*C) instead of O(T*H*W*C).
    A single learned master query per head replaces the per-token queries of standard attention.
    """

    def __init__(
        self,
        in_channels: int,
        n_heads:     int   = 16,
        d_k:         int   = 4,
        d_pos:       int   = 32,
        dropout:     float = 0.1,
    ):
        super().__init__()
        assert in_channels % n_heads == 0
        self.n_heads    = n_heads
        self.d_k        = d_k
        self.c_per_head = in_channels // n_heads

        self.fc_k     = nn.Linear(in_channels + d_pos, n_heads * d_k)
        self.master_q = nn.Parameter(torch.randn(n_heads, d_k) * 0.02)
        self.dropout  = nn.Dropout(dropout)
        self.scale    = math.sqrt(d_k)
        self.norm     = nn.GroupNorm(n_heads, in_channels)

    def forward(self, x: torch.Tensor, pos_enc: torch.Tensor):
        # x: [B, T, C, H, W]   pos_enc: [B, T, d_pos]
        B, T, C, H, W = x.shape

        x_avg = x.mean(dim=(-2, -1))                                   # [B, T, C]
        K     = self.fc_k(torch.cat([x_avg, pos_enc], dim=-1))         # [B, T, n_heads*d_k]
        K     = K.reshape(B, T, self.n_heads, self.d_k)

        Q      = self.master_q.unsqueeze(0).unsqueeze(0)                # [1, 1, n_heads, d_k]
        scores = (Q * K).sum(dim=-1) / self.scale                       # [B, T, n_heads]
        attn   = self.dropout(F.softmax(scores, dim=1))                 # [B, T, n_heads]

        x_h = x.reshape(B, T, self.n_heads, self.c_per_head, H, W)
        x_h = x_h.permute(0, 2, 1, 3, 4, 5)                           # [B, n_heads, T, c/h, H, W]
        w   = attn.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        out = (w * x_h).sum(dim=2).reshape(B, C, H, W)

        return self.norm(out), attn   # [B, C, H, W], [B, T, n_heads]


class UTAE(nn.Module):
    """
    U-Net with Temporal Attention Encoder for Sentinel-1 time series.

    Shared-weight CNN encoder processes all T timesteps (stacked as B*T).
    LTAE at the bottleneck collapses T into one feature map and returns attention weights.
    Those weights re-aggregate encoder skips at every decoder level, so temporal focus
    ("when did the change happen") is propagated across all spatial scales.
    """

    def __init__(
        self,
        in_channels:    int   = 3,
        encoder_widths: list  = None,
        decoder_widths: list  = None,
        n_heads:        int   = 16,
        d_k:            int   = 4,
        d_pos:          int   = 32,
        dropout:        float = 0.1,
    ):
        super().__init__()
        encoder_widths = encoder_widths or [64, 128, 256, 512]
        decoder_widths = decoder_widths or [256, 128, 64]

        assert len(decoder_widths) == len(encoder_widths) - 1
        assert all(w % n_heads == 0 for w in encoder_widths)

        self.n_heads        = n_heads
        self.encoder_widths = encoder_widths
        self.decoder_widths = decoder_widths

        self.pos_enc = PositionalEncoding(d_pos)

        widths = [in_channels] + encoder_widths
        self.enc_blocks = nn.ModuleList([
            ConvBNGELU(widths[i], widths[i + 1]) for i in range(len(encoder_widths))
        ])
        self.pool = nn.MaxPool2d(2)

        self.ltae = LTAE2d(encoder_widths[-1], n_heads, d_k, d_pos, dropout)

        self.dec_blocks = nn.ModuleList()
        in_c = encoder_widths[-1]
        for i, skip_c in enumerate(reversed(encoder_widths[:-1])):
            out_c = decoder_widths[i]
            self.dec_blocks.append(UpBlock(in_c, skip_c, out_c))
            in_c = out_c

        self.head = nn.Conv2d(decoder_widths[-1], 1, kernel_size=1)

    def _encode_all(self, x: torch.Tensor) -> list:
        B, T, C, H, W = x.shape
        current    = x.reshape(B * T, C, H, W)
        skip_feats = []
        for i, block in enumerate(self.enc_blocks):
            if i > 0:
                current = self.pool(current)
            current = block(current)
            _, C_i, H_i, W_i = current.shape
            skip_feats.append(current.reshape(B, T, C_i, H_i, W_i))
        return skip_feats

    def _agregar_con_atencion(self, x: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W  = x.shape
        c_per_head      = C // self.n_heads
        x_h = x.reshape(B, T, self.n_heads, c_per_head, H, W).permute(0, 2, 1, 3, 4, 5)
        w   = attn.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return (w * x_h).sum(dim=2).reshape(B, C, H, W)

    def forward(self, x: torch.Tensor, doys: torch.Tensor) -> torch.Tensor:
        """x [B, T, 3, H, W], doys [B, T] -> logits [B, 1, H, W]"""
        pos_enc    = self.pos_enc(doys)
        skip_feats = self._encode_all(x)
        out, attn_weights = self.ltae(skip_feats[-1], pos_enc)
        for i, dec_block in enumerate(self.dec_blocks):
            skip_agg = self._agregar_con_atencion(skip_feats[-(i + 2)], attn_weights)
            out      = dec_block(out, skip_agg)
        return self.head(out)

    def forward_con_atencion(self, x: torch.Tensor, doys: torch.Tensor) -> tuple:
        """Same as forward() but also returns attention weights [B, T, n_heads]."""
        pos_enc    = self.pos_enc(doys)
        skip_feats = self._encode_all(x)
        out, attn_weights = self.ltae(skip_feats[-1], pos_enc)
        for i, dec_block in enumerate(self.dec_blocks):
            skip_agg = self._agregar_con_atencion(skip_feats[-(i + 2)], attn_weights)
            out      = dec_block(out, skip_agg)
        return self.head(out), attn_weights


def crear_utae(variante: str = 'base') -> UTAE:
    """
    Instantiate UTAE from a named config.

    ligero  ~2.3M params, ~1.2 GB VRAM (fp16, B=4)
    base    ~9.2M params, ~3.0 GB VRAM  -- recommended
    grande ~36.0M params, ~10+ GB VRAM
    """
    configs = {
        'ligero': dict(encoder_widths=[32,  64,  128, 256 ], decoder_widths=[128, 64,  32 ], n_heads=8,  d_k=8),
        'base':   dict(encoder_widths=[64,  128, 256, 512 ], decoder_widths=[256, 128, 64 ], n_heads=16, d_k=8),
        'grande': dict(encoder_widths=[128, 256, 512, 1024], decoder_widths=[512, 256, 128], n_heads=16, d_k=16),
    }
    if variante not in configs:
        raise ValueError(f"variante must be one of {list(configs.keys())}")
    return UTAE(**configs[variante])


def contar_parametros(modelo: nn.Module) -> str:
    total     = sum(p.numel() for p in modelo.parameters())
    trainable = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return f"{trainable:,} trainable / {total:,} total"


def estimar_memoria_vram(
    batch_size:     int  = 4,
    T:              int  = 54,
    H:              int  = 128,
    W:              int  = 128,
    encoder_widths: list = None,
    bytes_por_elem: int  = 2,   # 2=fp16, 4=fp32
) -> str:
    """Rough VRAM lower bound from skip connection tensors (excludes gradients and optimizer state)."""
    encoder_widths = encoder_widths or [64, 128, 256, 512]
    scale, total_bytes = 1, 0
    for w in encoder_widths:
        total_bytes += batch_size * T * w * (H // scale) * (W // scale) * bytes_por_elem
        if scale < 2 ** (len(encoder_widths) - 1):
            scale *= 2
    precision = 'fp16' if bytes_por_elem == 2 else 'fp32'
    return f"~{total_bytes / 1e9:.2f} GB VRAM (skips only, {precision}, B={batch_size}, T={T}, {H}x{W})"


if __name__ == '__main__':
    import time

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device}\n")

    B, T, C, H, W = 2, 54, 3, 128, 128
    x    = torch.randn(B, T, C, H, W, device=device)
    doys = torch.randint(1, 367, (B, T), device=device)

    for variante in ['ligero', 'base']:
        model = crear_utae(variante).to(device)
        print(f"UTAE-{variante}")
        print(f"  params : {contar_parametros(model)}")
        print(f"  vram   : {estimar_memoria_vram(B, T, H, W)}")

        model.eval()
        with torch.no_grad():
            t0     = time.time()
            logits = model(x, doys)
            t1     = time.time()

        print(f"  output : {tuple(logits.shape)}  (expected [{B}, 1, {H}, {W}])")
        print(f"  prob   : {torch.sigmoid(logits).mean().item():.4f}")
        print(f"  time   : {(t1-t0)*1000:.1f} ms")

        with torch.no_grad():
            logits2, attn = model.forward_con_atencion(x, doys)
        print(f"  attn   : {tuple(attn.shape)}  top timestep: t={attn[0,:,0].argmax().item()}")
        print()
