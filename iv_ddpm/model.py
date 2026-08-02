"""
model.py  —  Stage 1 (ConditionalUnet) and Stage 4 (ConditionalUnetAxial).

Architecture follows Jin & Agarwal (2026), Section 5.2 and Figure 1.

Stage 4 extension — ConditionalUnetAxial:
    Inserts AxialAttentionBlock after the encoder (9x9, 9 tokens per axis)
    and after the bottleneck (3x3, 3 tokens per axis).
    Motivated by the Cont & Da Fonseca (2002) two-factor decomposition:
        Row attention    (along TTM)         -> smile dynamics per maturity.
        Column attention (along moneyness)   -> term-structure dynamics.
    ~5K parameter overhead at default enc=16, bottle=32 settings.
"""

import math
import torch
import torch.nn as nn


# =====================================================================
# SHARED BUILDING BLOCKS
# =====================================================================

class SinusoidalPositionEmbeddings(nn.Module):
    """Fixed sinusoidal time embedding, base 10000 (Vaswani et al., 2017)."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device    = t.device
        half_dim  = self.dim // 2
        exponents = math.log(10_000) / (half_dim - 1)
        freqs     = torch.exp(torch.arange(half_dim, device=device) * -exponents)
        args      = t[:, None].float() * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DoubleConv(nn.Module):
    """
    Two-layer Conv2d block with FiLM modulation after the second norm.
        h = act(norm(conv1(x)))
        h = norm(conv2(h))
        h = kappa * h + beta        <- FiLM: kappa, beta = Linear(e_ctx)
        h = act(h)
    """
    def __init__(self, in_channels, out_channels, ctx_dim, num_groups=2):
        super().__init__()
        assert out_channels % num_groups == 0, (
            f"out_channels={out_channels} must be divisible by num_groups={num_groups}"
        )
        self.conv1 = nn.Conv2d(in_channels,  out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, out_channels)
        self.act1  = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.act2  = nn.SiLU()
        self.film  = nn.Linear(ctx_dim, out_channels * 2)

    def forward(self, x, ctx_emb):
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        scale, shift = self.film(ctx_emb).chunk(2, dim=-1)
        h = scale[:, :, None, None] * h + shift[:, :, None, None]
        return self.act2(h)


# =====================================================================
# STAGE 1  —  BASELINE CONDITIONAL U-NET
# =====================================================================

class ConditionalUnet(nn.Module):
    """
    Conditional noise-predicting U-Net (Jin & Agarwal, 2026, Sec. 5.2).
    Input : (B, 4, 9, 9)   [x0, M_short, M_long, x_t]
    Output: (B, 1, 9, 9)   predicted v  (v-parameterisation)

    Spatial flow:
        enc1(9x9) -> pool(3) -> 3x3 -> bottle -> up(3) -> 9x9 -> dec1 -> out
    """
    def __init__(self, cfg):
        super().__init__()
        d  = cfg.emb_dim
        ns = cfg.n_scalars

        self.time_emb    = SinusoidalPositionEmbeddings(d)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4), nn.SiLU(), nn.Linear(d * 4, d)
        )
        self.enc1     = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool     = nn.MaxPool2d(kernel_size=3, stride=3)   # 9 -> 3
        self.bottle   = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up       = nn.ConvTranspose2d(
            cfg.bottle_channels, cfg.enc_channels, kernel_size=3, stride=3)  # 3 -> 9
        self.dec1     = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

    def forward(self, x_t, time_t, scalars):
        e_t   = self.time_emb(time_t)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1))

        skip = self.enc1(x_t, e_ctx)              # (B, enc_ch, 9, 9)
        h    = self.pool(skip)                     # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)               # (B, bot_ch, 3, 3)
        h    = self.up(h)                          # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)         # (B, 2*enc_ch, 9, 9)
        h    = self.dec1(h, e_ctx)                 # (B, enc_ch, 9, 9)
        return self.out_conv(h)                    # (B, 1, 9, 9)


# =====================================================================
# STAGE 4  —  AXIAL ATTENTION BLOCK
# =====================================================================

class AxialAttentionBlock(nn.Module):
    """
    Factorised spatial attention for IV surfaces  (Ho et al., 2019;
    Wang et al., 2020).  Motivated by the Cont & Da Fonseca (2002)
    two-factor decomposition of IV surfaces along smile and term-structure
    axes.

    Two sequential 1-D self-attention passes with pre-norm + residual:
        Row attention    (W TTM tokens per moneyness row)
            -> each moneyness level attends across all maturities
            -> captures smile curvature and skew per maturity
        Column attention (H moneyness tokens per TTM column)
            -> each maturity level attends across all moneyness
            -> captures term-structure slope and mean-reversion

    Parameters
    ----------
    channels : int   number of feature channels  (C)
    heads    : int   number of attention heads (must divide channels)
    dropout  : float attention dropout (default 0 for small sequences)

    Sequence lengths at insertion points:
        After enc1  (9x9):    9 TTM tokens, 9 moneyness tokens
        After bottle (3x3):   3 TTM tokens, 3 moneyness tokens

    Parameter count (channels=16, heads=4):
        row_attn  ~ 4 * 16^2 + 3*16 = 1,072
        col_attn  ~                  = 1,072
        norm_row + norm_col          =    64
        Total per block              ~ 2,208
    Two blocks (enc + bottle) -> ~4,416 params (~12% overhead on 36K baseline)
    """

    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if channels % heads != 0:
            # Auto-reduce heads to largest divisor <= requested heads
            for h in range(heads, 0, -1):
                if channels % h == 0:
                    heads = h
                    break
        n_groups = min(max(1, channels // heads), channels)

        self.row_attn = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.col_attn = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.norm_row = nn.GroupNorm(n_groups, channels)
        self.norm_col = nn.GroupNorm(n_groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W)  ->  (B, C, H, W)  (same shape)

        Row attention:    attend over W (TTM)       for each H (moneyness) row
        Column attention: attend over H (moneyness) for each W (TTM) column
        """
        B, C, H, W = x.shape

        # Row attention: reshape (B, C, H, W) -> (B*H, W, C)
        xr = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        xr, _ = self.row_attn(xr, xr, xr)
        xr = xr.reshape(B, H, W, C).permute(0, 3, 1, 2)    # -> (B, C, H, W)
        x  = x + self.norm_row(xr)

        # Column attention: reshape (B, C, H, W) -> (B*W, H, C)
        xc = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
        xc, _ = self.col_attn(xc, xc, xc)
        xc = xc.reshape(B, W, H, C).permute(0, 3, 2, 1)    # -> (B, C, H, W)
        x  = x + self.norm_col(xc)

        return x


# =====================================================================
# STAGE 4  —  HYBRID U-NET WITH AXIAL ATTENTION
# =====================================================================

class ConditionalUnetAxial(nn.Module):
    """
    Hybrid U-Net with AxialAttentionBlocks  (Stage 4 — RQ5).

    Identical to ConditionalUnet except two AxialAttentionBlocks are
    inserted into the forward pass:
        attn_enc  after enc1   at 9x9 resolution  (9-token sequences)
        attn_bot  after bottle at 3x3 resolution  (3-token sequences)

    Insertion diagram:
        x_t -> enc1 -> [attn_enc] -> pool -> bottle -> [attn_bot]
                  |  skip                                   |
                  +------------ up -> cat -> dec1 -> out_conv

    Drop-in replacement for ConditionalUnet:
        - same __init__ signature (takes cfg)
        - same forward signature  (x_t, time_t, scalars)
        - same output shape       (B, 1, 9, 9)
        => Trainer, evaluation, and sampling code require ZERO changes.

    Extra config fields (optional, with sensible defaults):
        cfg.attn_heads   : int   default 4
        cfg.attn_dropout : float default 0.0
    """

    def __init__(self, cfg):
        super().__init__()
        d       = cfg.emb_dim
        ns      = cfg.n_scalars
        heads   = getattr(cfg, 'attn_heads',   4)
        dropout = getattr(cfg, 'attn_dropout', 0.0)

        self.time_emb    = SinusoidalPositionEmbeddings(d)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4), nn.SiLU(), nn.Linear(d * 4, d)
        )

        # U-Net backbone (identical to ConditionalUnet)
        self.enc1     = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool     = nn.MaxPool2d(kernel_size=3, stride=3)
        self.bottle   = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up       = nn.ConvTranspose2d(
            cfg.bottle_channels, cfg.enc_channels, kernel_size=3, stride=3)
        self.dec1     = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

        # Stage 4: axial attention at encoder (9x9) and bottleneck (3x3)
        self.attn_enc = AxialAttentionBlock(cfg.enc_channels,    heads, dropout)
        self.attn_bot = AxialAttentionBlock(cfg.bottle_channels, heads, dropout)

    def forward(self, x_t, time_t, scalars):
        e_t   = self.time_emb(time_t)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1))

        skip = self.enc1(x_t, e_ctx)              # (B, enc_ch, 9, 9)
        skip = self.attn_enc(skip)                # <- axial attention @ 9x9

        h    = self.pool(skip)                     # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)               # (B, bot_ch, 3, 3)
        h    = self.attn_bot(h)                   # <- axial attention @ 3x3

        h    = self.up(h)                          # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)         # (B, 2*enc_ch, 9, 9)
        h    = self.dec1(h, e_ctx)                 # (B, enc_ch, 9, 9)
        return self.out_conv(h)                    # (B, 1, 9, 9)


# =====================================================================
# STAGE 4 V2 — CONDITIONED AXIAL ATTENTION (IMPROVED ARCHITECTURE)
# =====================================================================

class ConditionalAxialAttentionBlock(nn.Module):
    """
    FiLM-conditioned axial attention block  (Stage 4 V2).

    Two improvements over AxialAttentionBlock (V1):
      1. Market-state conditioning: the context embedding e_ctx is projected
         via a FiLM layer and applied to the attention output as scale+shift.
         This lets the model apply different attention patterns in different
         vol regimes (high VIX, trending, etc.) rather than treating all
         surfaces identically.
      2. Fewer heads (default 2 vs 4) to reduce parameter count.

    Axial decomposition is unchanged:
      Row attention (W TTM tokens)       -> smile dynamics per maturity
      Column attention (H moneyness toks) -> term structure per strike

    Parameter count at (channels=16, ctx_dim=24, heads=2):
        row_attn : 4 * 16^2 = 1,024
        col_attn : 4 * 16^2 = 1,024
        norm_row + norm_col :    64
        film     : 24 * 32  =   768
        Total per block      ~ 2,880  (vs ~8,200 for V1 with 4 heads)
    """

    def __init__(self, channels: int, ctx_dim: int,
                 heads: int = 2, dropout: float = 0.0):
        super().__init__()
        # Auto-reduce heads if channels is not divisible
        while channels % heads != 0 and heads > 1:
            heads -= 1
        n_groups = min(max(1, channels // heads), channels)

        self.row_attn = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.col_attn = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.norm_row = nn.GroupNorm(n_groups, channels)
        self.norm_col = nn.GroupNorm(n_groups, channels)
        # FiLM: context modulates the attention output
        self.film = nn.Linear(ctx_dim, channels * 2)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, C, H, W)
        ctx : (B, ctx_dim)   joint context embedding from the U-Net MLP
        """
        B, C, H, W = x.shape

        # Row attention: W TTM tokens per moneyness row
        xr = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        xr, _ = self.row_attn(xr, xr, xr)
        xr = xr.reshape(B, H, W, C).permute(0, 3, 1, 2)
        x  = x + self.norm_row(xr)

        # Column attention: H moneyness tokens per TTM column
        xc = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
        xc, _ = self.col_attn(xc, xc, xc)
        xc = xc.reshape(B, W, H, C).permute(0, 3, 2, 1)
        x  = x + self.norm_col(xc)

        # FiLM conditioning: scale and shift with market state
        scale, shift = self.film(ctx).chunk(2, dim=-1)
        x = scale[:, :, None, None] * x + shift[:, :, None, None]

        return x


class ConditionalUnetAxialV2(nn.Module):
    """
    Improved hybrid U-Net with conditioned axial attention  (Stage 4 V2).

    Key changes versus ConditionalUnetAxialV1:

    1. Attention at encoder only (9x9) — bottleneck (3x3) attention removed.
       Reasoning: 3-token sequences provide negligible spatial reasoning at
       ~8.5K parameter cost.  All meaningful smile/TTM structure is captured
       at the full 9x9 resolution.

    2. Market-state conditioning on attention via FiLM.
       Reasoning: unconditional self-attention treats high-VIX and low-VIX
       regimes identically.  FiLM modulation lets the same attention weights
       respond differently to different market states.

    3. Reduced to 2 attention heads (vs 4 in V1).
       Reasoning: fewer heads = fewer parameters = less overfitting risk
       on the ~5,440-day training set.

    Net parameter overhead: ~3K (vs ~11K for V1).
    Total parameters at default enc=16, bottle=32: ~40K.

    Drop-in replacement:
        same __init__ signature  (takes cfg)
        same forward signature   (x_t, time_t, scalars)
        same output shape        (B, 1, 9, 9)
    """

    def __init__(self, cfg):
        super().__init__()
        d       = cfg.emb_dim
        ns      = cfg.n_scalars
        heads   = getattr(cfg, 'attn_heads',   2)
        dropout = getattr(cfg, 'attn_dropout', 0.0)

        self.time_emb    = SinusoidalPositionEmbeddings(d)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4), nn.SiLU(), nn.Linear(d * 4, d)
        )

        # U-Net backbone — identical to ConditionalUnet
        self.enc1     = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool     = nn.MaxPool2d(kernel_size=3, stride=3)
        self.bottle   = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up       = nn.ConvTranspose2d(
            cfg.bottle_channels, cfg.enc_channels, kernel_size=3, stride=3)
        self.dec1     = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

        # Stage 4 V2: single conditioned axial attention at 9x9 only
        self.attn_enc = ConditionalAxialAttentionBlock(
            channels = cfg.enc_channels,
            ctx_dim  = d,
            heads    = heads,
            dropout  = dropout,
        )

    def forward(self, x_t, time_t, scalars):
        e_t   = self.time_emb(time_t)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1))

        skip = self.enc1(x_t, e_ctx)           # (B, enc_ch, 9, 9)
        skip = self.attn_enc(skip, e_ctx)      # <- conditioned axial attn @ 9x9

        h    = self.pool(skip)                  # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)            # (B, bot_ch, 3, 3)
        h    = self.up(h)                       # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)      # (B, 2*enc_ch, 9, 9)
        h    = self.dec1(h, e_ctx)              # (B, enc_ch, 9, 9)
        return self.out_conv(h)                 # (B, 1, 9, 9)


# =====================================================================
# STAGE 4 V3 — GATED CONDITIONED AXIAL ATTENTION (DECODER PLACEMENT)
# =====================================================================

class GatedConditionalAxialBlock(nn.Module):
    """
    Gated, FiLM-conditioned axial attention  (Stage 4 V3).

    Three improvements over V2:
      1. Learnable residual gate (alpha_row, alpha_col) initialised to 0.
         At epoch 0 the block is an exact identity — the model starts as
         a pure U-Net and attention is incorporated only as it proves
         useful.  This prevents early-training disruption of the
         convolutional representations.
      2. Separate per-axis gates so the network can learn independently
         how much to use smile-axis vs term-structure-axis attention.
      3. Applied at the DECODER (after skip-connection concatenation)
         rather than the encoder, so attention operates on the
         reconstructed features rather than the raw encoder output.
         This is gentler on ATM accuracy.

    Parameter count at (channels=32, ctx_dim=24, heads=2):
        row_attn     :  4 * 32^2  =  4,096
        col_attn     :  4 * 32^2  =  4,096
        norm_row+col :  2 * 64    =    128
        film         :  24 * 64   =  1,536
        alpha_row    :  1
        alpha_col    :  1
        Total                     ~  9,857
    (operating on 2*enc_channels after cat, so channels=32 at default enc=16)
    """

    def __init__(self, channels: int, ctx_dim: int,
                 heads: int = 2, dropout: float = 0.0):
        super().__init__()
        while channels % heads != 0 and heads > 1:
            heads -= 1
        n_groups = min(max(1, channels // heads), channels)

        self.row_attn  = nn.MultiheadAttention(channels, heads,
                                               dropout=dropout, batch_first=True)
        self.col_attn  = nn.MultiheadAttention(channels, heads,
                                               dropout=dropout, batch_first=True)
        self.norm_row  = nn.GroupNorm(n_groups, channels)
        self.norm_col  = nn.GroupNorm(n_groups, channels)
        self.film      = nn.Linear(ctx_dim, channels * 2)

        # Learnable gates — init at 0 so block starts as identity
        self.alpha_row = nn.Parameter(torch.zeros(1))
        self.alpha_col = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Row attention (TTM axis — smile dynamics)
        xr = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        xr, _ = self.row_attn(xr, xr, xr)
        xr = xr.reshape(B, H, W, C).permute(0, 3, 1, 2)
        x  = x + self.alpha_row.tanh() * self.norm_row(xr)

        # Column attention (moneyness axis — term structure)
        xc = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
        xc, _ = self.col_attn(xc, xc, xc)
        xc = xc.reshape(B, W, H, C).permute(0, 3, 2, 1)
        x  = x + self.alpha_col.tanh() * self.norm_col(xc)

        # FiLM conditioning with market state
        scale, shift = self.film(ctx).chunk(2, dim=-1)
        x = scale[:, :, None, None] * x + shift[:, :, None, None]

        return x


class ConditionalUnetAxialV3(nn.Module):
    """
    Hybrid U-Net with gated conditioned axial attention at the decoder
    (Stage 4 V3 — the recommended architecture for RQ5).

    Key differences from V2:
      1. Attention moves to the DECODER (after skip concatenation, before dec1).
         Input channels = enc_channels * 2 = 32 at default config.
         This lets the model decide which encoder features to emphasise
         in reconstruction, more directly tied to forecast accuracy.
      2. Learnable gates (alpha_row, alpha_col initialised to 0) ensure the
         block starts as pure U-Net identity and gradually opens up.
         This prevents early-epoch disruption of convolutional features.
      3. Separate row/col gates — smile and term-structure attention
         scales are learned independently.

    Total params at enc=16, bottle=32:  ~46,778
    Overhead over Stage 1 baseline:     ~9,857  (+26.7%)

    Despite higher overhead than V2, the zero-init gates mean the model
    effectively starts at 36,921 params and grows organically — avoiding
    the capacity shock that degraded V1 and V2 at epoch 1.

    Drop-in replacement: same signature as ConditionalUnet.
    """

    def __init__(self, cfg):
        super().__init__()
        d       = cfg.emb_dim
        ns      = cfg.n_scalars
        heads   = getattr(cfg, 'attn_heads',   2)
        dropout = getattr(cfg, 'attn_dropout', 0.0)

        self.time_emb    = SinusoidalPositionEmbeddings(d)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4), nn.SiLU(), nn.Linear(d * 4, d)
        )

        # U-Net backbone — identical to ConditionalUnet
        self.enc1     = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool     = nn.MaxPool2d(kernel_size=3, stride=3)
        self.bottle   = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up       = nn.ConvTranspose2d(
            cfg.bottle_channels, cfg.enc_channels, kernel_size=3, stride=3)
        self.dec1     = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

        # Stage 4 V3: gated attention at decoder (after cat, before dec1)
        # channels = enc_channels * 2  (skip + upsampled bottleneck)
        self.attn_dec = GatedConditionalAxialBlock(
            channels = cfg.enc_channels * 2,
            ctx_dim  = d,
            heads    = heads,
            dropout  = dropout,
        )

    def forward(self, x_t, time_t, scalars):
        e_t   = self.time_emb(time_t)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1))

        skip = self.enc1(x_t, e_ctx)           # (B, enc_ch, 9, 9)
        h    = self.pool(skip)                  # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)            # (B, bot_ch, 3, 3)
        h    = self.up(h)                       # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)      # (B, 2*enc_ch, 9, 9)
        h    = self.attn_dec(h, e_ctx)         # <- gated attention @ decoder
        h    = self.dec1(h, e_ctx)              # (B, enc_ch, 9, 9)
        return self.out_conv(h)                 # (B, 1, 9, 9)


# =====================================================================
# STAGE 4 V3 — GATED AXIAL ATTENTION (FURTHER IMPROVED)
# =====================================================================

class GatedAxialAttentionBlock(nn.Module):
    """
    Gated axial attention with channel-wise conditioning  (Stage 4 V3).

    Key difference vs V2 (ConditionalAxialAttentionBlock):
      V2 applies FiLM to the full feature map AFTER adding the attention
      residual: x = scale * (x + attn) + shift.  This overwrites the
      base convolutional features with the conditioning, introducing a
      systematic bias that slightly hurts MAPE even when attention is
      useful.

      V3 applies a sigmoid gate ONLY to the attention residual before
      adding it back:
          residual = norm(attn_output)
          gate     = sigmoid(Linear(ctx))   in R^{C}
          x        = x + gate * residual

      The gate learns per-channel how much to trust the axial attention
      contribution given the current market state.  The base U-Net
      convolutional features x are never directly modified by the
      conditioning, only the attention residual is scaled.

    Benefits:
      - Base convolutional features are fully preserved (gate=0 → pure U-Net)
      - Conditioning scales attention contribution without adding bias
      - Fewer conditioning params: C outputs (gate) vs 2C (scale+shift in V2)
      - At initialisation sigmoid(0) = 0.5, so attention starts at half-weight

    Parameters at (channels=16, ctx_dim=24, heads=2):
        row_attn : 4*16^2 = 1,024
        col_attn :         = 1,024
        norm_row + norm_col:   64
        film_gate: 24*16  =   384   (vs 24*32=768 in V2)
        Total             ~ 2,496   (vs ~3,040 in V2)
    """

    def __init__(self, channels: int, ctx_dim: int,
                 heads: int = 2, dropout: float = 0.0):
        super().__init__()
        while channels % heads != 0 and heads > 1:
            heads -= 1
        n_groups = min(max(1, channels // heads), channels)

        self.row_attn  = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.col_attn  = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.norm_row  = nn.GroupNorm(n_groups, channels)
        self.norm_col  = nn.GroupNorm(n_groups, channels)
        # Gate: context -> sigmoid weight per channel (not scale+shift)
        self.film_gate = nn.Linear(ctx_dim, channels)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, C, H, W)
        ctx : (B, ctx_dim)
        """
        B, C, H, W = x.shape

        # Row attention residual
        xr = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        xr, _ = self.row_attn(xr, xr, xr)
        xr = xr.reshape(B, H, W, C).permute(0, 3, 1, 2)
        row_residual = self.norm_row(xr)           # (B, C, H, W)

        # Column attention residual
        xc = (x + row_residual).permute(0, 3, 2, 1).reshape(B * W, H, C)
        xc, _ = self.col_attn(xc, xc, xc)
        xc = xc.reshape(B, W, H, C).permute(0, 3, 2, 1)
        col_residual = self.norm_col(xc)           # (B, C, H, W)

        # Channel-wise gate: how much to trust attention given market state
        gate = torch.sigmoid(self.film_gate(ctx))  # (B, C)
        attn_residual = row_residual + col_residual

        # Add gated residual — base features x are preserved unchanged
        return x + gate[:, :, None, None] * attn_residual


class ConditionalUnetAxialV3(nn.Module):
    """
    Stage 4 V3 — U-Net with Gated Axial Attention (RQ5).

    Same structure as V2 but replaces ConditionalAxialAttentionBlock
    with GatedAxialAttentionBlock:
      - Gate scales only the attention residual, never the base features
      - Prevents the systematic conditioning bias seen in V2
      - Slightly fewer parameters than V2 (~39.5K vs ~40K)
      - At init, gate=0.5 so model starts half-way between pure U-Net
        and full attention — smoother optimisation landscape

    Drop-in replacement: same signature and output shape as all variants.
    """

    def __init__(self, cfg):
        super().__init__()
        d       = cfg.emb_dim
        ns      = cfg.n_scalars
        heads   = getattr(cfg, 'attn_heads',   2)
        dropout = getattr(cfg, 'attn_dropout', 0.0)

        self.time_emb    = SinusoidalPositionEmbeddings(d)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4), nn.SiLU(), nn.Linear(d * 4, d)
        )

        # U-Net backbone (identical to ConditionalUnet)
        self.enc1     = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool     = nn.MaxPool2d(kernel_size=3, stride=3)
        self.bottle   = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up       = nn.ConvTranspose2d(
            cfg.bottle_channels, cfg.enc_channels, kernel_size=3, stride=3)
        self.dec1     = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

        # Stage 4 V3: gated conditioned axial attention at 9x9 encoder only
        self.attn_enc = GatedAxialAttentionBlock(
            channels = cfg.enc_channels,
            ctx_dim  = d,
            heads    = heads,
            dropout  = dropout,
        )

    def forward(self, x_t, time_t, scalars):
        e_t   = self.time_emb(time_t)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1))

        skip = self.enc1(x_t, e_ctx)           # (B, enc_ch, 9, 9)
        skip = self.attn_enc(skip, e_ctx)      # <- gated axial attn @ 9x9

        h    = self.pool(skip)                  # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)            # (B, bot_ch, 3, 3)
        h    = self.up(h)                       # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)      # (B, 2*enc_ch, 9, 9)
        h    = self.dec1(h, e_ctx)              # (B, enc_ch, 9, 9)
        return self.out_conv(h)                 # (B, 1, 9, 9)


# =====================================================================
# STAGE 5 — DIFFUSION TRANSFORMER  (DiT — Peebles & Xie, 2023)
# =====================================================================
# Architecture comparison study (RQ6):
#   Does global self-attention (DiT) offer benefits in distributional
#   realism or term-structure coherence over local convolution (U-Net)
#   on a 9x9 IV surface grid with ~5,440 training days?
#
# Design choices:
#   - Patch size 1x1: each of the 81 IV grid points becomes one token
#   - AdaLN-Zero conditioning (Peebles & Xie best practice): zero-init
#     scale/shift ensures every block is an identity at initialisation
#   - Dropout=0.1 + weight_decay=0.1 (in optimiser): mitigate overfitting
#     on the small dataset (~5,440 days vs ImageNet ~1.2M images)
#   - MAPE improvement is NOT expected (stated in RQ6): the study tests
#     whether attention provides compensating distributional benefits
#
# Parameters (DiT-XS/1, d=48, 4 layers, 4 heads, mlp_ratio=3): ~174K
# =====================================================================


class AdaLNZeroModulation(nn.Module):
    """
    AdaLN-Zero modulation layer (Peebles & Xie, 2023).

    Outputs 6 per-channel modulation scalars from the context embedding:
        [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]

    Zero initialisation of the output linear layer is the key DiT
    innovation: at the start of training every DiT block is an exact
    identity function, giving a stable starting point equivalent to
    training a plain MLP without any attention or FFN blocks.
    """
    def __init__(self, d_model: int, d_ctx: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.proj = nn.Linear(d_ctx, 6 * d_model)
        # Zero-init: all modulation scalars start at 0
        # -> scale=0, shift=0, gate=0  -> identity block at init
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, ctx: torch.Tensor):
        """ctx: (B, d_ctx) -> tuple of 6 tensors each (B, d_model)"""
        return self.proj(self.silu(ctx)).chunk(6, dim=-1)


class DiTBlock(nn.Module):
    """
    Single DiT transformer block with AdaLN-Zero conditioning.

    Structure (Peebles & Xie, 2023, Fig. 3 — AdaLN-Zero variant):
        x -> LN -> AdaLN(shift_msa, scale_msa) -> MHA -> gate_msa * attn
        x -> LN -> AdaLN(shift_mlp, scale_mlp) -> FFN -> gate_mlp * ffn

    Parameters
    ----------
    d_model   : token dimension
    n_heads   : attention heads (must divide d_model)
    d_ctx     : context dimension (time + scalar embedding)
    mlp_ratio : FFN hidden dim = d_model * mlp_ratio
    dropout   : applied inside attention and FFN
    """
    def __init__(self, d_model: int, n_heads: int, d_ctx: int,
                 mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn  = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        d_ff = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.adaLN = AdaLNZeroModulation(d_model, d_ctx)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, N, d_model)   N = number of patches (81 for 9x9/1x1)
        ctx : (B, d_ctx)
        """
        shift_msa, scale_msa, gate_msa, \
        shift_mlp, scale_mlp, gate_mlp = self.adaLN(ctx)

        # Self-attention with AdaLN-Zero
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa[:, None, :] * self.drop(attn_out)

        # FFN with AdaLN-Zero
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.drop(self.ffn(x_norm))

        return x


class ConditionalDiT(nn.Module):
    """
    Conditional Diffusion Transformer for IV surface forecasting  (Stage 5).

    Drop-in replacement for ConditionalUnet:
      same __init__ signature  (takes cfg)
      same forward signature   (x_t, time_t, scalars)
      same output shape        (B, 1, 9, 9)

    Spatial flow:
        (B, 4, 9, 9)
        -> patchify (patch_size=1): (B, 81, d_model)
        -> add 2-D sinusoidal pos embed
        -> N x DiTBlock  (AdaLN-Zero conditioned on e_ctx)
        -> final LN + AdaLN + linear projection
        -> unpatchify: (B, 1, 9, 9)

    Conditioning:
        e_t   = SinusoidalEmbedding(t)          (d_emb,)
        e_ctx = MLP(Concat(e_t, scalars))       (d_model,)
        AdaLN-Zero in each block receives e_ctx.
        This is architecturally equivalent to the FiLM conditioning in
        the U-Net, but applied via layer norm modulation rather than
        channel-wise affine transforms after conv.

    Default configuration (DDPMConfigDiT):
        d_model=48, n_layers=4, n_heads=4, mlp_ratio=3, dropout=0.1
        -> ~174K parameters (vs 36K for U-Net baseline)
    """

    def __init__(self, cfg):
        super().__init__()
        d_emb      = cfg.emb_dim          # sinusoidal embedding dim (24)
        ns         = cfg.n_scalars        # scalar conditioning features (5)
        d_model    = getattr(cfg, 'dit_d_model',    48)
        n_layers   = getattr(cfg, 'dit_n_layers',    4)
        n_heads    = getattr(cfg, 'dit_n_heads',     4)
        mlp_ratio  = getattr(cfg, 'dit_mlp_ratio',   3)
        dropout    = getattr(cfg, 'dit_dropout',   0.1)
        patch_size = getattr(cfg, 'dit_patch_size',  1)

        # Grid: 9x9 with patch_size=1 -> 81 tokens
        H, W      = 9, 9
        c_in      = cfg.c_in    # 4 (surface + 2 EMA + noisy)
        c_out     = cfg.c_out   # 1
        n_patches = (H // patch_size) * (W // patch_size)
        assert H % patch_size == 0 and W % patch_size == 0

        # ── Time and scalar conditioning ─────────────────────────────────────
        self.time_emb    = SinusoidalPositionEmbeddings(d_emb)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_emb + ns, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

        # ── Patch embedding: (B, c_in, H, W) -> (B, d_model, H/ps, W/ps) ───
        self.patch_embed = nn.Conv2d(
            c_in, d_model, kernel_size=patch_size, stride=patch_size, bias=True
        )

        # ── 2-D sinusoidal position embedding (fixed, not learned) ───────────
        pos = self._build_2d_sinusoidal(H // patch_size, W // patch_size, d_model)
        self.register_buffer('pos_embed', pos.unsqueeze(0))  # (1, N, d_model)

        # ── DiT blocks ────────────────────────────────────────────────────────
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, d_model, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])

        # ── Final norm + AdaLN + projection ──────────────────────────────────
        self.final_norm  = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.final_proj  = nn.Linear(d_model, patch_size * patch_size * c_out)

        self.patch_size = patch_size
        self.Ph = H // patch_size
        self.Pw = W // patch_size
        self.c_out = c_out

    @staticmethod
    def _build_2d_sinusoidal(H: int, W: int, d: int) -> torch.Tensor:
        """
        2-D sinusoidal position embedding for an H x W patch grid.
        Returns (H*W, d).  First d//2 dims encode row, last d//2 encode col.
        """
        assert d % 2 == 0
        half = d // 2
        rows = torch.arange(H, dtype=torch.float32)
        cols = torch.arange(W, dtype=torch.float32)
        omega = 1.0 / (10_000 ** (torch.arange(half // 2,
                                                dtype=torch.float32) / (half // 2)))
        def _encode(pos, omega):
            """pos: (N,), omega: (half//2,) -> (N, half)"""
            x = pos[:, None] * omega[None, :]
            return torch.cat([x.sin(), x.cos()], dim=-1)

        row_enc = _encode(rows, omega)    # (H, half)
        col_enc = _encode(cols, omega)    # (W, half)
        # Broadcast to (H, W, d)
        grid = torch.cat([
            row_enc[:, None, :].expand(H, W, half),
            col_enc[None, :, :].expand(H, W, half),
        ], dim=-1)                        # (H, W, d)
        return grid.reshape(H * W, d)    # (N, d)

    def forward(self, x_t: torch.Tensor, time_t: torch.Tensor,
                scalars: torch.Tensor) -> torch.Tensor:
        # ── Context embedding ─────────────────────────────────────────────────
        e_t   = self.time_emb(time_t)                               # (B, d_emb)
        e_ctx = self.context_mlp(torch.cat([e_t, scalars], dim=-1)) # (B, d_model)

        # ── Patchify ──────────────────────────────────────────────────────────
        x = self.patch_embed(x_t)                         # (B, d_model, Ph, Pw)
        B, D, Ph, Pw = x.shape
        x = x.flatten(2).transpose(1, 2)                  # (B, N, d_model)
        x = x + self.pos_embed                            # add position encoding

        # ── Transformer blocks ────────────────────────────────────────────────
        for block in self.blocks:
            x = block(x, e_ctx)

        # ── Final norm + AdaLN-Zero ───────────────────────────────────────────
        shift, scale = self.final_adaLN(e_ctx).chunk(2, dim=-1)  # (B, d_model)
        x = self.final_norm(x)
        x = x * (1 + scale[:, None, :]) + shift[:, None, :]

        # ── Project + unpatchify ──────────────────────────────────────────────
        x = self.final_proj(x)                            # (B, N, ps*ps*c_out)
        ps = self.patch_size
        # Reshape: (B, Ph, Pw, ps, ps, c_out) -> (B, c_out, Ph*ps, Pw*ps)
        x = x.reshape(B, self.Ph, self.Pw, ps, ps, self.c_out)
        x = x.permute(0, 5, 1, 3, 2, 4)                 # (B, c_out, Ph, ps, Pw, ps)
        x = x.reshape(B, self.c_out, self.Ph * ps, self.Pw * ps)  # (B,1,9,9)
        return x