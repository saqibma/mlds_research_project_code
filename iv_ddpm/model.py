"""
Conditional U-Net noise predictor.

Architecture follows Jin & Agarwal (2025), Section 5.2 and Figure 1:

  1. Sinusoidal time embedding  e_t ∈ R^{d_emb}  with base 10 000 (Table A.1,
     eq. in Section 5.2 — base confirmed as 10 000 in the paper).
  2. Joint context MLP:  e_ctx = MLP( Concat(e_t, c^(k)) )
     — two linear layers with SiLU (paper's exact description).
  3. Conditional U-Net encoder–decoder with skip connections.
  4. FiLM modulation after every convolutional block:
         FiLM(F_l | e_ctx) = κ_l ⊙ F_l + β_l
     where κ_l, β_l are learned linear projections of e_ctx.
"""

import math
import torch
import torch.nn as nn


# ── Sinusoidal time embedding ─────────────────────────────────────────────────

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Fixed sinusoidal position embedding (Vaswani et al., 2017).

    e_t[2j]   = sin( t / 10000^{2j / d_emb} )
    e_t[2j+1] = cos( t / 10000^{2j / d_emb} )

    Base = 10 000  (as written in Section 5.2 of Jin & Agarwal 2025,
                    Table A.1: d_emb = 24).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        t : (B,) long tensor of diffusion timesteps

        Returns
        -------
        (B, dim) sinusoidal embedding
        """
        device   = t.device
        half_dim = self.dim // 2
        # log(10000) / (half_dim − 1)  ←  base 10 000 confirmed by paper
        exponents = math.log(10_000) / (half_dim - 1)
        freqs     = torch.exp(torch.arange(half_dim, device=device) * -exponents)
        args      = t[:, None].float() * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)   # (B, dim)


# ── FiLM-conditioned convolutional block ──────────────────────────────────────

class DoubleConv(nn.Module):
    """
    Two-layer Conv2d block with a single FiLM modulation applied after the
    second normalisation (one FiLM per block, per paper Section 5.2).

        h  = act(norm(conv1(x)))
        h  = norm(conv2(h))
        h  = κ_l ⊙ h + β_l          # FiLM
        h  = act(h)

    GroupNorm is used; num_groups must divide out_channels.
    """
    def __init__(self, in_channels: int, out_channels: int,
                 ctx_dim: int, num_groups: int = 2):
        super().__init__()
        # Ensure divisibility for GroupNorm
        assert out_channels % num_groups == 0, (
            f"out_channels={out_channels} must be divisible by num_groups={num_groups}"
        )
        self.conv1 = nn.Conv2d(in_channels,  out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, out_channels)
        self.act1  = nn.SiLU()

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.act2  = nn.SiLU()

        # FiLM projection: e_ctx → (κ_l, β_l), each ∈ R^{C_l}
        self.film = nn.Linear(ctx_dim, out_channels * 2)

    def forward(self, x: torch.Tensor, ctx_emb: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))

        # FiLM:  κ_l, β_l are learned affine functions of the context embedding
        scale, shift = self.film(ctx_emb).chunk(2, dim=-1)      # each (B, C_l)
        h = scale[:, :, None, None] * h + shift[:, :, None, None]
        return self.act2(h)


# ── Conditional U-Net ─────────────────────────────────────────────────────────

class ConditionalUnet(nn.Module):
    """
    Conditional noise-predicting U-Net (Section 5.2, Figure 1).

    Input tensor  X_in^(k) ∈ R^{4 × 9 × 9}  is constructed by the caller
    (Trainer) by stacking  [x0^(k), M_short^(k), M_long^(k), x_t^(k+1)]
    along the channel dimension.

    Architecture
    ────────────
    Encoder : DoubleConv → MaxPool(3)
    Bottleneck: DoubleConv
    Decoder : ConvTranspose(3) → cat(skip) → DoubleConv → Conv(1×1)

    Context injection
    ─────────────────
    e_t     = SinusoidalEmbeddings(t)              ∈ R^{d_emb}
    input   = Concat(e_t, c^(k))                  ∈ R^{d_emb + n_scalars}
    e_ctx   = MLP( input )                         ∈ R^{d_emb}
    FiLM applied to every DoubleConv block.
    """

    def __init__(self, cfg):
        super().__init__()
        d   = cfg.emb_dim       # 24
        ns  = cfg.n_scalars     # 5

        # ── 1. Time embedding ────────────────────────────────────────────────
        self.time_emb = SinusoidalPositionEmbeddings(d)

        # ── 2. Joint context MLP ─────────────────────────────────────────────
        # Input : Concat(e_t, c^(k))  →  R^{d + ns}
        # Two linear layers with SiLU (Section 5.2 exact description)
        self.context_mlp = nn.Sequential(
            nn.Linear(d + ns, d * 4),
            nn.SiLU(),
            nn.Linear(d * 4, d),
        )

        # ── 3. U-Net ─────────────────────────────────────────────────────────
        self.enc1    = DoubleConv(cfg.c_in,              cfg.enc_channels,    d)
        self.pool    = nn.MaxPool2d(kernel_size=3, stride=3)          # 9→3
        self.bottle  = DoubleConv(cfg.enc_channels,      cfg.bottle_channels, d)
        self.up      = nn.ConvTranspose2d(cfg.bottle_channels,
                                          cfg.enc_channels,
                                          kernel_size=3, stride=3)   # 3→9
        self.dec1    = DoubleConv(cfg.enc_channels * 2,  cfg.enc_channels,    d)
        self.out_conv = nn.Conv2d(cfg.enc_channels, cfg.c_out, kernel_size=1)

    def forward(self, x_t: torch.Tensor,
                time_t: torch.Tensor,
                scalars: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_t     : (B, 4, 9, 9)  stacked input tensor  X_in^(k)
        time_t  : (B,)           diffusion timestep indices
        scalars : (B, 5)         scalar conditioning vector c^(k)

        Returns
        -------
        (B, 1, 9, 9)  predicted v (v-parameterisation)
        """
        # Step 1: sinusoidal time embedding  e_t ∈ R^{d_emb}
        e_t = self.time_emb(time_t)                          # (B, d)

        # Step 2: joint context embedding  e_ctx = MLP(Concat(e_t, c^(k)))
        ctx_input = torch.cat([e_t, scalars], dim=-1)        # (B, d+ns)
        e_ctx     = self.context_mlp(ctx_input)              # (B, d)

        # Step 3: U-Net forward with FiLM at each block
        skip = self.enc1(x_t, e_ctx)                         # (B, enc_ch, 9, 9)
        h    = self.pool(skip)                               # (B, enc_ch, 3, 3)
        h    = self.bottle(h, e_ctx)                         # (B, bot_ch, 3, 3)
        h    = self.up(h)                                    # (B, enc_ch, 9, 9)
        h    = torch.cat([h, skip], dim=1)                   # (B, 2*enc_ch, 9, 9)
        h    = self.dec1(h, e_ctx)                           # (B, enc_ch, 9, 9)
        return self.out_conv(h)                              # (B, 1, 9, 9)
