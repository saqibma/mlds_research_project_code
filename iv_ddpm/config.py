"""
Configuration dataclass for the IV-surface DDPM.
All default values are taken directly from Jin & Agarwal (2025), Table A.1,
unless marked [extension] to indicate a departure from or addition to the paper.
"""

from dataclasses import dataclass, field
import torch


@dataclass
class DDPMConfig:
    # ── Run identity ─────────────────────────────────────────────────────────
    run_name: str   = "iv_ddpm"
    seed:     int   = 42
    device:   str   = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # ── U-Net architecture ────────────────────────────────────────────────────
    # c_in = 4 channels stacked along the channel axis:
    #   [x0^(k), M_short^(k), M_long^(k), x_t^(k+1)]  (Section 5.2)
    c_in:           int   = 4
    c_out:          int   = 1    # predicted v (v-parameterisation, see diffusion.py)
    n_scalars:      int   = 5    # dim(c^(k)): [m^S_r, m^L_r, m^S_σ, m^L_σ, r_vix]
    enc_channels:   int   = 16   # C_l at encoder level   (Table A.1 / Stage 1 best config)
    bottle_channels: int  = 32   # C_l at bottleneck      (Table A.1 / Stage 1 best config)
    # d_emb = 24 (Table A.1): sinusoidal time-embedding dimension
    emb_dim:        int   = 24

    # ── Diffusion schedule ────────────────────────────────────────────────────
    noise_steps:  int   = 500    # N  (Table A.1)
    EMA_beta:     float = 0.995  # β_EWMA (Table A.1)
    sampler:      str   = "ddpm" # [extension] 'ddpm' | 'ddim'
    # Min-SNR cap γ (Hang et al., 2023) — suppresses arbitrage penalty
    # at high-noise timesteps; not explicitly listed in paper but required
    # by the loss formulation in eq. (14).
    snr_gamma:    float = 5.0    # [extension default from Hang et al. 2023]

    # ── Training ──────────────────────────────────────────────────────────────
    epochs:      int   = 2000   # N_epochs (Table A.1)
    batch_size:  int   = 64     # B        (Table A.1)
    lr:          float = 3e-4   # η₀ (not in Table A.1; typical DDPM default)
    train_split: float = 0.80
    val_split:   float = 0.10

    # ── LR scheduler  (ReduceLROnPlateau, Table A.1) ─────────────────────────
    lr_decay_factor: float = 0.8    # γ_lr
    lr_patience:     int   = 300    # P_lr
    lr_min:          float = 1e-6   # η_min

    # ── Gradient clipping (Table A.1) ─────────────────────────────────────────
    grad_clip: float = 0.15   # c_grad

    # ── Arbitrage penalty weights [extension: two λs instead of paper's one] ─
    # Paper eq.(14): L_total = L_simple + λ · E[min(SNR,γ) · Φ(σ̂)]
    # Here we allow separate weights for butterfly and calendar terms.
    lambda_smile: float = 0.01
    lambda_ttm:   float = 0.01

    # ── Early stopping [extension] ───────────────────────────────────────────
    early_stop_patience: int = 400   # stop after N epochs with no val improvement
    n_samples:   int = 100   # paper generates 100 surfaces per day (Section 6.2.2)
    plot_every:  int = 50    # epoch interval for diagnostic surface plots


@dataclass
class DDPMConfigAxial(DDPMConfig):
    """
    Stage 4 config — Hybrid U-Net with Axial Attention (RQ5).

    Inherits all Stage 1 defaults.  Only the run_name and axial-attention
    parameters change.  Every other hyperparameter is identical to the
    Stage 1 baseline, ensuring a matched ablation that isolates the pure
    attention contribution.
    """
    run_name:      str   = "iv_ddpm_axial_v3"

    # attn_heads=2: divides enc_channels=16 cleanly (head_dim=8),
    # halves param count vs V1's 4 heads.
    attn_heads:   int   = 2
    attn_dropout: float = 0.0


@dataclass
class DDPMConfigDiT(DDPMConfig):
    """
    Stage 5 config — Diffusion Transformer (RQ6).

    Architecture comparison study: tests whether global self-attention
    (DiT) offers benefits in distributional realism or term-structure
    coherence over local convolution (U-Net baseline) on the 9x9 IV grid.

    MAPE improvement is NOT expected (~5,440 training days vs ImageNet-scale
    DiT training). The study characterises inductive bias tradeoffs between
    convolutional and attention-based diffusion architectures.

    Regularisation:
      dit_dropout=0.1 and weight_decay=0.1 (set in Trainer via cfg)
      to mitigate overfitting from the higher parameter count.
      early_stop_patience reduced to 200 since DiT converges faster.

    Parameters (d=48, 4 layers, 4 heads, mlp_ratio=3): ~174K
    """
    run_name:      str   = "iv_ddpm_dit"

    # ── DiT architecture ──────────────────────────────────────────────────────
    dit_d_model:    int   = 48    # token/embedding dimension
    dit_n_layers:   int   = 4     # number of transformer blocks
    dit_n_heads:    int   = 4     # attention heads (head_dim = 48/4 = 12)
    dit_mlp_ratio:  int   = 3     # FFN hidden = d_model * mlp_ratio = 144
    dit_dropout:    float = 0.1   # attention + FFN dropout
    dit_patch_size: int   = 1     # 1x1 patches -> 81 tokens from 9x9 grid

    # ── Regularisation overrides ──────────────────────────────────────────────
    # weight_decay is passed to AdamW in Trainer; override from DDPMConfig
    weight_decay:          float = 0.10   # was 0.0 in DDPMConfig
    early_stop_patience:   int   = 200    # reduced from 400 — DiT needs less