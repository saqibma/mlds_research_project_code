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
    enc_channels:   int   = 16   # C_l at encoder level
    bottle_channels: int  = 32   # C_l at bottleneck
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

    # ── Evaluation ────────────────────────────────────────────────────────────
    n_samples:   int = 100   # paper generates 100 surfaces per day (Section 6.2.2)
    plot_every:  int = 50    # epoch interval for diagnostic surface plots
