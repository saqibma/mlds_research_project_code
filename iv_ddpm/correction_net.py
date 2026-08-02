"""
Stage-2 PINN-style correction network.

Research question
──────────────────
Can a lightweight, physics-informed correction network improve the
financial consistency of DDPM-generated IV surfaces — no-arbitrage
compliance and higher-order distributional realism (kurtosis) — without
materially degrading forecast accuracy (MAPE)?

Design
──────
The DDPM (Stage 1) is treated as a fixed, frozen surface generator.
CorrectionNet learns a *residual* map

    σ_corrected = σ_raw + Δ(σ_raw, c),     |Δ| ≤ max_residual

applied post-hoc to every DDPM sample.  Three considerations motivate the
residual + bounded-Δ design rather than a full repaint network:

  1.  The DDPM already achieves MAPE 2.6661 % (vs paper 3.0026 %) and zero
      mean arbitrage penalty — there is little raw accuracy to gain and a
      real risk of losing it with an unconstrained network.
  2.  Bounding |Δ| ≤ max_residual is the actual "physics-informed" design
      choice here: it encodes the prior that any correction should be a
      local nudge, not a redrawn surface, which keeps the network close
      to the validated Stage-1 baseline by construction.
  3.  Training operates on *cached* DDPM outputs (no re-sampling inside
      the correction-network training loop), so iterating on λ-weights is
      cheap — seconds per epoch rather than the minutes/hours a full
      diffusion sampling pass would cost.

Loss
────
    L = λ_fidelity · MSE(σ_corrected, σ_real)
      + λ_arb       · ArbitragePenalty(σ_corrected)       [existing, IV-space]
      + λ_kurt      · KurtosisMatchingLoss(σ_corrected, σ_real)   [new]

All three terms operate directly on *denormalised* IV surfaces (raw vol
units), matching the convention already used by `ArbitragePenalties` and
`financial_utils.calculate_penalties_vectorized`.
"""

import os
import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import ArbitragePenalties
from .utils  import models_dir


# ════════════════════════════════════════════════════════════════════════════
# 1. CONFIG
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class CorrectionConfig:
    run_name:        str   = "iv_correction_v1"

    # ── Architecture ────────────────────────────────────────────────────────
    hidden_channels: int   = 16
    num_groups:      int   = 2
    n_scalars:       int   = 5      # must match DDPMConfig.n_scalars
    max_residual:    float = 0.01   # cap |Δ| at 1 vol point — tighter PINN prior

    # ── Training ────────────────────────────────────────────────────────────
    epochs:      int   = 500
    batch_size:  int   = 256        # large batch → stable batch-level kurtosis
    lr:          float = 1e-3
    grad_clip:   float = 1.0
    early_stop_patience: int = 60

    # ── Loss weights ────────────────────────────────────────────────────────
    lambda_fidelity: float = 10.0   # dominant term — must not sacrifice MAPE
    lambda_arb:      float = 0.05
    lambda_kurt:     float = 0.10

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ════════════════════════════════════════════════════════════════════════════
# 2. MODEL — lightweight FiLM-conditioned residual CNN (single pass, no
#    diffusion timestep: this is a static post-hoc correction, not a
#    generative model).
# ════════════════════════════════════════════════════════════════════════════

class _FiLMConvBlock(nn.Module):
    """Conv2d → GroupNorm → FiLM(c) → SiLU.  Same FiLM mechanism as the
    Stage-1 U-Net (model.py), reused here for architectural consistency."""

    def __init__(self, in_ch: int, out_ch: int, ctx_dim: int, num_groups: int = 2):
        super().__init__()
        assert out_ch % num_groups == 0, (
            f"out_ch={out_ch} must be divisible by num_groups={num_groups}"
        )
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups, out_ch)
        self.film = nn.Linear(ctx_dim, out_ch * 2)
        self.act  = nn.SiLU()

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.conv(x))
        scale, shift = self.film(ctx).chunk(2, dim=-1)        # each (B, out_ch)
        h = scale[:, :, None, None] * h + shift[:, :, None, None]
        return self.act(h)


class CorrectionNet(nn.Module):
    """
    Residual correction network.

        e_ctx = MLP(c^(k))                       ∈ R^{h}
        h     = FiLMConv(σ_raw,  e_ctx)           ∈ R^{h×9×9}
        h     = FiLMConv(h,      e_ctx)           ∈ R^{h×9×9}
        Δ     = tanh(Conv1x1(h)) · max_residual   ∈ R^{1×9×9}
        σ_out = σ_raw + Δ

    Operates directly on denormalised IV surfaces (raw vol units), not the
    log-normalised space used during Stage-1 DDPM training.
    """

    def __init__(self, cfg: CorrectionConfig):
        super().__init__()
        h = cfg.hidden_channels
        self.ctx_mlp = nn.Sequential(
            nn.Linear(cfg.n_scalars, h * 2),
            nn.SiLU(),
            nn.Linear(h * 2, h),
        )
        self.block1   = _FiLMConvBlock(1, h, h, cfg.num_groups)
        self.block2   = _FiLMConvBlock(h, h, h, cfg.num_groups)
        self.out_conv = nn.Conv2d(h, 1, kernel_size=1)
        self.max_residual = cfg.max_residual

    def forward(self, surf_raw: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """
        surf_raw : (B, 1, 9, 9)   DDPM-generated IV surface, denormalised
        scalars  : (B, n_scalars) conditioning vector c^(k)
        returns  : (B, 1, 9, 9)   corrected IV surface
        """
        ctx   = self.ctx_mlp(scalars)
        h     = self.block1(surf_raw, ctx)
        h     = self.block2(h, ctx)
        delta = torch.tanh(self.out_conv(h)) * self.max_residual
        return surf_raw + delta

    def predict_delta(self, surf_raw: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Returns only Δ (useful for diagnostics — how much did we correct?)."""
        ctx = self.ctx_mlp(scalars)
        h   = self.block1(surf_raw, ctx)
        h   = self.block2(h, ctx)
        return torch.tanh(self.out_conv(h)) * self.max_residual


# ════════════════════════════════════════════════════════════════════════════
# 3. KURTOSIS-MATCHING LOSS  (batch-level, per grid point)
# ════════════════════════════════════════════════════════════════════════════

def batch_excess_kurtosis(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Fisher excess kurtosis across the batch dimension, computed independently
    at every grid cell.

        κ(m,τ) = E[((x − μ)/s)⁴] − 3      (excess / Fisher convention)

    x : (B, 1, 9, 9)  →  returns (1, 1, 9, 9)

    Note: this requires a reasonably large batch (≥ ~100) for the 4th
    standardised moment to be a stable estimate; small batches give a noisy
    target and an unreliable gradient.  Use CorrectionConfig.batch_size=256
    or larger.
    """
    mu = x.mean(dim=0, keepdim=True)
    sd = x.std(dim=0, keepdim=True) + eps
    z  = (x - mu) / sd
    return (z ** 4).mean(dim=0, keepdim=True) - 3.0


class KurtosisMatchingLoss(nn.Module):
    """
    Penalises the squared difference between the batch-level excess kurtosis
    of corrected vs. real surfaces, at every grid point.  Directly targets
    the empirically diagnosed weakness (Section 6f): platykurtic ATM,
    leptokurtic OTM/ITM.
    """
    def forward(self, corrected: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        k_corr = batch_excess_kurtosis(corrected)
        k_real = batch_excess_kurtosis(real)
        return F.mse_loss(k_corr, k_real)


# ════════════════════════════════════════════════════════════════════════════
# 4. COMBINED LOSS
# ════════════════════════════════════════════════════════════════════════════

class CorrectionLoss(nn.Module):
    """
    L = λ_fidelity · MSE(corrected, real)
      + λ_arb       · mean(ArbitragePenalty(corrected))
      + λ_kurt      · KurtosisMatchingLoss(corrected, real)

    All terms operate on denormalised IV surfaces.
    """
    def __init__(self, cfg: CorrectionConfig, ttm_grid: np.ndarray, device: str):
        super().__init__()
        self.cfg  = cfg
        self.arb  = ArbitragePenalties(device, ttm_grid).to(device)
        self.kurt = KurtosisMatchingLoss()

    def forward(self, corrected: torch.Tensor, real: torch.Tensor):
        fidelity      = F.mse_loss(corrected, real)
        smile_p, ttm_p = self.arb(corrected)
        arb           = (smile_p + ttm_p).mean()
        kurt          = self.kurt(corrected, real)

        total = (self.cfg.lambda_fidelity * fidelity
                 + self.cfg.lambda_arb     * arb
                 + self.cfg.lambda_kurt    * kurt)

        return total, {
            "fidelity":  fidelity.item(),
            "arbitrage": arb.item(),
            "kurtosis":  kurt.item(),
        }


# ════════════════════════════════════════════════════════════════════════════
# 5. CACHING — run the frozen Stage-1 DDPM once over a dataloader and store
#    (generated, real, scalars) in DENORMALISED space for fast correction-
#    network training. No diffusion sampling happens after this point.
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def cache_ddpm_surfaces(eval_trainer, dataloader, norm_stats,
                        n_samples: int, device: str,
                        cache_path: str = None, desc: str = "Caching"):
    """
    Parameters
    ----------
    eval_trainer : diffusion.Trainer  (inference-only; ema_model already loaded)
    dataloader   : yields (cond_s, cond_ema_short, cond_ema_long, cond_sc, target_s)
                   — same 5-tuple convention as Trainer.one_epoch / Section 5.
    norm_stats   : dict {'mean': (9,9), 'std': (9,9)}  — for denormalisation
    n_samples    : DDPM samples averaged per day to form the cached mean surface.
                   Must match the n_samples used at test time (or at least be
                   of similar scale) to avoid train/test distribution mismatch.
                   Use ≥50 for clean targets; the Section-5 value (100) is ideal
                   but takes longer. Do NOT apply the trained CorrectionNet to
                   individual samples — always correct the ensemble MEAN only.

    Returns
    -------
    gen_denorm     : (N, 1, 9, 9)  mean-generated IV surfaces (denormalised)
    real_denorm    : (N, 1, 9, 9)  real IV surfaces           (denormalised)
    scalars        : (N, n_scalars)
    """
    from .utils import denormalize_surface
    from tqdm import tqdm

    if cache_path and os.path.exists(cache_path):
        logging.info(f"Loading cached surfaces from {cache_path}")
        d = np.load(cache_path)
        return d["gen"], d["real"], d["scalars"]

    gen_acc, real_list, scalar_list = [], [], []

    for cond_s, cond_ema_short, cond_ema_long, cond_sc, target_s in tqdm(
        dataloader, desc=desc
    ):
        cond_s, cond_ema_short, cond_ema_long, cond_sc = (
            cond_s.to(device), cond_ema_short.to(device),
            cond_ema_long.to(device), cond_sc.to(device),
        )
        B = target_s.shape[0]
        acc = torch.zeros(B, 1, 9, 9, device=device)
        for _ in range(n_samples):
            acc += eval_trainer.sample(cond_s, cond_ema_short, cond_ema_long, cond_sc)
        mean_gen_norm = (acc / n_samples).cpu().numpy()             # (B,1,9,9) normalised

        gen_acc.append(mean_gen_norm)
        real_list.append(target_s.numpy())
        scalar_list.append(cond_sc.cpu().numpy())

    gen_norm  = np.concatenate(gen_acc,    axis=0)
    real_norm = np.concatenate(real_list,  axis=0)
    scalars   = np.concatenate(scalar_list, axis=0)

    gen_denorm  = denormalize_surface(gen_norm.squeeze(1),  norm_stats['mean'], norm_stats['std'])[:, None]
    real_denorm = denormalize_surface(real_norm.squeeze(1), norm_stats['mean'], norm_stats['std'])[:, None]

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, gen=gen_denorm, real=real_denorm, scalars=scalars)
        logging.info(f"Cached {gen_denorm.shape[0]} surfaces to {cache_path}")

    return gen_denorm, real_denorm, scalars


# ════════════════════════════════════════════════════════════════════════════
# 6. TRAINER — supervised training of CorrectionNet on cached arrays
# ════════════════════════════════════════════════════════════════════════════

class CorrectionTrainer:
    """
    Trains CorrectionNet purely on cached (generated, real, scalars) arrays.
    No diffusion sampling occurs inside `fit()` — every epoch is a handful
    of forward/backward passes through a small CNN, so this is fast
    (seconds, not hours) even on CPU.
    """

    def __init__(self, cfg: CorrectionConfig, ttm_grid: np.ndarray,
                gen_train: np.ndarray, real_train: np.ndarray, scalars_train: np.ndarray,
                gen_val:   np.ndarray, real_val:   np.ndarray, scalars_val:   np.ndarray):
        self.cfg    = cfg
        self.device = cfg.device

        self.net     = CorrectionNet(cfg).to(self.device)
        self.opt     = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.loss_fn = CorrectionLoss(cfg, ttm_grid, self.device)

        self.gen_train     = torch.tensor(gen_train,     dtype=torch.float32)
        self.real_train    = torch.tensor(real_train,    dtype=torch.float32)
        self.scalars_train = torch.tensor(scalars_train, dtype=torch.float32)

        self.gen_val     = torch.tensor(gen_val,     dtype=torch.float32, device=self.device)
        self.real_val    = torch.tensor(real_val,    dtype=torch.float32, device=self.device)
        self.scalars_val = torch.tensor(scalars_val, dtype=torch.float32, device=self.device)

    def fit(self):
        cfg = self.cfg
        n_train   = self.gen_train.shape[0]
        n_batches = max(1, n_train // cfg.batch_size)

        best_val = float("inf")
        epochs_without_improvement = 0
        train_losses, val_losses = [], []

        ckpt_dir = os.path.join(models_dir(), cfg.run_name)
        os.makedirs(ckpt_dir, exist_ok=True)

        for epoch in range(1, cfg.epochs + 1):
            self.net.train()
            perm = torch.randperm(n_train)
            ep_loss = 0.0

            for i in range(n_batches):
                idx = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
                if len(idx) < 2:
                    continue
                gen_b  = self.gen_train[idx].to(self.device)
                real_b = self.real_train[idx].to(self.device)
                sca_b  = self.scalars_train[idx].to(self.device)

                corrected = self.net(gen_b, sca_b)
                loss, _   = self.loss_fn(corrected, real_b)

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                self.opt.step()
                ep_loss += loss.item()

            tr_loss = ep_loss / n_batches
            train_losses.append(tr_loss)

            self.net.eval()
            with torch.no_grad():
                corrected_val   = self.net(self.gen_val, self.scalars_val)
                va_loss, va_comps = self.loss_fn(corrected_val, self.real_val)
                va_loss = va_loss.item()
            val_losses.append(va_loss)

            logging.info(
                f"[Correction] Epoch {epoch}/{cfg.epochs} | "
                f"Train {tr_loss:.5f} | Val {va_loss:.5f} | "
                f"fid {va_comps['fidelity']:.5f} | "
                f"arb {va_comps['arbitrage']:.5f} | "
                f"kurt {va_comps['kurtosis']:.5f}"
            )

            if va_loss < best_val:
                best_val = va_loss
                epochs_without_improvement = 0
                torch.save(self.net.state_dict(),
                          os.path.join(ckpt_dir, "best_correction.pt"))
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= cfg.early_stop_patience:
                    logging.info(f"[Correction] Early stopping at epoch {epoch}")
                    break

        return best_val, train_losses, val_losses


# ════════════════════════════════════════════════════════════════════════════
# 7. EVALUATION HELPERS — apply trained correction to (ensembles of)
#    denormalised surfaces and recompute the standard metric suite.
# ════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def apply_correction(net: CorrectionNet, surf_denorm: np.ndarray,
                     scalars: np.ndarray, device: str,
                     batch_size: int = 512) -> np.ndarray:
    """
    Applies a trained CorrectionNet to an array of denormalised IV surfaces.

    surf_denorm : (..., 1, 9, 9)  — any leading shape, e.g. (n_test, 1, 9, 9)
                  or (n_samples, n_test, 1, 9, 9) for a full ensemble.
    scalars     : matching leading shape (..., n_scalars)

    Returns corrected surfaces with the same leading shape.
    """
    net.eval()
    orig_shape = surf_denorm.shape
    flat_surf  = surf_denorm.reshape(-1, 1, 9, 9)
    flat_sca   = scalars.reshape(-1, scalars.shape[-1])

    out_chunks = []
    for i in range(0, flat_surf.shape[0], batch_size):
        s = torch.tensor(flat_surf[i:i + batch_size], dtype=torch.float32, device=device)
        c = torch.tensor(flat_sca[i:i + batch_size],  dtype=torch.float32, device=device)
        out_chunks.append(net(s, c).cpu().numpy())

    corrected = np.concatenate(out_chunks, axis=0)
    return corrected.reshape(orig_shape)


def evaluate_correction(mean_pred_denorm: np.ndarray, true_denorm: np.ndarray,
                        m_grid: np.ndarray, ttm_grid: np.ndarray,
                        P_T: np.ndarray, P_K: np.ndarray, PB_K: np.ndarray) -> dict:
    """
    Mirrors the metric definitions used in Section 5 evaluation, operating
    directly on already-denormalised arrays (avoids a redundant
    normalise/denormalise round trip).

    Returns dict{'mape': float, 'arbitrage': float}
    """
    from .financial_utils import calculate_penalties_vectorized

    eps  = 1e-9
    mape = 100.0 * np.mean(
        np.abs(mean_pred_denorm - true_denorm) / (np.abs(true_denorm) + eps)
    )
    _, _, _, penalties = calculate_penalties_vectorized(
        np.squeeze(mean_pred_denorm, axis=1) if mean_pred_denorm.ndim == 4 else mean_pred_denorm,
        m_grid, ttm_grid, P_T, P_K, PB_K
    )
    return {"mape": float(mape), "arbitrage": float(np.mean(penalties))}