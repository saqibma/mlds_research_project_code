"""
Diffusion training and sampling.

Key design notes vs Jin & Agarwal (2025)
─────────────────────────────────────────
1.  V-PARAMETERISATION (kept).
    The paper predicts noise ε.  This implementation uses v-prediction
    (Salimans & Ho, 2022):  v = √ᾱ·ε − √(1−ᾱ)·x₀.
    V-prediction is often more stable for bounded data such as IV surfaces
    and is kept as a deliberate extension.  The x₀ recovery formula and
    sampling loops are adjusted accordingly.

2.  MIN-SNR CAP (fixed from previous version).
    Previous code was missing `min(SNR(t), γ)` from eq. (14).
    Now included with γ = cfg.snr_gamma (default 5, Hang et al. 2023).

3.  COSINE SCHEDULE (paper).
    Nichol & Dhariwal (2021); N = 500 diffusion steps (Table A.1).

4.  TWO λ WEIGHTS (kept as extension).
    Paper uses a single λ; we keep separate λ_smile and λ_ttm for
    more granular control of the penalty terms.

5.  `torch.autograd.set_detect_anomaly` is NOT set here.
    Enable it in the notebook only when actively debugging.
"""

import os
import copy
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from .losses import ArbitragePenalties
from .utils  import denormalize_surface_torch, models_dir


# ── Noise schedule ────────────────────────────────────────────────────────────

def get_cosine_schedule(noise_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine beta schedule (Nichol & Dhariwal, 2021)."""
    steps = noise_steps + 1
    x     = torch.linspace(0, noise_steps, steps)
    ac    = torch.cos(((x / noise_steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    ac    = ac / ac[0]
    betas = 1 - ac[1:] / ac[:-1]
    return torch.clip(betas, 1e-4, 0.9999)


# ── EMA parameter averaging ───────────────────────────────────────────────────

class EMA:
    """Exponential moving average of model parameters (β_EWMA, Table A.1)."""

    def __init__(self, beta: float = 0.995):
        self.beta = beta

    def update(self, ema_model: nn.Module, model: nn.Module):
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data = self.beta * ema_p.data + (1 - self.beta) * p.data


# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    """
    Manages training and sampling for the conditional DDPM.

    Parameters
    ----------
    model        : ConditionalUnet
    train_loader : DataLoader  (can be None for inference-only use)
    val_loader   : DataLoader  (can be None for inference-only use)
    cfg          : DDPMConfig
    norm_stats   : dict with keys 'mean', 'std'  (numpy H×W arrays)
    m_grid       : (9,) moneyness grid
    ttm_grid     : (9,) TTM grid in years
    trial        : Optuna trial object (optional)
    """

    def __init__(self, model, train_loader, val_loader, cfg,
                 norm_stats=None, m_grid=None, ttm_grid=None, trial=None):
        self.cfg          = cfg
        self.device       = cfg.device
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.trial        = trial
        self.norm_stats   = norm_stats

        # ── Model and EMA ─────────────────────────────────────────────────────
        self.model     = model.to(self.device)
        self.ema_model = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.ema       = EMA(beta=cfg.EMA_beta)

        # ── Optimiser and scheduler ───────────────────────────────────────────
        # Allow Optuna to suggest lr if a trial is provided
        lr = (trial.suggest_float("lr", 1e-5, 9e-4, log=True)
              if trial else cfg.lr)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=cfg.lr_decay_factor,   # γ_lr = 0.8 (Table A.1)
            patience=cfg.lr_patience,     # P_lr = 300 (Table A.1)
            min_lr=cfg.lr_min,            # η_min = 1e-6 (Table A.1)
        )
        self.lr_history: list = []

        # ── Diffusion schedule (cosine, N=500) ────────────────────────────────
        self.beta      = get_cosine_schedule(cfg.noise_steps).to(self.device)
        self.alpha     = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)  # ᾱ_t

        # ── Arbitrage penalties ───────────────────────────────────────────────
        if ttm_grid is not None:
            self.penalty_fn = ArbitragePenalties(self.device, ttm_grid).to(self.device)
        else:
            self.penalty_fn = None

        # Allow Optuna to tune penalty weights
        self.lambda_smile = (trial.suggest_float("lambda_smile", 1e-4, 1.0, log=True)
                             if trial else cfg.lambda_smile)
        self.lambda_ttm   = (trial.suggest_float("lambda_ttm",   1e-4, 1.0, log=True)
                             if trial else cfg.lambda_ttm)

        self.m_grid   = m_grid
        self.ttm_grid = ttm_grid

    # ── Forward diffusion (v-parameterisation) ────────────────────────────────

    def noise_surfaces(self, x0: torch.Tensor, t: torch.Tensor):
        """
        Adds noise to a clean surface x0 at timestep t.

        v-target: v = √ᾱ_t · ε − √(1−ᾱ_t) · x0
        Noised:   x_t = √ᾱ_t · x0 + √(1−ᾱ_t) · ε
        """
        sqrt_ah   = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_1mah = torch.sqrt(1.0 - self.alpha_hat[t])[:, None, None, None]
        eps       = torch.randn_like(x0)
        x_t       = sqrt_ah * x0 + sqrt_1mah * eps
        v_target  = sqrt_ah * eps - sqrt_1mah * x0
        return x_t, v_target

    def _recover_x0(self, x_t: torch.Tensor, v_pred: torch.Tensor,
                    t: torch.Tensor) -> torch.Tensor:
        """Recover x̂₀ from noisy state and predicted v."""
        sqrt_ah   = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_1mah = torch.sqrt(1.0 - self.alpha_hat[t])[:, None, None, None]
        return sqrt_ah * x_t - sqrt_1mah * v_pred

    # ── One training / validation epoch ──────────────────────────────────────

    def one_epoch(self, is_train: bool):
        loader = self.train_loader if is_train else self.val_loader
        self.model.train(is_train)

        total_losses, smile_losses, ttm_losses, grad_norms = [], [], [], []

        for batch in tqdm(loader, leave=False,
                          disable="SLURM_JOB_ID" in os.environ):
            cond_s, cond_ema_short, cond_ema_long, cond_sc, target_s = batch
            cond_s, cond_ema_short, cond_ema_long, cond_sc, target_s = (
                cond_s.to(self.device),
                cond_ema_short.to(self.device),
                cond_ema_long.to(self.device),
                cond_sc.to(self.device),
                target_s.to(self.device),
            )

            with torch.set_grad_enabled(is_train):
                B = target_s.shape[0]
                t = torch.randint(1, self.cfg.noise_steps, (B,), device=self.device)

                x_t, v_target = self.noise_surfaces(target_s, t)

                # Stacked 4-channel input: [cond, ema_short, ema_long, noisy]
                model_input = torch.cat(
                    [cond_s, cond_ema_short, cond_ema_long, x_t], dim=1
                )
                v_pred = self.model(model_input, t, cond_sc)

                # ── Simple MSE loss on v-prediction ─────────────────────────
                mse_loss = F.mse_loss(v_pred, v_target)

                # ── Arbitrage penalty on predicted x̂₀ ──────────────────────
                if self.penalty_fn is not None and self.norm_stats is not None:
                    x0_hat    = self._recover_x0(x_t, v_pred, t)
                    sigma_hat = denormalize_surface_torch(
                        x0_hat,
                        self.norm_stats['mean'],
                        self.norm_stats['std']
                    )
                    smile_p, ttm_p = self.penalty_fn(sigma_hat)  # (B,), (B,)

                    # Min-SNR weighting: min(SNR(t), γ) — eq.(14), Hang et al.2023
                    snr          = self.alpha_hat / (1.0 - self.alpha_hat + 1e-8)
                    snr_weights  = torch.clamp(snr[t], max=self.cfg.snr_gamma)  # cap at γ

                    struct_loss = (self.lambda_smile * smile_p
                                   + self.lambda_ttm  * ttm_p)
                    total_loss  = mse_loss + (snr_weights * struct_loss).mean()

                    smile_losses.append(smile_p.mean().item())
                    ttm_losses.append(ttm_p.mean().item())
                else:
                    total_loss = mse_loss

            if is_train:
                self.optimizer.zero_grad()
                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.cfg.grad_clip
                )
                # Record post-clip gradient norm for diagnostics
                g_norm = sum(
                    p.grad.data.norm(2).item() ** 2
                    for p in self.model.parameters() if p.grad is not None
                ) ** 0.5
                grad_norms.append(g_norm)

                self.optimizer.step()
                self.lr_history.append(self.optimizer.param_groups[0]['lr'])
                self.ema.update(self.ema_model, self.model)

            total_losses.append(total_loss.item())

        return (
            np.mean(total_losses),
            {"smile": np.mean(smile_losses) if smile_losses else 0.0,
             "ttm":   np.mean(ttm_losses)   if ttm_losses   else 0.0},
            grad_norms,
        )

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample(self, cond_s, cond_ema_short, cond_ema_long, scalars,
               n_steps: int = None):
        if self.cfg.sampler == 'ddim':
            return self._sample_ddim(cond_s, cond_ema_short, cond_ema_long,
                                     scalars, n_steps=n_steps or 100)
        return self._sample_ddpm(cond_s, cond_ema_short, cond_ema_long, scalars)

    def _sample_ddpm(self, cond_s, cond_ema_short, cond_ema_long, scalars):
        """Full DDPM reverse-diffusion sampler (Algorithm 2 of paper)."""
        n = cond_s.shape[0]
        self.ema_model.eval()
        with torch.no_grad():
            x_t = torch.randn((n, self.cfg.c_out, 9, 9), device=self.device)
            for i in tqdm(reversed(range(1, self.cfg.noise_steps)),
                          leave=False, desc="DDPM sampling",
                          disable="SLURM_JOB_ID" in os.environ):
                t = torch.full((n,), i, device=self.device, dtype=torch.long)

                model_input = torch.cat(
                    [cond_s, cond_ema_short, cond_ema_long, x_t], dim=1
                )
                v_pred = self.ema_model(model_input, t, scalars)

                ah_t    = self.alpha_hat[t][:, None, None, None]
                ah_prev = self.alpha_hat[t - 1][:, None, None, None]
                a_t     = self.alpha[t][:, None, None, None]
                b_t     = self.beta[t][:, None, None, None]

                sqrt_ah   = torch.sqrt(ah_t)
                sqrt_1mah = torch.sqrt(1.0 - ah_t)

                x0_hat  = sqrt_ah * x_t - sqrt_1mah * v_pred
                # Posterior mean (DDPM)
                mean = (torch.sqrt(ah_prev) * b_t / (1.0 - ah_t)) * x0_hat + \
                       (torch.sqrt(a_t) * (1.0 - ah_prev) / (1.0 - ah_t)) * x_t

                var = (b_t * (1.0 - ah_prev)) / (1.0 - ah_t)
                z   = torch.randn_like(x_t) if i > 1 else torch.zeros_like(x_t)
                x_t = mean + torch.sqrt(var) * z
        return x_t

    def _sample_ddim(self, cond_s, cond_ema_short, cond_ema_long, scalars,
                     n_steps: int = 100, eta: float = 0.0):
        """Fast DDIM sampler (Song et al., 2020) — extension beyond the paper."""
        n = cond_s.shape[0]
        self.ema_model.eval()

        times      = torch.linspace(self.cfg.noise_steps - 1, 0,
                                    n_steps + 1, device=self.device)
        time_pairs = list(zip(times.int().tolist()[:-1], times.int().tolist()[1:]))

        with torch.no_grad():
            x_t = torch.randn((n, self.cfg.c_out, 9, 9), device=self.device)
            for time, time_next in tqdm(time_pairs, leave=False,
                                        desc="DDIM sampling",
                                        disable="SLURM_JOB_ID" in os.environ):
                t      = torch.full((n,), time,      device=self.device, dtype=torch.long)
                t_next = torch.full((n,), time_next, device=self.device, dtype=torch.long)

                model_input = torch.cat(
                    [cond_s, cond_ema_short, cond_ema_long, x_t], dim=1
                )
                v_pred = self.ema_model(model_input, t, scalars)

                ah_t    = self.alpha_hat[t][:, None, None, None]
                ah_next = self.alpha_hat[t_next][:, None, None, None]
                sqrt_ah   = torch.sqrt(ah_t)
                sqrt_1mah = torch.sqrt(1.0 - ah_t)

                x0_hat  = sqrt_ah * x_t - sqrt_1mah * v_pred
                eps_hat = sqrt_ah * v_pred + sqrt_1mah * x_t

                c1    = (1 - ah_t / ah_next)
                c2    = (1 - ah_next) / (1 - ah_t)
                sigma = eta * torch.sqrt(c1 * c2)
                z     = torch.randn_like(x_t) if time_next > 0 else torch.zeros_like(x_t)
                x_t   = (torch.sqrt(ah_next) * x0_hat
                         + torch.sqrt(1.0 - ah_next - sigma ** 2) * eps_hat
                         + sigma * z)
        return x_t

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(self):
        """
        Train for cfg.epochs epochs, save the best EMA model by validation loss.
        Returns the best validation loss.
        """
        import optuna  # optional; only used if self.trial is set
        from .plotting import plot_loss_curves, plot_gradient_norms, plot_lr_curve

        ckpt_dir = os.path.join(models_dir(), self.cfg.run_name)
        os.makedirs(ckpt_dir, exist_ok=True)

        self.train_losses  = []   # stored as instance attrs so callers can
        self.val_losses    = []   # access them after fit() returns
        train_losses       = self.train_losses
        val_losses         = self.val_losses
        all_grad_norms     = []
        best_val = float('inf')
        epochs_without_improvement = 0

        for epoch in range(1, self.cfg.epochs + 1):
            tr_loss, tr_comps, tr_norms = self.one_epoch(is_train=True)
            va_loss, va_comps, _        = self.one_epoch(is_train=False)

            train_losses.append(tr_loss)
            val_losses.append(va_loss)
            all_grad_norms.extend(tr_norms)

            logging.info(
                f"Epoch {epoch}/{self.cfg.epochs} | "
                f"Train {tr_loss:.4f} | Val {va_loss:.4f} | "
                f"smile {tr_comps['smile']:.4f} | ttm {tr_comps['ttm']:.4f}"
            )

            # Save best EMA model
            if va_loss < best_val:
                best_val = va_loss
                epochs_without_improvement = 0
                ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
                if self.trial is not None:
                    trial_dir = os.path.join(ckpt_dir, f"trial_{self.trial.number}")
                    os.makedirs(trial_dir, exist_ok=True)
                    ckpt_path = os.path.join(trial_dir, "best_model.pt")
                torch.save(self.ema_model.state_dict(), ckpt_path)
                logging.info(f"  → Saved best EMA model (val {best_val:.4f})")
            else:
                epochs_without_improvement += 1

            self.scheduler.step(va_loss)

            # Early stopping
            if epochs_without_improvement >= self.cfg.early_stop_patience:
                logging.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {self.cfg.early_stop_patience} epochs)"
                )
                break

            # Optuna integration
            if self.trial is not None:
                self.trial.report(va_loss, epoch)
                if self.trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

        # Save diagnostic plots
        plot_dir = os.path.join(models_dir(), "..", "results", self.cfg.run_name)
        os.makedirs(plot_dir, exist_ok=True)
        plot_loss_curves(train_losses, val_losses, plot_dir)
        plot_gradient_norms(all_grad_norms, plot_dir)
        plot_lr_curve(self.lr_history, plot_dir)

        return best_val