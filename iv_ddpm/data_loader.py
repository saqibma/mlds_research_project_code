"""
Data loading for the IV-surface DDPM.

Key fixes vs previous version
──────────────────────────────
1.  EMA surfaces are now computed in *normalised* (log-standardised) space,
    matching the paper's definition  M^(k) = α·x₀^(k) + (1−α)·M^(k−1)
    where x₀^(k) is already the standardised surface (Section 5.1).
    Previous version computed EWMAs on raw σ then normalised; since
    EWMA(log σ) ≠ log(EWMA(σ)), this produced wrong conditioning signals.

2.  The log transform no longer adds 1e-8.  IV surfaces produced by the
    vega-weighted kernel smoother are always strictly positive; a small
    safety clip (1e-6) is applied instead, which is consistent with the
    clean T⁻¹ = exp(x·s + μ) in utils.py.

3.  Scalar features are standardised by a StandardScaler fitted only on the
    training set; the scaler is serialised alongside the surface stats so
    evaluation is fully reproducible.
"""

import os
import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from .financial_utils import penalty_mutau
from .utils            import models_dir, resolve_model_paths


# ── Dataset ───────────────────────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    """
    Produces (condition_day_k, target_day_k+1) pairs.

    __getitem__(idx) returns:
        cond_surface      : x₀^(k)       (1, 9, 9) normalised
        cond_ema_short    : M_short^(k)   (1, 9, 9) normalised
        cond_ema_long     : M_long^(k)    (1, 9, 9) normalised
        scalars           : c^(k)         (5,)
        target_surface    : x₀^(k+1)     (1, 9, 9) normalised
    """

    def __init__(self, surfaces, ema_short, ema_long, scalars, dates):
        assert len(surfaces) == len(scalars) == len(dates), (
            "surfaces, scalars, dates must have the same first dimension"
        )
        self.surfaces  = surfaces
        self.ema_short = ema_short
        self.ema_long  = ema_long
        self.scalars   = scalars
        self.dates     = dates

    def __len__(self):
        # Last day has no next-day target
        return len(self.surfaces) - 1

    def __getitem__(self, idx):
        return (
            self.surfaces[idx],        # condition surface  x₀^(k)
            self.ema_short[idx],       # M_short^(k)
            self.ema_long[idx],        # M_long^(k)
            self.scalars[idx],         # c^(k)
            self.surfaces[idx + 1],    # target surface     x₀^(k+1)
        )


# ── Main data-loading function ────────────────────────────────────────────────

def get_dataloaders(cfg, is_evaluation: bool = False):
    """
    Load IV surfaces, scalar features, and dates; split chronologically;
    normalise; build DataLoaders.

    Two modes
    ─────────
    is_evaluation=False  (training)
        Computes normalisation stats from the training split and saves them.

    is_evaluation=True   (evaluation)
        Loads pre-saved stats; returns only the test DataLoader.

    Returns
    ───────
    train_loader, val_loader, test_loader : DataLoaders (first two are None
                                           in evaluation mode)
    norm_stats : dict{'mean': (9,9), 'std': (9,9)}
    m_grid, ttm_grid : coordinate arrays
    P_T, P_K, PB_K   : finite-difference penalty matrices
    scaler            : fitted StandardScaler for scalar features
    """
    data_path = 'data'
    try:
        all_surfaces = (np.load(os.path.join(data_path, 'iv_surfaces.npy'),
                                allow_pickle=True).astype(np.float64))
        all_scalars  = (np.load(os.path.join(data_path, 'cond_array.npy'),
                                allow_pickle=True).astype(np.float64))
        all_dates    = (np.load(os.path.join(data_path, 'dates.npy'),
                                allow_pickle=True).astype(str))
    except FileNotFoundError as e:
        logging.error("Data files not found.  Run the data-acquisition cell first.")
        raise

    n_days, H, W    = all_surfaces.shape  # (T, 9, 9)
    train_end       = int(n_days * cfg.train_split)
    val_end         = train_end + int(n_days * cfg.val_split)

    run_dir    = os.path.join(models_dir(), cfg.run_name)
    stats_path = os.path.join(run_dir, "surface_stats.npz")

    # ── Normalisation stats ───────────────────────────────────────────────────
    if is_evaluation:
        _, sp = resolve_model_paths(cfg.run_name)
        if sp:
            stats_path = sp
        sf = np.load(stats_path)
        mean_log = sf['mean']
        std_log  = sf['std']
        logging.info(f"Loaded normalisation stats from {stats_path}")
    else:
        # Clip to guard against any near-zero edge values after kernel smoothing
        train_surfaces = np.clip(all_surfaces[:train_end], 1e-6, None)
        log_train      = np.log(train_surfaces)
        mean_log       = log_train.mean(axis=0)                    # (9, 9)
        std_log        = log_train.std(axis=0)
        std_log[std_log < 1e-8] = 1.0                             # avoid div-by-zero
        os.makedirs(run_dir, exist_ok=True)
        np.savez(stats_path, mean=mean_log, std=std_log)
        logging.info(f"Saved normalisation stats to {stats_path}")

    norm_stats = {'mean': mean_log, 'std': std_log}

    # ── Normalise all surfaces: x = (log σ − μ) / s ──────────────────────────
    log_surfaces  = np.log(np.clip(all_surfaces, 1e-6, None))
    surfaces_norm = (log_surfaces - mean_log) / std_log            # (T, 9, 9)

    # ── Compute EWMA conditioning surfaces IN NORMALISED SPACE ───────────────
    # Paper Section 5.1:  M^(k) = α·x₀^(k) + (1−α)·M^(k−1)
    # where x₀^(k) is the *standardised* surface.
    # span=5  → α ≈ 0.3333  (α_short, Table A.1)
    # span=20 → α ≈ 0.0952  (α_long,  Table A.1)
    surf_flat_norm   = surfaces_norm.reshape(n_days, H * W)
    df_norm          = pd.DataFrame(surf_flat_norm)
    ema_short_norm   = df_norm.ewm(span=5,  adjust=False).mean().values.reshape(n_days, H, W)
    ema_long_norm    = df_norm.ewm(span=20, adjust=False).mean().values.reshape(n_days, H, W)

    # ── Convert to tensors: unsqueeze channel dim ─────────────────────────────
    def to_tensor(arr):
        return torch.from_numpy(arr).float().unsqueeze(1)   # (T, 1, 9, 9)

    T_surf      = to_tensor(surfaces_norm)
    T_ema_short = to_tensor(ema_short_norm)
    T_ema_long  = to_tensor(ema_long_norm)

    # ── Scalar features: fit StandardScaler on train only ────────────────────
    scaler = StandardScaler()
    scaler.fit(all_scalars[:train_end])

    train_sc = torch.from_numpy(scaler.transform(all_scalars[:train_end])).float()
    val_sc   = torch.from_numpy(scaler.transform(all_scalars[train_end:val_end])).float()
    test_sc  = torch.from_numpy(scaler.transform(all_scalars[val_end:])).float()

    # ── Arbitrage penalty matrices (fixed grid; computed once) ────────────────
    m_grid   = np.linspace(0.6, 1.4, 9)
    ttm_grid = np.array([1/252, 1/52, 2/52, 1/12, 1/6, 1/4, 1/2, 3/4, 1])
    P_T, P_K, PB_K = penalty_mutau(m_grid, ttm_grid)

    # ── Test dataset (always needed) ──────────────────────────────────────────
    test_ds = TimeSeriesDataset(
        T_surf[val_end:],
        T_ema_short[val_end:],
        T_ema_long[val_end:],
        test_sc,
        all_dates[val_end:],
    )
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    if is_evaluation:
        return None, None, test_loader, norm_stats, m_grid, ttm_grid, P_T, P_K, PB_K, scaler

    # ── Train / validation datasets ───────────────────────────────────────────
    train_ds = TimeSeriesDataset(
        T_surf[:train_end],
        T_ema_short[:train_end],
        T_ema_long[:train_end],
        train_sc,
        all_dates[:train_end],
    )
    val_ds = TimeSeriesDataset(
        T_surf[train_end:val_end],
        T_ema_short[train_end:val_end],
        T_ema_long[train_end:val_end],
        val_sc,
        all_dates[train_end:val_end],
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False)

    return (train_loader, val_loader, test_loader,
            norm_stats, m_grid, ttm_grid, P_T, P_K, PB_K, scaler)
