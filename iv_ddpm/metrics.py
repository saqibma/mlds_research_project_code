"""
Evaluation metrics.

Input contract
──────────────
`calculate_quality_metrics` and `calculate_mape_per_sample_day` both expect
their surface arguments in *normalised* space (output of the diffusion model).
Denormalisation is performed internally.  Do NOT pass already-denormalised
surfaces; that would cause a double-exponentiation and completely wrong metrics.
This was a bug in the previous evaluation script and is now enforced here.

MAPE definition (paper eq. in Section 6.1):
    MAPE(k) = (1 / N_m N_τ) Σᵢ Σⱼ |σ̂ᵢⱼ − σᵢⱼ| / σᵢⱼ
"""

import numpy as np

from .utils            import denormalize_surface
from .financial_utils  import penalty_mutau, calculate_penalties_vectorized


def calculate_quality_metrics(predicted_norm, real_norm,
                               norm_stats, m_grid, ttm_grid,
                               P_T=None, P_K=None, PB_K=None):
    """
    Compute MAPE (%) and mean arbitrage penalty on a batch of surfaces.

    Parameters
    ----------
    predicted_norm : array-like (N, [1,] 9, 9)  **normalised** predictions
    real_norm      : array-like (N, [1,] 9, 9)  **normalised** ground truth
    norm_stats     : dict{'mean': (9,9), 'std': (9,9)}
    P_T, P_K, PB_K : optional precomputed penalty matrices (saves recomputation)

    Returns
    -------
    dict{'accuracy_mape': float, 'arbitrage': float}
    """
    pred_denorm = denormalize_surface(predicted_norm, norm_stats['mean'], norm_stats['std'])
    real_denorm = denormalize_surface(real_norm,      norm_stats['mean'], norm_stats['std'])

    # Arbitrage penalty on predicted surfaces
    if P_T is None:
        P_T, P_K, PB_K = penalty_mutau(m_grid, ttm_grid)
    _, _, _, penalties = calculate_penalties_vectorized(
        pred_denorm, m_grid, ttm_grid, P_T, P_K, PB_K
    )

    # MAPE: paper eq.  100 * |σ̂ − σ| / σ  averaged over grid and batch
    eps  = 1e-9
    mape = 100.0 * np.mean(
        np.abs(pred_denorm - real_denorm) / (np.abs(real_denorm) + eps)
    )

    return {"accuracy_mape": float(mape),
            "arbitrage":     float(np.mean(penalties))}


def calculate_mape_per_sample_day(all_samples_norm, true_norm, norm_stats):
    """
    MAPE for each (sample, day) pair.

    Parameters
    ----------
    all_samples_norm : (n_samples, n_days, [1,] 9, 9)  **normalised**
    true_norm        : (n_days, [1,] 9, 9)              **normalised**
    norm_stats       : dict

    Returns
    -------
    (n_samples, n_days) MAPE array
    """
    samples_denorm = denormalize_surface(all_samples_norm, norm_stats['mean'], norm_stats['std'])
    true_denorm    = denormalize_surface(true_norm,        norm_stats['mean'], norm_stats['std'])

    # Broadcast true: (1, n_days, [1,] 9, 9)
    true_exp = true_denorm[np.newaxis]
    eps      = 1e-9
    ape      = 100.0 * np.abs(samples_denorm - true_exp) / (np.abs(true_exp) + eps)

    # Average over spatial dims; handle optional channel dim
    spatial_axes = tuple(range(2, ape.ndim))
    return ape.mean(axis=spatial_axes)   # (n_samples, n_days)


def composite_objective_score(mape: float, arbitrage: float,
                               arbitrage_threshold: float,
                               mape_tolerance: float,
                               arbitrage_weight: float = 100.0) -> float:
    """
    Scalar score for Optuna when a trial misses the strict gauntlet bounds.

    Score = mape  +  arbitrage_weight * max(0, arbitrage − threshold)

    The raw MAPE is always the primary objective; the arbitrage term adds a
    heavy penalty only when the threshold is violated.
    Note: the `mape_tolerance` parameter is accepted for API consistency but
    is not used in the return value (MAPE is never clamped to a floor here).
    """
    arb_excess = max(0.0, arbitrage - arbitrage_threshold)
    return mape + arbitrage_weight * arb_excess

def calculate_model_performance_comparison_metrics(mean_pred_denorm, true_denorm):
    """
    Compute MAE (%), MSE (%²), RMSE (%), MAPE (%) broken down by
    moneyness region × maturity bucket, matching Table 2 of Jin & Agarwal (2025).
 
    Grid layout (9×9):
        Moneyness axis (rows, idx 0–8): 0.6 … 1.4  (step 0.1)
          ATM : idx 3,4,5  (0.9, 1.0, 1.1)
          OTM : idx 6,7,8  (1.2, 1.3, 1.4)   ← OTM calls / ITM puts
          ITM : idx 0,1,2  (0.6, 0.7, 0.8)   ← ITM calls / OTM puts
 
        TTM axis (cols, idx 0–8):
          idx 0 → 1-Day  (1/252)
          idx 1 → 1-Week (1/52)
          idx 3 → 1-Month (1/12)
          idx 5 → 3-Month (1/4)
 
    Parameters
    ----------
    mean_pred_denorm : (n_test, 9, 9)  mean generated surfaces (denormalised)
    true_denorm      : (n_test, 9, 9)  real surfaces (denormalised)
 
    Returns
    -------
    pd.DataFrame  indexed by metric, columns = region×maturity + Overall
    """
    import pandas as pd
 
    eps = 1e-9
 
    # ── Index definitions ─────────────────────────────────────────────────────
    REGION_SLICES = {
        "ATM": slice(3, 6),   # moneyness 0.9–1.1
        "OTM": slice(6, 9),   # moneyness 1.2–1.4
        "ITM": slice(0, 3),   # moneyness 0.6–0.8
    }
    MATURITY_INDICES = {
        "1-Day":   0,
        "1-Week":  1,
        "1-Month": 3,
        "3-Month": 5,
    }
 
    pred = mean_pred_denorm   # (N, 9, 9)
    real = true_denorm        # (N, 9, 9)
 
    def _metrics(p, r):
        """Return dict of MAE%, MSE%², RMSE%, MAPE% for arrays p, r."""
        ae   = np.abs(p - r)
        ape  = 100.0 * ae / (np.abs(r) + eps)
        mae  = 100.0 * ae.mean()
        mse  = (100.0 * ae ** 2).mean()          # MSE in %² units (×10⁴ if IV in decimals)
        rmse = np.sqrt((ae ** 2).mean()) * 100.0
        mape = ape.mean()
        return {"MAE (%)": mae, "MSE (%²)": mse,
                "RMSE (%)": rmse, "MAPE (%)": mape}
 
    rows = {m: {} for m in ["MAE (%)", "MSE (%²)", "RMSE (%)", "MAPE (%)"]}
 
    for region, m_sl in REGION_SLICES.items():
        for mat, t_idx in MATURITY_INDICES.items():
            col   = f"{region}\n{mat}"
            p_sub = pred[:, m_sl, t_idx]   # (N, 3)
            r_sub = real[:, m_sl, t_idx]
            for metric, val in _metrics(p_sub, r_sub).items():
                rows[metric][col] = round(val, 4)
 
    # Overall (all grid points)
    for metric, val in _metrics(pred, real).items():
        rows[metric]["Overall"] = round(val, 4)
 
    return pd.DataFrame(rows).T
    
def calculate_ci_breach_rate(true_denorm, lower_denorm, upper_denorm):
    """
    Fraction of (day, grid-point) values outside the predicted 90% CI.
    A perfectly calibrated model should return ≈ 0.10.
    """
    outside = (true_denorm < lower_denorm) | (true_denorm > upper_denorm)
    return float(outside.mean())
