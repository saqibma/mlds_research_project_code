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


def calculate_ci_breach_rate(true_denorm, lower_denorm, upper_denorm):
    """
    Fraction of (day, grid-point) values outside the predicted 90% CI.
    A perfectly calibrated model should return ≈ 0.10.
    """
    outside = (true_denorm < lower_denorm) | (true_denorm > upper_denorm)
    return float(outside.mean())
