"""
Financial utility functions.

penalty_mutau / calculate_penalties_vectorized implement the exact
no-arbitrage checks from Jin & Agarwal (2025), eqs. (1)–(3), working in
call-price space via the normalised Black-Scholes formula (eq. in Section 2).
These are used for *evaluation* only (non-differentiable).
Differentiable training penalties live in losses.py.
"""

import numpy as np
from scipy.stats import norm


# ── Black-Scholes (normalised, r=0 unless overridden) ─────────────────────────

def bs_call_price(m: np.ndarray, tau: np.ndarray,
                  sigma: np.ndarray, r: float = 0.0) -> np.ndarray:
    """
    Normalised BS call price:  c(m,τ,σ) = N(d₁) − m·N(d₂)·e^{−rτ}
    where  m = K/S  (moneyness),  τ = TTM in years.
    """
    d1 = (-np.log(m) + tau * (r + 0.5 * sigma ** 2)) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return norm.cdf(d1) - m * norm.cdf(d2) * np.exp(-r * tau)


# ── Finite-difference penalty matrices ────────────────────────────────────────

def penalty_mutau(mu: np.ndarray, T: np.ndarray):
    """
    Build three finite-difference matrices that, when multiplied against a
    matrix of call prices, expose arbitrage violations.

    Returns
    -------
    P_T   : calendar-spread matrix  (|T| × |T|)
    P_K   : monotonicity matrix     (|mu| × |mu|)
    PB_K  : butterfly matrix        (|mu| × |mu|)
    """
    nm, nt = len(mu), len(T)
    P_T  = np.zeros((nt, nt))
    P_K  = np.zeros((nm, nm))
    PB_K = np.zeros((nm, nm))

    # Calendar: P_T encodes  w_j/Δτ − w_{j+1}/Δτ  (total-variance non-decrease)
    for j in range(nt - 1):
        P_T[j,   j  ] =  T[j] / (T[j + 1] - T[j])
        P_T[j + 1, j] = -T[j] / (T[j + 1] - T[j])

    # Monotonicity: call prices strictly decrease in moneyness
    for i in range(nm - 1):
        P_K[i, i  ] = -1.0 / (mu[i + 1] - mu[i])
        P_K[i, i+1] =  1.0 / (mu[i + 1] - mu[i])

    # Butterfly: second-order difference (convexity in strike)
    for i in range(1, nm - 1):
        dm_l = mu[i]     - mu[i - 1]
        dm_r = mu[i + 1] - mu[i]
        PB_K[i, i - 1] = -dm_r / (dm_l * dm_r)
        PB_K[i, i    ] =  (dm_r + dm_l) / (dm_l * dm_r)
        PB_K[i, i + 1] = -dm_l / (dm_l * dm_r)

    return P_T, P_K, PB_K


# ── Vectorised penalty evaluation ─────────────────────────────────────────────

def calculate_penalties_vectorized(iv_tensor: np.ndarray,
                                   m_grid: np.ndarray,
                                   ttm_grid: np.ndarray,
                                   P_T:  np.ndarray,
                                   P_K:  np.ndarray,
                                   PB_K: np.ndarray,
                                   r_val: float = 0.0):
    """
    Compute calendar, monotonicity, and butterfly arbitrage penalties for a
    batch of IV surfaces.

    Parameters
    ----------
    iv_tensor : (N, 9, 9) or (N, 1, 9, 9) — implied volatility surfaces
    m_grid    : (9,)  moneyness nodes
    ttm_grid  : (9,)  TTM nodes (years)

    Returns
    -------
    P1, P2, P3              : per-cell penalty arrays
    total_penalty_per_surface : (N,) scalar penalty for each surface
    """
    if iv_tensor.ndim == 4:
        iv_tensor = np.squeeze(iv_tensor, axis=1)

    M, Tau = np.meshgrid(m_grid, ttm_grid, indexing='ij')  # (9,9) each
    M   = M[np.newaxis]    # (1, 9, 9)
    Tau = Tau[np.newaxis]  # (1, 9, 9)

    # Convert IV surface → normalised call prices  (N, 9, 9)
    price = bs_call_price(M, Tau, iv_tensor, r_val)

    # Calendar penalty:  violations where total variance decreases with τ
    P1 = np.maximum(0.0, price @ P_T)

    # Monotonicity penalty:  violations where call price increases with K/S
    P2 = np.maximum(0.0, np.einsum('ij,njk->nik', P_K,  price))

    # Butterfly penalty:  violations of convexity in strike
    P3 = np.maximum(0.0, np.einsum('ij,njk->nik', PB_K, price))

    total = np.sum(P1 + P2 + P3, axis=(1, 2))
    return P1, P2, P3, total
