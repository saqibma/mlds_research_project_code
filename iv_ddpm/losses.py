"""
Differentiable arbitrage penalty losses for use inside the training loop.

Two penalties are implemented as fixed-weight convolutions, both operating
directly on the IV surface  σ ∈ R^{N_m × N_τ}  rather than on call prices.

Approximation note
──────────────────
The paper's butterfly constraint (eq. 2) is ultimately a convexity condition
on *call prices* with respect to strike price. Working on IV directly is an
approximation (IV convexity ≠ price convexity), but it is differentiable,
computationally cheap, and sufficient as a soft training regulariser.
The exact call-price-based check is applied at evaluation time via
`financial_utils.calculate_penalties_vectorized`.

Bug fix vs previous version
────────────────────────────
Previous code used `.squeeze()` (no argument), which collapsed the batch
dimension to a scalar when B=1.  Fixed to `.squeeze(1)` which only removes
the channel dimension.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArbitragePenalties(nn.Module):
    """
    Differentiable proxies for calendar and butterfly arbitrage.

    Calendar (eq. 1 in paper):
        Φ_τ(σ) = Σ max(0,  w_j − w_{j+1})²   where w = σ²·τ
        Kernel [1, −1] along the TTM axis detects decreases in total variance.

    Butterfly (eq. 2 in paper, IV-space approximation):
        Φ_b(σ) ≈ Σ max(0, −[σ_{i-1} − 2σ_i + σ_{i+1}])²
        Kernel [1, −2, 1] along the moneyness axis detects non-convexity.
    """

    def __init__(self, device: torch.device, taus: "np.ndarray"):
        super().__init__()

        # τ tensor broadcast-ready: (1, 1, 1, N_τ)
        self.register_buffer(
            'taus',
            torch.tensor(taus, dtype=torch.float32).view(1, 1, 1, -1)
        )

        # ── Butterfly kernel: (1,1,3,1) operates along dim-2 (moneyness) ──
        smile_k = torch.tensor([[[[1.], [-2.], [1.]]]], dtype=torch.float32)
        self.smile_conv = nn.Conv2d(1, 1, kernel_size=(3, 1), padding=0, bias=False)
        self.smile_conv.weight.data = smile_k
        self.smile_conv.weight.requires_grad_(False)

        # ── Calendar kernel: (1,1,1,2) operates along dim-3 (TTM) ──
        ttm_k = torch.tensor([[[[1., -1.]]]], dtype=torch.float32)
        self.ttm_conv = nn.Conv2d(1, 1, kernel_size=(1, 2), padding=0, bias=False)
        self.ttm_conv.weight.data = ttm_k
        self.ttm_conv.weight.requires_grad_(False)

        # Move all conv weights and the taus buffer to the target device.
        # Without this, smile_conv and ttm_conv stay on CPU and cause a
        # device mismatch when sigma_hat (on CUDA) is passed through them.
        self.to(device)

    def forward(self, sigma: torch.Tensor):
        """
        Parameters
        ----------
        sigma : (B, 1, N_m, N_τ)  IV surface in original (denormalised) space

        Returns
        -------
        smile_loss : (B,)  per-sample butterfly penalty
        ttm_loss   : (B,)  per-sample calendar penalty
        """
        # ── Butterfly: penalise negative curvature in moneyness ──────────────
        curvature  = self.smile_conv(sigma)                      # (B,1,N_m-2,N_τ)
        smile_loss = F.relu(-curvature).pow(2).mean(dim=(2, 3)).squeeze(1)  # (B,)

        # ── Calendar: penalise decreases in total implied variance ────────────
        w       = sigma ** 2 * self.taus                         # (B,1,N_m,N_τ)
        ttm_diff = self.ttm_conv(w)                              # (B,1,N_m,N_τ-1)
        ttm_loss = F.relu(ttm_diff).pow(2).mean(dim=(2, 3)).squeeze(1)     # (B,)

        return smile_loss, ttm_loss