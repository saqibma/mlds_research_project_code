"""
Utility helpers: paths, seeding, and surface (de)normalisation.

Normalisation convention (eq. 4 of Jin & Agarwal 2025):
    Forward  T:  x = (log σ − μ) / s
    Inverse T⁻¹: σ = exp(x·s + μ)

IVs are always strictly positive after kernel smoothing, so no log-domain
offset (e.g. log(σ + 1e-8)) is needed.  A small clip is applied at the
data-acquisition stage instead to guard against any near-zero outliers.
"""

import os
import glob
import random

import numpy as np
import torch

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def chdir_to_project_root():
    """Ensure all relative paths resolve from the repository root."""
    os.chdir(PROJECT_ROOT)


def models_dir() -> str:
    return os.path.join(PROJECT_ROOT, "models")


def results_dir() -> str:
    return os.path.join(PROJECT_ROOT, "results")


def mk_folders(run_name: str):
    os.makedirs(os.path.join(models_dir(), run_name), exist_ok=True)
    os.makedirs(os.path.join(results_dir(), run_name), exist_ok=True)


def find_run_directories(base_run_name: str):
    pattern = os.path.join(models_dir(), f"{base_run_name}*")
    return sorted(d for d in glob.glob(pattern) if os.path.isdir(d))


def resolve_model_paths(run_name: str, trial_number=None):
    """
    Return (checkpoint_path, stats_path) for a given run (and optional trial).
    Searches models/ directory; returns (None, None) if not found.
    """
    run_dir   = os.path.join(models_dir(), run_name)
    stats     = os.path.join(run_dir, "surface_stats.npz")
    if trial_number is not None:
        ckpt = os.path.join(run_dir, f"trial_{trial_number}", "best_model.pt")
    else:
        ckpt = os.path.join(run_dir, "best_model.pt")
    if os.path.exists(ckpt) and os.path.exists(stats):
        return ckpt, stats
    return None, None


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(s: int):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)


# ── Surface (de)normalisation ─────────────────────────────────────────────────

def denormalize_surface(x_norm, mean_log, std_log):
    """
    T⁻¹: x_norm → σ  via  σ = exp(x·s + μ).

    Accepts torch.Tensor or np.ndarray for x_norm;
    always returns np.ndarray.
    """
    if isinstance(x_norm, torch.Tensor):
        x_norm = x_norm.detach().cpu().numpy()
    if isinstance(mean_log, torch.Tensor):
        mean_log = mean_log.cpu().numpy()
    if isinstance(std_log, torch.Tensor):
        std_log = std_log.cpu().numpy()

    return np.exp(x_norm * std_log + mean_log)


def denormalize_surface_torch(x_norm: torch.Tensor, mean_log: np.ndarray,
                               std_log: np.ndarray) -> torch.Tensor:
    """
    Differentiable T⁻¹ for use inside the training loop.
    Inputs: x_norm (B,1,H,W) tensor; mean_log, std_log numpy arrays (H,W).
    """
    device = x_norm.device
    dtype  = x_norm.dtype
    mu  = torch.from_numpy(mean_log).to(device, dtype=dtype)
    sig = torch.from_numpy(std_log).to(device, dtype=dtype)
    return torch.exp(x_norm * sig + mu)
