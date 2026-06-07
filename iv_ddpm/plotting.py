"""
Visualisation helpers.

Every function saves the figure to disk, then returns the matplotlib Figure
object so the caller (e.g. a Jupyter notebook) can call plt.show() itself.

Typical notebook usage:
    fig = plot_mape_timeseries_with_ci(...)
    plt.show()
"""

import os
import math
import logging
import re

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt, ticker

from .utils import denormalize_surface, results_dir


# ── Internal helpers ──────────────────────────────────────────────────────────

def _safe_filename(title: str) -> str:
    return re.sub(r'[^\w\-]', '_', title.lower())


def _iv_meshgrid():
    m_grid   = np.linspace(0.6, 1.4, 9)
    ttm_grid = np.array([1/252, 1/52, 2/52, 1/12, 1/6, 1/4, 1/2, 3/4, 1])
    X, Y = np.meshgrid(ttm_grid, m_grid)
    return X, Y


# ── Surface plots ─────────────────────────────────────────────────────────────

def plot_surfaces(surfaces, dates, title: str, epoch: int,
                  save_dir: str, norm_stats: dict):
    """3-D surface grid.  Returns the Figure for display in the notebook."""
    surfaces = denormalize_surface(surfaces, norm_stats['mean'], norm_stats['std'])
    n = surfaces.shape[0]
    if n == 0:
        return None

    n_cols = max(1, math.ceil(math.sqrt(n)))
    n_rows = math.ceil(n / n_cols)
    fig    = plt.figure(figsize=(n_cols * 6, n_rows * 5))
    X, Y   = _iv_meshgrid()

    for i in range(n):
        ax = fig.add_subplot(n_rows, n_cols, i + 1, projection='3d')
        z  = surfaces[i]
        if z.ndim == 3 and z.shape[0] == 1:
            z = z[0]
        ax.plot_surface(X, Y, z, cmap='viridis', edgecolor='none')
        ax.view_init(elev=30, azim=-135)
        ax.invert_yaxis()
        ax.set_title(pd.to_datetime(dates[i]).strftime('%Y-%m-%d'), pad=20)
        ax.set_xlabel("TTM")
        ax.set_ylabel("Moneyness")
        ax.set_zlabel("")
        fig.text(0.01, 0.5, "Implied Vol",
                 va='center', ha='left', rotation='vertical', fontsize=10)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"surfaces_epoch_{epoch:04d}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logging.info(f"Saved surface grid to {save_path}")
    return fig


def plot_mean_surface_grid(surfaces_denorm: np.ndarray, dates,
                            run_name: str, n_plots: int = 20):
    """Grid of mean denormalised surfaces from the test set.  Returns Figure."""
    n_test  = len(surfaces_denorm)
    n_plots = min(n_plots, n_test)
    if n_plots == 0:
        return None

    indices = np.linspace(0, n_test - 1, n_plots, dtype=int)
    X, Y    = _iv_meshgrid()
    ncols   = min(5, n_plots)
    nrows   = math.ceil(n_plots / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 5, nrows * 4),
                              subplot_kw={'projection': '3d'})
    fig.suptitle(f'Mean Generated Surfaces — Test Set ({n_plots} samples)', fontsize=16)

    if n_plots == 1:
        axes = [axes]
    else:
        axes = np.array(axes).flatten()

    for i, idx in enumerate(indices):
        ax = axes[i]
        ax.plot_surface(X, Y, surfaces_denorm[idx], cmap='viridis', edgecolor='none')
        ax.set_title(pd.to_datetime(dates[idx]).strftime('%Y-%m-%d'), pad=10)
        ax.set_xlabel("TTM", labelpad=8)
        ax.set_ylabel("Moneyness", labelpad=8)
        ax.set_zlabel("")
        ax.view_init(elev=30, azim=-135)
        ax.invert_yaxis()

    for j in range(n_plots, len(axes)):
        axes[j].set_visible(False)

    fig.text(0.01, 0.5, "Implied Vol",
             va='center', ha='left', rotation='vertical', fontsize=10)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    save_path = os.path.join(results_dir(), run_name, "mean_test_surfaces.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logging.info(f"Saved mean surface grid to {save_path}")
    return fig


# ── Time-series / CI plots ────────────────────────────────────────────────────

def plot_iv_slice_comparison_with_ci(dates, true_surfaces, mean_predictions,
                                     lower_bound, upper_bound,
                                     moneyness_idx: int, ttm_idx: int,
                                     title: str, run_name: str):
    """IV time-series with 90% CI for one grid point.  Returns Figure."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(dates, true_surfaces[:, moneyness_idx, ttm_idx],
            color='black', lw=1.3, ls='--', label='Actual IV')
    ax.plot(dates, mean_predictions[:, moneyness_idx, ttm_idx],
            color='C0', label='Mean Predicted IV')
    ax.fill_between(dates,
                    lower_bound[:, moneyness_idx, ttm_idx],
                    upper_bound[:, moneyness_idx, ttm_idx],
                    color='C0', alpha=0.3, label='90% CI')
    ax.set(xlabel='Date', ylabel='Implied Volatility', title=title)
    ax.legend(); ax.grid(True, ls='--', alpha=0.6)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()

    save_path = os.path.join(results_dir(), run_name,
                             _safe_filename(title) + "_ci.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    logging.info(f"Saved IV slice CI plot to {save_path}")
    return fig


def plot_mape_timeseries_with_ci(dates, median_mape, lower_bound,
                                  upper_bound, run_name: str):
    """Daily MAPE with 90% CI (Figure 8 equivalent).  Returns Figure."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(dates, median_mape, color='C0', ls='--', label='Median Predicted MAPE')
    ax.fill_between(dates, lower_bound, upper_bound,
                    color='C0', alpha=0.3, label='90% CI (Predicted)')
    ax.set(xlabel='Date', ylabel='MAPE (%)',
           title='Daily MAPE with 90% CI — Test Set')
    ax.legend(); ax.grid(True, ls='--', alpha=0.6)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()

    save_path = os.path.join(results_dir(), run_name, "mape_timeseries_ci.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # plt.savefig(save_path, dpi=200, bbox_inches='tight')
    # logging.info(f"Saved MAPE time-series CI to {save_path}")
    return fig


def plot_arbitrage_timeseries(dates, true_penalties, mean_penalties,
                               lower_bound, upper_bound, run_name: str):
    """Arbitrage penalty time series.  Returns Figure."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(dates, true_penalties,  color='red', ls='--', label='Actual Arbitrage')
    ax.plot(dates, mean_penalties,  color='C0', ls='--', label='Mean Predicted Arbitrage')
    ax.fill_between(dates, lower_bound, upper_bound,
                    color='C0', alpha=0.3, label='90% CI')
    ax.set(xlabel='Date', ylabel='Arbitrage Penalty',
           title='Daily Arbitrage Penalty — Test Set')
    ax.legend(); ax.grid(True, ls='--', alpha=0.6)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()

    save_path = os.path.join(results_dir(), run_name, "arbitrage_timeseries.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    logging.info(f"Saved arbitrage time-series to {save_path}")
    return fig


# ── Training diagnostics ──────────────────────────────────────────────────────

def plot_loss_curves(train_losses, val_losses, save_dir: str):
    """Training and validation loss curves on log scale.  Returns Figure."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    epochs = range(1, len(train_losses) + 1)
    for ax, losses, name, colour in zip(
        axes, [train_losses, val_losses],
        ['Training', 'Validation'], ['tab:blue', 'tab:orange']
    ):
        ax.plot(epochs, losses, color=colour)
        ax.set_title(f'{name} Loss')
        ax.set_ylabel('Loss (log scale)')
        ax.set_yscale('log')
        ax.grid(True, ls='--', alpha=0.6)
    axes[-1].set_xlabel('Epoch')
    fig.suptitle('Training & Validation Loss', fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    save_path = os.path.join(save_dir, "loss_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logging.info(f"Saved loss curves to {save_path}")
    return fig


def plot_gradient_norms(grad_norms, save_dir: str):
    """Per-step gradient norms on log scale.  Returns Figure."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(grad_norms)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.grid(True, which='both', ls='--', lw=0.5)
    ax.set(xlabel='Training Step', ylabel='Gradient Norm (log)',
           title='Gradient Norm Over Training')
    fig.tight_layout()

    save_path = os.path.join(save_dir, "gradient_norms.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logging.info(f"Saved gradient norms to {save_path}")
    return fig


def plot_lr_curve(lr_history, save_dir: str):
    """Learning rate schedule over training steps.  Returns Figure."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(lr_history)
    ax.set(xlabel='Training Step', ylabel='Learning Rate',
           title='Learning Rate Schedule')
    ax.grid(True, ls='--', alpha=0.6)
    fig.tight_layout()

    save_path = os.path.join(save_dir, "lr_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logging.info(f"Saved LR curve to {save_path}")
    return fig