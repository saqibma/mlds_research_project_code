# Forecasting SPX Implied Volatility Surfaces with Conditional Diffusion Models

**MSc Machine Learning and Data Science — Imperial College London**
**CID: 06031137 · Supervisor: Dr Francesco Sanna Passino**

> *Forecasting SPX Implied Volatility Surfaces: A Comparative Study of Conditional Diffusion Models, Physics-Informed Correction, and Attention-Based Architectures*

---

## Overview

This repository contains all code, notebooks, and experiment scripts for a five-stage MSc research project investigating conditional denoising diffusion probabilistic models (DDPMs) for one-day-ahead SPX implied volatility (IV) surface forecasting.

The project independently replicates Jin and Agarwal (2026), systematically ablates training configuration and model capacity, benchmarks against VolGAN, investigates a physics-informed post-hoc correction network, and introduces two attention-based architectural extensions: a conditioned axial attention hybrid U-Net and a Diffusion Transformer (DiT-XS/1).

**Key results across five stages:**

| Stage | Model | MAPE (%) | Arbitrage | CI Breach |
|-------|-------|----------|-----------|-----------|
| Benchmark | Paper DDPM (Jin & Agarwal, 2026) | 3.003 | — | — |
| Benchmark | Paper VolGAN (Vuletić & Cont, 2024) | 3.842 | — | — |
| Stage 2 | VolGAN (ours, matched data) | 3.734 | ≈0 | — |
| Stage 1 | Conditional U-Net DDPM (baseline) | 2.685 | 0.000 | 0.055 |
| Stage 3 | U-Net + PINN Correction (Protocol C) | 2.689 | 0.000 | 0.054 |
| Stage 4 | U-Net + Axial Attention V2 | 2.757 | 0.000 | **0.052** |
| **Stage 5** | **DiT-XS/1** | **2.573** | **0.000** | 0.075 |

All models achieve zero mean arbitrage penalty throughout the 704-day test period (April 2021 – January 2024).

---

## Repository Structure

```
mlds_research_project_code/
│
├── iv_ddpm/                        # Core package — shared across all stages
│   ├── __init__.py
│   ├── config.py                   # DDPMConfig, DDPMConfigAxial, DDPMConfigDiT
│   ├── model.py                    # ConditionalUnet, ConditionalUnetAxialV2,
│   │                               #   ConditionalDiT, AxialAttentionBlock,
│   │                               #   GatedAxialAttentionBlock, DiTBlock,
│   │                               #   AdaLNZeroModulation
│   ├── diffusion.py                # Trainer: fit(), sample(), EMA, early stopping
│   ├── losses.py                   # ArbitragePenalties (butterfly + calendar)
│   ├── correction_net.py           # CorrectionNet, CorrectionTrainer (Stage 3)
│   ├── data_loader.py              # get_dataloaders(), NW smoother interface
│   ├── metrics.py                  # MAPE, MAE, MSE, RMSE, CI breach rate,
│   │                               #   calculate_quality_metrics(),
│   │                               #   calculate_table2_metrics()
│   ├── plotting.py                 # Loss curves, MAPE time-series, IV slices
│   ├── financial_utils.py          # Black-Scholes, arbitrage penalty evaluation
│   └── utils.py                    # denormalize_surface(), results_dir(), models_dir()
│
├── volgan/                         # Stage 2 — VolGAN standalone implementation
│   ├── volgan_standalone.py        # Generator, Discriminator, training loop
│   └── volgan_evaluation.py        # Evaluation metrics against DDPM baseline
│
├── data/                           # Preprocessed data (not tracked in git)
│   ├── iv_surfaces.npy             # (T, 9, 9) vega-smoothed IV surfaces
│   ├── cond_array.npy              # (T, 5) scalar conditioning variables
│   ├── dates.npy                   # (T,) trading dates
│   └── VIX.csv                     # VIX daily closing values (FRED)
│
└── iv_surface.ipynb                # Main notebook — all five stages (Colab-ready)
                                    #   Stage 1: DDPM replication & capacity ablation
                                    #   Stage 2: VolGAN benchmark
                                    #   Stage 3: PINN correction network
                                    #   Stage 4: Axial attention hybrid U-Net
                                    #   Stage 5: DiT-XS/1 architecture comparison
```

---

## Five Experimental Stages

### Stage 1 — Conditional U-Net DDPM (Baseline)
Replication and optimisation of Jin and Agarwal (2026). A 36K-parameter conditional U-Net with v-parameterisation, cosine noise schedule (N=500), corrected min-SNR loss weighting, SNR-weighted arbitrage penalty, AdamW, EMA, and early stopping. Achieves MAPE 2.685% — a 0.318 pp improvement over the paper's reported 3.003%.

### Stage 2 — VolGAN Benchmark
Standalone VolGAN (Vuletić and Cont, 2024) trained on identical NW-smoothed data. Vectorised smoothness penalties reduce training time from ~9 hours to ~90 minutes. MAPE 3.734% vs. paper 3.842%.

### Stage 3 — Physics-Informed Correction Network
Post-hoc FiLM-conditioned residual CNN (4,337 parameters) with bounded output (|Δ| ≤ 0.005 vol points). Three evaluation protocols: (A) per-sample, (B) ensemble mean with loose bound, (C) ensemble mean with tight bound and de-biasing. Protocol C achieves kurtosis improvement at all five tested grid points at MAPE cost +0.004 pp.

### Stage 4 — Axial Attention Hybrid U-Net
Single `ConditionalAxialAttentionBlock` inserted after `enc1` at 9×9 resolution. Row MHA attends over 9 TTM tokens per moneyness row (smile dynamics); Col MHA attends over 9 moneyness tokens per TTM column (term structure). Sigmoid gate conditioned on market state. Adds only 3,040 parameters (+8.2%). OTM 1-Week kurtosis |Δ|: 0.279 → 0.021 (dramatic improvement). MAPE 2.757%.

### Stage 5 — Diffusion Transformer (DiT-XS/1)
Replaces the U-Net backbone with a Vision Transformer. Each of the 81 IV grid points becomes one token. Four DiT blocks with AdaLN-Zero conditioning, 4 attention heads, hidden dimension 144. Zero initialisation ensures identity blocks at training start. MAPE **2.573%** — best of all five stages, beating the paper by 0.430 pp. Best ATM kurtosis and best CI calibration (breach rate 0.075 vs. ideal 0.10).

---

## Installation

```bash
git clone https://github.com/saqibma/mlds_research_project_code.git
cd mlds_research_project_code
pip install -r requirements.txt
```

**Requirements:**
```
torch>=2.0.0
numpy
pandas
scipy
matplotlib
tqdm
```

The code is designed to run on **Google Colab with a T4 GPU**. Training times per stage: Stage 1 ~24 min, Stage 2 ~90 min, Stage 3 ~10 min, Stage 4 ~18 min, Stage 5 ~3 hrs.

---

## Data

Data is **not included** in this repository due to licensing restrictions.

SPX option data must be obtained from **OptionMetrics IvyDB US** via [WRDS](https://wrds-www.wharton.upenn.edu/) under an academic licence. VIX data is freely available from [FRED](https://fred.stlouisfed.org/series/VIXCLS).

Once obtained, place the preprocessed files in `data/`:

| File | Shape | Description |
|------|-------|-------------|
| `iv_surfaces.npy` | `(T, 9, 9)` | Vega-weighted NW-smoothed IV surfaces |
| `cond_array.npy` | `(T, 5)` | EWMA trend (S/L), EWMA vol (S/L), VIX return |
| `dates.npy` | `(T,)` | Trading dates (datetime objects) |
| `VIX.csv` | — | Columns: `observation_date`, `VIXCLS` |

The preprocessing pipeline (NW smoothing, filtering, conditioning variable construction) is documented in `iv_surface.ipynb` Section 1.

**Grid specification:**
- Moneyness: `{0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4}`
- TTM (years): `{1/252, 1/52, 2/52, 1/12, 1/6, 1/4, 1/2, 3/4, 1}`
- Sample: 7,043 daily surfaces (Jan 1996 – Dec 2023)
- Split: 80/10/10 chronological (train/val/test)

---

## Usage

### Running on Google Colab

Mount your Google Drive and set the project root:

```python
from google.colab import drive
drive.mount('/content/drive')

PROJECT_ROOT = "/content/drive/MyDrive/mlds_research_project_code"
import sys; sys.path.insert(0, PROJECT_ROOT)
```

### Main Notebook — All Five Stages

Open `iv_surface.ipynb` in Colab. The notebook is fully self-contained and
covers all five experimental stages in order. Each stage is organised into
clearly labelled sections:

| Section | Stage | Content |
|---------|-------|---------|
| 1–2 | Pre-processing | Data loading, NW smoothing, conditioning variables |
| 3–6 | Stage 1 | DDPM training, capacity ablation, evaluation |
| 7   | Stage 2 | VolGAN benchmark |
| 8   | Stage 3 | PINN correction network (Protocols A, B, C) |
| 9   | Stage 4 | Axial attention U-Net training and ablation |
| 10  | Stage 5 | DiT-XS/1 training and architecture comparison |

Each stage section within the notebook is designed to be **re-runnable
independently** — cells load pre-saved checkpoints and sample arrays from
Google Drive so expensive training steps do not need to be repeated. When
resuming a stage, set the corresponding `run_name` variable at the top of
that section to point to the existing checkpoint directory.

```python
# Example: resume Stage 4 sampling/evaluation without retraining
STAGE4_RUN_NAME = "iv_ddpm_axial_20260629_1941"   # existing run
# Then run the sampling and evaluation cells — skip the training cell
```

### Key configuration

All hyperparameters are defined in `iv_ddpm/config.py`:

```python
from iv_ddpm.config import DDPMConfig, DDPMConfigAxial, DDPMConfigDiT

# Stage 1 baseline (36K params)
cfg = DDPMConfig(run_name="my_run")

# Stage 4 axial attention (39K params)
cfg4 = DDPMConfigAxial(run_name="my_axial_run", attn_heads=2)

# Stage 5 DiT-XS/1 (170K params)
cfg5 = DDPMConfigDiT(run_name="my_dit_run", dit_d_model=48, dit_n_layers=4)
```

---

## Model Architectures

### Conditional U-Net (Stage 1)
```
Input (B, 4, 9, 9)
  → enc1: DoubleConv + FiLM  →  (B, 16, 9, 9)
  → MaxPool(3)                →  (B, 16, 3, 3)
  → bottle: DoubleConv + FiLM →  (B, 32, 3, 3)
  → ConvTranspose(3)          →  (B, 16, 9, 9)
  → Concat(skip)              →  (B, 32, 9, 9)
  → dec1: DoubleConv + FiLM  →  (B, 16, 9, 9)
  → Conv1×1                  →  (B, 1, 9, 9)   [velocity v̂]
```

### Axial Attention Block (Stage 4, inserted after enc1)
```
H ∈ (B, 16, 9, 9)
  → Row MHA  (9 TTM tokens per moneyness row)    →  R
  → Col MHA  (9 moneyness tokens per TTM column) →  Q
  → Gate:  g = sigmoid(Linear(e_ctx))
  → H_out = H + g ⊙ (R + Q)
```

### DiT-XS/1 (Stage 5)
```
Input (B, 4, 9, 9)
  → Conv1×1 patch embed + 2D sinusoidal pos embed  →  (B, 81, 48)
  → 4 × DiTBlock [AdaLN-Zero, MHA(4 heads), FFN(144)]
  → Final AdaLN + Linear(48→1)
  → Reshape                                         →  (B, 1, 9, 9)
```

---

## Output Files

Results are saved to `results/<run_name>/` and checkpoints to `models/<run_name>/`:

| File | Contents |
|------|----------|
| `best_model.pt` | Best EMA checkpoint (lowest val loss) |
| `loss_history.npz` | `train_losses`, `val_losses`, `best_val` |
| `samples.npz` | `all_samples_norm` (100, n_test, 1, 9, 9), `all_target_norm`, `final_dates` |
| `eval_arrays.npz` | Denormalised predictions, targets, CI bounds, scalar metrics |
| `table2_metrics.csv` | MAPE/MAE/MSE/RMSE by region × maturity |
| `kurtosis_stage*.csv` | Excess kurtosis comparison at five grid points |
| `loss_curves.png` | Training and validation loss over epochs |

---

## Citation

If you use this code, please cite the thesis and the original papers:

```bibtex
@mastersthesis{saqib2026iv,
  title   = {Forecasting {SPX} Implied Volatility Surfaces: A Comparative Study
             of Conditional Diffusion Models, Physics-Informed Correction,
             and Attention-Based Architectures},
  author  = {Saqib, Adnan},
  school  = {Imperial College London},
  year    = {2026},
  note    = {MSc Machine Learning and Data Science}
}

@article{jin2026,
  title   = {Forecasting Implied Volatility Surface with Generative Diffusion Models},
  author  = {Jin, C. and Agarwal, A.},
  journal = {arXiv preprint arXiv:2511.07571v2},
  year    = {2026}
}

@article{vuletic2024,
  title   = {{VolGAN}: A Generative Model for Arbitrage-Free Implied Volatility Surfaces},
  author  = {Vuleti{\'c}, M. and Cont, R.},
  journal = {Applied Mathematical Finance},
  volume  = {31},
  pages   = {203--238},
  year    = {2024}
}

@inproceedings{peebles2023,
  title     = {Scalable Diffusion Models with Transformers},
  author    = {Peebles, W. and Xie, S.},
  booktitle = {ICCV},
  year      = {2023}
}
```

---

## Licence

This code is released for academic research purposes under the MIT Licence.
The underlying SPX option data is subject to OptionMetrics licensing terms
and is not included in this repository.

---

## Acknowledgements

Supervised by **Dr Francesco Sanna Passino**, Department of Mathematics,
Imperial College London. SPX option data provided by OptionMetrics IvyDB US
via WRDS under an Imperial College London academic licence. Training
conducted on NVIDIA T4 GPU via Google Colaboratory.
