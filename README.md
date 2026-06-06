# Stochastic Interest-Rate Modelling & Prediction

**Calibrating and extending the Cox–Ingersoll–Ross (CIR) model on real yield-curve data.**
Finance Club, IIT Roorkee — Open Projects 2026.

Reconstruct the full yield curve (6M–30Y) for each out-of-sample day using **only** that day's
3-Month yield as a proxy for the short rate $r_t$.

## Results

| | |
|---|---|
| **Out-of-sample R²** | **0.87** (pooled) — clears the 0.85 bar |
| Benchmark | beats naive free-OLS (0.79) |
| Calibrated parameters | κ = 0.15, θ = 2.6%, σ = 4.1% (Feller satisfied) |
| Extension 1 | CIR++ deterministic shift — overfits out-of-sample (shown by backtest) |
| Extension 2 | Two-factor (Longstaff–Schwartz) CIR — better in-sample fit; identifiability limit on a 3M-only forecast |

| Tenor | OOS R² | RMSE (bps) |
|---|---|---|
| 6M | 0.99 | 7 |
| 9M | 0.96 | 15 |
| 1Y | 0.89 | 22 |
| 2Y | 0.29 | 39 |
| **Pooled** | **0.87** | 24 |

## Contents

| File | Description |
|---|---|
| `CIR_Yield_Curve_Modelling.ipynb` | **Main deliverable** — runs top-to-bottom; data engineering, calibration, prediction, extensions, analysis |
| `CIR_Project_Explained.pdf` | Companion document: theory, design decisions, results, interview Q&A |
| `train_data.csv`, `test_data.csv`, `test_data_3M.csv` | Provided yield data (9 / 5 / 1 tenors) |
| `Problem_statement.pdf` | Original problem statement |
| `build_notebook.py` | Generator that builds the notebook |
| `make_pdf.py`, `make_figures.py` | Generators for the PDF and its figures |

## Run it

**Google Colab** — upload the notebook and the three CSVs, then *Runtime ▸ Run all*.

**Locally**
```bash
pip install numpy pandas scipy scikit-learn matplotlib nbformat jupyter
jupyter nbconvert --to notebook --execute --inplace CIR_Yield_Curve_Modelling.ipynb
```

## Method (one paragraph)

The CIR yield is affine in the short rate, `y(τ) = b(τ)·r + a(τ)`, so one observed yield inverts to an implied
`r` that then prices every other maturity. σ is fixed from realised volatility; κ is chosen by time-series
cross-validation (unconstrained fitting degenerates to a κ→0 random walk that overfits). The mean-reverting
structure regularises and beats a free per-maturity OLS out-of-sample, and the Feller condition holds. The
hardest tenor is the 2Y, which decouples from the 3M when the curve inverts — the single-factor ceiling.
