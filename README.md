# Beyond Prediction: What Drives Movie Box Office Success?

An exploration- and inference-focused analysis of how **budget, genre, and release timing** relate to worldwide box office revenue, with a held-out model comparison and a data-quality audit of our earlier prediction project.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-TMDB%20(The%20Movies%20Dataset)-orange.svg)](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](Paper.pdf)

## Overview

Most movie-revenue projects ask *how well can revenue be predicted?* This project asks a different question:

> **Which movie characteristics are associated with box office revenue, and how much do budget, genre, and release timing contribute to explaining revenue differences?**

Using **4,692 theatrically released films (1980–2016)** from the public TMDB metadata, we combine:

- **Hypothesis tests**: bootstrap correlation CIs, Kruskal–Wallis, and Welch *t*-tests with Benjamini–Hochberg FDR correction
- **Multiple regression** with HC3 heteroskedasticity-robust standard errors, comparing *marginal* and *conditional* effects
- **Shapley/LMG variance decomposition** of R² with bootstrap CIs, to measure "how much each factor contributes"
- **Held-out prediction** (train 1980–2010, test 2011–2016): OLS vs. ridge/lasso vs. random forest vs. gradient boosting, plus a **leakage experiment**
- **Assumption checks** (residuals, Breusch–Pagan, VIF, Cook's distance) and **five sensitivity analyses**
- A **data audit** of the dataset used by our earlier prediction project

The paper is in [`Paper.pdf`](Paper.pdf) (LaTeX source in [`paper/`](paper/)).

---

## Key Findings

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **Budget dominates.** Revenue scales almost one-for-one with budget (simple elasticity 0.98), so the revenue/budget multiple is flat in budget. Conditional elasticity: **0.84** (95% CI 0.79–0.89). | Paper Fig. 2, §IV-A |
| 2 | **Budget explains ~62% of explained variance.** Pre-release features reach R² = 0.503. Shapley shares: budget 0.310, genre 0.065 (13%), release month 0.021 (4%), sequel 0.025 (5%), runtime/language/U.S. 0.080 (16%). | Paper Table III |
| 3 | **Raw genre gaps are mostly budget gaps.** Adventure earns ≈4× more unconditionally but no more after controls. Horror goes from −0.52 to +0.18 log points. Robust conditional effects: Family **+34%**, Animation **+33%**, Drama **−33%** (FDR q < 0.05). | Paper Fig. 3, Table II |
| 4 | **Seasonality is real but smaller than it looks.** Big films go to summer and the holidays. After controls, the best-to-worst month spread shrinks from 1.40 to 0.57 log points: July **+36%**, June +18%, December +16%, September **−23%** vs. the average month. | Paper Fig. 4 |
| 5 | **Nonlinear models don't help.** Test RMSE: OLS 1.65, tuned gradient boosting 1.63 (paired difference CI includes 0). All tuning uses forward-chaining validation inside the training years. The typical error is ≈5× in dollars; only 43% of predictions fall within 2× of actual revenue. | Paper Table V |
| 6 | **Leakage inflates accuracy.** Adding post-release votes/popularity raises test R² from 0.51 to 0.59–0.63. A naive "franchise" flag also leaks: series *originators* look better than sequels because only hits get sequels. | Paper §IV-E |
| 7 | **The earlier project's revenue data is unreliable.** For matched films above ~$50M, revenue is about **one-tenth** of TMDB (Avatar: $292M instead of $2.92B), and for all 413 films with US domestic gross > $50M in IMDb it is **below the domestic gross**. 2,730 films without TMDB revenue carry a revenue value, and trailer counts are implausible (7.6% negative). With this revenue column the budget elasticity is 0.47 instead of 0.87. | Paper Fig. 6, §V |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) re-download the data; it is already in data/raw/
./download_data.sh

# 3. Run the full analysis (~2 min) and the data audit (~10 s)
python run_analysis.py
python audit_prior_data.py

# 4. Explore interactively
jupyter notebook Analysis.ipynb
```

All tables go to `results/`, all figures to `figures/`, and every number in the paper is in `results/summary.json` and `results/prior_data_audit.json`.

---

## Project Structure

```
Final-Movie-Revenue-Prediction/
├── README.md                     # This file
├── Paper.pdf                     # Final report: 4-page body (all figures/tables), AI statement, references, code appendix
├── paper/main.tex                # LaTeX source of the paper
├── paper/make_code_excerpt.py    # Writes the code appendix (paper/code_excerpt.py) from run_analysis.py
├── run_analysis.py               # Main reproducible pipeline (9 stages)
├── audit_prior_data.py           # Audit of the earlier project's dataset
├── Analysis.ipynb                # Interactive, executed walkthrough
├── download_data.sh              # Data acquisition + checksum
├── requirements.txt
├── data/
│   ├── raw/movies_metadata.csv   # TMDB snapshot (45,453 films)
│   └── processed/analysis_sample.csv   # 4,692-film analysis sample
├── results/                      # All tables (CSV) + summary.json + run logs
├── figures/                      # All figures (PNG, 300 dpi)
└── prior_work/                   # Earlier prediction project (archived, unchanged)
    ├── README.md, FinalModel.ipynb, xgboost_model.ipynb, *.Rmd
    └── data/                     # movies.csv, movie_data_encoded.csv, ...
```

---

## Data

**Source:** TMDB metadata snapshot distributed as *The Movies Dataset* (Banik, 2017, CC0). It contains worldwide revenue, budget, genres, release date, runtime, original language, production countries, and collection membership.

**Sample construction** (`results/sample_flow.csv`):

| Step | Films |
|------|------:|
| Raw TMDB records | 45,453 |
| Valid, de-duplicated id | 45,422 |
| Status = Released | 44,975 |
| Released 1980–2016 | 32,713 |
| Runtime 40–240 min | 30,368 |
| Budget **and** revenue reported | 4,787 |
| Budget and revenue ≥ $10,000 (quality-control threshold) | 4,700 |
| ≥ 1 genre → **analysis sample** | **4,692** |

**Variables** (all known *before* release):

| Block | Variables |
|-------|-----------|
| Budget | log(budget) |
| Genre | 17 multi-label indicators (genres with ≥ 50 films) |
| Release month | 11 month dummies (reported as deviations from the average month) |
| Release year | year, year² (decades from 2000) |
| Sequel | 1 if an *earlier installment* of the same TMDB collection exists |
| Other | runtime (per 10 min), English original language, U.S. production |

Post-release audience metrics (vote count, popularity, rating) are used **only** in the leakage experiment.

**Selection caveat:** films with public budget and revenue are much more visible than the rest (median 306 vs. 10 TMDB votes, 81% vs. 40% U.S.-produced). Conclusions apply to wide-release, mostly Hollywood films (`results/selection_check.csv`).

---

## Methods

| Stage | Method | Output |
|-------|--------|--------|
| Transformation | log(revenue); Box-Cox λ̂ = 0.16 supports log | `fig1_revenue_distribution.png` |
| Budget association | Pearson/Spearman with 1,000-rep bootstrap CIs; simple and multiple elasticity | `fig2_budget_vs_revenue.png` |
| Genre tests | Kruskal–Wallis; per-genre Welch *t* + BH-FDR (raw); HC3 regression *p* + BH *q* (adjusted) | `genre_effects.csv`, `fig3` |
| Timing tests | Kruskal–Wallis/ANOVA; HC3 contrasts vs. the average month | `month_effects.csv`, `fig4` |
| Full model | OLS + HC3 SEs; robust Wald χ² block tests | `regression_full_model.csv` |
| Contribution | Exact Shapley/LMG over 2⁶ subset models; 500 bootstrap reps | `variance_decomposition.csv`, `fig5` |
| Prediction | Time split; all tuning by forward-chaining year-block CV inside 1980–2010; OLS, ridge, lasso, RF, HistGradientBoosting; paired bootstrap | `model_comparison.csv`, `fig6` |
| Leakage | ± post-release votes/popularity/rating | `leakage_experiment.csv` |
| Diagnostics | Residual plots, Q–Q, Jarque–Bera, Breusch–Pagan, VIF, Cook's D | `fig7_regression_diagnostics.png` |
| Sensitivity | Cleaning threshold ($0–$1M); U.S./English only; drop influential; 2000–2016; median regression | `threshold_sensitivity.csv`, `sensitivity_analyses.csv` |

---

## Results

### How much does each factor explain? (log revenue, total R² = 0.503)

| Block | Shapley R² | 95% CI | Share | R² alone | Unique R² |
|-------|-----------:|:------:|------:|---------:|----------:|
| Budget | 0.310 | [0.289, 0.327] | 62% | 0.454 | 0.183 |
| Genre | 0.065 | [0.061, 0.076] | 13% | 0.128 | 0.016 |
| Release month | 0.021 | [0.016, 0.029] | 4% | 0.047 | 0.005 |
| Release year | 0.003 | [0.002, 0.005] | 1% | 0.002 | 0.001 |
| Sequel | 0.025 | [0.019, 0.030] | 5% | 0.051 | 0.008 |
| Runtime, language, U.S. | 0.080 | [0.070, 0.091] | 16% | 0.148 | 0.018 |

### Held-out prediction (train 1980–2010 → test 2011–2016, n = 1,296)

| Model | Test RMSE (log) | 95% CI | Test R² | Median abs. % error |
|-------|---------------:|:------:|--------:|-------------------:|
| Mean only | 2.356 | [2.25, 2.46] | 0.00 | 88% |
| OLS, budget only | 1.697 | [1.59, 1.80] | 0.48 | 67% |
| OLS, all pre-release | 1.652 | [1.55, 1.75] | 0.51 | 64% |
| Ridge (CV) | 1.651 | [1.55, 1.75] | 0.51 | 64% |
| Lasso (CV) | 1.639 | [1.53, 1.74] | 0.52 | 64% |
| Random forest | 1.642 | [1.55, 1.74] | 0.51 | 66% |
| Gradient boosting (tuned) | 1.628 | [1.52, 1.72] | 0.52 | 65% |

### Figures

| | |
|:--:|:--:|
| ![](figures/fig3_genre_effects.png) | ![](figures/fig4_release_month_effects.png) |
| Genre effects: raw vs. conditional | Release-month effects: raw vs. conditional |
| ![](figures/fig5_variance_decomposition.png) | ![](figures/fig8_prior_data_audit.png) |
| Shapley/LMG R² shares | Audit: prior revenue vs. TMDB |

---

## Data Audit of the Earlier Project

`audit_prior_data.py` matches `prior_work/data/movies.csv` (17,034 films) to TMDB by id (10,028 matches):

| Status | Films | Share |
|--------|------:|------:|
| Matches TMDB | 4,435 | 26.0% |
| **Exactly 10× too small** | 2,009 | 11.8% |
| **Imputed** (TMDB revenue unknown) | 2,730 | 16.0% |
| Other mismatch | 854 | 5.0% |
| Not in 2017 snapshot (mostly post-2017) | 7,006 | 41.1% |

- Only **1 of 2,212** matched films with TMDB revenue above $50M has the TMDB value, and 96.9% are within 10^±0.2 of one-tenth of it. Films below $50M match. Budgets agree in 94% of cases.
- **Independent check (IMDb, not TMDB):** for all 413 matched films with US domestic gross > $50M, the prior file's "worldwide" revenue is *below* the domestic gross (median ratio 0.23); TMDB is below it for only 3.6% (median ratio 2.3).
- The encoded modeling file inherits the error (Avatar: budget $347M, revenue $427M after inflation adjustment).
- 7.6% of `trailer_views` are negative, and all 67 pre-1930 silent films have non-zero trailer metrics, which genuine counts cannot show; the origin of these fields could not be traced. Trailer likes were the top-ranked feature of the earlier XGBoost model.
- On matched films, the budget elasticity is **0.47** (R² 0.26) with the prior revenue column but **0.87** (R² 0.42) with TMDB revenue.

The earlier project also used a different sample, features and evaluation design, so its R² ≈ 0.83 is not directly comparable to the ≈ 0.5 here; the revenue discrepancy means its results cannot be relied on as they stand.

---

## Limitations

- **Observational data.** Every effect is an association. Budget reflects studio expectations (stars, IP, marketing), so it is not randomly assigned.
- **Omitted variables.** We have no marketing spend, screen counts, star power, reviews, or opening-weekend competition.
- **Noisy, selected financials.** TMDB figures are crowd-sourced, and only 16% of eligible films report both budget and revenue.
- **Revenue ≠ profit.** Worldwide gross ignores marketing costs and the exhibitors' share.
- **Time coverage.** The data ends in 2017, before the streaming/pandemic shifts in theatrical windows.

## Reproducibility

- Random seed `42` throughout. The data file is committed, with its SHA-256 checked in `download_data.sh`.
- `python run_analysis.py --n-boot 200` gives a faster run with slightly different bootstrap CIs.
- Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, statsmodels 0.15, scikit-learn 1.9, matplotlib 3.11.

## Relationship to Prior Work

This project was informed by our earlier undergraduate project, [Movie_Revenue_Web_Application](https://github.com/Eric7895/Movie_Revenue_Web_Application), which built XGBoost/GAM prediction models and a web demo. That code is archived unchanged in [`prior_work/`](prior_work/). This is a **new, inference-focused analysis** on a different, validated dataset. It does not reuse the earlier models or results.

## Citation

```bibtex
@misc{banik2017movies,
  title  = {The Movies Dataset: Metadata on over 45,000 movies},
  author = {Banik, Rounak},
  year   = {2017},
  howpublished = {Kaggle, \url{https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset}}
}
```

## Acknowledgments

- **Data:** TMDB and GroupLens, via *The Movies Dataset* (Rounak Banik).
- **Libraries:** pandas, NumPy, SciPy, statsmodels, scikit-learn, matplotlib.

**Disclaimer:** This is an educational research project. The estimates describe historical associations in public data and are not investment advice.
