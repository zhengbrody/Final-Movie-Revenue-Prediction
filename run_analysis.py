#!/usr/bin/env python3
"""
Beyond Prediction: What Drives Movie Box Office Success?
=======================================================

Reproducible exploration + inference pipeline for the ECE 225 project plan.

Research question
    Which movie characteristics are associated with box office revenue, and how
    much do budget, genre, and release timing contribute to explaining revenue
    differences?

Pipeline stages
    [1/9] Load TMDB metadata and apply documented filters (sample-flow table)
    [2/9] Feature construction (pre-release characteristics only)
    [3/9] Exploratory figures (distributions, budget-revenue, trends)
    [4/9] Hypothesis tests: budget association, genre, release month
    [5/9] Multiple regression with HC3 robust SEs + assumption checks
    [6/9] Variance decomposition (Shapley / LMG R^2 shares, bootstrap CIs)
    [7/9] Held-out predictive comparison (time split) + leakage experiment
    [8/9] Sensitivity analyses and sample-selection check
    [9/9] Write results/summary.json

Usage
    python run_analysis.py                     # full run (~2-4 min)
    python run_analysis.py --n-boot 200        # faster bootstrap
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "movies_metadata.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 42

YEAR_MIN, YEAR_MAX = 1980, 2016      # 2017 revenue is incomplete in the snapshot
MIN_DOLLARS = 10_000                 # quality-control threshold (some smaller values look like unit
                                     # errors, e.g. budget = 8); varied in threshold_sensitivity()
RUNTIME_MIN, RUNTIME_MAX = 40, 240   # feature films only
MIN_GENRE_N = 50                     # genres with fewer films are not modelled separately
TRAIN_LAST_YEAR = 2010               # time split: train 1980-2010, test 2011-2016
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Reference categorical palette (fixed order, validated for CVD separation)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647",
     "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": C["axis"], "axes.labelcolor": C["ink2"], "axes.titlesize": 10,
    "axes.titlecolor": C["ink"], "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "legend.frameon": False,
})


def banner(step: str) -> None:
    print(f"\n{step}")


def _collection_id(s):
    if not isinstance(s, str) or not s.startswith("{"):
        return np.nan
    try:
        return ast.literal_eval(s).get("id", np.nan)
    except (ValueError, SyntaxError):
        return np.nan


def parse_names(s, key="name"):
    """Parse TMDB's stringified list-of-dicts columns."""
    if not isinstance(s, str) or not s.startswith("["):
        return []
    try:
        return [d[key] for d in ast.literal_eval(s)]
    except (ValueError, SyntaxError, KeyError):
        return []


# --------------------------------------------------------------------------
# [1/9] Load & filter
# --------------------------------------------------------------------------
def load_and_filter(path: Path = RAW, min_dollars: float = MIN_DOLLARS):
    raw = pd.read_csv(path, low_memory=False)
    flow = [("Raw TMDB records", len(raw))]

    df = raw.copy()
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id"]).drop_duplicates("id")
    flow.append(("Valid, de-duplicated TMDB id", len(df)))

    for c in ["budget", "revenue", "runtime", "popularity", "vote_count", "vote_average"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date"].dt.year
    # Franchise position, computed on ALL TMDB films (before filtering) so that a
    # film counts as a sequel only if an earlier installment exists anywhere in TMDB.
    df["collection_id"] = df["belongs_to_collection"].apply(_collection_id)
    first = df.dropna(subset=["collection_id", "release_date"]).groupby("collection_id")["release_date"].min()
    df["collection_first"] = df["collection_id"].map(first)
    df["month"] = df["release_date"].dt.month

    df = df[df["status"] == "Released"]
    flow.append(("Status = Released", len(df)))

    df = df[df["year"].between(YEAR_MIN, YEAR_MAX)]
    flow.append((f"Released {YEAR_MIN}-{YEAR_MAX}", len(df)))

    df = df[df["runtime"].between(RUNTIME_MIN, RUNTIME_MAX)]
    flow.append((f"Runtime {RUNTIME_MIN}-{RUNTIME_MAX} min", len(df)))
    universe = df.copy()   # used later for the selection-bias check

    df = df[(df["budget"] > 0) & (df["revenue"] > 0)]
    flow.append(("Budget and revenue reported (> 0)", len(df)))

    df = df[(df["budget"] >= min_dollars) & (df["revenue"] >= min_dollars)]
    flow.append((f"Budget and revenue >= ${min_dollars:,.0f} (quality-control threshold)", len(df)))

    df["genre_list"] = df["genres"].apply(parse_names)
    df = df[df["genre_list"].str.len() > 0]
    flow.append(("At least one genre", len(df)))

    flow = pd.DataFrame(flow, columns=["step", "n_movies"])
    return df.reset_index(drop=True), flow, universe


# --------------------------------------------------------------------------
# [2/9] Features
# --------------------------------------------------------------------------
def build_features(df: pd.DataFrame):
    d = df.copy()
    d["log_revenue"] = np.log(d["revenue"])
    d["log_budget"] = np.log(d["budget"])
    d["log_roi"] = d["log_revenue"] - d["log_budget"]
    d["budget_c"] = d["log_budget"] - d["log_budget"].median()
    d["year_c"] = (d["year"] - 2000) / 10.0               # decades from 2000
    d["year_c2"] = d["year_c"] ** 2
    d["runtime_c"] = (d["runtime"] - 105) / 10.0          # per 10 minutes
    d["english"] = (d["original_language"] == "en").astype(int)
    d["us_production"] = d["production_countries"].apply(
        lambda s: int("US" in parse_names(s, "iso_3166_1")))
    in_coll = d["collection_id"].notna()
    # sequel = a later installment (known before release); originator = first film of a
    # collection, which is only a "franchise" in hindsight (look-ahead / success bias)
    d["sequel"] = (in_coll & (d["release_date"] > d["collection_first"])).astype(int)
    d["originator"] = (in_coll & (d["sequel"] == 0)).astype(int)
    d["franchise_any"] = in_coll.astype(int)
    d["month_name"] = pd.Categorical(d["month"].map(lambda m: MONTHS[int(m) - 1]),
                                     categories=MONTHS)
    d["season"] = np.select([d["month"].isin([5, 6, 7]), d["month"].isin([11, 12])],
                            ["Summer (May-Jul)", "Holiday (Nov-Dec)"], "Other months")

    counts = d["genre_list"].explode().value_counts()
    genres = [g for g in counts.index if counts[g] >= MIN_GENRE_N and g not in ("Foreign", "TV Movie")]
    gcols = {}
    for g in genres:
        col = "g_" + g.replace(" ", "_")
        d[col] = d["genre_list"].apply(lambda L, g=g: int(g in L))
        gcols[g] = col
    d["primary_genre"] = d["genre_list"].apply(lambda L: next((x for x in L if x in gcols), "Other"))
    # post-release audience metrics (used ONLY in the leakage experiment)
    d["log_votes"] = np.log1p(d["vote_count"])
    d["log_popularity"] = np.log1p(d["popularity"])
    return d, gcols


def block_columns(d, gcols):
    """Predictor blocks used for inference, variance decomposition and prediction."""
    month_dummies = pd.get_dummies(d["month_name"], prefix="m", drop_first=True).astype(int)
    for c in month_dummies:
        d[c] = month_dummies[c]
    return {
        "Budget": ["budget_c"],
        "Genre": list(gcols.values()),
        "Release month": list(month_dummies.columns),
        "Release year (era)": ["year_c", "year_c2"],
        "Sequel": ["sequel"],
        "Runtime, language, US": ["runtime_c", "english", "us_production"],
    }


# --------------------------------------------------------------------------
# [3/9] EDA figures
# --------------------------------------------------------------------------
def fig_distributions(d):
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.1))
    ax[0].hist(d["revenue"] / 1e6, bins=80, color=C["blue"], edgecolor="white", linewidth=0.3)
    ax[0].set_xlabel("Revenue (US$ millions)")
    ax[0].set_ylabel("Number of movies")
    ax[0].set_title(f"Raw (skew {stats.skew(d['revenue']):.1f})")
    ax[1].hist(d["log_revenue"], bins=60, color=C["blue"], edgecolor="white", linewidth=0.3)
    ax[1].set_xlabel("log(revenue)")
    ax[1].set_title(f"Log (skew {stats.skew(d['log_revenue']):.2f})")
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_revenue_distribution.png")
    plt.close(fig)


def fig_budget_revenue(d, slope, intercept):
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    hb = ax.hexbin(d["log_budget"] / np.log(10), d["log_revenue"] / np.log(10), gridsize=40,
                   cmap="Blues", mincnt=1, bins="log", linewidths=0.2)
    xs = np.linspace(d["log_budget"].min(), d["log_budget"].max(), 100)
    ax.plot(xs / np.log(10), (intercept + slope * xs) / np.log(10), color=C["orange"], lw=2,
            label=f"OLS (elasticity {slope:.2f})")
    lw = lowess(d["log_revenue"], d["log_budget"], frac=0.3)
    ax.plot(lw[:, 0] / np.log(10), lw[:, 1] / np.log(10), color=C["ink"], lw=1.5, ls="--", label="LOWESS")
    ax.plot(xs / np.log(10), xs / np.log(10), color=C["ink2"], lw=1, ls=":", label="Revenue = budget")
    ax.set_xlabel("log10(budget, US$)")
    ax.set_ylabel("log10(revenue, US$)")
    ax.legend(loc="upper left", fontsize=7)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Movies per cell", color=C["ink2"])
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_budget_vs_revenue.png")
    plt.close(fig)


def fig_trends(d):
    g = d.groupby("year").agg(n=("id", "size"), med_rev=("revenue", "median"),
                              med_bud=("budget", "median"), med_roi=("log_roi", "median"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ax[0].bar(g.index, g["n"], color=C["blue"], width=0.8)
    ax[0].set_title("Movies per release year in the sample")
    ax[0].set_ylabel("Movies")
    ax[0].grid(axis="x", visible=False)
    ax[1].plot(g.index, np.exp(g["med_roi"]), color=C["blue"], lw=2, marker="o", ms=3)
    ax[1].axhline(1, color=C["ink2"], lw=1, ls=":")
    ax[1].set_title("Median revenue / budget ratio by year")
    ax[1].set_ylabel("Revenue / budget (median)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_s1_trends.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# [4/9] Hypothesis tests
# --------------------------------------------------------------------------
def bootstrap_corr(x, y, n_boot, rng, method="pearson"):
    n = len(x)
    f = (lambda a, b: np.corrcoef(a, b)[0, 1]) if method == "pearson" else \
        (lambda a, b: stats.spearmanr(a, b)[0])
    reps = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        reps.append(f(x[i], y[i]))
    return np.percentile(reps, [2.5, 97.5])


def budget_association(d, n_boot, rng):
    x, y = d["log_budget"].values, d["log_revenue"].values
    r, p = stats.pearsonr(x, y)
    rho, p_s = stats.spearmanr(x, y)
    simple = smf.ols("log_revenue ~ log_budget", d).fit(cov_type="HC3")
    roi = smf.ols("log_roi ~ log_budget", d).fit(cov_type="HC3")
    out = {
        "pearson_r_log": r, "pearson_p": p,
        "pearson_ci": bootstrap_corr(x, y, n_boot, rng).tolist(),
        "spearman_rho": rho, "spearman_p": p_s,
        "spearman_ci": bootstrap_corr(x, y, min(n_boot, 300), rng, "spearman").tolist(),
        "pearson_r_raw_dollars": stats.pearsonr(d["budget"], d["revenue"])[0],
        "simple_elasticity": simple.params["log_budget"],
        "simple_elasticity_ci": simple.conf_int().loc["log_budget"].tolist(),
        "simple_r2": simple.rsquared,
        "roi_slope": roi.params["log_budget"],
        "roi_slope_ci": roi.conf_int().loc["log_budget"].tolist(),
        "share_revenue_gt_budget": float((d["revenue"] > d["budget"]).mean()),
    }
    return out, simple


def genre_marginal_tests(d, gcols):
    rows = []
    for g, col in gcols.items():
        a = d.loc[d[col] == 1, "log_revenue"]
        b = d.loc[d[col] == 0, "log_revenue"]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        diff = a.mean() - b.mean()
        ar = d.loc[d[col] == 1, "log_roi"]
        br = d.loc[d[col] == 0, "log_roi"]
        se_r = np.sqrt(ar.var() / len(ar) + br.var() / len(br))
        dr = ar.mean() - br.mean()
        rows.append({"genre": g, "n": len(a), "marginal_diff": diff,
                     "roi_marg": dr, "roi_marg_lo": dr - 1.96 * se_r, "roi_marg_hi": dr + 1.96 * se_r,
                     "roi_marg_p": stats.ttest_ind(ar, br, equal_var=False).pvalue,
                     "median_roi_with": float(np.exp(ar.median())),
                     "marginal_lo": diff - 1.96 * se, "marginal_hi": diff + 1.96 * se,
                     "welch_t": t, "p_value": p,
                     "median_rev_with_M": np.exp(a.median()) / 1e6,
                     "median_rev_without_M": np.exp(b.median()) / 1e6})
    out = pd.DataFrame(rows)
    out["p_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    groups = [grp["log_revenue"].values for _, grp in d.groupby("primary_genre") if len(grp) >= 20]
    kw = stats.kruskal(*groups)
    return out, {"kruskal_H": kw.statistic, "kruskal_p": kw.pvalue, "k_groups": len(groups)}


def month_marginal_tests(d):
    groups = [g["log_revenue"].values for _, g in d.groupby("month")]
    kw = stats.kruskal(*groups)
    an = stats.f_oneway(*groups)
    grand = d["log_revenue"].mean()
    rows = []
    for m in range(1, 13):
        v = d.loc[d["month"] == m, "log_revenue"]
        se = v.std() / np.sqrt(len(v))
        rows.append({"month": MONTHS[m - 1], "n": len(v), "marginal_dev": v.mean() - grand,
                     "marginal_lo": v.mean() - grand - 1.96 * se,
                     "marginal_hi": v.mean() - grand + 1.96 * se,
                     "median_rev_M": np.exp(v.median()) / 1e6,
                     "median_budget_M": d.loc[d["month"] == m, "budget"].median() / 1e6})
    return pd.DataFrame(rows), {"kruskal_H": kw.statistic, "kruskal_p": kw.pvalue,
                                "anova_F": an.statistic, "anova_p": an.pvalue}


# --------------------------------------------------------------------------
# [5/9] Multiple regression + diagnostics
# --------------------------------------------------------------------------
def fit_full(d, blocks, outcome="log_revenue", cov="HC3", data=None):
    data = d if data is None else data
    cols = [c for b in blocks.values() for c in b]
    X = sm.add_constant(data[cols].astype(float))
    return sm.OLS(data[outcome], X).fit(cov_type=cov), cols


def month_conditional_effects(res, blocks):
    """Month effects as deviations from the average month (HC3 contrasts)."""
    names = list(res.params.index)
    mcols = blocks["Release month"]               # Feb..Dec, Jan is reference
    rows = []
    for k, mon in enumerate(MONTHS):
        L = np.zeros(len(names))
        for c in mcols:
            L[names.index(c)] -= 1 / 12
        if k > 0:
            L[names.index(mcols[k - 1])] += 1
        tt = res.t_test(L)
        lo, hi = np.asarray(tt.conf_int()).ravel()
        rows.append({"month": mon, "cond_dev": float(np.asarray(tt.effect).ravel()[0]),
                     "cond_lo": lo, "cond_hi": hi, "cond_p": float(np.asarray(tt.pvalue).ravel()[0])})
    return pd.DataFrame(rows)


def block_wald(res, cols):
    names = list(res.params.index)
    R = np.zeros((len(cols), len(names)))
    for i, c in enumerate(cols):
        R[i, names.index(c)] = 1
    w = res.wald_test(R, scalar=True)
    return {"chi2": float(w.statistic), "df": len(cols), "p": float(w.pvalue)}


def diagnostics(d, res, cols):
    resid, fitted = res.resid, res.fittedvalues
    X = sm.add_constant(d[cols].astype(float))
    bp = het_breuschpagan(resid, X)
    ols_plain = sm.OLS(d["log_revenue"], X).fit()
    infl = ols_plain.get_influence()
    cooks = infl.cooks_distance[0]
    cont = ["budget_c", "year_c", "runtime_c", "english", "us_production", "sequel"]
    Xc = sm.add_constant(d[cont].astype(float))
    vif = {c: variance_inflation_factor(Xc.values, i) for i, c in enumerate(Xc.columns) if c != "const"}
    Xall = X.values
    vif_all = [variance_inflation_factor(Xall, i) for i in range(1, Xall.shape[1])]
    bc_lambda = stats.boxcox(d["revenue"].values)[1]
    jb = stats.jarque_bera(resid)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax[0].scatter(fitted, resid, s=3, alpha=0.25, color=C["blue"], linewidths=0)
    lw = lowess(resid, fitted, frac=0.3)
    ax[0].plot(lw[:, 0], lw[:, 1], color=C["orange"], lw=2)
    ax[0].axhline(0, color=C["ink2"], lw=1, ls=":")
    ax[0].set(xlabel="Fitted log(revenue)", ylabel="Residual", title="Residuals vs fitted")
    sm.qqplot(resid, line="s", ax=ax[1], markersize=2, alpha=0.4, color=C["blue"])
    ax[1].get_lines()[1].set_color(C["orange"])
    ax[1].set_title("Normal Q-Q of residuals")
    ax[2].hist(resid, bins=60, color=C["blue"], edgecolor="white", linewidth=0.3)
    ax[2].set(xlabel="Residual", title=f"Residual skewness {stats.skew(resid):.2f}")
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_regression_diagnostics.png")
    plt.close(fig)

    top = d.assign(cooks=cooks).nlargest(8, "cooks")[["title", "year", "budget", "revenue", "cooks"]]
    return {
        "breusch_pagan_LM": bp[0], "breusch_pagan_p": bp[1],
        "jarque_bera": float(jb.statistic), "resid_skew": float(stats.skew(resid)),
        "resid_kurtosis": float(stats.kurtosis(resid)),
        "boxcox_lambda_revenue": bc_lambda,
        "vif_continuous": vif, "vif_max_all": float(np.max(vif_all)),
        "n_cooks_gt_4n": int((cooks > 4 / len(d)).sum()),
        "share_resid_below_minus2": float((resid < -2).mean()),
        "share_resid_above_plus2": float((resid > 2).mean()),
    }, top, cooks


# --------------------------------------------------------------------------
# [6/9] Variance decomposition (Shapley / LMG)
# --------------------------------------------------------------------------
def _r2(Xmat, y):
    X1 = np.column_stack([np.ones(len(y)), Xmat]) if Xmat.shape[1] else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    return 1 - resid.var() / y.var()


def lmg_shares(Xblocks, y):
    names = list(Xblocks)
    k = len(names)
    r2 = {}
    for size in range(k + 1):
        for S in itertools.combinations(range(k), size):
            mats = [Xblocks[names[j]] for j in S]
            r2[S] = _r2(np.column_stack(mats) if mats else np.empty((len(y), 0)), y)
    from math import factorial
    shap = {}
    for j in range(k):
        val = 0.0
        others = [i for i in range(k) if i != j]
        for size in range(k):
            for S in itertools.combinations(others, size):
                w = factorial(size) * factorial(k - size - 1) / factorial(k)
                val += w * (r2[tuple(sorted(S + (j,)))] - r2[S])
        shap[names[j]] = val
    # "alone" and "last" (unique) contributions for context
    full = r2[tuple(range(k))]
    alone = {names[j]: r2[(j,)] for j in range(k)}
    unique = {names[j]: full - r2[tuple(i for i in range(k) if i != j)] for j in range(k)}
    return shap, alone, unique, full


def variance_decomposition(d, blocks, n_boot, rng, outcome="log_revenue"):
    Xb = {b: d[c].astype(float).values for b, c in blocks.items()}
    y = d[outcome].values
    shap, alone, unique, full = lmg_shares(Xb, y)
    reps = {b: [] for b in blocks}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        s, *_ = lmg_shares({b: X[i] for b, X in Xb.items()}, y[i])
        for b in blocks:
            reps[b].append(s[b])
    tab = pd.DataFrame({
        "block": list(blocks),
        "shapley_r2": [shap[b] for b in blocks],
        "ci_lo": [np.percentile(reps[b], 2.5) if reps[b] else np.nan for b in blocks],
        "ci_hi": [np.percentile(reps[b], 97.5) if reps[b] else np.nan for b in blocks],
        "r2_alone": [alone[b] for b in blocks],
        "r2_unique_last": [unique[b] for b in blocks],
    })
    tab["share_of_explained"] = tab["shapley_r2"] / full
    return tab, full


# --------------------------------------------------------------------------
# [7/9] Predictive comparison
# --------------------------------------------------------------------------
def forward_year_splits(years, blocks=((2001, 2002), (2003, 2004), (2005, 2006), (2007, 2008), (2009, 2010))):
    """Expanding-window validation inside the training years: train on all films released
    before a block of years, validate on that block. Returns positional index pairs."""
    return [(np.where(years < lo)[0], np.where((years >= lo) & (years <= hi))[0]) for lo, hi in blocks]


def predictive_comparison(d, blocks, n_boot, rng):
    cols = [c for b in blocks.values() for c in b]
    tr = d[d["year"] <= TRAIN_LAST_YEAR]
    te = d[d["year"] > TRAIN_LAST_YEAR]
    ytr, yte = tr["log_revenue"].values, te["log_revenue"].values

    # Every tuning and validation step below uses the training years only. Validation is
    # forward-chaining by release year: each block of years is predicted from earlier years.
    tr = tr.reset_index(drop=True)
    splits = forward_year_splits(tr["year"].values)
    gbm = GridSearchCV(
        HistGradientBoostingRegressor(random_state=SEED),
        {"learning_rate": [0.03, 0.1], "max_depth": [3, None], "max_iter": [200, 400],
         "min_samples_leaf": [20, 50]},
        cv=splits, scoring="neg_root_mean_squared_error", n_jobs=-1)
    models = {
        "Mean only": None,
        "OLS: budget only": ("budget", LinearRegression()),
        "OLS: all pre-release features": ("all", LinearRegression()),
        "Ridge (CV)": ("all", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30), cv=splits))),
        "Lasso (CV)": ("all", make_pipeline(StandardScaler(), LassoCV(cv=splits, random_state=SEED))),
        "Random forest": ("all", RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                                        n_jobs=-1, random_state=SEED)),
        "Gradient boosting (tuned)": ("all", gbm),
    }
    feats = {"budget": ["budget_c"], "all": cols}
    rows, preds = [], {}
    for name, spec in models.items():
        if spec is None:
            p = np.full(len(yte), ytr.mean())
            cv = np.nan
        else:
            fs, m = spec
            m.fit(tr[feats[fs]].values, ytr)
            p = m.predict(te[feats[fs]].values)
            # validation error of the tuned model (hyper-parameters fixed at their training-CV choice)
            if name == "Gradient boosting (tuned)":
                est = m.best_estimator_
            elif name == "Ridge (CV)":
                est = make_pipeline(StandardScaler(), Ridge(alpha=m[-1].alpha_))
            elif name == "Lasso (CV)":
                est = make_pipeline(StandardScaler(), Lasso(alpha=m[-1].alpha_))
            else:
                est = m
            cv = -cross_val_score(est, tr[feats[fs]].values, ytr, cv=splits,
                                  scoring="neg_root_mean_squared_error").mean()
        preds[name] = p
        ape = np.abs(np.exp(p) - np.exp(yte)) / np.exp(yte)
        rows.append({"model": name, "test_rmse_log": np.sqrt(mean_squared_error(yte, p)),
                     "test_mae_log": mean_absolute_error(yte, p),
                     "test_r2_log": r2_score(yte, p),
                     "test_median_ape_dollars": np.median(ape),
                     "test_within_2x": float(np.mean(np.abs(p - yte) < np.log(2))),
                     "cv_forward_rmse_log_train": cv})
    tab = pd.DataFrame(rows)

    # bootstrap CIs on test RMSE and paired differences vs OLS
    base = preds["OLS: all pre-release features"]
    n = len(yte)
    ci, diffs = {k: [] for k in preds}, {k: [] for k in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        rb = np.sqrt(np.mean((yte[i] - base[i]) ** 2))
        for k, p in preds.items():
            r = np.sqrt(np.mean((yte[i] - p[i]) ** 2))
            ci[k].append(r)
            diffs[k].append(r - rb)
    tab["rmse_ci_lo"] = [np.percentile(ci[k], 2.5) for k in tab["model"]]
    tab["rmse_ci_hi"] = [np.percentile(ci[k], 97.5) for k in tab["model"]]
    tab["diff_vs_ols_lo"] = [np.percentile(diffs[k], 2.5) for k in tab["model"]]
    tab["diff_vs_ols_hi"] = [np.percentile(diffs[k], 97.5) for k in tab["model"]]
    tab["gbm_best_params"] = ""
    tab.loc[tab["model"] == "Gradient boosting (tuned)", "gbm_best_params"] = str(gbm.best_params_)

    # Leakage experiment: add post-release audience metrics
    leak_cols = cols + ["log_votes", "log_popularity", "vote_average"]
    leak = []
    for name, m in [("OLS", LinearRegression()),
                    ("Gradient boosting", HistGradientBoostingRegressor(random_state=SEED, **gbm.best_params_))]:
        for label, fs in [("pre-release only", cols), ("+ post-release votes/popularity", leak_cols)]:
            m.fit(tr[fs].values, ytr)
            p = m.predict(te[fs].values)
            leak.append({"model": name, "features": label,
                         "test_r2_log": r2_score(yte, p),
                         "test_rmse_log": np.sqrt(mean_squared_error(yte, p))})
    leak = pd.DataFrame(leak)
    split = {"n_train": len(tr), "n_test": len(te),
             "train_years": f"{int(tr.year.min())}-{int(tr.year.max())}",
             "test_years": f"{int(te.year.min())}-{int(te.year.max())}"}
    return tab, leak, split


def fig_model_comparison(tab, leak):
    t = tab[tab["model"] != "Mean only"].iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(t))
    ax[0].errorbar(t["test_rmse_log"], y,
                   xerr=[t["test_rmse_log"] - t["rmse_ci_lo"], t["rmse_ci_hi"] - t["test_rmse_log"]],
                   fmt="o", color=C["blue"], ms=6, capsize=3, lw=1.5)
    mean_rmse = tab.loc[tab["model"] == "Mean only", "test_rmse_log"].item()
    ax[0].axvline(mean_rmse, color=C["ink2"], ls=":", lw=1)
    ax[0].text(mean_rmse - 0.02, -0.35, f"mean-only\nbaseline {mean_rmse:.2f}", color=C["ink2"],
               fontsize=7, ha="right", va="bottom")
    ax[0].set_yticks(y, t["model"])
    ax[0].set_xlabel("Test RMSE, log(revenue) (2011-2016)")
    ax[0].set_title("Held-out error (95% bootstrap CI)")
    ax[0].grid(axis="y", visible=False)
    models = leak["model"].unique()
    w = 0.38
    for k, (lab, col) in enumerate([("pre-release only", C["blue"]),
                                     ("+ post-release votes/popularity", C["orange"])]):
        vals = [leak[(leak.model == m) & (leak.features == lab)]["test_r2_log"].item() for m in models]
        bars = ax[1].bar(np.arange(len(models)) + (k - 0.5) * w, vals, w * 0.92, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7,
                       color=C["ink"])
    ax[1].set_xticks(np.arange(len(models)), models)
    ax[1].set_ylabel("Test R², log(revenue)")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Leakage from post-release metrics")
    ax[1].legend(fontsize=7, loc="upper left")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_model_comparison.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figures for inference results
# --------------------------------------------------------------------------
def fig_genres(gt):
    g = gt.sort_values("cond_coef")
    y = np.arange(len(g))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    ax[0].hlines(y, g["marginal_diff"], g["cond_coef"], color=C["axis"], lw=1.5, zorder=1)
    ax[0].scatter(g["marginal_diff"], y, color=C["ink2"], s=22, zorder=2, label="Marginal (raw difference)",
                  facecolors="white", linewidths=1.3)
    ax[0].errorbar(g["cond_coef"], y, xerr=[g["cond_coef"] - g["cond_lo"], g["cond_hi"] - g["cond_coef"]],
                   fmt="o", color=C["blue"], ms=5, capsize=2, lw=1.2, zorder=3,
                   label="Conditional on budget & controls")
    ax[0].axvline(0, color=C["ink2"], lw=1)
    ax[0].set_yticks(y, g["genre"])
    ax[0].set_xlabel("Effect on log(revenue)")
    ax[0].set_title("Revenue: genre effect shrinks after controls")
    ax[0].grid(axis="y", visible=False)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    ax[1].errorbar(g["roi_marg"], y, xerr=[g["roi_marg"] - g["roi_marg_lo"], g["roi_marg_hi"] - g["roi_marg"]],
                   fmt="o", color=C["orange"], ms=5, capsize=2, lw=1.2)
    ax[1].axvline(0, color=C["ink2"], lw=1)
    ax[1].set_xlabel("Raw difference in log(revenue / budget)")
    ax[1].set_title("Return per budget dollar (unadjusted)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "fig3_genre_effects.png")
    plt.close(fig)


def fig_months(mt):
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.errorbar(x - 0.17, mt["marginal_dev"],
                yerr=[mt["marginal_dev"] - mt["marginal_lo"], mt["marginal_hi"] - mt["marginal_dev"]],
                fmt="o", color=C["ink2"], mfc="white", ms=4, capsize=1.5, lw=1, label="Raw")
    ax.errorbar(x + 0.17, mt["cond_dev"], yerr=[mt["cond_dev"] - mt["cond_lo"], mt["cond_hi"] - mt["cond_dev"]],
                fmt="o", color=C["blue"], ms=4, capsize=1.5, lw=1, label="Adjusted")
    ax.axhline(0, color=C["ink2"], lw=1)
    for lo, hi in [(3.5, 6.5), (9.5, 11.5)]:
        ax.axvspan(lo, hi, color=C["yellow"], alpha=0.12, lw=0)
    ax.set_xticks(x, [m[0] for m in MONTHS])
    ax.set_ylabel("Deviation from average month,\nlog(revenue)", fontsize=8)
    ax.set_ylim(-1.15, 1.0)
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_release_month_effects.png")
    plt.close(fig)


def fig_lmg(tab, full_r2):
    t = tab.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(3.9, 2.3))
    ax.barh(y, t["shapley_r2"], color=C["blue"], height=0.6)
    ax.errorbar(t["shapley_r2"], y, xerr=[t["shapley_r2"] - t["ci_lo"], t["ci_hi"] - t["shapley_r2"]],
                fmt="none", ecolor=C["ink"], capsize=3, lw=1)
    for yi, v, hi, s in zip(y, t["shapley_r2"], t["ci_hi"], t["share_of_explained"]):
        ax.text(hi + 0.008, yi, f"{v:.3f}  ({s:.0%})", va="center", fontsize=7, color=C["ink"])
    ax.set_yticks(y, t["block"])
    ax.set_xlabel(f"Shapley (LMG) R² share  (total R² = {full_r2:.3f})")
    ax.set_xlim(0, max(t["ci_hi"]) * 1.35)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_variance_decomposition.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# [8/9] Sensitivity & selection
# --------------------------------------------------------------------------
def sensitivity(d, blocks, cooks, gcols):
    specs = {
        "Main specification": d,
        "Budget & revenue >= $1M": d[(d.budget >= 1e6) & (d.revenue >= 1e6)],
        "US-produced, English-language": d[(d.us_production == 1) & (d.english == 1)],
        "Drop influential (Cook's D > 4/n)": d[cooks <= 4 / len(d)],
        "Released 2000-2016 only": d[d.year >= 2000],
    }
    keys = {"budget_c": "Budget elasticity", gcols.get("Horror", ""): "Horror",
            gcols.get("Animation", ""): "Animation", gcols.get("Drama", ""): "Drama",
            "sequel": "Sequel"}
    rows = []
    for name, sub in specs.items():
        sub = sub.copy()
        res, _ = fit_full(sub, blocks)
        row = {"specification": name, "n": len(sub), "r2": res.rsquared}
        for k, lab in keys.items():
            if k in res.params:
                row[lab] = res.params[k]
                row[lab + " CI"] = "[{:.2f}, {:.2f}]".format(*res.conf_int().loc[k])
        sm_ = d if name == "Main specification" else sub
        sm_ = sm_.copy()
        sm_["summer"] = sm_["month"].isin([5, 6, 7]).astype(int)
        sm_["holiday"] = sm_["month"].isin([11, 12]).astype(int)
        bl = dict(blocks)
        bl["Release month"] = ["summer", "holiday"]
        r2, _ = fit_full(sm_, bl)
        row["Summer (May-Jul)"] = r2.params["summer"]
        row["Holiday (Nov-Dec)"] = r2.params["holiday"]
        rows.append(row)
    # median (quantile) regression for the main spec
    cols = [c for b in blocks.values() for c in b]
    qr = sm.QuantReg(d["log_revenue"], sm.add_constant(d[cols].astype(float))).fit(q=0.5)
    row = {"specification": "Median regression (main sample)", "n": len(d), "r2": np.nan}
    for k, lab in keys.items():
        if k in qr.params:
            row[lab] = qr.params[k]
            row[lab + " CI"] = "[{:.2f}, {:.2f}]".format(*qr.conf_int().loc[k])
    rows.append(row)
    return pd.DataFrame(rows)


def threshold_sensitivity(thresholds=(1, 1_000, 10_000, 100_000, 1_000_000)):
    """Re-run the main regression with different minimum budget/revenue thresholds."""
    rows = []
    for t in thresholds:
        df_t, _, _ = load_and_filter(min_dollars=t)
        d_t, g_t = build_features(df_t)
        b_t = block_columns(d_t, g_t)
        res, _ = fit_full(d_t, b_t)
        row = {"min_budget_and_revenue": t, "n": len(d_t), "r2": res.rsquared}
        for k, lab in [("budget_c", "Budget elasticity"), ("sequel", "Sequel"),
                       (g_t.get("Family"), "Family"), (g_t.get("Animation"), "Animation"),
                       (g_t.get("Drama"), "Drama"), (g_t.get("Horror"), "Horror")]:
            row[lab] = res.params[k]
            row[lab + " CI"] = "[{:.2f}, {:.2f}]".format(*res.conf_int().loc[k])
        rows.append(row)
    return pd.DataFrame(rows)


def selection_check(d, universe):
    u = universe.copy()
    u["in_sample"] = u["id"].isin(d["id"])
    u["english"] = (u["original_language"] == "en").astype(int)
    u["us"] = u["production_countries"].apply(lambda s: int("US" in parse_names(s, "iso_3166_1")))
    t = u.groupby("in_sample").agg(n=("id", "size"), median_vote_count=("vote_count", "median"),
                                   median_popularity=("popularity", "median"),
                                   share_english=("english", "mean"), share_us=("us", "mean"),
                                   median_runtime=("runtime", "median"))
    t.index = ["Excluded (no usable budget/revenue)", "Analysis sample"]
    return t.reset_index().rename(columns={"index": "group"})


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(n_boot: int = 1000):
    rng = np.random.default_rng(SEED)
    for p in (PROCESSED, RESULTS, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print("Beyond Prediction: What Drives Movie Box Office Success?")
    print("=" * 64)

    banner("[1/9] Loading TMDB metadata and applying filters...")
    df, flow, universe = load_and_filter()
    flow.to_csv(RESULTS / "sample_flow.csv", index=False)
    for _, r in flow.iterrows():
        print(f"  {r['step']:<58s} {r['n_movies']:>7,}")

    banner("[2/9] Building features...")
    d, gcols = build_features(df)
    blocks = block_columns(d, gcols)
    keep = ["id", "title", "year", "month", "budget", "revenue", "runtime", "original_language",
            "primary_genre", "season", "english", "us_production", "sequel", "originator", "log_revenue",
            "log_budget", "log_roi"] + list(gcols.values())
    d[keep].to_csv(PROCESSED / "analysis_sample.csv", index=False)
    print(f"  {len(d):,} movies, {len(gcols)} genres, {sum(len(v) for v in blocks.values())} predictors")

    banner("[3/9] Exploratory analysis...")
    desc = d[["budget", "revenue", "runtime"]].describe(percentiles=[.25, .5, .75, .9, .99]).T
    desc.to_csv(RESULTS / "descriptive_stats.csv")
    fig_distributions(d)
    fig_trends(d)

    banner("[4/9] Hypothesis tests (budget, genre, release month)...")
    budget, simple = budget_association(d, n_boot, rng)
    fig_budget_revenue(d, simple.params["log_budget"], simple.params["Intercept"])
    print(f"  log-log Pearson r = {budget['pearson_r_log']:.3f} "
          f"(95% CI {budget['pearson_ci'][0]:.3f}-{budget['pearson_ci'][1]:.3f})")
    g_marg, g_kw = genre_marginal_tests(d, gcols)
    m_marg, m_kw = month_marginal_tests(d)
    print(f"  Kruskal-Wallis primary genre H = {g_kw['kruskal_H']:.1f}, p = {g_kw['kruskal_p']:.2e}")
    print(f"  Kruskal-Wallis release month  H = {m_kw['kruskal_H']:.1f}, p = {m_kw['kruskal_p']:.2e}")

    banner("[5/9] Multiple regression (HC3) and assumption checks...")
    res, cols = fit_full(d, blocks)
    coef = pd.DataFrame({"coef": res.params, "se_hc3": res.bse, "ci_lo": res.conf_int()[0],
                         "ci_hi": res.conf_int()[1], "p": res.pvalues})
    coef["pct_effect"] = np.exp(coef["coef"]) - 1
    coef.to_csv(RESULTS / "regression_full_model.csv")
    inv = {v: k for k, v in gcols.items()}
    gt = g_marg.copy()
    gt["cond_coef"] = [res.params[gcols[g]] for g in gt["genre"]]
    gt["cond_lo"] = [res.conf_int().loc[gcols[g], 0] for g in gt["genre"]]
    gt["cond_hi"] = [res.conf_int().loc[gcols[g], 1] for g in gt["genre"]]
    gt["cond_p"] = [res.pvalues[gcols[g]] for g in gt["genre"]]
    gt["cond_p_bh"] = multipletests(gt["cond_p"], method="fdr_bh")[1]
    gt["roi_marg_p_bh"] = multipletests(gt["roi_marg_p"], method="fdr_bh")[1]
    gt = gt.sort_values("cond_coef", ascending=False)
    gt.to_csv(RESULTS / "genre_effects.csv", index=False)
    fig_genres(gt)
    mt = m_marg.merge(month_conditional_effects(res, blocks), on="month")
    mt.to_csv(RESULTS / "month_effects.csv", index=False)
    fig_months(mt)
    wald = {b: block_wald(res, c) for b, c in blocks.items() if len(c) > 1}
    # Look-ahead check: TMDB tags the FIRST film of a series as part of a collection too.
    la_cols = [c for c in cols if c != "sequel"] + ["sequel", "originator"]
    la = sm.OLS(d["log_revenue"], sm.add_constant(d[la_cols].astype(float))).fit(cov_type="HC3")
    nf_cols = [c for c in cols if c != "sequel"] + ["franchise_any"]
    nf = sm.OLS(d["log_revenue"], sm.add_constant(d[nf_cols].astype(float))).fit(cov_type="HC3")
    lookahead = {"n_sequel": int(d.sequel.sum()), "n_originator": int(d.originator.sum()),
                 "sequel_coef": la.params["sequel"], "sequel_ci": la.conf_int().loc["sequel"].tolist(),
                 "originator_coef": la.params["originator"],
                 "originator_ci": la.conf_int().loc["originator"].tolist(),
                 "naive_collection_flag_coef": nf.params["franchise_any"],
                 "r2_with_naive_flag": nf.rsquared, "r2_with_sequel_flag": res.rsquared}
    diag, top_infl, cooks = diagnostics(d, res, cols)
    top_infl.to_csv(RESULTS / "most_influential_movies.csv", index=False)
    print(f"  Full model R² = {res.rsquared:.3f} (adj {res.rsquared_adj:.3f}); "
          f"budget elasticity = {res.params['budget_c']:.3f}")
    print(f"  Breusch-Pagan p = {diag['breusch_pagan_p']:.1e}; max VIF = {diag['vif_max_all']:.2f}; "
          f"Box-Cox lambda = {diag['boxcox_lambda_revenue']:.3f}")

    banner(f"[6/9] Shapley/LMG variance decomposition ({n_boot // 2} bootstrap reps)...")
    lmg, full_r2 = variance_decomposition(d, blocks, n_boot // 2, rng)
    lmg.to_csv(RESULTS / "variance_decomposition.csv", index=False)
    fig_lmg(lmg, full_r2)
    lmg_roi, full_r2_roi = variance_decomposition(d, blocks, 0, rng, outcome="log_roi")
    lmg_roi.to_csv(RESULTS / "variance_decomposition_roi.csv", index=False)
    for _, r in lmg.iterrows():
        print(f"  {r['block']:<42s} {r['shapley_r2']:.3f} ({r['share_of_explained']:.0%})")

    banner("[7/9] Held-out predictive comparison (time-based split)...")
    pred, leak, split = predictive_comparison(d, blocks, n_boot, rng)
    pred.to_csv(RESULTS / "model_comparison.csv", index=False)
    leak.to_csv(RESULTS / "leakage_experiment.csv", index=False)
    fig_model_comparison(pred, leak)
    print(pred[["model", "test_rmse_log", "test_r2_log", "test_median_ape_dollars"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    banner("[8/9] Sensitivity analyses and sample-selection check...")
    sens = sensitivity(d, blocks, cooks, gcols)
    sens.to_csv(RESULTS / "sensitivity_analyses.csv", index=False)
    thr = threshold_sensitivity()
    thr.to_csv(RESULTS / "threshold_sensitivity.csv", index=False)
    sel = selection_check(d, universe)
    sel.to_csv(RESULTS / "selection_check.csv", index=False)
    print(sens[["specification", "n", "Budget elasticity", "Horror", "Summer (May-Jul)"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    banner("[9/9] Writing results/summary.json...")
    summary = {
        "sample": {"n": len(d), "years": f"{YEAR_MIN}-{YEAR_MAX}", "n_genres": len(gcols),
                   "flow": flow.to_dict("records"),
                   "median_budget_M": d.budget.median() / 1e6, "median_revenue_M": d.revenue.median() / 1e6,
                   "revenue_skew_raw": float(stats.skew(d.revenue)),
                   "revenue_skew_log": float(stats.skew(d.log_revenue)),
                   "top1pct_revenue_share": float(d.revenue.nlargest(int(len(d) * 0.01)).sum() / d.revenue.sum()),
                   "top10pct_revenue_share": float(d.revenue.nlargest(int(len(d) * 0.10)).sum() / d.revenue.sum())},
        "budget": budget,
        "genre_tests": g_kw, "month_tests": m_kw,
        "full_model": {"r2": res.rsquared, "adj_r2": res.rsquared_adj, "n_params": int(res.df_model),
                       "budget_elasticity": res.params["budget_c"],
                       "budget_elasticity_ci": res.conf_int().loc["budget_c"].tolist(),
                       "sequel": res.params["sequel"], "sequel_ci": res.conf_int().loc["sequel"].tolist(),
                       "lookahead_check": lookahead,
                       "runtime_per10": res.params["runtime_c"], "english": res.params["english"],
                       "us_production": res.params["us_production"],
                       "block_wald_tests": wald},
        "diagnostics": diag,
        "variance_decomposition": {"full_r2": full_r2, "table": lmg.to_dict("records"),
                                   "roi_full_r2": full_r2_roi, "roi_table": lmg_roi.to_dict("records")},
        "prediction": {"split": split, "table": pred.to_dict("records"), "leakage": leak.to_dict("records")},
        "sensitivity": sens.to_dict("records"),
        "threshold_sensitivity": thr.to_dict("records"),
        "selection": sel.to_dict("records"),
    }
    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(f"  Results -> {RESULTS.relative_to(ROOT)}/, figures -> {FIGURES.relative_to(ROOT)}/")
    print("\nDone.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates (default 1000)")
    main(ap.parse_args().n_boot)
