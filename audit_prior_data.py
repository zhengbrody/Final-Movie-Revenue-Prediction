#!/usr/bin/env python3
"""
Data-quality audit of the earlier movie-revenue project's dataset
=================================================================

The earlier prediction project (see prior_work/) trained models on
prior_work/data/movies.csv and prior_work/data/movie_data_encoded.csv.
This script cross-checks prior_work/data/movies.csv against two other sources:
  (a) the public TMDB snapshot in data/raw/movies_metadata.csv, matched on TMDB id;
  (b) the IMDb file prior_work/data/IMDB-Movie-Data.csv (US domestic gross, 2006-2016),
      matched on title + year. Worldwide revenue can never be below domestic gross,
      so this gives an independent lower bound that does not rely on TMDB.

Findings it reproduces (for the matched films only)
  1. Revenue above ~$50M is about one-tenth of the TMDB value.
  2. Many of these values are below the film's US domestic gross alone.
  3. Films with NO reported revenue in TMDB carry a revenue value in the prior file.
  4. Trailer view/like counts include negative values, which genuine counts cannot have;
     the origin of these fields could not be traced.

Usage
    python audit_prior_data.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT / "prior_work" / "data"
REF = ROOT / "data" / "raw" / "movies_metadata.csv"
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2"}
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
                     "axes.edgecolor": C["axis"], "axes.labelcolor": C["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": C["grid"], "grid.linewidth": 0.6, "xtick.color": C["ink2"],
                     "ytick.color": C["ink2"], "legend.frameon": False})


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    print("=" * 64)
    print("Audit of the earlier project's movie dataset")
    print("=" * 64)

    prior = pd.read_csv(PRIOR / "movies.csv", low_memory=False).rename(columns={" ": "id"})
    ref = pd.read_csv(REF, low_memory=False, usecols=["id", "budget", "revenue", "title"])
    ref["id"] = pd.to_numeric(ref["id"], errors="coerce")
    for c in ["budget", "revenue"]:
        ref[c] = pd.to_numeric(ref[c], errors="coerce")
    ref = ref.dropna(subset=["id"]).drop_duplicates("id")

    j = prior.merge(ref[["id", "budget", "revenue"]], on="id", how="left", suffixes=("", "_tmdb"))
    print(f"\n[1/4] Prior file: {len(prior):,} rows; matched to TMDB snapshot by id: "
          f"{j['revenue_tmdb'].notna().sum():,}")

    lr = np.log10(j["revenue_tmdb"] / j["revenue"])
    j["status"] = np.select(
        [j["revenue_tmdb"].isna(),
         j["revenue_tmdb"] == 0,
         lr.abs() < 0.01,
         (lr - 1).abs() < 0.01],
        ["Not in 2017 TMDB snapshot", "Imputed (TMDB revenue unknown)",
         "Matches TMDB", "Exactly 10x too small"],
        "Other mismatch")
    counts = j["status"].value_counts().rename_axis("status").reset_index(name="n_movies")
    counts["share_of_prior_file"] = counts["n_movies"] / len(j)
    print(counts.to_string(index=False))

    pos = j[j["revenue_tmdb"] > 0]
    bins = [0, 1e7, 5e7, 1e8, 5e8, 3e9]
    by_size = (pos.assign(true_revenue=pd.cut(pos["revenue_tmdb"], bins,
                                              labels=["<$10M", "$10-50M", "$50-100M", "$100-500M", ">$500M"]))
               .groupby("true_revenue", observed=True)["status"].value_counts(normalize=True)
               .unstack(fill_value=0).round(3))
    print("\n[2/4] Share of each status by TRUE revenue band:")
    print(by_size.to_string())
    above = pos[pos["revenue_tmdb"] > 5e7]
    share_scaled_above_50m = float((above["status"] == "Exactly 10x too small").mean())
    lr_above = np.log10(above["revenue_tmdb"] / above["revenue"])
    share_near10_above_50m = float(lr_above.between(0.8, 1.2).mean())    # within +-0.2 decades of 10x
    share_unchanged_above_50m = float((lr_above.abs() < 0.05).mean())

    # budget is fine?
    jb = j[(j["budget_tmdb"] > 0) & (j["budget"] > 0)]
    budget_match = float((np.abs(np.log10(jb["budget_tmdb"] / jb["budget"])) < 0.01).mean())

    # trailer features: implausible values (negative counts, trailers for silent films)
    neg_views = float((prior["trailer_views"] < 0).mean())
    neg_likes = float((prior["trailer_likes"] < 0).mean())
    enc = pd.read_csv(PRIOR / "movie_data_encoded.csv", low_memory=False)
    enc["year"] = pd.to_datetime(enc["release_date"], errors="coerce").dt.year
    pre1930 = enc[enc["year"] < 1930]
    enc_examples = enc[enc["name"].isin(["Avatar", "Avengers: Endgame", "Inception"])][
        ["name", "budget", "revenue"]].round(0).to_dict("records")
    print(f"\n[3/4] Trailer views < 0: {neg_views:.1%} of rows; trailer likes < 0: {neg_likes:.1%}")
    print(f"      Encoded file: {len(pre1930)} pre-1930 films, "
          f"{(pre1930['trailer_views'].abs() > 0).mean():.0%} of them have non-zero 'trailer views'")

    # Independent check against IMDb US domestic gross (does not use TMDB at all)
    imdb = pd.read_csv(PRIOR / "IMDB-Movie-Data.csv")
    imdb = imdb.dropna(subset=["Revenue (Millions)"])
    imdb["key"] = imdb["Title"].str.lower().str.strip() + "|" + imdb["Year"].astype(str)
    pk = prior.assign(key=prior["title"].astype(str).str.lower().str.strip() + "|"
                      + pd.to_datetime(prior["release_date"], errors="coerce", format="mixed").dt.year.astype("Int64").astype(str))
    ji = pk.merge(imdb[["key", "Revenue (Millions)"]], on="key").drop_duplicates("key")
    ji["domestic"] = ji["Revenue (Millions)"] * 1e6
    big = ji[ji["domestic"] > 5e7]
    big_tmdb = big.merge(ref[["id", "revenue"]], on="id", suffixes=("", "_tmdb"))
    big_tmdb = big_tmdb[big_tmdb["revenue_tmdb"] > 0]
    imdb_check = {
        "n_matched_imdb": len(ji), "n_domestic_gt_50M": len(big),
        "share_prior_below_domestic": float((big["revenue"] < big["domestic"]).mean()),
        "median_prior_over_domestic": float((big["revenue"] / big["domestic"]).median()),
        "n_with_tmdb": len(big_tmdb),
        "share_tmdb_below_domestic": float((big_tmdb["revenue_tmdb"] < big_tmdb["domestic"]).mean()),
        "median_tmdb_over_domestic": float((big_tmdb["revenue_tmdb"] / big_tmdb["domestic"]).median()),
    }
    print(f"\n      IMDb check: {len(big)} films with US domestic gross > $50M; prior 'worldwide' revenue "
          f"is below the domestic gross for {imdb_check['share_prior_below_domestic']:.1%} of them "
          f"(TMDB: {imdb_check['share_tmdb_below_domestic']:.1%})")

    # Consequence for inference: simple log-log elasticity on matched films
    m = pos[(pos["budget"] >= 1e4) & (pos["revenue_tmdb"] >= 1e4)].copy()
    m["lb"] = np.log(m["budget"])
    fit_prior = smf.ols("np.log(revenue) ~ lb", m).fit()
    fit_true = smf.ols("np.log(revenue_tmdb) ~ lb", m).fit()
    print(f"\n[4/4] On {len(m):,} matched films: budget elasticity using prior revenue = "
          f"{fit_prior.params['lb']:.3f} (R^2 {fit_prior.rsquared:.3f}); using TMDB revenue = "
          f"{fit_true.params['lb']:.3f} (R^2 {fit_true.rsquared:.3f})")

    # Figure
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    styles = {"Other mismatch": (C["axis"], 3), "Matches TMDB": (C["blue"], 5),
              "Exactly 10x too small": (C["orange"], 5)}
    for st, (col, size) in styles.items():
        s = pos[pos["status"] == st]
        ax.scatter(np.log10(s["revenue_tmdb"]), np.log10(s["revenue"]), s=size, alpha=0.6, color=col,
                   linewidths=0, label=f"{st} (n={len(s):,})")
    xs = np.array([3, 9.6])
    ax.plot(xs, xs, color=C["ink"], lw=0.8, ls=":")
    ax.plot(xs, xs - 1, color=C["ink"], lw=0.8, ls="--")
    ax.axvline(np.log10(5e7), color=C["ink2"], lw=0.8)
    ax.text(np.log10(5e7) + 0.05, 3.2, "$50M", color=C["ink2"], fontsize=7)
    ax.set_xlabel("log10 revenue in TMDB snapshot")
    ax.set_ylabel("log10 revenue in prior project file")
    ax.set_xlim(3, 9.6)
    ax.set_ylim(3, 9.6)
    leg = ax.legend(fontsize=6.5, loc="upper left", markerscale=3)
    for hnd in leg.legend_handles:
        hnd.set_alpha(1)
    ax.text(6.2, 4.95, "revenue / 10", color=C["ink"], fontsize=7, rotation=36)
    ax.text(5.6, 5.95, "identical", color=C["ink"], fontsize=7, rotation=36)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_prior_data_audit.png")
    plt.close(fig)

    counts.to_csv(RESULTS / "prior_data_audit.csv", index=False)
    by_size.to_csv(RESULTS / "prior_data_audit_by_revenue_band.csv")
    out = {
        "n_prior_rows": len(prior), "n_matched": int(j["revenue_tmdb"].notna().sum()),
        "status_counts": counts.to_dict("records"),
        "share_scaled_among_true_rev_gt_50M": share_scaled_above_50m,
        "n_true_rev_gt_50M": len(above),
        "share_near_10x_among_true_rev_gt_50M": share_near10_above_50m,
        "share_unchanged_among_true_rev_gt_50M": share_unchanged_above_50m,
        "encoded_file_examples": enc_examples,
        "max_unscaled_true_revenue": float(pos.loc[pos["status"] == "Matches TMDB", "revenue_tmdb"].max()),
        "min_scaled_true_revenue": float(pos.loc[pos["status"] == "Exactly 10x too small", "revenue_tmdb"].min()),
        "budget_match_share": budget_match,
        "trailer_views_negative_share": neg_views, "trailer_likes_negative_share": neg_likes,
        "encoded_pre1930_n": len(pre1930),
        "encoded_pre1930_nonzero_trailer_share": float((pre1930["trailer_views"].abs() > 0).mean()),
        "elasticity_prior_revenue": fit_prior.params["lb"], "r2_prior_revenue": fit_prior.rsquared,
        "elasticity_tmdb_revenue": fit_true.params["lb"], "r2_tmdb_revenue": fit_true.rsquared,
        "n_elasticity_check": len(m),
        "imdb_domestic_check": imdb_check,
        "examples": pos[pos["status"] == "Exactly 10x too small"].nlargest(5, "revenue_tmdb")[
            ["title", "revenue", "revenue_tmdb"]].to_dict("records"),
    }
    with open(RESULTS / "prior_data_audit.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("\nSaved results/prior_data_audit*.csv|json and figures/fig8_prior_data_audit.png")


if __name__ == "__main__":
    main()
