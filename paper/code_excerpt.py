# Excerpt from run_analysis.py (functions copied verbatim). Full code:
# https://github.com/zhengbrody/Final-Movie-Revenue-Prediction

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
