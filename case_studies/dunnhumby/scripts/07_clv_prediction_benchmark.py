"""Stage 07: CLV prediction benchmark (machine learning vs BTYD).

Target: each household's total spend in the 180-day holdout DAY 451..630
(undiscounted). DAY 631..711 is unused.

Households are split FIRST (stratified by calibration-spend quartile,
60/15/25), so no model ever sees test households during fitting. All models'
predictions are floored at 0, applied uniformly.

Two protocols are reported, because they give machine learning different
information:

    time_shifted (headline, fair)
        Every model is fit and selected using data up to DAY 450 only.
        ML: features at DAY 270 -> target DAY 271..450 on training households
        (validation households, same window, for early stopping and model
        selection); the fitted models are then applied to features at
        DAY 450 to predict DAY 451..630 for test households.
        BTYD: BG/NBD + Gamma-Gamma fit on training households' DAY <= 450
        RFM (for selection, a second fit on DAY <= 270 scores validation
        households over DAY 271..450).

    same_window (for comparison)
        ML is trained on training households' DAY 451..630 spend: the same
        calendar window as the test target, so it learns that window's level
        (for example seasonality) from other households. BTYD still sees
        DAY <= 450 only. The gap between the two protocols measures that
        advantage.

BG/NBD is fit with the smallest penalty that converges (see btyd_fit.py);
Gamma-Gamma with none. Households with no repeat purchase in calibration get
Gamma-Gamma's population mean spend, not $0.

Uncertainty: a paired bootstrap over test households (2,000 resamples) gives
95% intervals for the MAE and RMSE differences between models.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifetimes import GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from btyd_fit import fit_bgnbd_smallest_penalty
from config import (ARTIFACTS_DIR, CALIBRATION_END, HOLDOUT_END, HORIZON_DAYS,
                    PROCESSED_DIR, RANDOM_STATE, SYNTHETIC_EPOCH)

OUT = ARTIFACTS_DIR / "clv"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["figure.dpi"] = 110

SHIFTED_CUTOFF = CALIBRATION_END - HORIZON_DAYS      # 270
FEATURE_WINDOW = SHIFTED_CUTOFF                      # trailing 270 days at every cutoff
N_BOOT = 2000
MODELS = ["LinearRegression", "RandomForest", "XGBoost", "BTYD_GG"]
ML_MODELS = MODELS[:3]


def build_ml_features(baskets: pd.DataFrame, cal_end: int, households,
                      window: int = FEATURE_WINDOW) -> pd.DataFrame:
    """Features from the trailing `window` days ending at cal_end, one row per household.

    A fixed-length window makes cumulative features (basket counts, total
    spend, tenure) mean the same thing at every cutoff, so a model trained at
    DAY 270 can be applied at DAY 450 without extrapolating. Households with
    no basket in the window get zero activity and days_since_last = window.
    """
    b = baskets[(baskets["DAY"] <= cal_end) & (baskets["DAY"] > cal_end - window)].copy()
    feats = b.groupby("household_key").agg(
        n_baskets=("BASKET_ID", "nunique"),
        total_spend=("SALES_VALUE", "sum"),
        avg_spend=("SALES_VALUE", "mean"),
        std_spend=("SALES_VALUE", "std"),
        first_day=("DAY", "min"),
        last_day=("DAY", "max"),
        avg_basket_lines=("N_LINES", "mean"),
        avg_unique_products=("N_UNIQUE_PRODUCTS", "mean"),
        avg_departments=("N_DEPARTMENTS", "mean"),
        avg_private_label_ratio=("PRIVATE_LABEL_RATIO", "mean"),
        total_disc=("TOTAL_DISC", lambda s: float(s.abs().sum())),
    ).reset_index()

    for days, suffix in [(30, "30d"), (90, "90d")]:
        sub = b[b["DAY"] > cal_end - days].groupby("household_key").agg(
            **{f"spend_last_{suffix}": ("SALES_VALUE", "sum"),
               f"baskets_last_{suffix}": ("BASKET_ID", "nunique")}
        ).reset_index()
        feats = feats.merge(sub, on="household_key", how="left")
    for c in [c for c in feats.columns if c.startswith(("spend_last_", "baskets_last_"))]:
        feats[c] = feats[c].fillna(0)

    bb = b.sort_values(["household_key", "DAY"]).drop_duplicates(["household_key", "BASKET_ID"])
    bb["prev"] = bb.groupby("household_key")["DAY"].shift(1)
    bb["gap"] = bb["DAY"] - bb["prev"]
    gap = bb.groupby("household_key")["gap"].agg(avg_gap="mean", std_gap="std", last_gap="last").reset_index()
    feats = feats.merge(gap, on="household_key", how="left")
    for c in ["avg_gap", "std_gap", "last_gap"]:
        feats[c] = feats[c].fillna(0)

    feats["T_days"] = cal_end - feats["first_day"] + 1   # tenure within the window
    feats["days_since_last_at_cutoff"] = cal_end - feats["last_day"]
    feats["std_spend"] = feats["std_spend"].fillna(0)
    # Calendar position is not a behavior: drop the raw day columns so the
    # same features mean the same thing at DAY 270 and at DAY 450.
    feats = feats.drop(columns=["first_day", "last_day"])
    feats = feats.set_index("household_key").reindex(pd.Index(sorted(households), name="household_key"))
    feats["days_since_last_at_cutoff"] = feats["days_since_last_at_cutoff"].fillna(window)
    return feats.fillna(0).reset_index()


def build_target(baskets: pd.DataFrame, start_excl: int, end_incl: int) -> pd.DataFrame:
    h = baskets[(baskets["DAY"] > start_excl) & (baskets["DAY"] <= end_incl)]
    return h.groupby("household_key")["SALES_VALUE"].sum().rename("target_spend").reset_index()


def rfm_at(baskets: pd.DataFrame, hh_set: set, cal_end: int) -> pd.DataFrame:
    cal = baskets[(baskets["DAY"] <= cal_end) & (baskets["household_key"].isin(hh_set))]
    cal_end_date = pd.to_datetime(SYNTHETIC_EPOCH) + pd.Timedelta(days=cal_end - 1)
    return summary_data_from_transaction_data(
        cal, customer_id_col="household_key", datetime_col="INVOICE_DATE",
        monetary_value_col="SALES_VALUE", observation_period_end=cal_end_date, freq="D",
    ).reset_index()


def fit_btyd(baskets: pd.DataFrame, train_hh: set, cal_end: int):
    """Fit BG/NBD + Gamma-Gamma on TRAINING households' data up to cal_end."""
    rfm = rfm_at(baskets, train_hh, cal_end)
    bgf, penalty = fit_bgnbd_smallest_penalty(rfm["frequency"], rfm["recency"], rfm["T"])
    repeat = rfm[(rfm["frequency"] > 0) & (rfm["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=0.0)
    ggf.fit(repeat["frequency"], repeat["monetary_value"])
    assert ggf.params_["q"] > 1, "Gamma-Gamma q <= 1: implied mean spend undefined"
    return bgf, ggf, penalty


def btyd_predict(baskets: pd.DataFrame, hh_set: set, bgf, ggf, cal_end: int) -> pd.DataFrame:
    """Expected purchases over HORIZON_DAYS x expected spend per purchase.

    conditional_expected_average_profit returns the population mean
    p * v / (q - 1) at frequency 0, so households with no repeat purchase are
    scored with the population mean spend rather than $0.
    """
    rfm = rfm_at(baskets, hh_set, cal_end)
    pred_txns = bgf.conditional_expected_number_of_purchases_up_to_time(
        HORIZON_DAYS, rfm["frequency"], rfm["recency"], rfm["T"])
    pred_avg = ggf.conditional_expected_average_profit(rfm["frequency"], rfm["monetary_value"])
    return pd.DataFrame({"household_key": rfm["household_key"].values,
                         "pred": (np.asarray(pred_txns) * np.asarray(pred_avg))})


def fit_ml(X_train, y_train, X_val, y_val):
    scaler = StandardScaler().fit(X_train)
    lr = LinearRegression().fit(scaler.transform(X_train), y_train)
    rf = RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=5,
                               random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)
    xgb = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                       random_state=RANDOM_STATE, early_stopping_rounds=30)
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)  # early stop on VALIDATION
    return {
        "LinearRegression": lambda X: lr.predict(scaler.transform(X)),
        "RandomForest": rf.predict,
        "XGBoost": xgb.predict,
    }, int(xgb.best_iteration)


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
        # Aggregate bias: total predicted spend over total actual spend (1 = unbiased)
        "total_pred_over_actual": float(np.sum(y_pred) / np.sum(y_true)),
    }


def paired_bootstrap(y, preds: dict, pairs, n_boot=N_BOOT, seed=RANDOM_STATE):
    """95% percentile intervals for metric(A) - metric(B), resampling households."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    abs_err = {k: np.abs(preds[k] - y) for k in preds}
    sq_err = {k: (preds[k] - y) ** 2 for k in preds}
    out = {}
    for a, b in pairs:
        mae_d = abs_err[a][idx].mean(axis=1) - abs_err[b][idx].mean(axis=1)
        rmse_d = np.sqrt(sq_err[a][idx].mean(axis=1)) - np.sqrt(sq_err[b][idx].mean(axis=1))
        out[f"{a}_minus_{b}"] = {
            "mae_diff": float(abs_err[a].mean() - abs_err[b].mean()),
            "mae_diff_ci95": [float(np.percentile(mae_d, 2.5)), float(np.percentile(mae_d, 97.5))],
            "rmse_diff": float(np.sqrt(sq_err[a].mean()) - np.sqrt(sq_err[b].mean())),
            "rmse_diff_ci95": [float(np.percentile(rmse_d, 2.5)), float(np.percentile(rmse_d, 97.5))],
        }
    return out


def main():
    print("=" * 64)
    print("STAGE 07: CLV BENCHMARK (split-first, train-only fitting)")
    print(f"  calibration 1..{CALIBRATION_END}, holdout {CALIBRATION_END + 1}..{HOLDOUT_END}")
    print("=" * 64)

    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    baskets["INVOICE_DATE"] = pd.to_datetime(baskets["INVOICE_DATE"])

    # Population: every household with a basket on or before DAY 450.
    cal_spend = (baskets[baskets["DAY"] <= CALIBRATION_END].groupby("household_key")["SALES_VALUE"]
                 .sum().rename("cal_spend").reset_index())
    population = set(cal_spend["household_key"])
    feats_cal = build_ml_features(baskets, CALIBRATION_END, population)
    ml_features = [c for c in feats_cal.columns if c != "household_key"]
    df = (cal_spend.merge(feats_cal, on="household_key")
          .merge(build_target(baskets, CALIBRATION_END, HOLDOUT_END), on="household_key", how="left"))
    df["target_spend"] = df["target_spend"].fillna(0)
    print(f"[dataset] {len(df)} households with a basket on or before DAY {CALIBRATION_END}; "
          f"ML features use the trailing {FEATURE_WINDOW} days at each cutoff")

    # ----- STEP 1: SPLIT FIRST (households, stratified by calibration-spend quartile) -----
    bins = pd.qcut(df["cal_spend"].rank(method="first"), q=4, labels=False)
    trainval_df, test_df = train_test_split(df, test_size=0.25, random_state=RANDOM_STATE, stratify=bins)
    bins_tv = pd.qcut(trainval_df["cal_spend"].rank(method="first"), q=4, labels=False)
    train_df, val_df = train_test_split(trainval_df, test_size=0.20, random_state=RANDOM_STATE, stratify=bins_tv)
    train_hh, val_hh, test_hh = set(train_df["household_key"]), set(val_df["household_key"]), set(test_df["household_key"])
    print(f"[split] train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
    y_test = test_df["target_spend"].values

    # ----- BTYD fitted on training households, DAY <= 450, scores test -----
    bgf, ggf, pen_450 = fit_btyd(baskets, train_hh, CALIBRATION_END)
    btyd_test = test_df[["household_key"]].merge(
        btyd_predict(baskets, test_hh, bgf, ggf, CALIBRATION_END), on="household_key", how="left")
    assert btyd_test["pred"].notna().all()
    print(f"[btyd] DAY <= {CALIBRATION_END} fit on training households: BG/NBD penalizer {pen_450:g}, "
          f"a = {bgf.params_['a']:.4f}, Gamma-Gamma q = {ggf.params_['q']:.3f}")

    protocols = {}

    # ----- Protocol A: same_window (ML sees other households' DAY 451..630 spend) -----
    fns, best_it = fit_ml(train_df[ml_features], train_df["target_spend"],
                          val_df[ml_features], val_df["target_spend"])
    btyd_val_same = val_df[["household_key"]].merge(
        btyd_predict(baskets, val_hh, bgf, ggf, CALIBRATION_END), on="household_key", how="left")
    preds = {k: fns[k](test_df[ml_features]) for k in ML_MODELS}
    preds["BTYD_GG"] = btyd_test["pred"].values
    val_preds = {k: fns[k](val_df[ml_features]) for k in ML_MODELS}
    val_preds["BTYD_GG"] = btyd_val_same["pred"].values
    protocols["same_window"] = dict(preds=preds, val_preds=val_preds, y_val=val_df["target_spend"].values,
                                    xgb_best_iter=best_it, max_day_used_for_fitting=HOLDOUT_END,
                                    n_ml_train=len(train_df), n_ml_val=len(val_df))

    # ----- Protocol B: time_shifted (nothing after DAY 450 is used for fitting or selection) -----
    shift_pop = set(baskets.loc[baskets["DAY"] <= SHIFTED_CUTOFF, "household_key"])
    feats_shift = build_ml_features(baskets, SHIFTED_CUTOFF, shift_pop)
    shift = feats_shift.merge(build_target(baskets, SHIFTED_CUTOFF, CALIBRATION_END), on="household_key", how="left")
    shift["target_spend"] = shift["target_spend"].fillna(0)
    tr_s = shift[shift["household_key"].isin(train_hh)]
    va_s = shift[shift["household_key"].isin(val_hh)]
    fns_s, best_it_s = fit_ml(tr_s[ml_features], tr_s["target_spend"], va_s[ml_features], va_s["target_spend"])
    bgf_s, ggf_s, pen_270 = fit_btyd(baskets, train_hh, SHIFTED_CUTOFF)
    btyd_val_s = va_s[["household_key"]].merge(
        btyd_predict(baskets, set(va_s["household_key"]), bgf_s, ggf_s, SHIFTED_CUTOFF), on="household_key", how="left")
    preds_s = {k: fns_s[k](test_df[ml_features]) for k in ML_MODELS}
    preds_s["BTYD_GG"] = btyd_test["pred"].values
    val_preds_s = {k: fns_s[k](va_s[ml_features]) for k in ML_MODELS}
    val_preds_s["BTYD_GG"] = btyd_val_s["pred"].values
    protocols["time_shifted"] = dict(preds=preds_s, val_preds=val_preds_s, y_val=va_s["target_spend"].values,
                                     xgb_best_iter=best_it_s, max_day_used_for_fitting=CALIBRATION_END,
                                     n_ml_train=len(tr_s), n_ml_val=len(va_s), btyd_penalizer_day270=pen_270)
    print(f"[time_shifted] ML trained on {len(tr_s)} training households (features DAY <= {SHIFTED_CUTOFF}, "
          f"target DAY {SHIFTED_CUTOFF + 1}..{CALIBRATION_END}); validation {len(va_s)}")

    # ----- Evaluate -----
    summary = {}
    pairs = [("BTYD_GG", "LinearRegression"), ("BTYD_GG", "RandomForest"), ("BTYD_GG", "XGBoost"),
             ("RandomForest", "LinearRegression"), ("XGBoost", "LinearRegression")]
    for name, pr in protocols.items():
        pr["preds"] = {k: np.maximum(v, 0) for k, v in pr["preds"].items()}
        pr["val_preds"] = {k: np.maximum(v, 0) for k, v in pr["val_preds"].items()}
        results = {}
        print(f"\n[{name}]")
        for m in MODELS:
            r = evaluate(y_test, pr["preds"][m])
            r["val_mae"] = float(mean_absolute_error(pr["y_val"], pr["val_preds"][m]))
            results[m] = r
            print(f"  [{m:16s}] MAE=${r['mae']:7.2f}  RMSE=${r['rmse']:7.2f}  R2={r['r2']:6.3f}  "
                  f"r={r['pearson_r']:.3f}  total/actual={r['total_pred_over_actual']:.3f}  "
                  f"(val MAE=${r['val_mae']:.2f})")
        best = min(results, key=lambda k: results[k]["val_mae"])
        boot = paired_bootstrap(y_test, pr["preds"], pairs)
        ml_maes = [results[m]["mae"] for m in ML_MODELS]
        print(f"  best by val MAE: {best} (test MAE ${results[best]['mae']:.2f}); "
              f"ML MAE spread ${max(ml_maes) - min(ml_maes):.2f}")
        for k, v in boot.items():
            lo, hi = v["mae_diff_ci95"]
            rlo, rhi = v["rmse_diff_ci95"]
            print(f"  {k:32s} MAE diff ${v['mae_diff']:7.2f}  95% CI [{lo:7.2f}, {hi:7.2f}]   "
                  f"RMSE diff ${v['rmse_diff']:7.2f}  95% CI [{rlo:7.2f}, {rhi:7.2f}]")
        summary[name] = {
            "results": results,
            "best_by_val_mae": best,
            "ml_mae_spread": max(ml_maes) - min(ml_maes),
            "paired_bootstrap": boot,
            "xgb_best_iteration": pr["xgb_best_iter"],
            "max_day_used_for_fitting": pr["max_day_used_for_fitting"],
            "n_ml_train": int(pr["n_ml_train"]),
            "n_ml_val": int(pr["n_ml_val"]),
        }
        if "btyd_penalizer_day270" in pr:
            summary[name]["btyd_penalizer_day270_selection_fit"] = pr["btyd_penalizer_day270"]

    # --- Plot scatter (headline protocol) ---
    head = protocols["time_shifted"]["preds"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 4), sharey=True)
    for ax, m in zip(axes, MODELS):
        ax.scatter(y_test, head[m], s=8, alpha=0.35, color="#3b82f6")
        lim = max(y_test.max(), head[m].max())
        ax.plot([0, lim], [0, lim], "r--", lw=1)
        ax.set_title(f"{m}\nMAE=${summary['time_shifted']['results'][m]['mae']:.0f}")
        ax.set_xlabel("Actual spend ($)")
    axes[0].set_ylabel("Predicted spend ($)")
    fig.suptitle("Test households, time-shifted protocol (no data after DAY 450 used for fitting)")
    fig.tight_layout(); fig.savefig(OUT / "scatter.png"); plt.close(fig)

    # --- Persist ---
    out_df = test_df[["household_key", "cal_spend", "target_spend"]].rename(columns={"target_spend": "holdout_spend"})
    for m in MODELS:
        out_df[f"pred_{m}"] = head[m]
    for m in ML_MODELS:
        out_df[f"pred_{m}_same_window"] = protocols["same_window"]["preds"][m]
    out_df.to_parquet(PROCESSED_DIR / "clv_benchmark.parquet", index=False)

    assignment = pd.concat([
        train_df[["household_key"]].assign(split="train"),
        val_df[["household_key"]].assign(split="val"),
        test_df[["household_key"]].assign(split="test"),
    ], ignore_index=True)
    assignment.to_parquet(PROCESSED_DIR / "clv_split_assignment.parquet", index=False)

    with open(OUT / "metrics.json", "w") as fh:
        json.dump({
            "calibration_end_day": CALIBRATION_END,
            "holdout_end_day": HOLDOUT_END,
            "horizon_days": HORIZON_DAYS,
            "shifted_feature_cutoff_day": SHIFTED_CUTOFF,
            "target": "undiscounted total spend per household in DAY 451..630",
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "ml_feature_window_days": FEATURE_WINDOW,
            "btyd_bgnbd_penalizer": pen_450,
            "btyd_bgnbd_params": {k: float(bgf.params_[k]) for k in ["r", "alpha", "a", "b"]},
            "btyd_gamma_gamma_params": {k: float(ggf.params_[k]) for k in ["p", "q", "v"]},
            "headline_protocol": "time_shifted",
            "protocols": summary,
            "selection_rule": "min validation MAE within each protocol; test reported once",
            "bootstrap": f"paired, {N_BOOT} resamples of test households, percentile 95% intervals",
        }, fh, indent=2)
    print("\n[output] processed/clv_benchmark.parquet, artifacts/clv/metrics.json")


if __name__ == "__main__":
    main()
