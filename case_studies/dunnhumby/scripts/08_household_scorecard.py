"""Stage 08: household survival scorecard.

Consolidates the landmark survival, BTYD and CLV outputs into one row per
household. The scorecard mixes information from two points in time, and its
column names say which:

    *_day500 columns   come from the landmark model. Features use DAY <= 500
                       and S(t) is measured from DAY 500 forward, so the risk
                       tier is "risk as judged on DAY 500", for the households
                       alive (active within the last 14 days) on DAY 500.
    *_day711 columns   describe the end of the data (DAY 711): whether the
                       household has been inactive for more than 14 days, and
                       the full-window BG/NBD p_alive.

Because DAY 711 outcomes are known, the DAY 500 tiers can be checked against
what happened next: artifacts/scorecard/summary.json reports, per tier, the
share of households that churned after the landmark (on the held-out
survival test fold, which the scoring model never saw).

Scoring households as of DAY 711 would mean rebuilding the landmark features
at DAY 711 and applying the model there; this scorecard does not do that.

Methodology notes:
    - S(Δ) columns come directly from the landmark model, measured from
      DAY 500 forward, so they are already conditional on "alive at DAY 500".
    - S(Δ) values beyond the modeled time range are capped (stage 06 prints
      which ones), never extrapolated.

Input files (all produced by earlier stages):
    processed/household_features_full.parquet
    processed/survival_predictions.parquet           (landmark survival, S_30d..S_180d)
    processed/btyd_predictions.parquet               (BG/NBD + Gamma-Gamma on the full window)
    processed/clv_benchmark.parquet                  (test households only)

Outputs:
    outputs/household_survival_scorecard.csv
    artifacts/scorecard/summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (ARTIFACTS_DIR, CHURN_WINDOW, LANDMARK_DAY, MAX_DAY,
                    PROCESSED_DIR, SCORECARD_PATH)

OUT = ARTIFACTS_DIR / "scorecard"
OUT.mkdir(exist_ok=True, parents=True)

TIERS = ["Low Risk", "Medium Risk", "High Risk"]
NOT_IN_COHORT = "Not in DAY 500 cohort"


def tier_at_landmark(row):
    """Risk tier on DAY 500, from the landmark model only.

    Households alive on DAY 500 are bucketed on S_30d and on their risk
    percentile within the cohort. The event is a terminal lapse judged at
    DAY 711 and dated at the last basket plus 14 days, so S_30d is the
    model's probability that this date falls after DAY 530: in plain terms,
    that the household still buys at some point after DAY 516, before the
    data end. It is not the probability of shopping during DAY 501..530.
    Households outside the cohort get no tier.
    """
    if row["not_in_survival_cohort"]:
        return NOT_IN_COHORT
    if row["risk_percentile"] >= 0.85 or row["S_30d"] < 0.85:
        return "High Risk"
    if row["risk_percentile"] >= 0.60 or row["S_30d"] < 0.95:
        return "Medium Risk"
    return "Low Risk"


def main():
    print("=" * 64)
    print(f"STAGE 08: HOUSEHOLD SCORECARD (tiers as of the DAY {LANDMARK_DAY} landmark)")
    print("=" * 64)

    full = pd.read_parquet(PROCESSED_DIR / "household_features_full.parquet")
    survival = pd.read_parquet(PROCESSED_DIR / "survival_predictions.parquet")
    btyd = pd.read_parquet(PROCESSED_DIR / "btyd_predictions.parquet")
    demo = pd.read_parquet(PROCESSED_DIR / "demographics.parquet")
    clv_bench = pd.read_parquet(PROCESSED_DIR / "clv_benchmark.parquet")

    # Base table: all 2,500 households with activity stats over the full window
    df = full[["household_key", "first_day", "last_day", "days_since_last",
               "n_baskets", "total_spend", "avg_spend"]].copy()
    df = df.rename(columns={"first_day": "first_basket_day", "last_day": "last_basket_day",
                            "days_since_last": "days_since_last_day711"})
    churned_711 = df["days_since_last_day711"] > CHURN_WINDOW
    df["status_day711"] = np.where(churned_711, f"Inactive > {CHURN_WINDOW} days", "Active")

    df = df.merge(demo[["household_key", "HAS_DEMOGRAPHICS", "AGE_DESC", "INCOME_DESC",
                        "HH_COMP_DESC", "HOUSEHOLD_SIZE_DESC", "KID_CATEGORY_DESC",
                        "MARITAL_STATUS_CODE", "HOMEOWNER_DESC"]], on="household_key", how="left")

    # Landmark survival outputs (as of DAY 500)
    surv_keep = survival[["household_key", "segment", "risk_score", "split",
                          "S_30d", "S_60d", "S_90d", "S_180d",
                          "event_time_from_t0", "event_observed"]].rename(columns={
        "segment": "segment_day500", "risk_score": "risk_score_day500",
        "split": "survival_split",
        "S_30d": "S_30d_from_day500", "S_60d": "S_60d_from_day500",
        "S_90d": "S_90d_from_day500", "S_180d": "S_180d_from_day500",
        "event_observed": "churned_after_day500",
        "event_time_from_t0": "survival_time_from_day500",
    })
    df = df.merge(surv_keep, on="household_key", how="left")
    df["not_in_survival_cohort"] = df["segment_day500"].isna()
    print(f"[coverage] {int((~df['not_in_survival_cohort']).sum())} / {len(df)} households in the "
          f"DAY {LANDMARK_DAY} landmark cohort")

    # BTYD on the full window (as of DAY 711), for information only
    btyd_keep = btyd[["household_key", "frequency", "p_alive", "expected_txns_180d",
                      "predicted_avg_spend", "clv_180d"]].rename(columns={
        "p_alive": "p_alive_day711", "expected_txns_180d": "expected_txns_180d_after_day711",
        "predicted_avg_spend": "predicted_avg_spend_day711", "clv_180d": "clv_180d_after_day711"})
    df = df.merge(btyd_keep, on="household_key", how="left")
    # BG/NBD returns p_alive = 1.0 by construction at frequency 0 (a model
    # artifact, not an estimate), so mask it.
    df.loc[df["frequency"] == 0, "p_alive_day711"] = np.nan
    df = df.drop(columns=["frequency"])

    # CLV benchmark predictions of DAY 451..630 spend (test households only)
    clv_keep = clv_bench[["household_key", "pred_LinearRegression", "pred_BTYD_GG"]].rename(
        columns={"pred_LinearRegression": "clv_bench_linreg_day451_630",
                 "pred_BTYD_GG": "clv_bench_btyd_day451_630"})
    df = df.merge(clv_keep, on="household_key", how="left")

    # Risk percentile WITHIN the landmark cohort (not globally)
    cohort_mask = ~df["not_in_survival_cohort"]
    df["risk_percentile_day500"] = np.nan
    df.loc[cohort_mask, "risk_percentile_day500"] = df.loc[cohort_mask, "risk_score_day500"].rank(pct=True)
    df["risk_tier_day500"] = df.rename(columns={"risk_percentile_day500": "risk_percentile",
                                                "S_30d_from_day500": "S_30d"}).apply(tier_at_landmark, axis=1)

    cols = [
        "household_key",
        "HAS_DEMOGRAPHICS", "AGE_DESC", "INCOME_DESC", "HH_COMP_DESC", "HOUSEHOLD_SIZE_DESC",
        "KID_CATEGORY_DESC", "MARITAL_STATUS_CODE", "HOMEOWNER_DESC",
        "first_basket_day", "last_basket_day", "days_since_last_day711", "status_day711",
        "n_baskets", "total_spend", "avg_spend",
        "not_in_survival_cohort", "segment_day500",
        "risk_score_day500", "risk_percentile_day500", "risk_tier_day500",
        "S_30d_from_day500", "S_60d_from_day500", "S_90d_from_day500", "S_180d_from_day500",
        "survival_split", "churned_after_day500", "survival_time_from_day500",
        "p_alive_day711", "expected_txns_180d_after_day711", "predicted_avg_spend_day711",
        "clv_180d_after_day711",
        "clv_bench_linreg_day451_630", "clv_bench_btyd_day451_630",
    ]
    df = df[cols]
    df.to_csv(SCORECARD_PATH, index=False)
    print(f"[output] outputs/{SCORECARD_PATH.name}  shape={df.shape}")

    # --- Summary artifact ---
    cohort = df[cohort_mask]
    tier_counts = cohort["risk_tier_day500"].value_counts().reindex(TIERS).fillna(0).astype(int)
    test_rows = cohort[cohort["survival_split"] == "test"]
    backtest = {}
    for t in TIERS:
        sub_all, sub_test = cohort[cohort["risk_tier_day500"] == t], test_rows[test_rows["risk_tier_day500"] == t]
        backtest[t] = {
            "n_cohort": int(len(sub_all)),
            "share_of_cohort": float(len(sub_all) / len(cohort)),
            "churned_after_day500_rate_all": float(sub_all["churned_after_day500"].mean()) if len(sub_all) else None,
            "n_test": int(len(sub_test)),
            "churned_after_day500_rate_test": float(sub_test["churned_after_day500"].mean()) if len(sub_test) else None,
            "inactive_at_day711_rate": float((sub_all["status_day711"] != "Active").mean()) if len(sub_all) else None,
        }
    status_counts = df["status_day711"].value_counts()
    summary = {
        "n_households": int(len(df)),
        "landmark_day": LANDMARK_DAY,
        "max_day": MAX_DAY,
        "churn_window_days": CHURN_WINDOW,
        "n_landmark_cohort": int(len(cohort)),
        "n_not_in_cohort": int((~cohort_mask).sum()),
        "status_day711_counts": {k: int(v) for k, v in status_counts.items()},
        "status_day711_share": {k: float(v / len(df)) for k, v in status_counts.items()},
        "risk_tier_day500_counts": {k: int(v) for k, v in tier_counts.items()},
        "risk_tier_day500_backtest": backtest,
        "tier_rule": ("High: risk percentile >= 0.85 or S_30d < 0.85; Medium: risk percentile >= 0.60 "
                      "or S_30d < 0.95; Low: otherwise (DAY 500 cohort only)"),
        "note": ("Tiers describe risk as judged on DAY 500. The test-fold churn rates are "
                 "out of sample: the scoring model was refit on the train and validation folds."),
    }
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n[status on DAY 711]")
    print(status_counts.to_string())
    print(f"\n[risk tiers on DAY {LANDMARK_DAY}, landmark cohort of {len(cohort)}]")
    for t in TIERS:
        b = backtest[t]
        print(f"  {t:12s} n={b['n_cohort']:5d} ({b['share_of_cohort'] * 100:4.1f}%)  "
              f"churned after DAY {LANDMARK_DAY}: all {b['churned_after_day500_rate_all'] * 100:5.1f}%  "
              f"test fold {b['churned_after_day500_rate_test'] * 100:5.1f}% (n={b['n_test']})")
    print("\n[output] artifacts/scorecard/summary.json")


if __name__ == "__main__":
    main()
