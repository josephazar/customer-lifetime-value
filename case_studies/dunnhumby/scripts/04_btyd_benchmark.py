"""Stage 04: BTYD benchmark (lifetimes BG/NBD + Gamma-Gamma).

Fits the BG/NBD purchase model (Fader, Hardie and Lee, 2005) and the
Gamma-Gamma spend model (Fader, Hardie and Lee, 2005b; Colombo and Jiang,
1999) on the synthesized datetime transaction log and produces per-household
p_alive, expected transactions over 180 days and an undiscounted 180-day
spend estimate.

These outputs feed the final scorecard. They are *excluded* from the survival
model's features, because a full-window p_alive or CLV would carry
post-landmark information into the landmark model.

Outputs:
    processed/btyd_predictions.parquet
    artifacts/btyd/bgnbd_diagnostic.png
    artifacts/btyd/summary.json
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifetimes import GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data, calibration_and_holdout_data

from btyd_fit import fit_bgnbd_smallest_penalty
from config import (PROCESSED_DIR, ARTIFACTS_DIR, MAX_DAY, SYNTHETIC_EPOCH,
                    CALIBRATION_END, HOLDOUT_END, HORIZON_DAYS)

# No warning filters here: lifetimes' RuntimeWarnings (overflow, invalid
# values in the likelihood) are the signal the BTYD field guide asks you to
# watch, so they stay visible.

OUT = ARTIFACTS_DIR / "btyd"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["figure.dpi"] = 110


def build_rfm(baskets: pd.DataFrame) -> pd.DataFrame:
    """Use lifetimes' helper with synthesized InvoiceDate."""
    obs_end = pd.to_datetime(SYNTHETIC_EPOCH) + pd.Timedelta(days=MAX_DAY - 1)
    rfm = summary_data_from_transaction_data(
        baskets,
        customer_id_col="household_key",
        datetime_col="INVOICE_DATE",
        monetary_value_col="SALES_VALUE",
        observation_period_end=obs_end,
        freq="D",
    ).reset_index()
    return rfm


def build_calibration_holdout(baskets: pd.DataFrame, calibration_end_day: int = CALIBRATION_END,
                              holdout_end_day: int = HOLDOUT_END) -> pd.DataFrame:
    """Calibration DAY 1..450, holdout DAY 451..630 (180 days), the same split as stage 07."""
    cal_end = pd.to_datetime(SYNTHETIC_EPOCH) + pd.Timedelta(days=calibration_end_day - 1)
    hold_end = pd.to_datetime(SYNTHETIC_EPOCH) + pd.Timedelta(days=holdout_end_day - 1)
    calhold = calibration_and_holdout_data(
        baskets,
        customer_id_col="household_key",
        datetime_col="INVOICE_DATE",
        calibration_period_end=cal_end,
        observation_period_end=hold_end,
        freq="D",
        monetary_value_col="SALES_VALUE",
    ).reset_index()
    return calhold


def fit_gamma_gamma(rfm: pd.DataFrame) -> GammaGammaFitter:
    # No penalty: v is in dollars, so a penalty on v**2 swamps the data. With
    # penalizer 0.001 this fit gave an implied mean basket of $43 against an
    # observed $36. Only repeat customers with positive monetary values.
    repeat = rfm[(rfm["frequency"] > 0) & (rfm["monetary_value"] > 0)].copy()
    ggf = GammaGammaFitter(penalizer_coef=0.0)
    ggf.fit(repeat["frequency"], repeat["monetary_value"])
    return ggf


def main():
    print("=" * 60)
    print("STAGE 04: BTYD BENCHMARK (Lifetimes)")
    print("=" * 60)

    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    baskets["INVOICE_DATE"] = pd.to_datetime(baskets["INVOICE_DATE"])

    rfm = build_rfm(baskets)
    print(f"[rfm] shape={rfm.shape}  repeat={(rfm['frequency'] > 0).sum()}  monetary>0={(rfm['monetary_value'] > 0).sum()}")

    # --- Fit on full RFM (for the scorecard) --------------------------------
    bgf, bg_penalty = fit_bgnbd_smallest_penalty(rfm["frequency"], rfm["recency"], rfm["T"])
    print(f"[bg/nbd] full-window fit converged with penalizer_coef = {bg_penalty:g} "
          "(smallest value in the ladder that converges)")
    ggf = fit_gamma_gamma(rfm)

    # Gamma-Gamma precondition: frequency and monetary value must be
    # (approximately) independent. Check it rather than assume it.
    repeat = rfm[(rfm["frequency"] > 0) & (rfm["monetary_value"] > 0)]
    freq_monetary_corr = float(repeat[["frequency", "monetary_value"]].corr().iloc[0, 1])
    print(f"[gamma-gamma check] corr(frequency, monetary) = {freq_monetary_corr:.3f} "
          f"({'OK' if abs(freq_monetary_corr) < 0.1 else 'WARNING: assumption strained'})")
    gg_p, gg_q, gg_v = (float(ggf.params_[k]) for k in ["p", "q", "v"])
    assert gg_q > 1, f"Gamma-Gamma fit with q = {gg_q:.3f} <= 1: implied mean spend undefined"
    print(f"[gamma-gamma check] q = {gg_q:.3f} > 1; implied mean basket ${gg_p * gg_v / (gg_q - 1):.2f} "
          f"vs observed ${repeat['monetary_value'].mean():.2f}")

    # BG/NBD dropout check. On a dense, loyal grocery panel the dropout
    # parameter `a` is close to 0, so the model says that almost no household
    # has dropped out. That is plausible for a frequent-shopper panel, but it
    # leaves p_alive near 1 for nearly everyone, so p_alive carries little
    # churn information here. The threshold a < 0.05 follows the BTYD field
    # guide; the scorecard does not use p_alive to assign risk tiers.
    a_param, b_param = float(bgf.params_["a"]), float(bgf.params_["b"])
    mean_dropout_prob = a_param / (a_param + b_param)
    near_zero_dropout = a_param < 0.05
    if near_zero_dropout:
        print(f"[bg/nbd diagnostic] dropout parameter a = {a_param:.4f} (< 0.05); mean dropout "
              f"probability per purchase a / (a + b) = {mean_dropout_prob:.4f}. p_alive is near 1 "
              "for almost every household and is not used as a churn signal on this panel.")

    rfm["p_alive"] = bgf.conditional_probability_alive(rfm["frequency"], rfm["recency"], rfm["T"])
    rfm["expected_txns_180d"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        HORIZON_DAYS, rfm["frequency"], rfm["recency"], rfm["T"]
    )

    # Expected spend per basket. Gamma-Gamma's conditional expectation is a
    # weighted blend of the household's own average and the population mean
    # p * v / (q - 1); at frequency 0 it returns the population mean, so every
    # household gets a spend estimate (only 3 households have frequency 0).
    rfm["predicted_avg_spend"] = ggf.conditional_expected_average_profit(
        rfm["frequency"], rfm["monetary_value"]
    ).values
    # Undiscounted 180-day spend, on the same horizon as stage 07's target.
    rfm["clv_180d"] = rfm["expected_txns_180d"] * rfm["predicted_avg_spend"]

    # --- Calibration / holdout validation -----------------------------------
    calhold = build_calibration_holdout(baskets)
    print(f"[calhold] shape={calhold.shape}")
    bgf_cal, cal_penalty = fit_bgnbd_smallest_penalty(
        calhold["frequency_cal"], calhold["recency_cal"], calhold["T_cal"])
    print(f"[calhold] calibration fit converged with penalizer_coef = {cal_penalty:g}")

    holdout_duration_days = float(calhold["duration_holdout"].max())
    assert holdout_duration_days == HORIZON_DAYS, holdout_duration_days
    calhold["predicted_holdout_txns"] = bgf_cal.conditional_expected_number_of_purchases_up_to_time(
        holdout_duration_days, calhold["frequency_cal"], calhold["recency_cal"], calhold["T_cal"]
    )

    mae = float(np.abs(calhold["predicted_holdout_txns"] - calhold["frequency_holdout"]).mean())
    corr = float(calhold[["predicted_holdout_txns", "frequency_holdout"]].corr().iloc[0, 1])
    rmse = float(np.sqrt(((calhold["predicted_holdout_txns"] - calhold["frequency_holdout"]) ** 2).mean()))
    print(f"[holdout] MAE={mae:.3f}  RMSE={rmse:.3f}  Pearson r={corr:.3f}  (holdout {holdout_duration_days:.0f}d)")

    # --- Diagnostics ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(rfm["p_alive"], bins=40, color="#3b82f6", edgecolor="white")
    axes[0].set_title(f"P(alive) distribution: median={rfm['p_alive'].median():.2f}")
    axes[0].set_xlabel("P(alive)")

    axes[1].scatter(calhold["frequency_holdout"], calhold["predicted_holdout_txns"],
                    s=10, alpha=0.4, color="#8b5cf6")
    lim = max(calhold["frequency_holdout"].max(), calhold["predicted_holdout_txns"].max())
    axes[1].plot([0, lim], [0, lim], color="red", linestyle="--", lw=1)
    axes[1].set_xlabel("Actual holdout txns")
    axes[1].set_ylabel("Predicted holdout txns")
    axes[1].set_title(f"Holdout ({holdout_duration_days:.0f} days): Pearson r = {corr:.3f}")
    fig.tight_layout(); fig.savefig(OUT / "bgnbd_diagnostic.png"); plt.close(fig)

    # --- Persist outputs -----------------------------------------------------
    rfm.to_parquet(PROCESSED_DIR / "btyd_predictions.parquet", index=False)

    summary = {
        "n_households": int(len(rfm)),
        "n_repeat": int((rfm["frequency"] > 0).sum()),
        "bgnbd_penalizer_full_window": bg_penalty,
        "bgnbd_penalizer_calibration": cal_penalty,
        "bgnbd_params": {k: float(bgf.params_[k]) for k in ["r", "alpha", "a", "b"]},
        "bgnbd_mean_dropout_prob_per_purchase": mean_dropout_prob,
        "gamma_gamma_params": {k: float(ggf.params_[k]) for k in ["p", "q", "v"]},
        "gamma_gamma_implied_mean_spend": gg_p * gg_v / (gg_q - 1),
        "observed_mean_spend_repeat": float(repeat["monetary_value"].mean()),
        "p_alive_median": float(rfm["p_alive"].median()),
        "p_alive_mean": float(rfm["p_alive"].mean()),
        "freq_monetary_corr_repeat": freq_monetary_corr,
        "near_zero_dropout_flag": near_zero_dropout,
        "near_zero_dropout_note": ("a < 0.05: the model says almost no household has dropped "
                                   "out, which is plausible for a loyal frequent-shopper panel; "
                                   "p_alive is near 1 for nearly all households and is not used "
                                   "as a churn signal" if near_zero_dropout else None),
        "clv_180d_median": float(rfm["clv_180d"].median()),
        "clv_180d_mean": float(rfm["clv_180d"].mean()),
        "clv_180d_note": "undiscounted expected spend over the next 180 days",
        "holdout_mae": mae,
        "holdout_rmse": rmse,
        "holdout_pearson_r": corr,
        "calibration_end_day": CALIBRATION_END,
        "holdout_end_day": HOLDOUT_END,
        "holdout_window_days": holdout_duration_days,
    }
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n[summary]")
    print(json.dumps(summary, indent=2))
    print("[output] processed/btyd_predictions.parquet")


if __name__ == "__main__":
    main()
