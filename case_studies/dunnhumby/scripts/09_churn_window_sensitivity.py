"""Stage 09: sensitivity of the results to the churn window.

The pipeline calls a household churned after more than CHURN_WINDOW = 14
days without a basket. Grocery gaps of two or three weeks are ordinary, so a
14-day label also catches households that are only between trips. This stage
measures how much that matters, for windows of 14, 21, 30 and 60 days:

1. Label check (retrospective). Pretend the data end on DAY 600. Among
   households with at least two baskets by then, flag those inactive for more
   than w days on DAY 600, and count how many of the flagged households buy
   again during DAY 601..711. A flagged household that comes back was on an
   ordinary gap, not churned.

2. Downstream check. Rebuild the DAY 500 landmark cohort and survival target
   with window w (stage 03's code), fit the same CoxPH ridge model (penalizer
   0.1, stage 06's settings) on a 60/20/20 event-stratified split, and report
   the cohort size, the event rate and the test IPCW C-index. The CoxPH ridge
   model is a fixed reference here; the full model comparison of stage 06 is
   run only at 14 days.

Outputs (in artifacts/churn_window/):
    sensitivity.csv
    sensitivity.json
"""
from __future__ import annotations

import importlib
import json
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv

from config import ARTIFACTS_DIR, CHURN_WINDOW, LANDMARK_DAY, MAX_DAY, RANDOM_STATE

warnings.filterwarnings("ignore", category=FutureWarning, module=r"(lifelines|pandas|sklearn)")

fe = importlib.import_module("03_feature_engineering")
surv = importlib.import_module("06_customer_survival_analysis")

OUT = ARTIFACTS_DIR / "churn_window"
WINDOWS = [14, 21, 30, 60]
PSEUDO_END = 600


def label_check(baskets: pd.DataFrame, window: int, pseudo_end: int = PSEUDO_END) -> dict:
    pre = baskets[baskets["DAY"] <= pseudo_end].groupby("household_key").agg(
        last_day=("DAY", "max"), n_baskets=("BASKET_ID", "nunique"))
    pre = pre[pre["n_baskets"] > 1]
    flagged = pre.index[(pseudo_end - pre["last_day"]) > window]
    returned = set(baskets.loc[baskets["DAY"] > pseudo_end, "household_key"])
    n_back = int(sum(h in returned for h in flagged))
    return {
        "n_households": int(len(pre)),
        "n_flagged": int(len(flagged)),
        "flag_rate": float(len(flagged) / len(pre)),
        "n_flagged_returned": n_back,
        "share_flagged_returned": float(n_back / len(flagged)) if len(flagged) else float("nan"),
    }


def downstream_check(inputs, window: int) -> dict:
    features = fe.build_landmark_matrix(*inputs, t0=LANDMARK_DAY, window=window)
    X, feat_cols = surv.build_feature_matrix(features)
    rows = features.reset_index(drop=True)
    X = X.reset_index(drop=True)
    idx_tv, idx_te = train_test_split(rows.index, test_size=0.20, random_state=RANDOM_STATE,
                                      stratify=rows["event_observed"])
    idx_tr, _ = train_test_split(idx_tv, test_size=0.25, random_state=RANDOM_STATE,
                                 stratify=rows.loc[idx_tv, "event_observed"])
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X.loc[idx_tr]))
    Xte = sc.transform(imp.transform(X.loc[idx_te]))
    y = rows[["event_time", "event_observed"]]
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(pd.concat([pd.DataFrame(Xtr, columns=feat_cols, index=idx_tr), y.loc[idx_tr]], axis=1),
            duration_col="event_time", event_col="event_observed", show_progress=False)
    risk_te = cph.predict_partial_hazard(pd.DataFrame(Xte, columns=feat_cols)).values.ravel()

    def to_s(d):
        return Surv.from_arrays(event=d["event_observed"].astype(bool).values, time=d["event_time"].astype(float).values)

    c_test = concordance_index_ipcw(to_s(y.loc[idx_tr]), to_s(y.loc[idx_te]), risk_te)[0]
    return {
        "cohort_size": int(len(rows)),
        "event_rate": float(rows["event_observed"].mean()),
        "coxph_ridge_test_c_index_ipcw": float(c_test),
        "n_test": int(len(idx_te)),
    }


def main():
    print("=" * 64)
    print(f"STAGE 09: CHURN WINDOW SENSITIVITY (windows {WINDOWS}; pipeline uses {CHURN_WINDOW})")
    print("=" * 64)
    inputs = fe.load_inputs()
    baskets = inputs[0]

    rows = []
    for w in WINDOWS:
        lab = label_check(baskets, w)
        down = downstream_check(inputs, w)
        rows.append({"window_days": w, **{f"label_{k}": v for k, v in lab.items()}, **down})
        print(f"  {w:3d}d  flagged on DAY {PSEUDO_END}: {lab['flag_rate'] * 100:5.1f}%, of whom "
              f"{lab['share_flagged_returned'] * 100:5.1f}% shop again by DAY {MAX_DAY}  |  "
              f"DAY {LANDMARK_DAY} cohort {down['cohort_size']:,}, event rate {down['event_rate'] * 100:4.1f}%, "
              f"CoxPH test C-index {down['coxph_ridge_test_c_index_ipcw']:.3f}")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sensitivity.csv", index=False)
    agreement = pd.read_csv(OUT / "label_agreement.csv", index_col=0)
    summary = {
        "pipeline_window_days": CHURN_WINDOW,
        "pseudo_end_day": PSEUDO_END,
        "windows": WINDOWS,
        "label_agreement_14_vs_21": float(agreement.loc[14, "21"]),
        "label_agreement_note": ("share of repeat households given the same end-of-data churn label "
                                 "by the two windows (artifacts/churn_window/label_agreement.csv)"),
        "by_window": rows,
        "downstream_model": "CoxPH, ridge penalizer 0.1, stage 06 features, 60/20/20 event-stratified split",
    }
    with open(OUT / "sensitivity.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n[output] artifacts/churn_window/sensitivity.csv, sensitivity.json")


if __name__ == "__main__":
    main()
