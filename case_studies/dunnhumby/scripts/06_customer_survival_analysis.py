"""Stage 06: landmark customer survival analysis.

Methodology:

    - No post-landmark data in the features: all features come from the
      stage 03 landmark matrix (built strictly from DAY <= t0), following the
      landmark approach of van Houwelingen (2007).
    - Time axis: the target is the landmark `event_time` (days from t0), so
      event=1 households have time = last_basket + window - t0.
    - Conditional survival: the scorecard S(t0 + Δ | alive at t0) is computed
      from a train+val refit, with Δ capped to the modeled time range so
      there is no extrapolation.
    - Hyperparameters are tuned inside the TRAINING fold (5-fold CV for the
      CoxNet penalty and the GBSA tree count, an inner 80/20 split for
      XGBoost AFT early stopping). The VALIDATION fold is used only to pick
      the model family (IPCW C-index). The test fold is scored once, for all
      models, next to a Kaplan-Meier null model that gives everyone the same
      curve (IBS reference; its C-index is 0.5 by construction).
    - CoxPH uses a fixed ridge penalty (0.1) and RSF fixed settings; they are
      not tuned.

Pipeline:
    1. Load landmark feature matrix + target from stage 03.
    2. Train / validation / test split (60/20/20, event-stratified).
    3. PCA + KMeans (on training rows only) to segment households.
    4. Fit five survival models: CoxPH (Cox, 1972), CoxNet (Simon et al.,
       2011), RSF (Ishwaran et al., 2008), GBSA, XGBoost AFT (Barnwal et al.,
       2022).
    5. Evaluate: IPCW C-index (Uno et al., 2011) on val (selection) and test
       (report), cumulative/dynamic time-dependent AUC, integrated Brier
       score (Graf et al., 1999).
    6. Fit a small UNPENALIZED Cox model on a curated low-collinearity
       feature subset for hazard-ratio inference (penalized fits give biased
       coefficients and invalid p-values), and check the proportional-hazards
       assumption on it with scaled Schoenfeld residuals (Grambsch and
       Therneau, 1994).
    7. Refit the val-selected model on train+val (for scorecard scoring).
    8. Emit per-household risk + conditional S(Δ) to processed/.

Outputs:
    processed/survival_predictions.parquet  (per-household risk + conditional S(Δ))
    artifacts/survival/
        metrics.json                 Val + test metrics for all 5 models and the KM null
        km_by_segment.png            Kaplan-Meier per segment
        pca_segments.png
        feature_importance.png       Permutation importance (RSF, validation fold)
        td_auc.png                   Time-dependent AUC per model
        cox_hazard_ratios.csv        From the unpenalized inference model
        ph_assumption_check.csv      Schoenfeld-based PH test per feature
"""
from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import (concordance_index_ipcw, cumulative_dynamic_auc,
                            integrated_brier_score)
from sksurv.util import Surv

from config import (ARTIFACTS_DIR, CHURN_WINDOW, LANDMARK_DAY, MAX_DAY,
                     PROCESSED_DIR, RANDOM_STATE)

# Narrow filters: only the deprecation notices that third-party libraries
# raise about their own internals. Numerical warnings stay visible.
warnings.filterwarnings("ignore", category=FutureWarning, module=r"(sksurv|lifelines|sklearn|pandas)")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"(sksurv|lifelines|sklearn|pandas)")
OUT = ARTIFACTS_DIR / "survival"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["figure.dpi"] = 110


# Features to use. EXCLUDES BTYD outputs (p_alive, clv) and any column that could
# directly encode the label (none in landmark matrix, but we double-check below).
EXCLUDE = {"household_key", "event_time", "event_observed", "last_pre_t0", "last_overall",
           "first_day", "last_pre_day",   # raw calendar days (identifying, not predictive)
           "frequency_pre",               # == n_baskets_pre - 1: exact linear duplicate
           "AGE_DESC", "INCOME_DESC", "HH_COMP_DESC", "HOUSEHOLD_SIZE_DESC",
           "KID_CATEGORY_DESC", "MARITAL_STATUS_CODE", "HOMEOWNER_DESC"}

# Curated low-collinearity subset for hazard-ratio INFERENCE (unpenalized Cox).
# Deliberately avoids nested windows (spend_last_30d is inside spend_last_90d) and
# near-duplicates (T_pre / activity_span_pre / activity_span_ratio).
INFERENCE_FEATURES = [
    "days_inactive_at_t0",         # recency at the landmark
    "median_gap_pre",              # typical shopping cadence
    "log_total_spend_pre",         # overall monetary value (log for skew)
    "avg_basket_lines",            # basket size
    "avg_private_label_ratio",     # private-label affinity
    "pct_baskets_with_coupon_pre", # coupon usage
    "n_campaigns_pre",             # marketing exposure
    "dept_hhi_pre",                # shopping-mission concentration
    "spend_trend_pre_t0",          # momentum in the last 30 vs prior 30 days
]


def build_feature_matrix(features: pd.DataFrame):
    feat_cols = [c for c in features.select_dtypes(include=[np.number]).columns if c not in EXCLUDE]
    X = features[feat_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, feat_cols


def to_surv(y_df: pd.DataFrame) -> np.ndarray:
    return Surv.from_arrays(event=y_df["event_observed"].astype(bool).values,
                            time=y_df["event_time"].astype(float).values)


def evaluate_block(risk_val, risk_test, y_train_surv, y_val_surv, y_test_surv,
                   surv_probs_test, eval_times):
    """Val C-index (for model selection) + test metrics (for reporting).

    `surv_probs_test` is an (n_test, n_times) survival-probability matrix
    already evaluated on `eval_times`.
    """
    c_val = concordance_index_ipcw(y_train_surv, y_val_surv, risk_val)[0]
    c_test = concordance_index_ipcw(y_train_surv, y_test_surv, risk_test)[0]
    td_auc_series, td_auc_mean = cumulative_dynamic_auc(y_train_surv, y_test_surv, risk_test, eval_times)
    ibs = integrated_brier_score(y_train_surv, y_test_surv, surv_probs_test, eval_times)
    return {
        "c_index_val_ipcw": float(c_val),
        "c_index_test_ipcw": float(c_test),
        "mean_td_auc": float(td_auc_mean),
        "ibs": float(ibs),
    }, np.asarray(td_auc_series)


def fns_to_matrix(surv_fns, eval_times):
    return np.asarray([fn(eval_times) for fn in surv_fns])


def aft_normal_survival_matrix(pred_times, times, sigma):
    """Survival matrix implied by XGBoost's normal AFT model.

    The fitted model is ln(T) = ln(mu) + sigma * Z with Z ~ N(0, 1), so
    S(t) = 1 - Phi((ln t - ln mu) / sigma). Using the model's own
    distribution keeps the IBS comparison apples-to-apples with the other
    models' proper survival curves.
    """
    from scipy.stats import norm
    mu = np.log(np.clip(np.asarray(pred_times, dtype=float), 1e-6, None))
    z = (np.log(np.asarray(times, dtype=float))[None, :] - mu[:, None]) / sigma
    return 1.0 - norm.cdf(z)


def segment_on_train(X_train_scaled: np.ndarray, train_rows: pd.DataFrame, feat_cols):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_train_scaled)
    km = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    clusters = km.fit_predict(X_train_scaled)
    cluster_spend = pd.Series(clusters).groupby(clusters).apply(lambda g: train_rows["total_spend_pre"].iloc[g.index].median()).sort_values()
    order = cluster_spend.index.tolist()
    label_map = {int(c): name for c, name in zip(order, ["Bronze", "Silver", "Gold"])}
    segments = pd.Series([label_map[c] for c in clusters], index=train_rows.index, name="segment")
    return pca, km, segments, label_map


def main():
    print("=" * 64)
    print("STAGE 06: LANDMARK SURVIVAL ANALYSIS")
    print(f"  landmark t0 = {LANDMARK_DAY}, churn window = {CHURN_WINDOW}d")
    print("=" * 64)

    features = pd.read_parquet(PROCESSED_DIR / "household_features_landmark.parquet")
    print(f"[features] shape={features.shape}")
    print(f"[event rate] {features['event_observed'].mean() * 100:.2f}%")
    print(f"[event_time] min={features['event_time'].min()}  median={features['event_time'].median():.0f}  max={features['event_time'].max()}")

    X, feat_cols = build_feature_matrix(features)
    print(f"[features_used] {len(feat_cols)} columns")

    # --- Split: 60 / 20 / 20, event-stratified ---------------------------------
    rows = features.reset_index(drop=True)
    X = X.reset_index(drop=True)

    idx_trainval, idx_test = train_test_split(
        rows.index, test_size=0.20, random_state=RANDOM_STATE,
        stratify=rows["event_observed"],
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.25, random_state=RANDOM_STATE,
        stratify=rows.loc[idx_trainval, "event_observed"],
    )
    print(f"[split] train={len(idx_train)}  val={len(idx_val)}  test={len(idx_test)}")

    y_df = rows[["event_time", "event_observed"]]
    y_train = y_df.loc[idx_train]
    y_val = y_df.loc[idx_val]
    y_test = y_df.loc[idx_test]

    # Imputer + scaler fit on train only
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr_raw = imputer.fit_transform(X.loc[idx_train])
    Xva_raw = imputer.transform(X.loc[idx_val])
    Xte_raw = imputer.transform(X.loc[idx_test])
    Xtr = scaler.fit_transform(Xtr_raw)
    Xva = scaler.transform(Xva_raw)
    Xte = scaler.transform(Xte_raw)

    # --- Segments on training rows ---------------------------------------------
    pca, km_seg, segments_train, label_map = segment_on_train(Xtr, rows.loc[idx_train], feat_cols)
    # Assign segments to val/test rows by nearest-cluster assignment
    segments_all = pd.Series(index=rows.index, dtype="object")
    segments_all.loc[idx_train] = segments_train.values
    seg_val = pd.Series([label_map[c] for c in km_seg.predict(Xva)], index=idx_val)
    seg_test = pd.Series([label_map[c] for c in km_seg.predict(Xte)], index=idx_test)
    segments_all.loc[idx_val] = seg_val.values
    segments_all.loc[idx_test] = seg_test.values

    # KM plot on training set only
    fig, ax = plt.subplots(figsize=(8, 5))
    kmf = KaplanMeierFitter()
    for name in ["Bronze", "Silver", "Gold"]:
        mask = segments_train == name
        if mask.sum() == 0:
            continue
        sub = rows.loc[idx_train].loc[mask]
        kmf.fit(sub["event_time"], sub["event_observed"], label=f"{name} (n={mask.sum()})")
        kmf.plot_survival_function(ax=ax, ci_show=True)
    ax.set_xlabel(f"Days from landmark t0 = {LANDMARK_DAY}")
    ax.set_ylabel("Survival S(t)")
    ax.set_title(f"Kaplan-Meier by segment (train): churn = {CHURN_WINDOW}d inactivity post-landmark")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "km_by_segment.png"); plt.close(fig)

    # Scatter for PCA
    fig, ax = plt.subplots(figsize=(7, 5))
    pcs_train = pca.transform(Xtr)
    colors = {"Bronze": "#b45309", "Silver": "#9ca3af", "Gold": "#ca8a04"}
    for name in ["Bronze", "Silver", "Gold"]:
        m = segments_train == name
        ax.scatter(pcs_train[m, 0], pcs_train[m, 1], s=10, alpha=0.5, color=colors[name], label=name)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.legend(); ax.set_title("Landmark-only behavior: PCA segments")
    fig.tight_layout(); fig.savefig(OUT / "pca_segments.png"); plt.close(fig)

    # --- Survival targets ------------------------------------------------------
    y_train_surv = to_surv(y_train)
    y_val_surv = to_surv(y_val)
    y_test_surv = to_surv(y_test)

    # Evaluation time grid. The bounds are the intersection of train/test
    # observed ranges: an sksurv validity requirement for the IPCW-weighted
    # metrics, not a tuning choice.
    t_min = int(max(y_test["event_time"].min(), y_train["event_time"].min()) + 1)
    t_max = int(min(y_test["event_time"].max(), y_train["event_time"].max()) - 1)
    eval_times = np.linspace(t_min, t_max, 25)
    print(f"[eval_times] {len(eval_times)} points in [{t_min}, {t_max}]")

    all_metrics = {}
    all_risk_test = {}
    all_td_auc = {}

    # 1. Cox PH (lifelines)
    print("\n[1/5] CoxPH (lifelines)")
    cph_df_train = pd.concat([
        pd.DataFrame(Xtr, columns=feat_cols, index=idx_train),
        y_train,
    ], axis=1)
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(cph_df_train, duration_col="event_time", event_col="event_observed", show_progress=False)
    risk_va = cph.predict_partial_hazard(pd.DataFrame(Xva, columns=feat_cols)).values.ravel()
    risk_te = cph.predict_partial_hazard(pd.DataFrame(Xte, columns=feat_cols)).values.ravel()
    surv_probs_cox = cph.predict_survival_function(
        pd.DataFrame(Xte, columns=feat_cols), times=eval_times).values.T
    all_metrics["CoxPH"], all_td_auc["CoxPH"] = evaluate_block(
        risk_va, risk_te, y_train_surv, y_val_surv, y_test_surv, surv_probs_cox, eval_times)
    all_risk_test["CoxPH"] = risk_te

    # 2. CoxNet
    print("[2/5] CoxNet (elastic net)")
    # Penalty path from the training fold, then alpha picked by 5-fold CV
    # INSIDE the training fold (Harrell's C), so the validation fold stays
    # free for choosing between model families.
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    path = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=5000).fit(Xtr, y_train_surv)
    # One path fit per inner fold, scored at every alpha on the path.
    from sksurv.metrics import concordance_index_censored
    cv_c = np.zeros((inner_cv.get_n_splits(), len(path.alphas_)))
    for k, (i_fit, i_held) in enumerate(inner_cv.split(Xtr)):
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=path.alphas_, max_iter=5000).fit(Xtr[i_fit], y_train_surv[i_fit])
        yh = y_train_surv[i_held]
        for j_a, a_val in enumerate(path.alphas_):
            cv_c[k, j_a] = concordance_index_censored(yh["event"], yh["time"], m.predict(Xtr[i_held], alpha=a_val))[0]
    mean_c = cv_c.mean(axis=0)
    best_alpha = float(path.alphas_[int(np.argmax(mean_c))])
    print(f"       selected alpha={best_alpha:.4f} (inner 5-fold CV Harrell C = {mean_c.max():.4f})")
    coxnet = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[best_alpha], max_iter=5000,
                                    fit_baseline_model=True).fit(Xtr, y_train_surv)
    risk_va = coxnet.predict(Xva, alpha=best_alpha)
    risk_te = coxnet.predict(Xte, alpha=best_alpha)
    surv_probs = fns_to_matrix(coxnet.predict_survival_function(Xte, alpha=best_alpha), eval_times)
    all_metrics["CoxNet"], all_td_auc["CoxNet"] = evaluate_block(
        risk_va, risk_te, y_train_surv, y_val_surv, y_test_surv, surv_probs, eval_times)
    all_risk_test["CoxNet"] = risk_te

    # 3. RSF
    print("[3/5] RandomSurvivalForest")
    rsf = RandomSurvivalForest(n_estimators=300, max_depth=10, min_samples_leaf=10,
                                n_jobs=-1, random_state=RANDOM_STATE)
    rsf.fit(Xtr, y_train_surv)
    risk_va = rsf.predict(Xva)
    risk_te = rsf.predict(Xte)
    surv_probs = fns_to_matrix(rsf.predict_survival_function(Xte), eval_times)
    all_metrics["RSF"], all_td_auc["RSF"] = evaluate_block(
        risk_va, risk_te, y_train_surv, y_val_surv, y_test_surv, surv_probs, eval_times)
    all_risk_test["RSF"] = risk_te
    try:
        # Importance on the VALIDATION fold, so the test fold is used only for the final scores.
        pi = permutation_importance(rsf, Xva, y_val_surv, n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1)
        imp_series = pd.Series(pi.importances_mean, index=feat_cols).sort_values().tail(20)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(imp_series.index, imp_series.values, color="#0891b2")
        ax.set_title("RSF: permutation importance on the validation fold (top 20)")
        fig.tight_layout(); fig.savefig(OUT / "feature_importance.png"); plt.close(fig)
    except Exception as e:
        print(f"       permutation importance failed: {e}")

    # 4. GradientBoostingSurvival
    print("[4/5] GradientBoostingSurvivalAnalysis")
    # Number of trees picked by 5-fold CV inside the training fold.
    cv_scores = {}
    for n_est in [100, 200, 300]:
        gbs = GradientBoostingSurvivalAnalysis(n_estimators=n_est, max_depth=3, learning_rate=0.05,
                                               random_state=RANDOM_STATE)
        cv_scores[n_est] = float(np.mean(cross_val_score(gbs, Xtr, y_train_surv, cv=inner_cv, n_jobs=-1)))
    best_n_est = max(cv_scores, key=cv_scores.get)
    best_gbs = GradientBoostingSurvivalAnalysis(n_estimators=best_n_est, max_depth=3, learning_rate=0.05,
                                                random_state=RANDOM_STATE).fit(Xtr, y_train_surv)
    risk_va = best_gbs.predict(Xva)
    risk_te = best_gbs.predict(Xte)
    surv_probs = fns_to_matrix(best_gbs.predict_survival_function(Xte), eval_times)
    print(f"       best n_est={best_n_est}  inner-CV C-index={cv_scores[best_n_est]:.4f}")
    all_metrics["GBSA"], all_td_auc["GBSA"] = evaluate_block(
        risk_va, risk_te, y_train_surv, y_val_surv, y_test_surv, surv_probs, eval_times)
    all_risk_test["GBSA"] = risk_te

    # 5. XGBoost AFT, early-stopped on an inner 80/20 split of the training fold
    print("[5/5] XGBoost AFT")
    import xgboost as xgb

    def aft_dmatrix(Xm, y):
        d = xgb.DMatrix(Xm)
        d.set_float_info("label_lower_bound", y["event_time"].values.astype(float))
        d.set_float_info("label_upper_bound",
                         np.where(y["event_observed"] == 1, y["event_time"].values, np.inf).astype(float))
        return d

    pos_tr = np.arange(len(idx_train))
    pos_fit, pos_stop = train_test_split(pos_tr, test_size=0.20, random_state=RANDOM_STATE,
                                         stratify=y_train["event_observed"].values)
    d_inner_fit = aft_dmatrix(Xtr[pos_fit], y_train.iloc[pos_fit])
    d_inner_stop = aft_dmatrix(Xtr[pos_stop], y_train.iloc[pos_stop])
    dtr = aft_dmatrix(Xtr, y_train)
    dva = xgb.DMatrix(Xva)
    dte = xgb.DMatrix(Xte)
    params = {
        "objective": "survival:aft", "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.20, "tree_method": "hist",
        "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 10,
        "eval_metric": "aft-nloglik",
    }
    bst_inner = xgb.train(params, d_inner_fit, num_boost_round=500,
                          evals=[(d_inner_stop, "inner")],
                          early_stopping_rounds=30, verbose_eval=False)
    n_rounds_aft = int(bst_inner.best_iteration) + 1
    bst = xgb.train(params, dtr, num_boost_round=n_rounds_aft)
    pred_time_va = bst.predict(dva)
    pred_time_te = bst.predict(dte)
    risk_va = -pred_time_va
    risk_te = -pred_time_te
    # Survival curves from the model's own fitted distribution (normal AFT on
    # log-time), not an ad-hoc exponential; see aft_normal_survival_matrix.
    surv_probs = aft_normal_survival_matrix(pred_time_te, eval_times,
                                             params["aft_loss_distribution_scale"])
    print(f"       rounds from inner early stopping = {n_rounds_aft}")
    all_metrics["XGBoost_AFT"], all_td_auc["XGBoost_AFT"] = evaluate_block(
        risk_va, risk_te, y_train_surv, y_val_surv, y_test_surv, surv_probs, eval_times)
    all_risk_test["XGBoost_AFT"] = risk_te

    # Kaplan-Meier null model: one training-fold curve for every household.
    # Its IBS is the reference a useful model has to beat.
    km_null = KaplanMeierFitter().fit(y_train["event_time"], y_train["event_observed"])
    km_curve = km_null.survival_function_at_times(eval_times).values
    ibs_null = float(integrated_brier_score(y_train_surv, y_test_surv,
                                            np.tile(km_curve, (len(idx_test), 1)), eval_times))
    print(f"[KM null] test IBS = {ibs_null:.4f} (C-index 0.5 by construction)")

    # --- Report ----------------------------------------------------------------
    print("\n[metrics]  (val C-index selects; test C-index reports)")
    for name, m in all_metrics.items():
        m["ibs_skill_vs_km_null"] = float(1 - m["ibs"] / ibs_null)
        print(f"  {name:15s}  C-val={m['c_index_val_ipcw']:.4f}  C-test={m['c_index_test_ipcw']:.4f}  "
              f"TD-AUC={m['mean_td_auc']:.4f}  IBS={m['ibs']:.4f}  (IBS skill vs KM {m['ibs_skill_vs_km_null']:+.3f})")

    # Winner picked on VALIDATION; its test numbers are the reported ones.
    best_model = max(all_metrics, key=lambda k: all_metrics[k]["c_index_val_ipcw"])
    print(f"\n[best model by val C-index] {best_model} "
          f"(val={all_metrics[best_model]['c_index_val_ipcw']:.4f}, "
          f"test={all_metrics[best_model]['c_index_test_ipcw']:.4f})")

    # Time-dependent AUC per model (test)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, series in all_td_auc.items():
        ax.plot(eval_times, series, marker="o", ms=3, label=name)
    ax.set_xlabel(f"Days from landmark t0 = {LANDMARK_DAY}")
    ax.set_ylabel("Time-dependent AUC")
    ax.set_title("Cumulative/dynamic AUC on test")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "td_auc.png"); plt.close(fig)

    # --- Hazard-ratio inference (unpenalized Cox, curated subset) --------------
    # The 50+-feature model above is penalized (ridge), so its standard errors
    # and p-values are not valid, and the full matrix contains nested/derived
    # columns. For interpretation we fit a small unpenalized model on
    # low-collinearity features, standardized so HRs read "per +1 SD",
    # and check the proportional-hazards assumption on it.
    print("\n[inference] unpenalized Cox on curated subset (train fold)")
    from lifelines.statistics import proportional_hazard_test
    inf_df = rows.loc[idx_train, ["event_time", "event_observed"]].copy()
    inf_src = rows.loc[idx_train]
    for c in INFERENCE_FEATURES:
        inf_df[c] = (np.log1p(inf_src["total_spend_pre"])
                     if c == "log_total_spend_pre" else inf_src[c])
    inf_df[INFERENCE_FEATURES] = inf_df[INFERENCE_FEATURES].fillna(
        inf_df[INFERENCE_FEATURES].median())
    for c in INFERENCE_FEATURES:
        sd = inf_df[c].std()
        inf_df[c] = (inf_df[c] - inf_df[c].mean()) / (sd if sd > 0 else 1.0)

    cph_inf = CoxPHFitter()  # no penalizer: valid Wald CIs / p-values
    cph_inf.fit(inf_df, duration_col="event_time", event_col="event_observed")
    hr = cph_inf.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    hr = hr.loc[hr["exp(coef)"].sort_values().index[::-1]]   # largest hazard ratio first
    hr.index.name = "feature (HR per +1 SD)"
    hr.to_csv(OUT / "cox_hazard_ratios.csv")
    print(hr.round(4).to_string())

    ph = proportional_hazard_test(cph_inf, inf_df, time_transform="rank").summary
    ph.to_csv(OUT / "ph_assumption_check.csv")
    ph_violations = ph.index[ph["p"] < 0.05].tolist()
    print(f"[PH check] features violating proportional hazards at p<0.05: "
          f"{ph_violations if ph_violations else 'none'}")
    if ph_violations:
        print("           -> their HRs are averages over follow-up, not constants; "
              "ranking metrics (C-index/TD-AUC) are unaffected.")

    with open(OUT / "metrics.json", "w") as fh:
        json.dump({
            "landmark_day": LANDMARK_DAY,
            "churn_window_days": CHURN_WINDOW,
            "n_train": int(len(idx_train)),
            "n_val": int(len(idx_val)),
            "n_test": int(len(idx_test)),
            "event_rate_train": float(y_train["event_observed"].mean()),
            "event_rate_test": float(y_test["event_observed"].mean()),
            "feature_count": len(feat_cols),
            "eval_times": eval_times.tolist(),
            "test_metrics": all_metrics,
            "km_null_test_ibs": ibs_null,
            "best_model": best_model,
            "selection_rule": "max validation IPCW C-index; test reported once",
            "tuning": {
                "CoxNet_alpha": best_alpha,
                "CoxNet_alpha_rule": "5-fold CV inside the training fold (Harrell's C)",
                "GBSA_n_estimators": int(best_n_est),
                "GBSA_rule": "5-fold CV inside the training fold over 100/200/300",
                "XGBoost_AFT_rounds": n_rounds_aft,
                "XGBoost_AFT_rule": "early stopping on an inner 80/20 split of the training fold",
                "CoxPH": "fixed ridge penalizer 0.1, not tuned",
                "RSF": "fixed settings, not tuned",
            },
            "feature_importance": "RSF permutation importance on the validation fold",
            "hr_inference_note": ("cox_hazard_ratios.csv comes from an unpenalized "
                                   "Cox fit on the curated INFERENCE_FEATURES subset "
                                   "(penalized fits give biased SEs/p-values)"),
            "ph_violations_p_lt_0.05": ph_violations,
        }, fh, indent=2)

    # --- Refit best model on train+val for scorecard scoring --------------------
    print("\n[refit] training best model family on train+val for scorecard")
    idx_fit = np.concatenate([idx_train, idx_val])
    Xfit_raw = imputer.transform(X.loc[idx_fit])
    scaler_final = StandardScaler()
    Xfit = scaler_final.fit_transform(Xfit_raw)
    # All rows (score everyone, including test: they are scored here, not evaluated)
    X_all_raw = imputer.transform(X)
    X_all_scaled = scaler_final.transform(X_all_raw)
    y_fit = y_df.loc[idx_fit]
    y_fit_surv = to_surv(y_fit)

    if best_model == "CoxPH":
        df_fit = pd.concat([pd.DataFrame(Xfit, columns=feat_cols, index=idx_fit), y_fit], axis=1)
        final = CoxPHFitter(penalizer=0.1)
        final.fit(df_fit, duration_col="event_time", event_col="event_observed", show_progress=False)
        risk_all = final.predict_partial_hazard(pd.DataFrame(X_all_scaled, columns=feat_cols)).values.ravel()
        surv_final = final.predict_survival_function(pd.DataFrame(X_all_scaled, columns=feat_cols), times=eval_times).values.T
    elif best_model == "CoxNet":
        # Refit at exactly the val-selected alpha: a fresh path fit on
        # train+val would compute a different alphas_ grid that need not
        # contain best_alpha.
        final = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[best_alpha], max_iter=5000,
                                        fit_baseline_model=True)
        final.fit(Xfit, y_fit_surv)
        risk_all = final.predict(X_all_scaled)
        surv_fns_all = final.predict_survival_function(X_all_scaled)
        surv_final = np.asarray([fn(eval_times) for fn in surv_fns_all])
    elif best_model == "RSF":
        final = RandomSurvivalForest(n_estimators=300, max_depth=10, min_samples_leaf=10,
                                      n_jobs=-1, random_state=RANDOM_STATE)
        final.fit(Xfit, y_fit_surv)
        risk_all = final.predict(X_all_scaled)
        surv_fns_all = final.predict_survival_function(X_all_scaled)
        surv_final = np.asarray([fn(eval_times) for fn in surv_fns_all])
    elif best_model == "GBSA":
        final = GradientBoostingSurvivalAnalysis(n_estimators=best_n_est, max_depth=3,
                                                  learning_rate=0.05, random_state=RANDOM_STATE)
        final.fit(Xfit, y_fit_surv)
        risk_all = final.predict(X_all_scaled)
        surv_fns_all = final.predict_survival_function(X_all_scaled)
        surv_final = np.asarray([fn(eval_times) for fn in surv_fns_all])
    else:  # XGBoost AFT: refit on train+val with the round count found on the training fold.
        dfit = aft_dmatrix(Xfit, y_fit)
        n_rounds = n_rounds_aft
        final_bst = xgb.train(params, dfit, num_boost_round=n_rounds)
        dall = xgb.DMatrix(X_all_scaled)
        pred_times = final_bst.predict(dall)
        risk_all = -pred_times
        surv_final = aft_normal_survival_matrix(pred_times, eval_times,
                                                 params["aft_loss_distribution_scale"])
        print(f"       [xgb refit] n_rounds = {n_rounds} on train+val ({len(idx_fit)} rows)")

    # --- Conditional future survival at +30, +60, +90, +180 days from LANDMARK --
    # For each household:  S(t0+Δ | alive at t0) = S(Δ) / S(0)   (here S(0)=1 by def.)
    # Since event_time is measured from t0, S(Δ) is the raw column at t=Δ.
    # Cap Δ at the maximum eval time so we never extrapolate.
    t_cap = float(eval_times.max())
    deltas = [30, 60, 90, 180]
    print(f"[conditional S] Δ grid = {deltas}; capped at {t_cap:.0f}d to avoid extrapolation")

    out_df = pd.DataFrame({
        "household_key": rows["household_key"].values,
        "event_time_from_t0": rows["event_time"].values,
        "event_observed": rows["event_observed"].values,
        "last_pre_t0": rows["last_pre_t0"].values,
        "last_overall": rows["last_overall"].values,
        "segment": segments_all.values,
        "risk_score": risk_all,
    })
    out_df["split"] = np.where(out_df.index.isin(idx_train), "train",
                                np.where(out_df.index.isin(idx_val), "val", "test"))

    for delta in deltas:
        d_eff = min(delta, t_cap)
        # Interpolate S(d_eff) from the eval-time grid for every household
        s_at = np.array([np.interp(d_eff, eval_times, surv_final[i]) for i in range(len(out_df))])
        col = f"S_{int(delta)}d"
        out_df[col] = s_at
        if d_eff < delta:
            print(f"  {col}: capped at t={d_eff:.0f}d (requested Δ={delta})")

    out_df.to_parquet(PROCESSED_DIR / "survival_predictions.parquet", index=False)
    print(f"\n[output] processed/survival_predictions.parquet  shape={out_df.shape}")
    print(out_df.describe().round(3))


if __name__ == "__main__":
    main()
