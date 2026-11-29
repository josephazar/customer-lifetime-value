# Case study 3. Dunnhumby grocery panel: survival, BTYD and machine learning

Landmark-based survival modeling and a CLV benchmark on the
[Dunnhumby "The Complete Journey"](https://www.dunnhumby.com/source-files/) panel:
2,500 US grocery households, about 2.6 million transactions over two years.

This is the dense, feature-rich counterpart of [case study 1](../online_retail/clv_prediction_benchmark.ipynb),
which runs the same comparison on sparse Online Retail II data. Here the answer depends on what the
machine-learning models are allowed to see. When every model is fit on data up to DAY 450 only,
linear regression, random forest and BG/NBD + Gamma-Gamma (4 + 3 = 7 parameters) are within $8 of each
other on MAE, and no difference between them is distinguishable from zero. Linear regression leads BTYD
by $23 ($4 to $44) only when the machine-learning models are trained on other households' spend in the
same calendar window as the target; random forest's and XGBoost's leads in that protocol include zero.
Once every model sees only the past, linear regression and BTYD cannot be told apart.
BG/NBD's dropout estimate is near zero on this loyal, frequent-shopper panel, so its P(alive) is close
to 1 for nearly every household and is not used as a churn signal.
Lesson [7.2](../../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) uses the pair of
case studies to make one point: benchmark on your own data.

**Start here if you are new:** [00_EDA_and_Business_Problem.ipynb](00_EDA_and_Business_Problem.ipynb)
walks through the business problem, the dataset and the plan of attack, with embedded plots. It shows
schemas and aggregates only, never raw rows.

For the methodology traps this pipeline is designed to avoid, see the
[survival field guide](../../docs/survival_field_guide.md) and the
[BTYD field guide](../../docs/btyd_field_guide.md).

## Data

The raw CSVs are **not** included: dunnhumby's terms do not allow redistribution. Request them from the
link above and place the eight CSV files in `data/raw/dunnhumby/` at the repository root
(see [data/README.md](../../data/README.md)). The pipeline reads six of them; `coupon.csv` and `causal_data.csv` are not used (the EDA notebook
lists their schemas only).

## Quick start

From the repository root, after installing the requirements:

```bash
cd case_studies/dunnhumby/scripts
for s in 00_data_prep 01_eda 02_churn_window_analysis 03_feature_engineering \
         04_btyd_benchmark 05_early_dropout_model 06_customer_survival_analysis \
         07_clv_prediction_benchmark 08_household_scorecard 09_churn_window_sensitivity; do
  ../../../.venv/bin/python $s.py
done
cd .. && ../../.venv/bin/python tests/test_leakage_and_smoke.py   # writes artifacts/tests/summary.json
../../.venv/bin/python build_eda_notebook.py --kernel clv-course   # rebuilds and executes the EDA notebook
```

## Key numbers

Every number below is in a committed file under `artifacts/`.

| Stage | Headline | Source |
|---|---|---|
| Churn window | **14 days**: the Kneedle elbow of the inter-basket gap CDF is 16 days (also 16 with same-day baskets collapsed), and 14 is the nearest candidate; 92.4% of gaps are 14 days or less | `churn_window/summary.json` |
| Churn-label noise | The 14- and 21-day windows give the same end-of-data label to 91.2% of repeat households (below the field guide's 95% rule of thumb). Of households flagged by the 14-day rule on a pseudo end date of DAY 600, **84.7%** shop again before DAY 711 (72.2% with a 60-day rule) | `churn_window/sensitivity.json` |
| Landmark | DAY 500 (211-day follow-up) | `survival/metrics.json` |
| Alive-at-landmark cohort | **1,794 / 2,500** households; event rate 23.7% | `features/leakage_report.json` |
| Survival model (selected on the **validation** C-index) | CoxPH with a ridge penalty: test IPCW C-index **0.737**, time-dependent AUC 0.766, integrated Brier score 0.040 (Kaplan-Meier null model: 0.043) | `survival/metrics.json` |
| How close the events sit to the end of the data | 216 of the 426 events (**50.7%**) have their last basket only 15 to 28 days before DAY 711, so they become events by crossing the 14-day threshold in the last four weeks of the data | `features/leakage_report.json` |
| Window sensitivity of the survival model | Same CoxPH model refit with 21-, 30- and 60-day windows: test C-index 0.686, 0.639, 0.728 (test folds of 390 to 449 households) | `churn_window/sensitivity.csv` |
| Hazard-ratio inference | a separate unpenalized Cox model on a curated 9-feature subset; pre-landmark spend has the largest effect (HR 0.58 per SD of log spend, 95% CI 0.48 to 0.70); proportional-hazards check finds no violations at p < 0.05 | `survival/cox_hazard_ratios.csv`, `survival/ph_assumption_check.csv` |
| Early-behavior churn classifier (validation-selected) | logistic regression on each household's first 90 days: test AUC **0.747** | `early_dropout/metrics.json` |
| CLV, 180-day spend, time-shifted protocol (headline) | no model uses data after DAY 450. Test MAE: linear regression **$354**, BTYD $360, random forest $361, XGBoost $378. BTYD minus linear regression: $6 (paired-bootstrap 95% CI -$19 to $30). Validation MAE selects BTYD. On RMSE, XGBoost ($513) and BTYD ($545) are not distinguishable: BTYD minus XGBoost is $32 (95% CI -$6 to $73). Total predicted over total actual spend: 1.086 for linear regression, 1.082 for random forest, 1.063 for XGBoost (about 6% to 9% too high) and 0.932 for BTYD (about 7% too low) | `clv/metrics.json` |
| CLV, same-window protocol (for comparison) | ML trained on DAY 451..630 spend of other households: linear regression $337 vs BTYD $360; difference $23 (95% CI $4 to $44). Only linear regression's lead excludes zero: BTYD minus random forest is $13 (-$7 to $33), BTYD minus XGBoost $11 (-$9 to $32). The three ML models are within $12 | `clv/metrics.json` |
| BG/NBD dropout | a = 0.024, mean dropout probability per purchase a / (a + b) = 0.0014, median P(alive) = 0.999 on the full window. Near-zero dropout is plausible for a loyal panel; it means P(alive) carries little churn information here. The full-window fit converges only with a small penalty (1e-5); the DAY 450 calibration fits converge unpenalized | `btyd/summary.json` |
| Risk tiers on DAY 500 (landmark cohort) | Low 60.0% / Medium 25.0% / High 15.1%. Share that lapsed after DAY 500, on the held-out test fold: 13.3% / 26.6% / 53.2% | `scorecard/summary.json` |
| Status on DAY 711 (all 2,500) | 68.3% active, 31.7% inactive for more than 14 days | `scorecard/summary.json` |
| Leakage and smoke tests | **27/27** assertions pass, including rebuilding two landmark features from the DAY <= 500 rows of the processed basket table, and reproducing every headline CLV test prediction from a basket table cut at DAY 450 | `tests/summary.json` |

## How to read these results

**The churn label is noisy.** The 14-day window comes from the elbow of the gap distribution, which says
where most ordinary gaps end. It does not prove that a longer gap is churn, and the retrospective check
above shows that most long lapses in this panel end. The survival event is "a lapse of more than 14 days
that lasts until the end of the data", a terminal lapse judged on DAY 711 and dated at the last basket
plus 14 days. So S(t) from the landmark is the probability that the household still buys at some point
after DAY 500 + t - 14, before the data end; it is not the probability of shopping during the next t
days. Half of the events (50.7%) have their last basket only 15 to 28 days before DAY 711, so many of
them may be households between trips: with a pseudo end date of DAY 600, 84.7% of the households flagged
by the 14-day rule came back. Read the survival metrics as ranking quality for that event, and see
stage 09 before relying on any single window.

**Basket quantities leave out fuel.** Gas-kiosk (fuel) lines do not hold item counts (median 10,005
per line, and 91.9% of lines above 100), and 47.9% of the coupon and miscellaneous lines (`MISC SALES TRAN`)
are above 100 as well; in every other department the median line quantity is 1. Counted over every line,
the mean basket quantity is 946 and the largest is 89,638, and the two departments supply 98.7% of all
units, so quantity features would mostly measure fuel. Stage 00 therefore counts quantity on the other
departments only (mean 12.1 and maximum 350 per basket; `eda/summary.json`); spend still includes every
line. This changes the landmark feature `avg_basket_qty` and the early-behavior features
`early_total_qty` and `early_avg_qty`. The CLV benchmark and BTYD use no quantity feature and are
unchanged.

**Model selection.** Each family's hyperparameters are tuned inside the training fold (5-fold CV for the
CoxNet penalty and the GBSA tree count, an inner 80/20 split for XGBoost AFT early stopping; CoxPH and
RSF use fixed settings). The validation fold only picks the family, and the test fold is scored once for
all five models. CoxPH wins on validation by a small margin (C-index 0.695 vs 0.693 for CoxNet); CoxNet's
test C-index of 0.743 is slightly higher, but the validation-selected model is the one reported. RSF
permutation importance is computed on the validation fold. With 359 test households, test C-index
differences of a few thousandths are well within noise.

**The CLV comparison.** In the same-window protocol the machine-learning models learn the level of the
DAY 451..630 window from other households' outcomes, an advantage BTYD does not get; the time-shifted
protocol removes it by training ML on features at DAY 270 and spend in DAY 271..450, then applying the
models at DAY 450. Both protocols use the same 625 test households, the same fixed 270-day trailing
feature window and the same undiscounted 180-day target. BTYD scores households with no repeat purchase
using Gamma-Gamma's population mean spend.

**The scorecard.** `outputs/household_survival_scorecard.csv` has one row per household. Columns ending in
`_day500` come from the landmark model (risk as judged on DAY 500, for households active in the 14 days
up to DAY 500); columns ending in `_day711` describe the end of the data. Scoring households as of
DAY 711 would mean rebuilding the landmark features at DAY 711 and applying the model there; the
scorecard does not do that.

**Stage 05's name.** The file and artifact folder say "early dropout" for short. The model is an
early-behavior churn classifier: it uses a household's first 90 days to predict whether the household
is inactive at the end of the data, not whether it drops out during those 90 days.

## Outputs

- `artifacts/<stage>/`: per-stage plots and metrics (committed, so you can read the results without the data)
- `processed/*.parquet`: intermediate tables (generated, not committed)
- `outputs/household_survival_scorecard.csv`: the 2,500-household risk export (generated, not committed)

## References

- Barnwal, A., Cho, H., and Hocking, T. (2022). Survival regression with accelerated failure time model in XGBoost. *Journal of Computational and Graphical Statistics*, 31(4), 1292-1302.
- Colombo, R., and Jiang, W. (1999). A stochastic RFM model. *Journal of Interactive Marketing*, 13(3), 2-12.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society, Series B*, 34(2), 187-220.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). "Counting your customers" the easy way: an alternative to the Pareto/NBD model. *Marketing Science*, 24(2), 275-284.
- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). RFM and CLV: using iso-value curves for customer base analysis. *Journal of Marketing Research*, 42(4), 415-430.
- Graf, E., Schmoor, C., Sauerbrei, W., and Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17-18), 2529-2545.
- Grambsch, P. M., and Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515-526.
- Hothorn, T., Buhlmann, P., Dudoit, S., Molinaro, A., and van der Laan, M. J. (2006). Survival ensembles. *Biostatistics*, 7(3), 355-373.
- Ishwaran, H., Kogalur, U. B., Blackstone, E. H., and Lauer, M. S. (2008). Random survival forests. *Annals of Applied Statistics*, 2(3), 841-860.
- Kaplan, E. L., and Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481.
- Satopaa, V., Albrecht, J., Irwin, D., and Raghavan, B. (2011). Finding a "kneedle" in a haystack: detecting knee points in system behavior. *31st International Conference on Distributed Computing Systems Workshops*, 166-171.
- Simon, N., Friedman, J., Hastie, T., and Tibshirani, R. (2011). Regularization paths for Cox's proportional hazards model via coordinate descent. *Journal of Statistical Software*, 39(5), 1-13.
- Uno, H., Cai, T., Tian, L., and Wei, L. J. (2007). Evaluating prediction rules for t-year survivors with censored regression models. *Journal of the American Statistical Association*, 102(478), 527-537.
- Uno, H., Cai, T., Pencina, M. J., D'Agostino, R. B., and Wei, L. J. (2011). On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *Statistics in Medicine*, 30(10), 1105-1117.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics*, 34(1), 70-85.
