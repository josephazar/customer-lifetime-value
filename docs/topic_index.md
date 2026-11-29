# Topic index

Where each customer-lifetime-value topic is taught. The first lesson listed is the main one.

## Foundations

| Topic | Lessons |
|---|---|
| What CLV is: future, profit, discounted | [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb) |
| The identity `CLV = Σ S(t) · m(t) · d(t)` | [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb), [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb), [6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb) |
| Discounting, net present value, timing conventions | [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb), [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb), [3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb) |
| Margin vs revenue, cost to serve | [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb), [6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb), [7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) |
| CAC, CLV:CAC, payback period | [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb), [1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb) |
| Descriptive vs predictive LTV, cohort curves, cohort and incubate | [1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb), [1.1](../notebooks/01_foundations/01_what_clv_is.ipynb) |
| Spreadsheet formulas: ARPU × margin / churn, AOV × frequency × lifespan × margin | [1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb), [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) |
| Why one churn rate is never right (heterogeneity, the sorting effect) | [1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb), [3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb) |
| Why regressing spend breaks: censoring, survivorship, zeros, heavy tails | [1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb) |
| `E[CLV] = P(retained) × E[spend \| retained]` | [1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb), [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) |

## Choosing a model

| Topic | Lessons |
|---|---|
| Contractual vs non-contractual; continuous vs discrete opportunities | [2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb), [3.9](../notebooks/03_survival_contractual/09_contractual_vs_btyd_vs_survival.ipynb) |
| The five model families and what each fills of `S · m · d` | [2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb) |
| Model cheat-sheet by business type, data profiler | [2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb) |
| Domain playbook and a 7-step operating procedure | [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) |

## Contractual businesses (survival analysis)

| Topic | Lessons |
|---|---|
| Censoring, Kaplan-Meier by hand | [3.1](../notebooks/03_survival_contractual/01_what_is_survival_analysis.ipynb) |
| Comparing groups: Kaplan-Meier curves, log-rank test | [3.2](../notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb) |
| Cox model, hazard ratios as retention levers | [3.3](../notebooks/03_survival_contractual/03_cox_model_driver_analysis.ipynb), [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) |
| Proportional-hazards checks, calibration at a horizon, leakage | [3.4](../notebooks/03_survival_contractual/04_assumptions_validation_and_leakage.ipynb) |
| Landmark design, time-based splits, risk scorecards | [3.5](../notebooks/03_survival_contractual/05_end_to_end_retention_project.ipynb), [case study 3](../case_studies/dunnhumby/README.md) |
| Scoring existing customers: `S(age + Δ) / S(age)` | [3.6](../notebooks/03_survival_contractual/06_age_conditioned_forward_survival_scoring.ipynb) |
| Restricted mean survival time (RMST) and survival-based CLV | [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) |
| Weibull, log-normal and log-logistic AFT models; extrapolation risk | [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) |
| Annual renewals: shifted-beta-geometric model, residual lifetime value | [3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb) |
| BTYD vs churn classifier vs survival when customers cancel | [3.9](../notebooks/03_survival_contractual/09_contractual_vs_btyd_vs_survival.ipynb) |

## Non-contractual businesses (BTYD models)

| Topic | Lessons |
|---|---|
| BG/NBD and Gamma-Gamma end to end | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb) |
| Inputs: frequency, recency, T, monetary value; the same-day convention | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb) |
| Health checks (`a + b > 1`, `a ≥ 0.05`, `q > 1`) and the penalizer trap | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb), [BTYD field guide](btyd_field_guide.md) |
| Parameter recovery on simulated data | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb), [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) |
| P(alive), the frequency-recency matrix, the P(alive) = 1 artifact | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb), [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) |
| Calibration/holdout backtests that score every customer | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb) |
| Pareto/NBD and MBG/NBD on CDNOW, replicating the published estimates | [4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb) |
| Discrete-time non-contractual data: BG/BB | [4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb) |
| Bayesian BTYD: priors, MAP, MCMC diagnostics | [4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb), [4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb) |
| Lifetimes vs PyMC-Marketing | [4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb), [case study 2](../case_studies/online_retail/library_comparison/BTYD_Library_Comparison_Report.md) |
| Rare purchases: the right grain, informed priors, segment-level reporting, seasonality | [4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb) |

## Machine learning and Markov models

| Topic | Lessons |
|---|---|
| Fixed-horizon targets and the calibration/holdout design for ML | [1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb), [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) |
| Two-stage (hurdle) models, probability calibration, smearing, Tweedie | [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) |
| BTYD outputs as machine-learning features | [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) |
| Deep LTV with the zero-inflated lognormal (ZILN) loss | [5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb) |
| Markov-chain LTV: states, transitions, rewards, scenarios | [6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb) |

## From model to practice

| Topic | Lessons |
|---|---|
| Ranking vs finance-grade accuracy | [7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb), [2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb) |
| Gini, Lorenz curves, decile lift, top-k capture | [7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb), [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb), [5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb) |
| Recalibrating a good ranker; uncertainty and sensitivity for finance | [7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) |
| Action tables and the confounded value-vs-risk quadrant | [4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb), [3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) |
| Campaign economics: uplift, break-even, cost netting | [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb), [4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb), [6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb) |
| The six traps that fail a review | [7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb), [BTYD field guide](btyd_field_guide.md) |
| Benchmarking on real data: BTYD vs machine learning | [case study 1](../case_studies/online_retail/clv_prediction_benchmark.ipynb), [case study 3](../case_studies/dunnhumby/README.md) |
