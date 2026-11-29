# Customer Lifetime Value

[![CI](https://github.com/josephazar/customer-lifetime-value/actions/workflows/ci.yml/badge.svg)](https://github.com/josephazar/customer-lifetime-value/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)

A hands-on course on **customer lifetime value (CLV)**: what it is, how to estimate it for any kind of
business, how to check that the estimate is right, and how to turn it into decisions.

It is written for analysts and data scientists meeting these ideas for the first time. Every term is
explained in plain words when it first appears, every formula is read aloud, and every lesson is a
Jupyter notebook saved with its outputs, so you can read it here on GitHub or run it yourself.

## What you will find here

- **One equation underneath everything.** `CLV = Σ S(t) · m(t) · d(t)`: the chance the customer is still
  with you at time `t`, times the margin they bring while they are, times a discount factor. Every model
  in the course is a way to fill in those three legs.
- **All five model families, side by side:** spreadsheet formulas, survival analysis, "buy till you die"
  (BTYD) probability models, machine learning (two-stage and deep ZILN models) and Markov chains.
- **Checks against a known truth.** Most lessons simulate their data from a documented generator, so each
  model is checked against the right answer, not only against other models. The classic CDNOW and
  renewal datasets are fitted and compared with the published estimates.
- **The traps, shown on purpose.** Censoring, survivorship bias, zero-inflated and heavy-tailed spend,
  fits that converge to implausible values without a warning, the P(alive) = 1 artifact, leakage, and
  validation that drops customers without saying so.
- **Real-data case studies that test the claims.** On sparse e-commerce data a BTYD model beats machine
  learning; on a dense grocery panel the two finish level once every model sees only the past.

## Start here

1. Read **Part 1** and **Part 2** in order. They take about four hours and set up everything else.
   The whole course is about 21 hours of reading and running.
2. Then follow your business:
   - customers cancel explicitly (subscriptions, telecom, insurance, gyms): **Part 3**;
   - customers stop buying without telling you (retail, e-commerce, hotels): **Part 4**;
   - you have rich behavioral data and many customers: **Part 5**;
   - customers move between tiers or lifecycle stages: **Part 6**.
3. Finish with **Part 7**, then test yourself on the **case studies**.

## Course map

### Part 1. Foundations

| | Lesson | You will learn |
|---|---|---|
| 1.1 | [What customer lifetime value is](notebooks/01_foundations/01_what_clv_is.ipynb) | CLV as future, discounted profit; the identity `Σ S·m·d`; discounting; margin vs revenue; CAC, CLV:CAC and payback |
| 1.2 | [Descriptive LTV and the spreadsheet formulas](notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb) | cohort LTV curves; ARPU and AOV formulas and where they come from; why one churn number is never right |
| 1.3 | [Why naive regression breaks](notebooks/01_foundations/03_why_naive_regression_breaks.ipynb) | censoring and survivorship bias in spend labels; zeros and heavy tails; `E[CLV] = P(retained) × E[spend \| retained]` |

### Part 2. Choosing a model

| | Lesson | You will learn |
|---|---|---|
| 2.1 | [Choosing a model](notebooks/02_choosing_a_model/01_choosing_a_model.ipynb) | the one question that routes the choice; the four kinds of customer relationship; five families; a cheat-sheet and a data profiler |

### Part 3. Contractual businesses and survival analysis

| | Lesson | You will learn |
|---|---|---|
| 3.1 | [What survival analysis is](notebooks/03_survival_contractual/01_what_is_survival_analysis.ipynb) | time zero, events, censoring; Kaplan-Meier by hand |
| 3.2 | [Kaplan-Meier curves and the log-rank test](notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb) | reading curves and their confidence intervals; comparing groups |
| 3.3 | [The Cox model as driver analysis](notebooks/03_survival_contractual/03_cox_model_driver_analysis.ipynb) | hazard ratios as retention levers; the proportional-hazards assumption |
| 3.4 | [Assumptions, validation and leakage](notebooks/03_survival_contractual/04_assumptions_validation_and_leakage.ipynb) | concordance, calibration at a horizon, two kinds of leakage |
| 3.5 | [An end-to-end retention project](notebooks/03_survival_contractual/05_end_to_end_retention_project.ipynb) | landmarking, time-based splits, a risk scorecard |
| 3.6 | [Scoring existing customers from today forward](notebooks/03_survival_contractual/06_age_conditioned_forward_survival_scoring.ipynb) | `S(age + Δ) / S(age)`, delayed entry and immortal time, look-ahead, and horizons the data can support |
| 3.7 | [From survival curves to CLV](notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) | restricted mean survival time, per-customer CLV from Cox, extrapolating with Weibull AFT |
| 3.8 | [Annual renewals: the shifted-beta-geometric model](notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb) | why retention rises with tenure; sBG fitted to published data; residual lifetime value |
| 3.9 | [When customers cancel: BTYD vs churn vs survival](notebooks/03_survival_contractual/09_contractual_vs_btyd_vs_survival.ipynb) | why the way churn is observed decides the model |

### Part 4. Non-contractual businesses and BTYD models

| | Lesson | You will learn |
|---|---|---|
| 4.1 | [BTYD from zero to useful](notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb) | BG/NBD and Gamma-Gamma end to end: inputs, health checks, holdout validation, parameter recovery, an action table |
| 4.2 | [BTYD from zero to useful, Bayesian version](notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb) | the same project in PyMC-Marketing: priors, MCMC diagnostics, parameter and predictive uncertainty per customer |
| 4.3 | [Pareto/NBD and the BTYD family](notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb) | Pareto/NBD, BG/NBD, MBG/NBD and BG/BB on the classic CDNOW and donations data |
| 4.4 | [Rare purchases: a hotel group](notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb) | when customers buy once a year: the right grain, priors, and segment-level reporting |

### Part 5. Machine-learning LTV

| | Lesson | You will learn |
|---|---|---|
| 5.1 | [Two-stage (hurdle) LTV models](notebooks/05_machine_learning/01_two_stage_ltv.ipynb) | classifier × regressor, calibration, Tweedie, BTYD features in ML, ranking metrics |
| 5.2 | [Deep LTV with the zero-inflated lognormal loss](notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb) | the ZILN loss in PyTorch, predictive distributions, whales |

### Part 6. Markov-chain LTV

| | Lesson | You will learn |
|---|---|---|
| 6.1 | [Markov-chain LTV from zero to useful](notebooks/06_markov/01_markov_chain_ltv.ipynb) | engagement tiers, transition matrices, backtests, campaign scenarios with bootstrap intervals |

### Part 7. From model to practice

| | Lesson | You will learn |
|---|---|---|
| 7.1 | [Evaluating CLV: ranking versus finance-grade accuracy](notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) | Gini, lift and calibration vs MAE and aggregate bias; recalibration; uncertainty for finance |
| 7.2 | [The CLV playbook](notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) | a domain playbook, a 7-step procedure on a new dataset, the six traps that fail a review |

### Case studies (real data)

| | Case study | Headline |
|---|---|---|
| 1 | [Online Retail II: machine learning vs BTYD](case_studies/online_retail/clv_prediction_benchmark.ipynb) | with every model limited to data before the forecast date, the 7-parameter BTYD model leads: 6-month spend RMSE **£1,828** vs **£2,310** for linear regression (95% interval of the gap £199 to £746), MAE **£529**, lower than linear regression and XGBoost and level with random forest, and the best ranking (AUC 0.80 vs 0.73 to 0.76); even when the machine-learning models learn from the test window, only linear regression gets a lower RMSE (£1,590), and that gap is within sampling noise |
| 2 | [Online Retail II: Lifetimes vs PyMC-Marketing](case_studies/online_retail/library_comparison/BTYD_Library_Comparison_Report.md) | correctly fitted, the libraries agree (customer CLV r > 0.9999 on all 5,867 customers, the same top 50, within about £6 for 95% of customers); MCMC adds a posterior for a few hundred times the run time, and its parameter uncertainty (median SD £4) is far smaller than the predictive uncertainty (median SD £503) |
| 3 | [Dunnhumby grocery panel: survival, BTYD and ML](case_studies/dunnhumby/README.md) | no clear winner when every model is fitted on data up to day 450: MAE **$354** for linear regression vs **$360** for BTYD (difference $6, 95% interval −$19 to $30), and no RMSE difference is distinguishable from zero either; linear regression leads by $23 (95% interval $4 to $44) only when the models are trained on other households' spend in the same calendar window as the target; BG/NBD's dropout estimate is near zero on this loyal panel, so P(alive) is close to 1 |

The two datasets lead to different conclusions, and case study 3 shows how much a benchmark depends on what each model is allowed to see. Neither result generalizes: benchmark on your own data.

### Case studies (synthetic data, with a brief to solve)

Each one is a business problem with a messy data export, a brief with questions to answer, and a worked
solution. The data are synthetic, so every answer has a known truth behind it; the generators are not
published, so you cannot peek. The data ship with the repository: no download needed.

| | Case study | What it exercises |
|---|---|---|
| 4 | [Fernhill Fitness: a subscription gym chain](case_studies/fernhill_fitness/README.md) | CLV and CLV:CAC by channel, voluntary vs payment-failure churn as competing risks, annual renewals with sBG, a price-rise impact study, a retention call list |
| 5 | [Harbor Lane Hotels: a hotel group](case_studies/harbor_lane_hotels/README.md) | identity resolution, the right purchase grain, per-segment BG/NBD with priors, direct vs OTA guest value, a randomized campaign, a 2026 forecast |
| 6 | [Pixel Forge: a mobile game](case_studies/pixel_forge/README.md) | data cleaning, day-7 LTV prediction with two-stage and ZILN models, model drift after an update, CLV:CAC by ad channel, whale detection, a revenue forecast |

Try the brief first, then compare with the solution notebook in the same folder.

## The one equation

```
CLV = Σ  S(t)  ·  m(t)  ·  d(t)
      t
```

| Leg | In plain words | How the course estimates it |
|---|---|---|
| `S(t)` | the chance the customer is still active at period `t` | Kaplan-Meier, Cox, Weibull AFT (3.x); sBG (3.8); BG/NBD, Pareto/NBD (4.x); a classifier (5.1); a Markov chain (6.1) |
| `m(t)` | the margin they bring in period `t` while active | a flat margin (1.1, 3.7); Gamma-Gamma (4.1, 4.3); a regression or ZILN network (5.x) |
| `d(t)` | what money at period `t` is worth today, `1 / (1 + r)^t` | set by finance (1.1) |

<p align="center">
  <img src="assets/clv_three_legs.png" width="85%" alt="The three legs of a gym member's 36-month CLV: survival, margin, discount factor and their product">
</p>
<p align="center"><em>The three legs for a gym member in lesson 1.1. CLV is the sum of the bars in the last panel.</em></p>

## Which model should I use?

| Business | Churn observed? | Start with | Lessons |
|---|---|---|---|
| Subscriptions, telecom, insurance, gyms | yes, a dated cancellation | survival analysis: Kaplan-Meier, Cox, Weibull AFT, RMST | 3.1 to 3.7 |
| Annual renewals | yes, only at renewal | shifted-beta-geometric | 3.8 |
| E-commerce and retail with frequent purchases | no, customers go quiet | BG/NBD + Gamma-Gamma | 4.1 to 4.3 |
| Hotels, travel, other rare purchases | no | BTYD; with short history, report by segment and use priors | 4.4 |
| Gaming, marketplaces, apps with rich behavioral data | no | two-stage models or ZILN networks | 5.1, 5.2 |
| Loyalty tiers and reactivation | partly | Markov chain | 6.1 |
| Any business with little data | | the spreadsheet formulas, as a baseline | 1.2 |

Lesson [2.1](notebooks/02_choosing_a_model/01_choosing_a_model.ipynb) explains the reasoning and includes a data profiler that makes the recommendation for you.

## Run it yourself

```bash
git clone https://github.com/josephazar/customer-lifetime-value.git
cd customer-lifetime-value
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name clv-course --display-name "Python (CLV course)"
jupyter lab
```

On Linux, install the CPU build of PyTorch first (`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`) to avoid a multi-gigabyte GPU download.

The lessons need no data download. To re-run every lesson and check the result:

```bash
python scripts/run_notebooks.py --tier all --kernel clv-course
python scripts/verify_content.py
```

Case studies 1 to 3 need two real datasets; [data/README.md](data/README.md) explains how to get them. Case studies 4 to 6 ship their data.

## Reference material

- [Topic index](docs/topic_index.md): where each CLV topic is taught, from discounting to ZILN.
- [Glossary](docs/glossary.md): every term used in the course, in plain words.
- [BTYD field guide](docs/btyd_field_guide.md): the traps in BTYD, Bayesian CLV and Markov LTV models, and how to avoid each.
- [Survival field guide](docs/survival_field_guide.md): the traps in survival analysis on transaction data.
- [Survival analysis guide](docs/survival_analysis_guide.md): survival concepts and metrics explained for newcomers.
- [Lesson standard](docs/lesson_standard.md): how the lessons are written and checked.

## Repository layout

```
notebooks/        the lessons, one folder per part
case_studies/     1 to 3 on real data (download needed), 4 to 6 on synthetic data (included)
docs/             glossary, field guides, lesson standard
data/             how to get the real datasets (downloads go to data/raw/, not committed)
scripts/          run_notebooks.py, verify_content.py, download_data.py, make_survival_lesson_data.py
tests/            structural tests for the course
curriculum.yaml   the course map that the scripts read
```

## Companion project

The survival lessons (3.1 to 3.6) and the Dunnhumby pipeline come from
[Survival_Analysis_Demo](https://github.com/josephazar/Survival_Analysis_Demo), which also holds an
Online Retail II survival pipeline.

## License

[MIT](LICENSE). The Online Retail II data is CC BY 4.0 (UCI Machine Learning Repository); the Dunnhumby
data has its own terms and is not redistributed here.
