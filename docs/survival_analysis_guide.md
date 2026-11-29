# Survival analysis: glossary and definitions guide

A practical reference for survival analysis concepts, metrics, and how they differ from standard machine learning. Written for readers meeting survival analysis for the first time.

> In this course the guide supports Part 3 and [case study 3](../case_studies/dunnhumby/README.md) (the Dunnhumby grocery panel). It was first written for the companion [survival-analysis project](https://github.com/josephazar/Survival_Analysis_Demo), and several examples come from that project's Online Retail II pipeline, which is not part of this course: the 45-day churn window, the one-time-buyer classifier, the Kaplan-Meier fallback for one-time buyers, and the `s_source` provenance column. Each such example below is labeled "companion project".

---

## Table of contents

1. [What is survival analysis?](#1-what-is-survival-analysis)
2. [Core concepts](#2-core-concepts)
3. [How survival models differ from standard ML](#3-how-survival-models-differ-from-standard-ml)
4. [The target variable: what are we predicting?](#4-the-target-variable-what-are-we-predicting)
5. [Key functions](#5-key-functions)
6. [Models used in the case study and the companion project](#6-models-used-in-the-case-study-and-the-companion-project)
7. [Evaluation metrics](#7-evaluation-metrics)
8. [How to judge if a model is trustworthy](#8-how-to-judge-if-a-model-is-trustworthy)
9. [Glossary: quick reference](#9-glossary-quick-reference)

---

## 1. What is survival analysis?

Survival analysis models **time until an event occurs**. Originally developed in medicine (time until death or relapse), it applies to any duration outcome:

| Domain | Event | Duration |
|--------|-------|----------|
| Medicine | Patient death | Days since diagnosis |
| Engineering | Machine failure | Hours of operation |
| HR | Employee resignation | Months since hire |
| **Customer analytics** | **Customer churn** | **Days since first purchase** |

The key question is not *"will the customer churn?"* (binary yes/no), but *"when will the customer churn, and what is their probability of still being active at day 30, 90, or 180?"*

This shift from **if** to **when** is what makes survival analysis more informative than standard classification.

---

## 2. Core concepts

### Survival time (duration)

The time elapsed from a defined starting point to the event of interest.

In the companion project's Online Retail II pipeline: the number of days from a customer's **first purchase** to the day they are declared **churned**, which is the day their silence after the last purchase passes the 45-day churn window.

A customer who first bought on Jan 1, 2011 and last bought on Mar 15, 2011 (and then never returned) has a gap of **73 days** between first and last purchase. Churn is declared 45 days after the last purchase, on Apr 29, so their survival time is `last + W − first = 73 + 45 =` **118 days**. Section 4 explains why the window is added.

### Event (failure)

The occurrence we are studying. In customer analytics, the event is **churn**: the customer stops purchasing.

- **Event observed (E=1):** The customer churned during the observation period.
- **Event not observed (E=0):** The customer was still active when our data ended (see *censoring* below).

### Censoring

The single most important concept that separates survival analysis from regular ML.

**Right censoring** occurs when we know a customer was still active at a certain date, but we do not know when (or if) they will eventually churn. This happens because:

- The study period ended (in Online Retail II, data collection stopped on Dec 9, 2011)
- The customer is genuinely still active

**Example:** A customer's last purchase was Nov 25, 2011, and our data ends Dec 9, 2011, only 14 days of silence. We cannot label them as churned (they may buy again next week), and we cannot label them as permanent either. They are **censored**.

**Why this matters:** In standard classification, you would either (a) drop these customers (losing data) or (b) guess their label (introducing bias). Survival analysis handles censored observations natively: it uses the partial information ("this customer survived *at least* this long") without requiring a definitive outcome.

### Observation window

The total time span of available data. In Online Retail II (companion project): Dec 2009 to Dec 2011 (about 2 years). Customers who joined late in this window have shorter observation periods, making censoring more common for recent cohorts.

### Churn window (inactivity threshold)

The number of days of inactivity after which a customer is considered churned. The companion project uses **45 days** for Online Retail II, chosen from the distribution of gaps between purchases (see [`churn-window-analysis.ipynb`](https://github.com/josephazar/Survival_Analysis_Demo/blob/main/churn-window-analysis.ipynb) in the companion project). Case study 3 uses **14 days** for the Dunnhumby grocery panel, chosen the same way.

Churn means **more than** `W` days of silence. A customer whose last purchase was more than 45 days ago, with no purchase since, is labeled churned; a customer silent for exactly 45 days is still active. The same boundary rule appears in the landmark filter in section 4.

---

## 3. How survival models differ from standard ML

### Standard supervised classification

| Aspect | Standard classification |
|--------|------------------------|
| **Target** | Binary label: churned (1) or not (0) |
| **Output** | P(churn): a single probability |
| **Limitation** | Ignores *when* churn happens; treats a customer churning at day 10 the same as day 300 |
| **Censoring** | No built-in handling; must drop or guess labels for incomplete cases |
| **Loss function** | Cross-entropy, log loss |

### Survival analysis

| Aspect | Survival analysis |
|--------|-------------------|
| **Target** | A pair: (duration, event indicator) |
| **Output** | S(t): a full survival curve giving P(active) at *every* time point |
| **Advantage** | Captures *when* as well as *if*; distinguishes early from late churners |
| **Censoring** | Handled natively in the likelihood function; no data is wasted |
| **Loss function** | Partial likelihood (Cox), negative log-likelihood with censoring adjustments |

### How training differs

In standard classification, the model sees `(features, label)` pairs and learns to minimize prediction error on the label.

In survival analysis, the model sees `(features, duration, event)` triples:

```
Customer A: features=[...], duration=120 days, event=1 (churned)
Customer B: features=[...], duration=85 days,  event=0 (censored: still active at day 85)
```

A Cox model is trained by maximizing its **partial likelihood**. At each time a churn occurs, look at everyone still active just before that moment (the **risk set**) and ask: given that exactly one of them churned now, what probability does the model give to the customer who actually did? That probability is the churner's predicted risk divided by the sum of the predicted risks of everyone in the risk set. The partial likelihood multiplies these probabilities over all observed churn times, and training picks the coefficients that make the product as large as possible.

In plain words: the model is rewarded when, at every churn, the customer who left was one it already rated as risky compared with the others still around. Only the order of the event times matters, not their exact values. Censored customers count in every risk set up to their censoring time, then drop out. (The C-index in section 7 also looks at orderings, but it is an evaluation metric that counts correctly ranked pairs; it is not what the Cox model maximizes.)

This means **every customer contributes information**, even those who never churned during the study.

---

## 4. The target variable: what are we predicting?

### The (duration, event) pair

Unlike standard ML where `y` is a single column, survival analysis requires two columns:

| Column | Name | Meaning |
|--------|------|---------|
| `duration` | Survival time | Time from a reference point until the event (or until censoring) |
| `event` | Event indicator | 1 = churned (event observed), 0 = censored (still active or data ended) |

### Watch-out: event and censoring times for inactivity-based churn

If the event is defined as **"inactive for more than `W` days"**, the natural intuition ("duration = last_purchase − first_purchase") is **wrong** on both sides:

| Customer type | Wrong definition | Correct definition |
|---|---|---|
| Churner | `duration = last_purchase − first_purchase` | `duration = last_purchase + W − first_purchase` (event is declared when inactivity *crosses* W) |
| Censored (still active at end) | `duration = last_purchase − first_purchase` | `duration = study_end − first_purchase` (censored at the last time we could have observed the event) |

The wrong version under-credits both groups: churners "survived" until the window was crossed, and active customers "survived" to the study end, beyond their most recent basket. Everything downstream (Kaplan-Meier, Cox, AFT) is shifted by up to `W` days.

One consequence for one-time buyers: their last purchase is their first, so under the correct definition every churned one-time buyer gets the same duration, exactly `W`. Section 8 explains why that pile-up is a reason to model them separately.

See [the survival field guide, §2](survival_field_guide.md#2-event-time-and-censoring-the-most-common-conceptual-error) for a deeper discussion.

### Landmark design: clean features, clean time axis

Rather than measuring duration from each customer's own first purchase, many pipelines pick a **fixed calendar landmark `t0`** in the past (for example DAY 500 of the 711-day Dunnhumby panel in case study 3, or `2011-06-01` for Online Retail II in the companion project) and:

- Keep only customers **alive at `t0`**: their last purchase on or before `t0` falls in `[t0 − W, t0]`. The lower bound is included (`>=`), because a customer silent for exactly `W` days has not yet passed the window.
- Build features from data **on or before `t0`**, so nothing from the prediction window can leak in.
- Measure event time **from `t0`**: the churn event for a customer with last basket `L` is declared at `L + W`, giving `event_time = L + W − t0`; for censored customers it is `study_end − t0`.

A benefit of this formulation: the survival-function outputs `S(Δ)` are automatically **conditional on "alive at `t0`"**, which is what a scorecard needs ("given this customer is still active today, what's the probability they're still active in 30 days?").

**Illustrative households in the case study 3 setup (landmark `t0` = DAY 500, `W` = 14 days):**

| Household | `last_overall` | Event | `event_time` (days from t0) | Interpretation |
|---|---|---|---|---|
| H-0001 | DAY 600 | 1 | `600 + 14 − 500 = 114` | Churned mid-way through follow-up |
| H-0002 | DAY 705 | 0 | `711 − 500 = 211` | Still active at study end (censored) |
| H-0003 | DAY 495 | 1 | `495 + 14 − 500 = 9` | Churned almost immediately after `t0` |

### Age-conditioned scoring: when your model clock starts at signup

Sometimes the model's time origin is still **signup** or **first purchase**,
but the scorecard is for customers who are already alive today. In that case,
reading `S(30)` from the curve does **not** mean "probability active 30 days
from today." It means "probability active 30 days after signup."

For a customer who is `a` days old today, the forward survival probability for
the next `Δ` days is:

```
S_from_today(Δ | age=a, x) = S(a + Δ | x) / S(a | x)
```

In plain words: of the customers like this one who reach age `a`, the share who also reach age `a + Δ`.

And the forward churn risk is:

```
Risk_from_today(Δ | age=a, x) = 1 - S(a + Δ | x) / S(a | x)
```

The denominator is the important part: it conditions on what you already know,
namely that the customer survived to today's scoring date. In `lifelines`, this
can be implemented directly with `predict_survival_function(...,
conditional_after=[age])`, or manually with the ratio above. Lesson 3.6 works
through it.

A vertical "today" line on a signup-time survival curve is only a visualization.
It becomes a planning probability only after this age-conditioning step.

### What the model outputs

Instead of a single number, survival models output a **survival function S(t)**: a curve that gives the probability of remaining active at any time `t`:

```
Customer C-12345:
  S(30 days)  = 0.92   →  92% chance of being active at day 30
  S(90 days)  = 0.71   →  71% chance of being active at day 90
  S(180 days) = 0.35   →  35% chance of being active at day 180
  S(365 days) = 0.08   →   8% chance of being active at day 365
```

This curve is **personalized**: each customer gets their own survival trajectory based on their features.

---

## 5. Key functions

### Survival function: S(t)

The probability that a customer survives (remains active) beyond time `t`.

- S(0) = 1.0 (everyone starts active)
- S(t) decreases over time (more customers churn)
- S(t) never increases (once churned, you cannot "un-churn" in classical survival analysis)

**Interpretation:** S(90) = 0.65 means "this customer has a 65% probability of still being active at day 90."

### Hazard function: h(t)

The instantaneous risk of the event occurring at time `t`, given survival up to that point. Think of it as the "danger rate" at each moment.

- **High hazard at early times:** Customer is at high risk of churning soon after first purchase
- **High hazard at later times:** Customer is at risk of churning after a long period of activity

The hazard function is the engine behind Cox models: they estimate how features shift a baseline hazard up or down.

### Cumulative hazard function: H(t)

The accumulated risk over time: H(t) = integral of h(t) from 0 to t.

Related to survival by: **S(t) = exp(-H(t))**

In plain words: the more risk has piled up by time `t`, the smaller the chance of still being active.

The companion project uses it to extrapolate median survival times when the observed survival curve does not drop below 0.5 within the data window. Any such extrapolation rests on an assumed shape for the hazard beyond the data and should be labeled as such.

### Kaplan-Meier estimator

A non-parametric method for estimating the survival function from observed data. It makes no assumptions about the shape of S(t): at each observed event time it multiplies the running survival probability by the share of at-risk customers who did not churn at that time.

**Formula (conceptual):** At each time point where a churn occurs, multiply the previous survival probability by (1 - d/n), where d = number of churns and n = number still at risk.

In plain words: survival to today is survival to yesterday times the fraction of people still around yesterday who made it through today.

In the companion project's Online Retail II pipeline, the Kaplan-Meier curve serves two purposes:
1. **Visualization:** Comparing survival across customer segments (Gold vs Silver vs Bronze)
2. **One-time-buyer scoring:** One-time buyers, who are kept out of the Cox model, receive the population-level KM survival estimate

---

## 6. Models used in the case study and the companion project

### Cox proportional hazards (Cox PH)

The most widely used survival model. Assumes each feature multiplies the baseline hazard by a constant factor (the **proportional hazards assumption**).

```
h(t | X) = h₀(t) × exp(β₁X₁ + β₂X₂ + ... + βₚXₚ)
```

In plain words: every customer shares the same basic risk curve over time, and each feature scales that curve up or down by a fixed factor.

- `h₀(t)` = baseline hazard (shared across all customers)
- `exp(βᵢ)` = **hazard ratio**: the factor by which the hazard differs for a one-unit higher Xᵢ, holding the other features fixed
  - Hazard ratio > 1: customers with higher Xᵢ churn faster
  - Hazard ratio < 1: customers with higher Xᵢ churn more slowly
  - Hazard ratio = 1: no association

A hazard ratio describes an **association** in the data, not the effect of changing the feature. A feature can carry a strong hazard ratio because it travels with something else that drives churn. Claims of the form "raising X would cut churn" need an experiment or a causal design.

**Strengths:** Interpretable coefficients, well-understood statistical properties, produces full survival curves.

**Limitation:** Assumes proportional hazards (the effect of each feature is constant over time).

### CoxNet (elastic net Cox)

Cox PH with **regularization**: a penalty that shrinks less important coefficients toward zero. Combines L1 (lasso, feature selection) and L2 (ridge, coefficient shrinkage). Useful when features are correlated or numerous. Penalized fits do not give valid p-values or confidence intervals; use them for prediction.

### Random survival forest (RSF)

The survival analysis equivalent of a random forest. Builds many decision trees, each splitting on the feature and threshold that best separate the survival of the resulting groups. Averages predictions across all trees.

**Strengths:** Captures non-linear relationships and feature interactions without the proportional hazards assumption. Often competitive with the best models on tabular data.

### Gradient boosting survival analysis

Sequentially builds weak survival models (typically small trees), where each new model corrects the errors of the previous ensemble. Similar in spirit to XGBoost but designed for censored outcomes.

### XGBoost accelerated failure time (AFT)

An **accelerated failure time** model: instead of modeling the hazard, it models the log of survival time directly:

```
log(T) = β₀ + β₁X₁ + ... + βₚXₚ + σε
```

In plain words: each feature stretches or shrinks the customer's expected lifetime by a fixed factor, plus random noise.

Features "accelerate" or "decelerate" the time to event. A coefficient > 0 means the feature is associated with longer survival time.

**Difference from Cox:** Cox models the *risk* at each moment; AFT models the *time itself*. They answer the same question from different angles.

---

## 7. Evaluation metrics

Survival models cannot be evaluated with standard classification metrics (accuracy, AUC-ROC) because the target is not a binary label: it is a time-to-event with censoring. Special metrics are required.

### Concordance index (C-index)

**What it measures:** Discrimination: can the model correctly rank customers by their risk?

**How it works:** Take all pairs of customers where we can determine who churned first. For each pair, check if the model assigned higher risk to the customer who actually churned sooner. The C-index is the fraction of pairs the model ranked correctly.

```
C-index = (# concordant pairs) / (# comparable pairs)
```

In plain words: pick two customers where we know who left first; the C-index is how often the model rated that one as riskier.

- **C-index = 1.0:** Perfect ranking: every higher-risk customer churned before every lower-risk customer
- **C-index = 0.5:** Random ranking, no better than flipping a coin
- **C-index < 0.5:** Worse than random (model is inverted)

**Practical interpretation:**
- 0.50–0.60: Poor discrimination
- 0.60–0.70: Moderate
- 0.70–0.80: Good
- 0.80–0.90: Very good
- 0.90+: Excellent

### IPCW C-index (inverse probability of censoring weighted)

**Why plain C-index is not enough:** The standard (Harrell's) C-index only uses pairs where the earlier time is an observed event. When censoring is heavy, or depends on time, the comparable pairs over-represent customers whose outcomes we got to see, and the estimate can be biased.

**What IPCW does:** It weights each comparable pair by the inverse of the probability that the earlier customer was still uncensored (still under observation) at their event time. (Uno's version, the one scikit-survival implements, uses the square of that probability.) The probability is usually estimated with a Kaplan-Meier curve of the *censoring* times. Outcomes that were unlikely to be observed get more weight, because each one stands in for similar customers whose outcomes were cut off by censoring.

**Practical difference:** The IPCW C-index is less biased when censoring is heavy. Case study 3 and the companion project both use it as the primary ranking metric.

### Time-dependent AUC (TD-AUC)

**What it measures:** How well the model discriminates *at a specific time point*.

The standard C-index gives one number for all time. But a model might be excellent at predicting 30-day churn and poor at predicting 1-year churn (or the reverse). TD-AUC evaluates performance at each time horizon separately.

**How it works:** At each time point `t`, classify customers as:
- **Cases:** Customers who experienced the event by time `t`
- **Controls:** Customers who survived past time `t`

Then compute an AUC (area under the ROC curve) using the model's risk score at that time point.

**Mean TD-AUC** averages across multiple time points (for example 30, 60, 90, ..., 360 days) to give a single summary of time-varying discrimination.

**Interpretation:** Same as standard AUC:
- 1.0 = perfect separation at every time point
- 0.5 = no discrimination at any time point

### Brier score (time-dependent)

**What it measures:** Overall accuracy of the predicted probabilities at a time `t`. It rewards both **calibration** (when the model says 70% survival, about 70% of such customers survive) and **discrimination** (the predictions sit near 1 for customers who survive and near 0 for those who do not). A model can score badly on either count.

**Formula (conceptual):**

```
BS(t) = average of (S(t|Xᵢ) - Iᵢ(t))²
```

Where `S(t|Xᵢ)` is the predicted survival probability and `Iᵢ(t)` is the actual outcome (1 if alive at `t`, 0 if not). Censored observations are handled with IPCW weights.

In plain words: for each customer, square the gap between the predicted chance of being alive at `t` and what happened (1 or 0), then average.

- **BS = 0:** Perfect: every prediction is 1 for survivors and 0 for churners
- **BS = 0.25:** The score of predicting 0.5 for everyone, an uninformative forecast. It is not the worst case
- **BS = 1:** The worst possible: fully confident and wrong for every customer
- **Lower is better.** A useful yardstick is the Brier score of the Kaplan-Meier curve with no features on the same data: a model should beat it

### Integrated Brier score (IBS)

**What it measures:** Overall accuracy of the predicted probabilities across the whole follow-up period, combining calibration and discrimination as the Brier score does.

The Brier score is time-specific (one value per time point). The IBS integrates (averages) the Brier score over the follow-up period to give a single summary number.

```
IBS = (1 / T_max) × ∫ BS(t) dt
```

In plain words: the average Brier score over the time range you care about.

**Interpretation:** The IBS depends on how common the event is and how long the follow-up runs, so there is no universal good or bad value. A rare event gives a low IBS even for a weak model. Compare the IBS with the IBS of a no-feature Kaplan-Meier curve on the same data and time range, and compare models with each other on the same data.

**Why it matters:** A model can rank well (high C-index) and still give probabilities that are off. You want both: correct ranking AND accurate probabilities. To check calibration itself, use a calibration table or plot at the horizons you will act on (predicted risk against a censoring-aware observed rate, such as Kaplan-Meier by risk group).

**Results: Online Retail II from the companion project, landmark design (after fixing the event-time misalignment and retrospective features described in section 8):**

| Model | C-index (IPCW) | Mean TD-AUC | IBS |
|-------|----------------|-------------|-----|
| RSF | 0.758 | 0.822 | 0.132 |
| CoxPH | 0.750 | 0.814 | 0.137 |
| GBSA | 0.747 | 0.808 | 0.137 |
| CoxNet | 0.746 | 0.811 | 0.139 |

**Dunnhumby grocery panel (case study 3): landmark design, 14-day churn window:**

| Model | C-index (IPCW) | Mean TD-AUC | IBS |
|-------|----------------|-------------|-----|
| CoxPH (val-selected winner) | 0.737 | 0.766 | 0.040 |
| CoxNet | 0.743 | 0.777 | 0.040 |
| XGBoost AFT | 0.735 | 0.771 | 0.046 |
| RSF | 0.723 | 0.756 | 0.040 |
| GBSA | 0.714 | 0.736 | 0.041 |
| Kaplan-Meier, no features (reference) | | | 0.043 |

(The winner is chosen on the **validation** fold (CoxPH, validation C-index 0.695 against 0.693 for CoxNet)
and reported at its test numbers. Picking CoxNet because it edges CoxPH on test would be exactly the
post-hoc selection the protocol forbids. The models are within a few hundredths of each other, and every
one beats the no-feature curve's IBS only modestly.)

The two IBS columns cannot be compared with each other: the datasets differ in event rate and in the length of follow-up.

Both datasets converge on C-indices in the **0.71–0.76** range for leakage-free landmark evaluations. Earlier reports of 0.89–0.99 on these datasets reflected either retrospective features (Online Retail II) or direct target leakage (Dunnhumby's `recency_ratio = duration / T_days`). The lower numbers are the right numbers.

---

## 8. How to judge if a model is trustworthy

A trustworthy survival model should satisfy multiple criteria. No single metric tells the whole story.

### Checklist for model trust

| Criterion | What to check | Where it is done (case study 3 = Dunnhumby; companion = Online Retail II) |
|-----------|---------------|--------------|
| **Discrimination** | C-index (IPCW) > 0.70 | Case study 3, CoxPH (val-selected): 0.737; companion, RSF (landmark): 0.758 |
| **Time-varying discrimination** | Mean TD-AUC > 0.75 | 0.77 to 0.82 across both |
| **Probability accuracy** | IBS below that of a no-feature Kaplan-Meier curve on the same data, plus a calibration table at the horizons you use | Case study 3: IBS 0.04; companion: 0.13 (not comparable across datasets) |
| **No feature leakage** | Every numeric feature has `\|corr\|` < 0.7 with the event and event-time targets | Case study 3: assertion in `case_studies/dunnhumby/tests/test_leakage_and_smoke.py` |
| **Landmark design** | Features built strictly pre-`t0`, event time measured from `t0` forward | Both |
| **Proper event time** | `event_time = last + W − first` or `(last + W) − t0`; censoring at study end | Both; asserted in the case study 3 smoke tests |
| **Pairwise-disjoint splits** | train ∩ val = val ∩ test = train ∩ test = ∅ | Case study 3: asserted in the smoke tests |
| **No test peek** | Early stopping, hyper-tuning, Youden thresholds, and model selection all use validation, not test | Case study 3: stages 06 and 07 choose on the validation fold; companion: its stage-1 conversion model does too |
| **Censoring handled** | Censored observations used, not dropped or mislabeled | IPCW-weighted metrics in both |
| **Predictions monotone** | `S(t)` non-increasing per customer | Case study 3: asserted |
| **Scorecard coverage** | Every scored customer has an S(Δ) with explicit provenance, or an explicit NaN where no estimate is defensible | Companion: `s_source` column (`cox_landmark` / `km_baseline` / `none_churned`) |

### Red flags to watch for

1. **C-index > 0.9 on customer churn data**: Suspiciously high. In case study 3, 0.993 was the result of a single feature (`recency_ratio = duration / T_days`) that embedded the survival target in the numerator. Audit every feature's correlation with the label before celebrating.

2. **Features anchored to the study end**: `spend_last_90d`, `freq_trend`, `days_since_last_at_end_of_data` and similar features all implicitly encode whether the customer stopped shopping. Anchor them to a **landmark** instead.

3. **Event time = `last_purchase − first_purchase`**: If the event is "inactive > W days", the event time for churners should be `last_purchase + W − first_purchase`, not `last_purchase − first_purchase`. For censored customers it should be `study_end − first_purchase`. See section 4.

4. **High C-index but high IBS**: The model ranks well but its probabilities are off. Check a calibration table before using the probabilities for decisions.

5. **Large gap between train and test performance**: Overfitting. The model memorized training patterns that do not generalize.

6. **BTYD scores (`p_alive`, `clv_6m`) computed with data after the feature cutoff**: P(alive) and expected purchases are legitimate features when the BTYD model is fit only on purchases up to the landmark (and only on training customers), as lesson [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) does. They leak when the BTYD fit or its recency and frequency inputs include purchases after the landmark: the score then already knows whether the customer came back. Even when built correctly, they are functions of recency, frequency and age, so they add little when those are already features.

7. **One-time buyers mixed with repeat customers**: Under the correct `last + W − first` convention, every churned one-time buyer has duration exactly `W` (under the wrong `last − first` convention, 0). Either way they form an artificial spike at a single time that distorts the baseline hazard. Model them separately (for example with a conversion classifier, as the companion project does) or restrict the survival model to repeat customers.

8. **Test set used for early stopping**: `xgb.fit(..., eval_set=[(X_test, y_test)], early_stopping_rounds=30)` selects `num_rounds` based on test performance. Carve a validation slice from train instead.

9. **Unconditional `S(Δ)` presented as forward risk**: `S(30)` from a model where time origin is "first purchase" is the probability of surviving the first 30 days of a customer's lifetime, not the probability of surviving the next 30 days from today. Use either a landmark model so `S(Δ)` is automatically conditional on "alive at landmark", or age-condition a signup-time model with `S(age + Δ) / S(age)`.

10. **Scorecard columns with unexplained `NaN`**: If your contract says every customer gets an `S_30d`, then every customer needs an `S_30d` or a documented reason why not. Use a population KM baseline to fill in out-of-cohort customers, and track provenance.

### What "good" looks like

For customer churn survival analysis with real-world data:

- **C-index 0.70–0.80:** Solid model. Customer ranking is meaningful. The landmark designs in case study 3 and the companion project land here (0.71–0.76).
- **C-index 0.80–0.90:** Strong ranking. Plausible on contractual or subscription data where the signal is cleaner.
- **C-index 0.90+:** On inactivity-based retail churn data, treat as a red flag until you have audited every feature. Case study 3 initially saw 0.99 and it was feature leakage.

A high churn-risk score says who is likely to leave, not who would stay if you intervened. Those are different questions: some high-risk customers leave whatever you do, and some low-risk ones respond well to an offer. Targeting a retention campaign needs an estimate of the treatment effect (uplift), usually from an experiment.

For probabilities, no IBS threshold on its own tells you that predictions can be taken at face value. Compare the IBS with a no-feature Kaplan-Meier baseline, and check a calibration table at each horizon you will act on. When calibration is poor, use the risk ranking and treat raw probability values with caution.

### A minimal workflow

1. Start with **Kaplan-Meier** to understand the raw time pattern and censoring.
2. Report a **median survival time** only if the curve actually crosses 50%.
3. Use a **log-rank test** to compare raw segment curves, and report an effect size as well.
4. Fit **Cox PH** when you want interpretable feature associations and survival curves.
5. Check the **proportional-hazards assumption** before quoting hazard ratios as stable.
6. Evaluate ranking with the **C-index**, then probability quality with a calibration table and the Brier score.
7. Hunt for **leakage** whenever metrics jump too high or features reference the study end.
8. Convert predictions into a **tier table** only after thresholds are chosen without touching test data.

---

## 9. Glossary: quick reference

| Term | Simple definition |
|------|-----------|
| **AFT (accelerated failure time)** | A survival model that directly models log(survival time) as a linear function of features. Features "speed up" or "slow down" the time to event. |
| **Age-conditioned survival scoring** | Scoring future survival for a customer who is already alive today. If the model clock starts at signup and the customer is age `a`, use `S(a + Δ) / S(a)`, not `S(Δ)`. |
| **Activation median** | In an activation analysis, the time by which 50% of users have activated. Same idea as median survival time, but the event is activation instead of churn. |
| **Baseline hazard h₀(t)** | The hazard function when all feature values are zero. In Cox models, individual hazards are this baseline multiplied by exp(βX). |
| **BG/NBD model** | Beta-geometric/negative binomial distribution: a probabilistic model for predicting customer purchase frequency and the probability that a customer is still "alive". |
| **Brier score** | The average squared difference between predicted survival probabilities and actual outcomes at a specific time. It measures overall accuracy (calibration and discrimination together). 0 is perfect, 0.25 is a flat 50% forecast, 1 is the worst. Lower is better. |
| **BTYD (Buy Till You Die)** | A family of probabilistic models (BG/NBD, Pareto/NBD) for non-contractual customer behavior. Models when customers are "alive" vs "dead." |
| **Calibration table** | A table comparing predicted risk with observed risk at a fixed horizon. In survival analysis, observed risk should handle censoring, often with Kaplan-Meier. |
| **C-index (concordance index)** | The proportion of comparable customer pairs where the model correctly identifies who churns first. Measures ranking accuracy. Range: 0.5 (random) to 1.0 (perfect). |
| **Censoring** | When the true survival time is unknown because the study ended or the customer was lost to follow-up. The customer was observed to survive *at least* this long. |
| **Churn window** | The number of inactive days after which a customer is declared churned (churn means more than this many days). 14 days in case study 3; 45 days in the companion project's Online Retail II pipeline. |
| **CLV (customer lifetime value)** | The total expected margin (revenue minus the cost of goods and of serving the customer), usually discounted to today, that a customer will generate over their relationship with the business. Using revenue instead overstates value. |
| **Conditional survival** | The probability of surviving an additional period given survival up to a previous time. Formula: `P(T > s + t \| T > s) = S(s + t) / S(s)`. |
| **Cox PH (Cox proportional hazards)** | A semi-parametric survival model that assumes features multiply the baseline hazard by constant factors (hazard ratios). |
| **CoxNet** | Cox PH with elastic net regularization (L1 + L2 penalty) to handle correlated features and perform feature selection. |
| **Duration** | Synonym for survival time: the time from entry (first purchase, or a landmark) to event (churn) or censoring. |
| **Event indicator** | Binary variable: 1 if the event (churn) was observed, 0 if censored. |
| **Feature leakage** | When a model input uses information that would not be available at prediction time, or encodes the target, inflating apparent performance. Example: computing `p_alive` from a BG/NBD fit that saw purchases after the cutoff, then using it to predict churn after the cutoff. Computed only from data up to the cutoff, `p_alive` is a legitimate feature (lesson 5.1). |
| **Gamma-Gamma model** | A probabilistic model for predicting the monetary value of future transactions, conditional on the customer being alive. |
| **Gradient boosting survival** | An ensemble method that sequentially builds weak models to correct previous errors, adapted for censored survival outcomes. |
| **Hazard function h(t)** | The instantaneous rate of the event occurring at time t, conditional on surviving to time t. Higher hazard = higher immediate risk. |
| **Hazard ratio (HR)** | exp(β) from a Cox model: how many times higher the hazard is for a one-unit higher feature, other features held fixed. HR > 1 means higher values go with faster churn; HR < 1 with slower churn. It is an association, not the effect of changing the feature. |
| **IBS (integrated Brier score)** | The Brier score averaged over a time range. A single number for overall probability accuracy. Lower is better; judge it against a no-feature Kaplan-Meier baseline on the same data. |
| **IPCW (inverse probability of censoring weighting)** | A correction that weights each observed outcome by one over the probability of still being uncensored at that time, so outcomes that were unlikely to be observed count for more. It reduces the bias censoring causes in evaluation metrics. |
| **Kaplan-Meier (KM) estimator** | A non-parametric estimator of the survival function. Makes no distributional assumptions. Plotted as a step function. |
| **KM shortcut example** | A teaching comparison showing why naive shortcuts, such as dropping censored rows, give biased answers compared with Kaplan-Meier. |
| **Log-rank test** | A test for whether two or more survival curves differ. It compares observed vs expected events over time. It is evidence of a difference, not a business effect size or causal proof. |
| **Median survival time** | The time at which S(t) = 0.5: the point where half the population has experienced the event. |
| **One-time buyer** | A customer with exactly one purchase who never returns. The companion project models them with a separate conversion classifier; case study 3 has only 3 of 2,500, so it models early dropout instead. |
| **Partial likelihood** | The quantity a Cox model maximizes. At each event time it takes the probability that the customer who churned is the one who churned, out of everyone still at risk, given the model's risk scores, and multiplies these probabilities over all event times. It uses only the order of event times, and censored customers count in the risk sets until they are censored. |
| **PCA (principal component analysis)** | A technique that compresses many correlated features into a few combined directions. In case study 3 it is used only to draw the k-means household segments in two dimensions; the clustering itself runs on the scaled features. |
| **PH test** | A proportional-hazards diagnostic. It checks whether a Cox feature's hazard ratio appears to change over time. A small p-value means inspect the feature. |
| **p-value** | A measure of how surprising the data would be if the null hypothesis were true. It is not the probability that the model or hypothesis is true. |
| **Proportional hazards assumption** | The assumption that hazard ratios are constant over time. If violated, time-varying coefficients or stratification may be needed. |
| **Random survival forest (RSF)** | An ensemble of survival trees. Each tree splits data to separate the survival of the resulting groups. No proportional hazards assumption required. |
| **RFM (recency, frequency, monetary)** | A customer segmentation framework based on how recently, how often, and how much a customer has purchased. |
| **Right censoring** | The most common type of censoring: the event has not yet occurred by the end of the study. The true survival time is somewhere beyond the observed time. |
| **Risk score** | A model's predicted relative risk for a customer. Higher scores indicate higher churn risk. Used for ranking, not as a probability, and not as a measure of who would respond to an intervention. |
| **Risk set** | At any time t, the set of all customers who have not yet experienced the event or been censored. This is the denominator in survival calculations. |
| **Risk tier / tier table** | An operational grouping of scored customers, such as Monitor or Immediate Intervention. Cutoffs should be chosen on train/validation data and then frozen for test or production scoring. |
| **S(t): survival function** | P(T > t): the probability of surviving beyond time t. Starts at 1.0 and decreases over time. |
| **Survival curve** | A plot of S(t) over time. A steep initial drop indicates high early churn; a long flat tail indicates a loyal subgroup. |
| **TD-AUC (time-dependent AUC)** | AUC computed at a specific time point, measuring how well the model separates those who experienced the event by that time from those who did not. |
| **Temporal split** | A train/test split based on time (train on earlier data, test on later data) rather than random splitting. Prevents temporal leakage. |
| **Two-part survival design (one-time-buyer classifier plus survival model)** | The companion project's design: part 1 classifies one-time buyers vs repeaters; part 2 applies survival analysis only to repeat customers. Not the same as the course's two-stage (hurdle) spend model in lesson 5.1. |

---

*This guide was first written for the companion [survival-analysis project](https://github.com/josephazar/Survival_Analysis_Demo). In this course it supports Part 3 and the Dunnhumby case study.*
