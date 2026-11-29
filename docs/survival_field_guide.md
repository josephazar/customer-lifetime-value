# Field guide: the traps in customer survival analysis

> Companion volume: the [BTYD field guide](btyd_field_guide.md)
> covers the probabilistic-CLV side: BG/NBD + Gamma-Gamma degenerate
> regimes, Bayesian workflow discipline, and Markov-chain LTV traps.
>
> Where this guide comes from: it was written while building two survival
> pipelines. The Dunnhumby pipeline is [case study 3](../case_studies/dunnhumby/README.md)
> of this course; the Online Retail II survival pipeline it also refers to
> lives in the companion [survival-analysis project](https://github.com/josephazar/Survival_Analysis_Demo).

The methodology traps that come with survival modeling on transactional
data, and how those pipelines defend against each. Every item came up while
building the Online Retail II and Dunnhumby pipelines; where a defense is
enforced in code or tests, the section says where. Read this before writing
your first survival feature, and come back before you report results.

---

## 1. Feature leakage: the subtle form is the dangerous one

The textbook kind of leakage ("I accidentally used the label as a feature")
is rare. The kind that produces a too-good-to-be-true 0.99 C-index is
subtler: **features that share their denominator with the survival target**.

### Specific traps

- `recency_ratio = duration / T_days` → `duration` **is** the survival
  target. You are regressing `y` on `y / constant`. C-index: 0.99.
- `spend_last_90d` when the 90-day window ends at the study end → a
  household with `spend_last_90d == 0` has by definition been inactive
  for the last 90 days, which (with a 14-day churn window) is certain
  churn.
- `spend_trend = recent_avg / older_avg` when both windows end at the
  study end → same problem, dressed up.

### Mitigation

Audit rule: **for every feature, ask "would I have known this value at
the prediction time?"**. If the feature references the study end, the
answer is no. Use a **landmark** (a fixed time `t0` in the past) and
build features strictly from data on or before `t0`.

### Automated check

Compute `|corr(feature, event_observed)|` and `|corr(feature, event_time)|`
for every numeric feature. If anything tops 0.7 on an inactivity-based
churn target, you have a leak. See
[`case_studies/dunnhumby/tests/test_leakage_and_smoke.py`](../case_studies/dunnhumby/tests/test_leakage_and_smoke.py)
for the assertion.

---

## 2. Event time and censoring: the most common conceptual error

For **inactivity-based** churn (the most common kind), a household is
declared churned when they have been silent for longer than the window.
That subtlety has two consequences most implementations miss.

| Observation | Wrong | Right |
|---|---|---|
| Churner event time | `last_purchase − first_purchase` | `last_purchase + window − first_purchase` |
| Censored (still active) time | `last_purchase − first_purchase` | `study_end − first_purchase` |

The wrong version under-credits both groups: churners "survived" longer
than you are giving them credit for (until the window was crossed), and
active customers "survived" to the study end, beyond their most recent
basket.

**What this breaks:** the time axis of every Kaplan-Meier curve, the
proportional-hazards denominator in Cox, the AFT target in XGBoost.
Everything downstream is wrong by up to `window` days.

### Even better: the landmark formulation

If you pick a landmark `t0` and measure event time from `t0` forward, the
formulas become:

- Churner: `event_time = last_purchase + window − t0`
- Censored: `event_time = study_end − t0`

Survival-function outputs `S(Δ)` are then automatically conditional on
"alive at `t0`", which is exactly what you want for a scorecard ("given
this household was active on DAY 500, what's the probability they're
still active on DAY 530?").

---

## 3. The off-by-one on "alive at the landmark"

Given churn is **strictly greater than** `window` days of inactivity, a
household whose last pre-landmark basket is exactly at `t0 − window` is
**still alive**. Their inactivity at `t0` is `window`, which is not
strictly greater than `window`.

So the alive filter is `last_pre_t0 >= t0 - window`, **not** `>`. On the
Dunnhumby data this flipped 27 of 1,794 households in and out of cohort,
a real effect, a real bug.

```python
# Wrong
alive = last_pre[last_pre > t0 - window].index

# Right
alive = last_pre[last_pre >= t0 - window].index
```

---

## 4. Data discipline: split first, fit later, touch test once

Five distinct mistakes all share the same root cause: **information bleeds
from test into anything that gets chosen or fitted**.

| Mistake | How it sneaks in | Symptom |
|---|---|---|
| Fit BTYD (BG/NBD + Gamma-Gamma) on all customers before the train/test split | "the model is population-level anyway" | Population parameters `(r, α, a, b)` tuned on test-set RFM too |
| XGBoost `eval_set=[(X_test, y_test)]` with `early_stopping_rounds` | copy-pasted example code | Number of rounds implicitly chosen on test, worth 0.01–0.02 AUC |
| Test-set used for best-alpha / best-n_estimators selection | "it's just one hyperparameter" | Same as above |
| Youden classification threshold computed from the **test** ROC curve | `roc_curve(y_test, p)` reads naturally | Reported F1 is tuned on the fold it is reported on |
| Winner-among-models picked by test metric | "the table is right there" | Small but systematic optimism; also contradicts any "test touched once" claim |

### Rule of thumb

```
split first    → train / val / test
fit always on  → train (for final models: train ∪ val)
choose on      → val   (hyperparameters, early stopping, thresholds, AND the winning model)
report once on → test
```

For BTYD specifically, that means `lifetimes.BetaGeoFitter.fit()` sees
only the training households' calibration RFM. Scoring is applied to
test households' own calibration RFM with the train-fit parameters.

### Smoke test

Don't trust a test name. Write an assertion that actually checks the
invariant you care about:

```python
train_hh = set(assignment.loc[assignment["split"] == "train", "household_key"])
val_hh   = set(assignment.loc[assignment["split"] == "val",   "household_key"])
test_hh  = set(assignment.loc[assignment["split"] == "test",  "household_key"])

assert len(train_hh & val_hh)  == 0
assert len(train_hh & test_hh) == 0
assert len(val_hh   & test_hh) == 0
```

A test named `test_clv_split_disjoint` that only asserts "test set size
is ~25%" would pass even if train and test fully overlapped: the name
promises an invariant the body doesn't check.

---

## 5. Scorecards: conditional vs unconditional survival

`S(30d)` means different things depending on anchor:

- **Unconditional from first purchase:** `P(still active 30 days after they
  joined)`. The wrong number for a live scorecard, because most customers
  are already far past day 30. (For a signup-clock model, the forward
  version is `S(age + Δ) / S(age)`; lesson 3.6 works through it.)
- **Conditional from today (= landmark):** `P(still active 30 days from
  today | alive today)`. This is the number an ops team cares about.

For a landmark model where `event_time` is measured from `t0`, the
conditional probability is just `S(Δ)` read off the model's survival
function at `t = Δ`. **Do not compute** `S(current_duration + Δ)` and
interpolate: that extrapolates past the modeled time range without any
warning. One of the pipelines behind this guide hit this: 57% of
households had identical `S(90d)` and `S(180d)` values because `np.interp`
was clamping both to the last training time point.

### Cap `Δ` at the maximum modeled time

```python
eval_times = np.linspace(1, max_train_event_time, 50)
capped_deltas = [min(delta, eval_times.max()) for delta in (30, 60, 90)]
```

If you have to extrapolate, at least label the column so nobody ships a
slide deck with it.

---

## 6. Fill gaps explicitly

If your scorecard contract says "every customer gets an `S_30d` value",
then every customer needs a value, including those outside the landmark cohort.

The right fallback hierarchy for customers outside the landmark cohort
(long-inactive, or joined too recently):

1. **Kaplan-Meier baseline** on the training cohort: a single
   population-average curve. Cheap, transparent, monotone. If the
   customer is already `a` days into their own clock, condition it the
   same way: `S_KM(a + Δ) / S_KM(a)`.
2. **BTYD `p_alive`**: useful as an independent cross-check, but not
   directly comparable to a Cox S(t) because the time axes differ.
3. **NaN**: only if you genuinely don't know.

Whatever you pick, **track provenance** in a column so consumers can
filter. The companion project's Online Retail II scorecard does it like
this:

```python
scorecard["s_source"] = np.where(in_cohort, "cox_landmark", "km_baseline")
```

---

## 7. Refit the chosen model on all training data before deploying

It is standard to use a train/val split for hyperparameter selection and
early stopping. But the model you then export (the one that scores
everyone for the scorecard) should be refit on `train ∪ val` using the
validated hyperparameters. Skipping this wastes 15–25% of training data.

**Watch the latent-path version of this bug.** In the companion project,
the refit was in place for CoxPH, CoxNet, RSF and GBSA but missing for
XGBoost AFT: had XGBoost won, the train-only model `bst` would have been
exported. It never won, so the bug never fired. But *"this doesn't matter
today"* is different from *"this is correct"*.

---

## 8. Apples-to-apples before/after comparisons

If you are reporting "the fix improved AUC from 0.620 to 0.628", change
**exactly one thing**. Otherwise the delta is unattributable.

It is very easy for a "fixed" script to also change the feature set, the
split, or the preprocessing, and then the reported delta mixes the
methodology fix with everything else. When we isolated a single
early-stopping fix on an identical feature set and split, the isolated
delta turned out to be small and *negative* (0.6204 → 0.6162): removing a
test peek usually costs you the points the peek was worth.

When you publish a before/after:

1. Keep the feature set and split identical to the original.
2. Change the single methodology choice you are isolating.
3. If you also want to show feature-set improvements, show them as a
   *separate* comparison.

---

## 9. Choose the churn window empirically, not by convention

Online retail practice uses 30 / 45 / 60-day windows. That can be fine
when customers return every few weeks: in the Online Retail II data
(companion project) the median gap between purchases is **24 days**, and
the gap CDF bends at 43 days, by which point 66% of returns have
happened. For a grocery panel where the median gap is **2 days** and the
95th percentile is **20 days** (Dunnhumby, case study 3), a 45-day window
is several weeks of silence that grocery shoppers almost never show
while still active: churn gets declared weeks late, and short lapses
that are real churn by grocery standards are missed.

Calibrate from the data:

1. Compute the CDF of observed inter-purchase gaps.
2. Apply Kneedle elbow detection + max-curvature as a sanity check.
3. Validate label stability across a grid of candidate windows (≥95%
   agreement between adjacent choices is a good sign).

Dunnhumby: Kneedle → 16 days → chose **14**. Online Retail II: Kneedle →
43 days → chose **45**. Both are defensible; both are data-driven; both
had to be derived, not assumed.

---

## 10. One-timers don't belong in survival models

A household with a single purchase has its last purchase on its first
day. Under the correct convention of §2, every churned one-timer gets
the same duration, `last + window − first = window` (under the wrong
`last − first` convention, 0). Either way, one-timers stack up as a mass
point at a single time, which a smooth hazard model cannot fit and which
distorts the baseline hazard for everyone else. Standard practice:

- **Exclude them from the survival model.** Model them separately as a
  binary conversion classifier (or an early-dropout classifier if your
  data is mostly repeaters, as with Dunnhumby where only 3 of 2,500
  households are one-timers: essentially no positive class for
  classical "will they come back?" framing).
- **Handle them in the scorecard via a population KM curve** or a
  "one-timer" tier, not the fitted Cox model.

The companion project's Online Retail II pipeline makes this split
explicit, with a separate conversion model for one-timers ahead of the
survival model; the same design applies to any dataset with many
one-time buyers.

---

## 11. BTYD outputs as features: only from data before the cutoff

`p_alive`, `expected_txns_6m`, and `clv_6m` from the BG/NBD + Gamma-Gamma
models summarize a customer's recency and frequency through a model of
buying and dropping out. Used as features in a churn or spend model they
are legitimate, on one condition: the BTYD model must be fit, and its
recency and frequency inputs computed, **only from purchases on or before
the feature cutoff** (the landmark), and only on training customers.
Lesson [5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) does
exactly this and measures what they add.

They leak when the BTYD fit or its inputs reach past the cutoff. A
`p_alive` computed from the full history already knows whether the
customer bought again in the target window, so a model that uses it to
predict churn in that window looks far better than it is.

Two further cautions, even when they are built correctly:

- They are deterministic functions of recency, frequency and customer
  age, so they add little when those columns are already features
  (lesson 5.1 finds a small lift for boosted trees with rich data).
- On dense panels `p_alive` can be close to 1 for everyone (§17), which
  makes it useless as a signal. Check before using it.

They are also useful:

- As **benchmarks** for CLV prediction.
- As **fallback scores** for out-of-cohort customers in the scorecard.
- For **exploratory segmentation**.

If you use them as features, compute them in the same pipeline as the
other landmark features, from the same pre-landmark data.

---

## 12. Documentation drift hides bugs

Docs that describe the *intended* behavior rather than the *actual*
behavior are worse than no docs: they make reviewers stop looking.
The classic failure modes:

- A docstring promises a fallback path ("KM baseline fills the rest")
  that the implementation skips, leaving NaNs.
- A docstring promises "refit on train+val" and four of five model
  branches comply: the fifth reuses the train-only model, and nobody
  notices because that branch never wins.
- A README's headline table is written once and never regenerated, so it
  drifts away from the artifacts the pipeline actually produces.

The prophylaxis: write docstrings **after** the code stabilizes; treat
every number in a README as a claim that must match a generated artifact;
and re-read the docs whenever the code changes ("if you catch yourself
writing 'refactored to use X' in a commit message, grep the code to make
sure X is actually used").

---

## 13. Test-suite discipline

Anti-patterns to watch for:

- **Size checks masquerading as disjointness checks.** `len(test_df) ≈
  25% of total` passes even when `train_hh == test_hh`.
- **Tests that don't regression-protect the main claim.** If the README
  says "we prevent CLV benchmark leakage", the test should assert
  disjointness, not file size.
- **Tests that skip without saying so.** If your fixture file doesn't
  exist, fail loudly instead of skipping.

One more subtle one: a runner whose `assert_true` helper only *prints*
PASS/FAIL. Run it under pytest and every test is green regardless of
failures. Either raise, or expose a single pytest entry point that
asserts the aggregate.

### Minimum test set for a survival pipeline

1. No feature has `|corr|` > 0.7 against the event or event time.
2. Key features **recomputed from raw pre-landmark data** match the stored
   matrix exactly (catches windowing bugs a correlation check can't).
3. `S(t)` is non-increasing per customer (monotonicity).
4. Event/censoring time formulas are self-consistent.
5. Splits are **pairwise disjoint**, checked directly rather than by size.
6. Scorecard has the promised coverage.

See [`case_studies/dunnhumby/tests/test_leakage_and_smoke.py`](../case_studies/dunnhumby/tests/test_leakage_and_smoke.py),
which covers these checks and exposes them as a single pytest test. Run it
locally after the pipeline stages, from `case_studies/dunnhumby/`. The
course's CI does not run it, because it needs the downloaded Dunnhumby
data and the pipeline outputs.

---

## 14. Read the data before you read the tutorials

Grocery and e-commerce differ in every variable that matters for
survival: inter-purchase cadence (a median gap of 2 days for Dunnhumby vs
24 for Online Retail II), basket size, household
vs individual identity, seasonality, one-timer rate, promo response.
A textbook 45-day churn window transplanted from online retail to
grocery is not a defensible starting point: it's a bug.

Dataset-specific priors to check before you start:

- Distribution of inter-purchase gaps (pick the churn window).
- Distribution of first-basket dates (decide eligibility for
  temporal splits).
- Ratio of one-timers (decide if a conversion model makes sense).
- Demographic coverage (decide on `Unknown` imputation vs sub-model).
- Seasonality (decide if the panel needs time-weighted fits).

---

## 15. Never "validate" a churn window with a classifier

If the label is `churn_w = (recency > w)`, then any recency-derived
feature predicts it **by definition**. Train a model on such features and
you get AUC = 1.0000 across every candidate window: a number that looks
like validation and means nothing. Window selection must rest on the gap
CDF (elbow detection), label stability across neighboring windows, and
business considerations. If a classifier metric enters the argument at
all, recency and its derivatives must be excluded from the features: at
which point the exercise usually stops being informative anyway.

---

## 16. Penalized Cox fits don't give valid p-values

Ridge/elastic-net penalties bias the coefficients and invalidate the
naive standard errors, so exporting `exp(coef)` with 95% CIs and p-values
from a `CoxPHFitter(penalizer=0.1)` on a 50-feature matrix (with nested
windows and near-duplicates) produces numbers that look like inference
but are not. If you want hazard ratios someone can quote:

1. Fit a **separate, unpenalized** Cox model on a small curated subset of
   low-collinearity features (standardized, so HRs read "per +1 SD").
2. **Check the proportional-hazards assumption** (Schoenfeld residuals,
   which measure at each event time how far the churner's feature value
   is from the risk-weighted average of those at risk, and should show no
   trend over time; lifelines' `proportional_hazard_test`) on that model,
   and say so. Hazard ratios from it are still associations, not the
   effect of changing a feature.
3. Keep the big penalized model for **prediction only**: risk scores and
   survival curves, no per-feature inference.

Also watch for exact linear dependencies sneaking into the design matrix
(e.g. `frequency = n_baskets - 1` with both columns kept).

---

## 17. BG/NBD `p_alive` can be structurally uninformative

Two distinct failure modes:

- **At frequency = 0**, `conditional_probability_alive` returns exactly
  1.0: a formula artifact, not an estimate. Mask it (NaN → a
  "New/Unproven" tier) rather than letting one-time buyers look like your
  healthiest customers.
- **On dense loyal panels** (e.g. grocery, median gap 2 days), the fitted
  dropout parameter `a` can collapse to ≈0: the model concludes nobody
  ever dies and `p_alive` ≈ 1 for everyone. Detect it (assert on the
  fitted `a`, look at the p_alive histogram), flag it in the artifacts,
  and don't build risk tiers on it. An MBG/NBD variant, or the survival
  model itself, is the right tool there.

---

## Appendix: checklist before you publish results

- [ ] Event time = `last + window − t0`; censoring = `study_end − t0`.
- [ ] Features built from data **strictly before** the landmark.
- [ ] Max `|corr|` of any feature with target < 0.7.
- [ ] Train / val / test split done BEFORE any model sees data.
- [ ] BTYD / population models fit on training households only, and only
      on data up to the landmark.
- [ ] Early stopping uses validation, never test.
- [ ] Hyperparameters (alpha, n_estimators) tuned on validation, never test.
- [ ] Classification thresholds (Youden) chosen on validation, never test.
- [ ] Winning model selected on validation; test reported once, for all models.
- [ ] Hazard ratios / p-values only from an unpenalized fit on a curated
      subset, with the PH assumption checked.
- [ ] Final scorecard model refit on train ∪ val.
- [ ] `S(Δ)` values are conditional forward-from-landmark, not
      unconditional-from-first-purchase.
- [ ] No extrapolation past `max(event_time_train)`: cap Δ.
- [ ] Scorecard coverage is 100% with explicit provenance.
- [ ] Docstrings match code. `git diff` them before shipping.
- [ ] Automated leakage + smoke tests green.
- [ ] Before/after AUC deltas isolate a single change.
