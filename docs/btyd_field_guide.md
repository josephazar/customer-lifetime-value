# Field guide: the traps in BTYD, Bayesian CLV, and Markov LTV modeling

Companion to the [survival field guide](survival_field_guide.md)
(survival-analysis traps). This file covers the probabilistic-CLV side:
BG/NBD + Gamma-Gamma, their Bayesian implementations, and Markov-chain LTV.
Every item below is a real failure mode that these models can and do produce,
and each one is guarded against, or explicitly demonstrated, in this course's
lessons (Part 4 and lesson 6.1) and case studies.

---

## 1. Check BG/NBD's parameters, not only whether the fit converged

A converged fit is not always a usable one. Run three checks **every time**,
one line each:

- **`a + b > 1`, a numerical check for `lifetimes`.** The BG/NBD model is
  well defined when `a + b` is below 1. But `lifetimes` computes the
  conditional expected purchases of a frequency-0 customer through a Gauss
  hypergeometric function whose third argument is `a + b − 1`. When that
  argument is negative, `lifetimes` can return **NaN for some frequency-0
  customers**, mostly those with a short `T`, and it raises no error. The
  closed form and a Monte Carlo simulation agree on the true value there,
  and PyMC-Marketing computes it without NaN. So the check guards against
  a software limit, not a bad model: if it fails, check every prediction
  for NaN or switch library. Never `dropna()` the result in a holdout
  evaluation: that removes exactly the hardest, lowest-activity customers
  from your metrics and flatters them.
- **`a >= 0.05`, a rule of thumb.** When `a` collapses toward 0, the
  dropout probability piles up near zero: the model has concluded that
  almost nobody leaves, `p_alive ≈ 1` for everyone, and any ranking built
  on it is empty. This can happen in dense loyal panels (see stage 04 of
  the [Dunnhumby case study](../case_studies/dunnhumby/README.md)) or
  through survivorship in the training data (section 2). The 0.05 line is
  the alarm level of the Dunnhumby pipeline, whose fit has `a = 0.0097` and
  calls the median household 99.97% alive. That fit keeps a penalty (see
  section 1b), so part of its small `a` may come from the penalty. Treat
  0.05 as a prompt to look closer, not as a theorem.
- **A behavioral check.** If most repeat buyers get `p_alive > 0.99`,
  `p_alive` cannot rank them, whatever the parameters say. This check
  decides when the rule of thumb is unclear.

```python
r, alpha, a, b = (bgf.params_[k] for k in ["r", "alpha", "a", "b"])
assert a + b > 1, "lifetimes may return NaN for some frequency-0 customers: check every prediction"
assert a >= 0.05, "the fit says almost nobody drops out: check whether p_alive still separates customers"
```

For Gamma-Gamma the analogous check is **`q > 1`**: the implied population
mean spend is `p·v / (q−1)`. If `q ≤ 1` that mean is undefined, and the
shrinkage weight flips sign: instead of pulling noisy customer averages
toward a population mean, the model pushes **every** prediction away from
the observed data. The tell: 100% of customers with predicted spend above
their observed average. Print the implied mean after every fit.

---

## 1b. The `lifetimes` penalizer is not a free safety net

`penalizer_coef` adds `coef × sum(parameter²)` to the **average**
log-likelihood per customer. Squaring makes the penalty depend on the units
of your data, and averaging makes the data's own pull small. So a "tiny"
`0.001` can dominate the fit:

- **Online Retail II, Gamma-Gamma:** `v` wants to be about 470 (pounds), so
  the penalty is about 0.001 × 470² ≈ 220 per customer. The optimizer
  escaped by shrinking `v` to about 12, which pushed `q` to 0.90, the
  degenerate regime above. Without the penalty: `q` ≈ 3.8, implied mean
  spend £394 against an observed £382, and a near-exact match with the
  PyMC-Marketing posterior.
- **Online Retail II, `penalizer_coef=0.01`** (the retrospective survival
  notebook of the companion [survival-analysis project](https://github.com/josephazar/Survival_Analysis_Demo)): BG/NBD fell to `a + b` ≈ 0.63, and
  `lifetimes` returned NaN predictions for 561 customers without raising an
  error. Gamma-Gamma fell to `q` ≈ 0.39.
- **Simulated Bean & Byte data, where the truth is known:** with `0.001`,
  `a`, `b` and all three Gamma-Gamma parameters miss their 95% intervals,
  while `alpha` barely moves, because `lifetimes` fits BG/NBD on a clock
  rescaled so that the oldest customer's age is 1, which makes `alpha` small
  in the optimizer's units.
  Without it, 6 of 7 parameters are recovered on 1,400 customers and 7 of 7
  on 10,000 ([lesson 4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), Section 7b).

Rule: fit with `penalizer_coef=0` first. Add a penalty only when the fit
fails to converge, then compare the parameters with and without it, or
rescale the data (weeks instead of days, hundreds instead of pounds) so the
parameters sit near 1. The one fit in this course that keeps a penalty is the
Dunnhumby BG/NBD: unpenalized, it does not converge, because that dense
panel carries almost no dropout signal, and the `a >= 0.05` check flags the
result.

---

## 2. Survivorship in the training data forges the dropout parameter

Fit BG/NBD only on customers who are currently active (or who survived to
some landmark) and you have shown the model a world where **no purchase
stream ever ends**. The dropout parameter goes to zero *by construction*,
`p_alive` is identically 1.0, and none of it is evidence about anything.
Fit on the full transaction history, including the customers who already
lapsed or cancelled, or the exercise is circular.

Related display trap: a constant score fed to `roc_auc_score` prints 0.500
by tie convention. That is not a "measured chance-level AUC"; it means
"ranking undefined." Label it as such, or leave it out of a comparison bar
chart.

---

## 3. `p_alive = 1.0` at frequency 0 is an artifact, not an estimate

A customer with no repeat purchase has never given the BG process a dropout
opportunity, so `conditional_probability_alive` returns exactly 1.0: a
formula convention. Consequences:

- the `p_alive` histogram has a spike at 1.0 (explain it, or readers will
  read it as "lots of super-healthy customers");
- never build a risk tier on raw `p_alive` without masking frequency-0
  customers (this course routes them to a "New/Unproven" tier);
- for spend, fit Gamma-Gamma on repeat customers only and give frequency-0
  customers the population mean `p·v / (q − 1)`, which is what the
  Gamma-Gamma conditional expectation returns at `x = 0`;
- agreement statistics between two BTYD implementations are inflated if you
  pool frequency-0 customers, because both return 1.0 identically.

---

## 4. If you simulate data, simulate the model's world, or disclose that you didn't

Two defensible options for a pedagogical or benchmark simulation:

1. **Generate from the model's own assumptions** (Poisson purchasing with
   gamma heterogeneity, dropout coin after each repeat purchase, Gamma-Gamma
   spend). Then fitted parameters should recover the truth, and you can
   *show* that: parameter recovery, `p_alive` vs the stored alive flag
   (AUC), predicted vs latent spend. That gives you a real validation
   section for free. Show the recovery as a table (true value, fitted value, 95%
   interval, inside or not), not as a sentence: "the fit recovers them
   closely" is a claim a reader cannot check. If an interval misses,
   re-simulate with more customers to tell bad luck from bias.
2. **Deliberately generate from a different world** (e.g., calendar-time
   dropout: the Pareto/NBD story) as a robustness exercise. Fine, but say
   so, because BG/NBD's `p_alive` will be systematically overconfident
   there, and a reader who checks will find it.

The indefensible middle ground: simulating a mismatched world by accident,
storing the ground truth, and never comparing the model against it.

---

## 5. Know your library's purchase-occasion convention

`lifetimes.summary_data_from_transaction_data(..., freq="D")` merges
same-day orders into **one purchase occasion** and sums their value before
averaging. So:

- `frequency` ≠ (number of orders − 1) whenever same-day orders exist;
- `monetary_value` is the mean of *day-level* spend over repeat purchase
  days, first purchase excluded.

If you also build RFM "by hand" (as [lesson 4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb) does), collapse to
purchase days first. Otherwise the two implementations model different
quantities from the same table, and nothing warns you.

---

## 6. Validation that drops customers is not validation

Rules for a calibration/holdout backtest:

- Refit on **calibration data only**; score the true holdout window length.
- Evaluate **all** customers. If any prediction is NaN, that is a problem
  to surface (section 1), not a row to drop. `assert
  predictions.notna().all()` is one line.
- Report an **aggregate bias line** (predicted vs actual total purchases)
  next to MAE, RMSE and the rank correlation. Decile tables hide net over-
  or under-prediction.
- Score a **zero baseline**. When most customers buy nothing in the holdout,
  forecasting zero for everyone has a small MAE, because MAE rewards the
  median outcome, and it can beat a good model on MAE (lesson 4.4). Read
  MAE next to RMSE, which rewards getting each customer's average right.
- When you compare two models, put a **paired bootstrap interval** on the
  difference (resample customers, score both models on the same resample).
  A difference whose interval includes zero is not a winner.
- If the number of evaluated customers differs from the cohort size,
  explain the difference in the text. "Evaluated: 1,212 of 1,400" with no
  explanation is where a reviewer starts digging.

---

## 7. A CLV × p_alive quadrant has confounded axes

The classic action matrix puts value on one axis and "fading" (`p_alive`)
on the other. If model CLV is the value axis, its most-advertised cell
starves: **CLV already embeds `p_alive`**, so few customers can be both
"high CLV" and "low p_alive". On the Bean & Byte data the win-back quadrant
shrinks from 174 to 111 customers when CLV replaces the run rate
([lesson 4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb), Section 9), and the faster customers drop out, the more
it shrinks. Use an *observable* value axis (for example, annual spend
run-rate) against the model's risk axis, and the win-back quadrant becomes
a real, targetable segment. If a promised segment comes back empty, say
why; do not let a `groupby` drop it without a word.

---

## 8. Bayesian means priors you can defend and diagnostics you actually ran

- **"Weak prior" is a claim about scale, not a vibe.** A `HalfNormal(10)`
  prior on a timescale parameter that lives near 50 days is *informative*:
  the posterior mode sits at about 4.7 times the prior's scale σ (7.8
  standard deviations, since a HalfNormal's SD is about 0.6σ) and is pulled
  down by about 9% ([lesson 4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb), Section 4). Scale priors to the parameter's natural range, and check: if the
  posterior mode lands in the extreme tail of your prior, your prior was
  not weak.
- **Know the defaults.** `pymc-marketing`'s Gamma-Gamma default priors are
  improper flat (`HalfFlat`): under MAP that is plain MLE with extra
  steps. State priors explicitly for every model in the analysis, including
  the second and third ones.
- **MAP is the posterior mode** (the peak of prior × likelihood), not "the
  most likely value under the prior". PyMC's `find_MAP` (5.x) searches over
  unconstrained, transformed parameters but leaves out the Jacobian term
  (`jacobian=False`), so the point it returns is the mode of the posterior
  on the parameters' original scale.
- **If uncertainty is the selling point, show uncertainty.** A MAP-only
  analysis advertising "Bayesian, uncertainty-aware" delivers neither. The
  minimum bar: several chains (2 to 4 keeps lessons fast; the lessons use
  4), R-hat < 1.01, bulk-ESS > 400 and zero divergences (checked,
  printed), credible intervals on parameters, and posterior spread on at
  least one customer-level quantity.
- **Say which uncertainty you report.** The posterior spread of a
  customer's *expected* CLV is parameter uncertainty only, and it is small.
  What the customer will actually be worth (the posterior predictive
  distribution: simulate purchases and spend from each posterior draw) is
  far wider. In [lesson 4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb) the top customer's predictive spread is
  dozens of times the parameter spread, with a real chance of no purchase
  at all. Quote the predictive range for any single-customer decision.
- **Unit traps in the API**: `expected_purchases(future_t=...)` is in the
  data's time units (days here); `expected_customer_lifetime_value(
  future_t=..., discount_rate=...)` measures `future_t` in **months** with
  a **monthly** discount rate regardless of `time_unit`. Name the units at
  every call site.

---

## 9. Markov LTV: the state definitions must match the transition structure

If states are defined by *recency*, the months since the last purchase
("Warm = no purchase this month"), then (a) a customer earns revenue only
on the move into the "purchased this month" state, and (b) the only legal
moves are deterministic aging (Warm → Cooling → Dormant) plus "purchase →
Active". This is the structure of the canonical example in Pfeifer and
Carraway (2000), whose states are recency cells. A matrix with
`Warm→Warm = 0.27` and revenue in every state contradicts those
definitions on sight. If you want free-form transitions and revenue in
every state, define the states by something else, such as spend or
engagement tiers that a customer can stay in from month to month; the
Markov-chain framework of Pfeifer and Carraway allows that, but it is no
longer their recency example. Pick one semantics and hold it everywhere:
narrative, generator, matrix, reward vector.

---

## 10. In non-contractual data, "Churned" as an absorbing state is a convention

BTYD exists because non-contractual churn is *latent*. A Markov model with
an observable absorbing "Churned" state is therefore making an operational
choice (recency cutoff, account closure) that real customers routinely
violate by coming back. Say so, and treat the absorption assumption as
something to sensitivity-check, not a fact of nature.

---

## 11. Row sums equal to 1 is not validation

That is the normalization you just performed. Real checks for an estimated
transition matrix:

- **Row support**: show the transition *counts* next to the probabilities.
  A row estimated from 30 observations and a row from 2,000 deserve
  different trust.
- **Recovery** (if simulated): `max |P̂ − P_true|`.
- **Temporal backtest**: estimate P on the first K months, project state
  counts forward, compare with the actual later months.
- **Uncertainty**: transition rows are estimates; bootstrap customers (or
  put Dirichlet posteriors on rows) and propagate to LTV. Reporting
  state-level LTV to the cent from a point estimate is false precision.
- **Zero-visit states**: `counts.div(row_sums).fillna(0)` turns a
  never-visited state into an all-zero (sub-stochastic) row without any
  warning. Assert coverage instead.

And two assumptions to name out loud: rewards independent of the next
transition given the state (false when big spenders retain better), and
time-homogeneity (real transition rates drift).

---

## 12. Scenario analyses need costs, sensitivity, and causal humility

A "win-back campaign" scenario that shifts a transition probability and
reports the gross LTV delta answers the CFO's question halfway. Net the
campaign cost against the affected state's reward, sweep the assumed shift
size (it is an assumption), and keep the disclaimer that a transition-matrix
what-if is not a causal estimate: an experiment is.

---

## 13. Model comparisons on simulated data are stacked by construction

If the data-generating process is a proportional-hazards model in exactly
the covariates you hand to Cox, then Cox is correctly specified *by
design*: the comparison's qualitative lesson can be real, but the
magnitudes are simulation artifacts, and PH diagnostics pass trivially.
Disclose it. Corollaries:

- AUC differences need uncertainty before you crown a winner. With about 65
  positives in a test fold, AUC standard errors are about ±0.05, so
  bootstrap the comparison.
- Wald p-values from a **penalized** Cox fit are not valid inference
  (same lesson as the survival guide, item 16: it applies to display
  tables in notebooks too).
- Contractual settings come in **discrete** (annual renewals: sBG,
  per-renewal hazards) and **continuous** (cancel-anytime) time. A
  "contractual vs non-contractual" discussion that covers only one
  quadrant of the Fader–Hardie taxonomy without saying so will be called
  on it.

---

## 14. Notebook hygiene that protects all of the above

- **Don't blanket-suppress warnings.** The RuntimeWarnings you silence are
  often the first signal that a fit is in trouble (section 1). Filter
  narrowly (FutureWarning, UserWarning) if you must, and say why in a
  comment.
- **Seed inside the generator.** A simulation that consumes a module-level
  RNG reproduces only under run-once discipline; `default_rng(seed)` inside
  the function makes every cell independently re-runnable.
- **Every number in the markdown must match an output**, every promised
  section must exist, and every promised segment must be non-empty, or
  the text must say why. Reviewers grep for exactly these gaps.

---

## Checklist before you publish a BTYD / LTV analysis

- [ ] BG/NBD: params printed and sane; `a >= 0.05` (rule of thumb) and the
      share of repeat buyers with `p_alive > 0.99` checked; in `lifetimes`,
      `a + b > 1` or an assertion that no prediction is NaN.
- [ ] Gamma-Gamma: `q > 1`, implied population mean finite and close to the
      observed mean, frequency–monetary independence checked *and
      interpreted*.
- [ ] `penalizer_coef=0` unless the fit fails to converge; any penalty kept
      is justified and its effect on the parameters measured.
- [ ] On simulated data: a parameter-recovery table (true, fitted, 95%
      interval), not a sentence.
- [ ] Trained on the full history, no survivor-only fitting.
- [ ] `p_alive` frequency-0 artifact explained; no tier built on it.
- [ ] Holdout backtest scores every customer, with no dropped rows;
      aggregate bias, RMSE and a zero baseline reported; paired intervals
      on model comparisons.
- [ ] CLV on margin (stated), not revenue; one-time buyers outside the
      Gamma-Gamma fit and scored with the population mean spend.
- [ ] Purchase-occasion convention (same-day merging) consistent across
      every RFM construction in the project.
- [ ] Action quadrants use an observable value axis; no empty flagship
      segment.
- [ ] Bayesian: priors stated for every model and defensible at the
      parameter's scale; several chains (2 to 4); R-hat, ESS and
      divergences printed and passing; credible intervals shown; parameter
      and predictive uncertainty kept apart.
- [ ] Markov: state semantics match the matrix; counts shown; recovery or
      backtest shown; LTV with uncertainty; absorbing churn acknowledged as
      operational.
- [ ] Scenarios net of cost, with sensitivity, framed non-causally.
- [ ] No blanket warning suppression; seeded generators; markdown numbers
      match outputs.
