# A Head-to-Head Analysis of BTYD Models: Lifetimes vs. PyMC-Marketing

Every number in this report comes from `lifetimes_results.json`, `pymc_results.json` or `comparison_summary.json`. Scripts 02, 03 and 04 write those files next to the scripts. Timings vary from run to run.

## 1. Introduction

Customer Lifetime Value (CLV) is a central metric for understanding customer behavior and making business decisions. Probabilistic "Buy Till You Die" (BTYD) models give a principled way to estimate it: the Beta-Geometric/Negative Binomial Distribution (BG/NBD) model for transaction frequency (Fader, Hardie and Lee, 2005a) and the Gamma-Gamma model for monetary value (Colombo and Jiang, 1999; Fader, Hardie and Lee, 2005b; Fader and Hardie, 2013). In Python, two libraries implement these models: `lifetimes` and `pymc-marketing`.

This report compares the two libraries on the Online Retail II dataset: how they are used, how fast they are, and whether they agree.

- **`lifetimes`** fits by maximum likelihood estimation (MLE). It is fast and deterministic. It reports standard errors and 95% confidence intervals for the parameters, from the curvature of the likelihood. Its customer-level predictions are point estimates.
- **`pymc-marketing`** is built on PyMC and fits the same models in a Bayesian way, usually by Markov chain Monte Carlo (MCMC). It returns posterior draws for the parameters and for every customer-level prediction.

## 2. Methodology

The analysis runs as a pipeline: data preparation, then one script per library, then a comparison script.

### 2.1. Data Preparation and RFM Summary

The raw dataset has over one million transaction lines. Cleaning steps:

1.  **Removing invalid data**: rows with a missing `Customer ID` were dropped, since customer-level analysis is impossible without them.
2.  **Handling returns**: invoices starting with 'C' (cancellations) were removed.
3.  **Filtering outliers**: lines with non-positive quantities or prices were excluded, and the top 0.1% of line totals were removed.

The cleaned transactions were then summarized into the frequency, recency, T and monetary format that BTYD models need, using `lifetimes.utils.summary_data_from_transaction_data` with the observation period ending at the last transaction date (December 9, 2011) and daily resolution. This gives **5,867 customers**: 4,182 with at least one repeat purchase and 1,685 one-time buyers (28.7%).

In this format, `frequency` is the number of repeat purchase days, `T` is the customer's age (days from first purchase to the end of the data), and `recency` is `t_x`, the customer's age at their *last* purchase (days from first to last purchase). It is not "days since the last purchase"; that quantity is `T - recency`.

![RFM Summary Distributions](./rfm_distributions.png)
*Figure 1: Distributions of frequency, recency `t_x`, T (customer age) and monetary value. The tall bar at recency 0 is the 1,685 one-time buyers, whose first purchase is also their last. Most customers make few repeat purchases.*

### 2.2. Modeling

Both libraries fit a BG/NBD model (how many future purchases) and a Gamma-Gamma model (how much per purchase). Combining them gives CLV.

- **Lifetimes**: `BetaGeoFitter` and `GammaGammaFitter`, fitted by numerical optimization of the likelihood, **with `penalizer_coef=0`** (Section 3.0). Fitting takes a few hundredths of a second.
- **PyMC-Marketing**: `BetaGeoModel` and `GammaGammaModel`, fitted by MCMC with 4 chains, 1,000 tuning steps and 1,000 posterior draws each. BG/NBD priors are HalfNormal(10) on `r`, `a` and `b` and HalfNormal(100) on `alpha`, which is measured in days (Section 3.4). Gamma-Gamma uses the library's default flat priors on `p`, `q` and `v`. Diagnostics are healthy: maximum R-hat 1.00 for both models, minimum bulk ESS 2,009 (BG/NBD) and 924 (Gamma-Gamma). A maximum a posteriori (MAP) estimate of the BG/NBD model is also computed as a fast point-estimate comparison.
- **CLV**: 6 months, discounted at 1% per month, with the same settings in both libraries. Gamma-Gamma is fitted on repeat customers only, but both libraries score every customer: at frequency 0 the expected spend per purchase is the population mean `p·v/(q−1)`.

## 3. Results

### 3.0. The `lifetimes` penalizer pitfall

Many tutorials fit `lifetimes` with `penalizer_coef=0.001`. On this data that setting breaks the Gamma-Gamma model, and script 02 fits it once for comparison.

`lifetimes` adds `penalizer_coef × (sum of the squared parameters)` to the *average* log-likelihood per customer. Gamma-Gamma's scale parameter `v` is measured in pounds and sits around 552 here, so even 0.001 adds a penalty of roughly 0.001 × 552² ≈ 300 per customer, which swamps the data. The optimizer escapes by shrinking `v` to 11.74 and pushing `q` to 0.89. With `q ≤ 1` the model's population-average spend `p·v/(q−1)` does not exist, and the predicted spend of 100% of repeat customers is pushed above their own observed average (68% without the penalty). The penalty also bends the BG/NBD dropout parameters: `b` comes out at 1.24 instead of 2.47.

Without the penalty, every `lifetimes` parameter lands next to the PyMC estimates (Table 1), and the checks pass: `a + b > 1`, `a ≥ 0.05`, `q > 1`, and an implied mean spend of £397.64 against an observed mean of £386.14 among repeat customers.

### 3.1. Model Parameter Estimates

| Model       | Parameter | Lifetimes MLE (SE) | PyMC MAP | PyMC MCMC mean (SD) | Lifetimes with penalizer 0.001 |
| :---------- | :-------- | :----------------- | :------- | :------------------ | :----------------------------- |
| **BG/NBD**  | `r`       | 0.6648 (0.0159)    | 0.6648   | 0.6653 (0.0163)     | 0.6664 |
|             | `alpha`   | 63.44 (1.94)       | 63.43    | 63.56 (2.02)        | 63.31 |
|             | `a`       | 0.1098 (0.0156)    | 0.1097   | 0.1175 (0.0178)     | 0.0738 |
|             | `b`       | 2.466 (0.536)      | 2.458    | 2.793 (0.659)       | 1.240 |
| **Gamma-Gamma** | `p`   | 2.059 (0.099)      | N/A      | 2.052 (0.097)       | 11.768 |
|             | `q`       | 3.856 (0.129)      | N/A      | 3.872 (0.125)       | **0.891** |
|             | `v`       | 551.7 (42.4)       | N/A      | 558.1 (42.2)        | 11.74 |

*Table 1: Fitted parameters. Lifetimes' standard errors and PyMC's posterior standard deviations are close, as expected with 5,867 customers. The posterior mean of `b` (2.79) sits above its MAP (2.46) because its posterior is right-skewed; the MAP matches the MLE. The last column is the penalized fit from Section 3.0; its `q` below 1 is the degenerate regime.*

### 3.2. Customer-Level Prediction Agreement

Customer-level predictions are practically identical, and the two libraries pick exactly the same top 50 and top 100 customers by CLV. Each row below states the customers it covers.

| Metric (customer-level)       | Customers | Pearson r | Spearman r | MAE (PyMC vs LT) | Notes |
| :---------------------------- | :-------- | :-------- | :--------- | :--------------- | :---- |
| Predicted purchases (180d)    | all 5,867 | 0.999999  | 0.99999    | 0.0025           | Mean 1.574 (Lifetimes) vs 1.573 (PyMC). |
| Probability of being alive    | repeat 4,182 | 0.99990 | 0.99988   | 0.0018           | Frequency-0 customers get P(alive) = 1.0 in both libraries by construction, which would inflate agreement if pooled. |
| CLV (6 months)                | repeat 4,182 | 0.9999995 | 0.99999 | £1.67           | Mean CLV £920.21 (Lifetimes) vs £919.41 (PyMC). |
| CLV (6 months)                | all 5,867 | 0.9999995 | 0.99999    | £1.20            | Mean CLV £706.81 (Lifetimes) vs £706.25 (PyMC), one-time buyers included. |
| Expected average spend        | repeat 4,182 | 0.999999 | 0.999999  | £0.36            | |

*Table 2: Agreement between the two libraries on customer-level predictions.*

Correlations say the two sets of predictions move together; they do not say how far apart they are. Because both libraries score the same customers, the direct measure is the paired difference, customer by customer:

| PyMC minus Lifetimes          | Customers | Mean difference | Middle 95% of differences | Median absolute difference | Largest absolute difference |
| :---------------------------- | :-------- | :-------------- | :------------------------ | :------------------------- | :-------------------------- |
| Predicted purchases (180d)    | 5,867     | −0.0009         | −0.0118 to 0.0054         | 0.0011                     | 0.083 |
| P(alive)                      | 4,182     | 0.0011          | −0.0025 to 0.0101         | 0.0006                     | 0.011 |
| Expected average spend        | 4,182     | £0.01           | −£1.43 to £0.64           | £0.26                      | £12.25 |
| CLV (6 months)                | 5,867     | −£0.56          | −£6.35 to £2.03           | £0.42                      | £218.52 |

*Table 3: Paired differences. For 95% of customers the two CLV estimates are within about £6 of each other; the largest gap, £218.52, belongs to the customer with the fourth-highest CLV (£54,910 in Lifetimes), a 0.4% difference.*

![Scatter Plot Comparison](./comparison_scatter.png)
*Figure 2: Lifetimes (x-axis) against PyMC-Marketing (y-axis). All three predictions sit on the y = x line.*

![Distribution Comparison](./comparison_distributions.png)
*Figure 3: Overlaid histograms of the main predictions.*

### 3.3. Performance and Speed

The big practical difference is speed. `lifetimes` fits by optimization in a fraction of a second; `pymc-marketing`'s MCMC sampling takes seconds.

| Operation         | Lifetimes (sec) | PyMC MAP (sec) | PyMC MCMC (sec) | Ratio (MCMC/LT) |
| :---------------- | :-------------- | :------------- | :-------------- | :-------------- |
| BG/NBD fit        | 0.062           | 1.8            | 9.9             | about 160x      |
| Gamma-Gamma fit   | 0.021           | N/A            | 6.7             | about 320x      |
| CLV computation   | 0.018           | N/A            | 11.0            | about 620x      |

*Table 4: Timing for the main operations on one laptop (seconds; they vary from run to run and machine to machine, but the orders of magnitude do not).*

PyMC's value is posterior uncertainty and modeling flexibility, not speed.

### 3.4. Prior scale matters

A prior must match the scale of its parameter. BG/NBD's `alpha` is a scale parameter in days (about 63 here). With a HalfNormal(10) prior, the MAP estimate of `alpha` is 61.22 instead of 63.43, a shift of about one posterior standard deviation (2.02), because that prior puts almost no mass near 63. With the HalfNormal(100) prior used here, the MAP is 63.43, equal to the MLE. Script 03 fits both and saves them under `prior_sensitivity` in `pymc_results.json`.

## 4. Key Differences

| Feature            | Lifetimes                                  | PyMC-Marketing |
| :----------------- | :----------------------------------------- | :------------- |
| **Method**         | Maximum likelihood estimation (MLE)        | Bayesian (MCMC / MAP) |
| **Uncertainty**    | Standard errors and 95% confidence intervals for the parameters; point estimates for customer-level predictions | Posterior draws for the parameters and for every customer-level prediction |
| **Speed**          | A fraction of a second                     | Seconds to minutes (MCMC); needs a C++ compiler for good speed |
| **Flexibility**    | Standard models as-is                      | Custom priors, covariates, hierarchical models |
| **Ease of use**    | Simple API, good for learning              | Steeper learning curve; needs Bayesian basics |
| **Maintenance**    | In maintenance mode                        | Actively developed by PyMC Labs |
| **Pitfall to know**| `penalizer_coef` scales with your units (Section 3.0) | Priors must match the parameter's scale (Section 3.4) |

**Two kinds of uncertainty.** PyMC-Marketing's posterior standard deviation of a customer's CLV describes *parameter uncertainty*: how unsure we are about the customer's expected value, given the model. Here it is small, because 5,867 customers pin the seven parameters down tightly: the median posterior SD of the 6-month CLV is £2.90, and of the undiscounted expected 180-day value £4.39. It does not describe *predictive uncertainty*: how much the customer's actual spend will vary around that expectation, depending on whether they are still active, how many purchases they make, and how much each is worth. Script 04 simulates that from the fitted model, conditional on each customer's history. The median predictive SD of the 180-day value is £503.16, about 119 times the parameter SD. For 50.6% of customers, the simulated 180-day spend is £0 in at least half of the draws. As a check, the simulation reproduces the model's expected values: mean simulated purchases 1.5737 against an analytic 1.5740, and mean simulated value £731.36 against £731.63.

The posterior is still useful. It shows how far the expected values can move when the parameters move, it supports custom priors and hierarchical models, and its draws can be propagated into any downstream calculation. For a budget decision about a single customer, though, the predictive spread is the one that matters, and the posterior SD alone understates it by two orders of magnitude.

![Uncertainty Visualization](./comparison_uncertainty.png)
*Figure 4: Left, the top 30 customers by expected 180-day value: PyMC's posterior mean ± 2 SD (orange, parameter uncertainty) inside the simulated 90% predictive interval (gray). Right, both standard deviations for all customers, on a log scale.*

## 5. Conclusion and Recommendation

Once both are fitted correctly, **the two libraries give the same answer**: Pearson and Spearman correlations of at least 0.99988 on every customer-level prediction (the lowest is the Spearman correlation of P(alive) among the 4,182 repeat customers; for CLV, on both the repeat customers and all 5,867 customers, both correlations are at least 0.99999), an identical top-50 list, and CLV estimates within about £6 of each other for 95% of customers. The choice between them is about speed versus a posterior to work with, not about which one is right.

`lifetimes` is the better fit for:
-   quick exploratory analysis and prototyping;
-   iterating on data preparation and validation;
-   environments where compute is limited or latency matters.

`pymc-marketing` is the better fit for:
-   propagating parameter uncertainty into downstream calculations;
-   adding business knowledge: custom priors, covariates such as acquisition channel;
-   hierarchical models that share strength across segments or regions.

**Recommendation:** start with `lifetimes` to build intuition and a baseline, fitted without a penalty and with the parameter checks in place. Move to `pymc-marketing` when priors, model customization or the propagation of parameter uncertainty drive the decision. With either library, simulate from the model when the question is how much a single customer will actually spend.

One lesson from this comparison applies to both: **a converged fit is not a healthy fit.** The penalized `lifetimes` fit converges without a warning and still produces a degenerate Gamma-Gamma model, and a prior on the wrong scale shifts a PyMC estimate without any diagnostic complaining. Check the parameters every time.

## 6. References

- Fader, P. S., Hardie, B. G. S. and Lee, K. L. (2005a). "Counting your customers" the easy way: An alternative to the Pareto/NBD model. *Marketing Science*, 24(2), 275-284.
- Fader, P. S., Hardie, B. G. S. and Lee, K. L. (2005b). RFM and CLV: Using iso-value curves for customer base analysis. *Journal of Marketing Research*, 42(4), 415-430.
- Fader, P. S. and Hardie, B. G. S. (2013). The Gamma-Gamma model of monetary value. Note, [brucehardie.com](https://www.brucehardie.com/notes/025/).
- Colombo, R. and Jiang, W. (1999). A stochastic RFM model. *Journal of Interactive Marketing*, 13(3), 2-12.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). CRC Press. Chapter 6 covers posterior predictive checking.
- Davidson-Pilon, C. *lifetimes* documentation, [lifetimes.readthedocs.io](https://lifetimes.readthedocs.io/).
- PyMC Labs. *PyMC-Marketing* CLV documentation, [pymc-marketing.io](https://www.pymc-marketing.io/).
- Chen, D., Sain, S. L. and Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer Strategy Management*, 19(3), 197-208.

---

### Attachments

- [Data preparation (`01_data_prep.py`)](./01_data_prep.py)
- [Lifetimes analysis (`02_lifetimes_analysis.py`)](./02_lifetimes_analysis.py)
- [PyMC-Marketing analysis (`03_pymc_analysis.py`)](./03_pymc_analysis.py)
- [Comparison analysis (`04_comparison.py`)](./04_comparison.py)

The four scripts write their charts and their parquet and JSON outputs into this folder, next to the scripts. Run them in order from this folder.
