# Glossary

Every technical term used in the course, in plain words. The link after each term points to a lesson where it is
explained with an example. Survival-analysis terms are covered in more depth in the
[survival analysis guide](survival_analysis_guide.md), and the traps behind many of them in the
[BTYD field guide](btyd_field_guide.md) and the [survival field guide](survival_field_guide.md).

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [X](#x) · [Z](#z)


## A

- **Absorbing state**: A state that, once entered, is never left, such as "Churned" in a Markov model. ([6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb))
- **Accelerated failure time (AFT) model**: A model where features stretch or shrink each customer's timeline. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Acquisition channel**: Where a customer first found the business (search, social, referral and so on). ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Action table**: A table that turns model scores into decisions, such as protect, win back, nurture or low-touch. ([4.1](../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb))
- **Active file**: The list of recently active customers only. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Administrative censoring**: Censoring caused only by the date the data were pulled, not by anything about the customer. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **ADR (average daily rate)**: Room revenue per occupied room night. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Aggregate bias**: Total predicted minus total actual, as a percentage of the actual total. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **AIC**: A fit score that rewards fit and charges for each parameter; lower is better. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **AOV (average order value)**: Revenue divided by the number of orders. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **ARPU**: Average revenue per user per period. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **At risk**: Still active and still being observed at a given time. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **AUC**: The chance that a randomly chosen positive case (for example an active customer) scores above a randomly chosen negative one. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Average precision**: The area under the precision-recall curve. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Award night**: A hotel night paid with loyalty points, so it brings no room revenue. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))

## B

- **Backtest**: Grading a model on a past period as if it had been used at the time. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Balance check**: Comparing randomized groups on characteristics measured before the treatment, to confirm the randomization worked. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Bare log**: A transaction table with only customer IDs, dates and amounts. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Baseline**: The simple method every model has to beat to earn its complexity. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Beta distribution**: A standard way to describe a spread of chances between 0 and 1. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Beta-binomial distribution**: The count of "yes" outcomes out of n tries when the chance of "yes" varies across people. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **BG/BB model**: The discrete-time BTYD model: at each opportunity a customer buys with probability p and may leave with probability θ. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **BG/NBD model**: A BTYD model in which a customer can drop out only right after a repeat purchase. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Binary cross-entropy**: The loss −log p for positives and −log(1 − p) for negatives. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Blended churn**: Churn measured across the whole customer base, which depends on the base's tenure mix. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Book value**: The summed residual value of all current customers. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Bootstrap**: Resampling customers with replacement, recomputing, and using the middle 95% of results as an interval. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Break-even uplift**: The campaign effect at which its gain exactly equals its cost. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Brier score**: The average squared gap between a predicted probability and the 0/1 outcome. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **BTYD (buy till you die)**: Models in which customers buy repeatedly while "alive", then stop for good without telling the business. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))

## C

- **CAC (customer acquisition cost)**: Acquisition spend divided by the number of new customers it brought. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Calibration**: Predicted and actual averages agree, group by group. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Calibration by cohort**: Whether predicted and actual totals agree within each group of customers who joined at the same time. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Calibration by decile**: Comparing predicted and observed rates within each tenth of customers sorted by predicted risk. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Calibration period**: The window of data a model is fitted on. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Cancellation and no-show**: Bookings that never become stays. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Censored customer**: Someone still active when the data were pulled: we only know their tenure is at least what we saw. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Censoring**: For customers still active, we only know a lower bound on when they will leave. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Chain (MCMC)**: One independent run of the sampler. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Churn**: A customer leaving. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Churn rate**: The share of customers present at the start of a period who leave during it. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Class balancing**: Up-weighting the rarer class in training; it inflates predicted probabilities, which matters when they are multiplied by amounts. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **CLV:CAC ratio**: Dollars of discounted profit each acquisition dollar brings back. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Cohort**: Customers who started in the same period. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Cohort and incubate**: Valuing new cohorts by what older cohorts produced in their first N months. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Cohort drift**: Later cohorts behaving differently from the ones a model learned from. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Cohort LTV curve**: Cumulative margin per acquired customer, by months since signup, one line per cohort. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Cohort triangle**: The cohort-by-month table whose rows stop where each cohort's data end. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Collection rate**: The share of billed money actually kept after failed payments and refunds. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Commission**: The share of revenue a sales channel keeps for each sale it brings. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Competing risks**: Different reasons for leaving, where leaving for one reason rules out the others. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Completion factor**: An older cohort's ratio of later to earlier revenue, used to scale a young cohort's observed revenue up to a full horizon. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Concentration curve**: Cumulative share of spend against share of customers, biggest spenders first. Sorted by the spend itself, it is what economists call a Lorenz curve. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Concept drift**: The link between inputs and outcome itself changes. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Concordance index (C-index)**: The share of comparable customer pairs that a model ranks in the right order; 0.5 is a coin flip. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Conditional expectations plot**: Average predicted vs actual holdout purchases, grouped by calibration frequency: the classic BTYD validation view. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Conditional survival**: S(a + Δ) / S(a): the chance that a customer who has already stayed a periods stays Δ more. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Confounding**: A hidden trait that drives both a feature and the outcome, making the feature look causal when it is not. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Connected components**: Groups joined by chains of links: if A links to B and B links to C, all three are one customer. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Continuation ratio**: Travelers' stays in the year after their company account ends, divided by their stays the year before. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Continuous vs discrete opportunities**: Customers can act on any day, versus only at fixed moments such as renewals or yearly drives. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Contractual business**: A business where customers cancel visibly, on a known date (subscriptions, insurance, gyms). ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Contribution margin**: Revenue minus the cost to serve. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Convergence diagnostics**: Checks such as R-hat and effective sample size that show whether MCMC results can be trusted. ([4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb))
- **Cooling-off period**: A short window after joining when a customer can cancel for a full refund. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Cost of capital**: The return a company's investors and lenders expect on their money; finance usually sets the discount rate from it. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Cost to serve**: The costs that exist only because this customer and their orders exist (shipping, support, payment fees, returns). ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Count calibration**: Rescaling probabilities so that their sum matches the observed number of events. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Covariate shift**: The mix of inputs changes while the link from inputs to outcome stays the same. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Covariates**: Customer traits used as inputs, such as plan or age band. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Cox proportional hazards model**: A model where each feature multiplies a shared baseline hazard by its own factor. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **CPI (cost per install)**: Acquisition spend divided by the installs a channel brought. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Credible interval**: A range that contains a parameter with a stated probability under the posterior. ([4.2](../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb))
- **Cross-fitting**: Train on four fifths of the data, predict the remaining fifth, and rotate, so every row gets a prediction from a model that never saw it. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Cross-validation**: Fitting on part of the data, scoring the rest, and rotating so every part is scored once. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Cumulative incidence (Aalen-Johansen)**: The share of customers who have left for a given reason by time t, accounting for the other reasons. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Customer equity**: The total value of the current customer base, as reported to a board or investors. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Customer lifetime value (CLV)**: The total profit a customer will bring over the rest of the relationship, expressed in today's money. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Cutoff date**: The day we pretend to stand on: features may use only data up to it, the target only data after it. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))

## D

- **Data richness**: How much is known about each customer, and about how many customers. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Decile**: One tenth of a sorted list. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Default prior**: The prior a library uses when you specify none; it is still a claim about scale. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Degenerate fit**: A fit that converged, but at parameters where the model stops making sense. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Demand shock (drift)**: The world changing between the period a model learned from and the period it is used in. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Descriptive CLV**: What customers have brought in so far: a scoreboard. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Descriptive (historical) LTV**: The margin customers have generated so far. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Deseasonalize**: Divide by a calendar index before modeling, then multiply back for the target period. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Difference-in-differences**: The change in a group that was affected minus the change in a comparison group that was not. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Discount factor d(t)**: Today's value of one dollar received t periods from now: 1 / (1 + r)^t. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Discount rate**: The return money could earn elsewhere, used to shrink future amounts to today's value. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Discounted expected residual lifetime (DERL)**: The expected number of future payments, in today's money, for a customer who has already renewed n times. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Discounted RMST**: Expected paid periods, with later periods counted at less than full value. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Discrete opportunity**: A fixed occasion when buying or giving is possible, such as a yearly fundraising drive. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Divergence**: A warning that the sampler could not follow the posterior somewhere; zero is wanted. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Duan's smearing estimate**: Multiplying exp(prediction) by the average of exp(residuals) to recover the mean from a log-scale model. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Dunning**: The process of retrying failed payments and reminding customers to update their card. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Duration dependence**: Individual customers becoming more (or less) loyal the longer they stay. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))

## E

- **Early stopping**: Stopping training once the loss on validation data stops improving. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Effective sample size (ESS)**: How many independent draws a correlated MCMC chain is worth; above 400 is wanted. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Epoch**: One pass of training over all the training examples. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Expected lifetime**: The average tenure, equal to the area under the survival curve. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Expected value**: The average result if a customer's future could be replayed many times. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Extrapolation**: Forecasting beyond the data, where the answer rests on an assumption the data cannot check. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))

## F

- **False alarm**: A customer labeled churned who buys again. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Fixed costs**: Costs that do not change when one customer comes or goes. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Fixed-horizon target**: Spend in a fixed window (for example the next 12 months) after a cutoff date. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Folio**: A hotel bill; a folio line is one charge on it (room, restaurant, spa). ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Forward (age-conditioned) survival**: S(age + Δ) / S(age): the chance that a customer who is active today stays Δ more periods. ([3.6](../notebooks/03_survival_contractual/06_age_conditioned_forward_survival_scoring.ipynb))
- **Freeze**: A paused membership: a small fee and no use for a few months. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Frequency (x)**: In BTYD models, the number of repeat purchases after the first one. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Frequency-recency matrix**: A heat map of P(alive) or expected purchases for every combination of frequency and recency. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))

## G

- **Gamma distribution**: A flexible shape for positive numbers, used for purchase rates (many slow buyers, a few fast ones) and spend. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Gamma loss**: A training loss for positive, skewed amounts that judges errors relative to the size of the prediction. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Gamma regression**: A regression that fits the mean of positive, skewed values directly. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Gamma-Gamma model**: A model of spend per purchase that blends a customer's own average with the population average. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **GDS (global distribution system)**: The booking network that travel agencies use to reserve hotel rooms. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Geometric (constant-retention) model**: A model in which everyone renews with the same probability every period. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Geometric mean**: The typical value obtained by averaging logs; it sits below the ordinary average for skewed data. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Geometric series**: A sum where each term is the previous one times the same number r; with |r| < 1 it adds up to 1 / (1 − r). ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Gini coefficient**: Twice the area between the Lorenz curve and the diagonal: how much better than random the ranking is. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Gradient boosting**: Many small decision trees built one after another, each fixing the previous ones' errors. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Gradient-boosted trees**: Many small decision trees, each one correcting the errors of the ones before. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Grain**: The level at which events are counted (folio line, night, stay); a BTYD model needs the purchase occasion. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Greenwood's formula**: The standard estimate of the variance of a Kaplan-Meier curve at each time. It gives pointwise confidence intervals, not a band that covers the whole curve at once. ([3.2](../notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb))
- **Gross margin**: Revenue minus the cost of the goods sold. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))

## H

- **Hazard**: The rate at which customers who are still active leave at a given tenure. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Hazard ratio**: The factor by which a feature multiplies the leaving rate; below 1 means customers stay longer. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Heavy right tail**: A few values that are far larger than typical. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Held-out years**: Data deliberately kept out of the fit and used only to test the forecast. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Heterogeneity**: Customers differ from one another (in churn risk, purchase rate or spend). ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Heuristic**: A quick formula built from averages, useful as a baseline. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Hierarchical Bayesian model**: A model that learns shared priors from all segments at once, so thin segments borrow strength from the others. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Holdout period**: Later data kept aside to test the model's predictions. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Horizon**: How many future periods a CLV sum counts (finite, such as 36 months, or infinite). ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Hybrid model**: A machine-learning model that also receives BTYD outputs (such as P(alive)) as features. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))

## I

- **Idempotent load**: A data load that can run twice without creating duplicate rows. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Identity resolution**: Finding the profiles that belong to the same person and merging them into one customer. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Implied population mean spend**: p·v/(q − 1) in the Gamma-Gamma model; it exists only when q > 1. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Incremental margin**: Margin a campaign causes, beyond what would have happened anyway. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Infinite-horizon value**: (I − dP)⁻¹ r: the total discounted value from each state, summed over all future periods. ([6.1](../notebooks/06_markov/01_markov_chain_ltv.ipynb))
- **Informed prior**: A prior centered on related evidence, such as established hotels, a sister brand or an earlier period. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **In-sample check**: A comparison on the same data the model was fitted to (weaker than a holdout check). ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Intention-to-treat (ITT)**: The effect of being assigned a treatment, comparing the groups exactly as they were randomized. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Interrupted time series**: A model of a monthly series with a trend and a step at the date of a change. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Involuntary churn**: A customer whose membership the business ends after failed payments. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Isotonic regression**: A never-decreasing staircase that maps scores to amounts. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))

## K

- **Kaplan-Meier estimator**: Builds the survival curve step by step, multiplying by one minus the share of at-risk customers who leave at each event time. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))

## L

- **Label**: The number a model learns to predict. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Landmark design**: Choosing a fixed date, building features only from what was known by then, and measuring outcomes only after it. ([3.5](../notebooks/03_survival_contractual/05_end_to_end_retention_project.ipynb))
- **Laplace approximation**: Treating the posterior as a bell curve centered at its peak, with its width read from the curvature of the fit. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Lapse**: A renewal lost because its payment failed, not because the customer chose to leave. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Late attribution**: Information on which channel brought an install that reaches the warehouse after the install row was written. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Late entry (left truncation)**: A customer who enters the data partway through their tenure; they cannot be counted as at risk before that. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Leakage**: A feature that secretly uses information from after the prediction date, making a model look better than it can be. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Lever**: A change to churn, price or cost whose effect on value a model can price before you act. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Life-table method**: Estimating retention at each tenure using only customers whose next period is inside the data. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Lift**: A group's mean actual value divided by the overall mean. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Live event**: A scheduled in-game event that changes how players spend while it runs. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Log trick**: Modeling log(spend) and converting predictions back with exp(), which needs a bias correction. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Logistic regression**: A weighted sum of features passed through an S-curve to give a probability. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Log-likelihood**: The log of how probable the observed data are under a fitted model; higher is better, but only comparable on the same data and units. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Log-logistic AFT model**: A survival model whose leaving rate can rise and then fall over tenure. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Lognormal distribution**: A distribution whose logarithm is bell-shaped, which gives a long right tail. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Log-odds**: log(p / (1 − p)), the scale on which logistic models work. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Log-rank test**: A test of whether two or more groups have the same hazard over time. It weights every event time equally, is most powerful when one group's hazard is a constant multiple of the other's, and can miss curves that cross. ([3.2](../notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb))
- **Lorenz (gains) curve**: The share of the actual total collected as you go down a list sorted by prediction. Machine-learning texts call it a gains or Lorenz curve; statisticians call a curve sorted by a different variable a concentration curve. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Lower bound**: A value the truth can only exceed. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))

## M

- **MAE (mean absolute error)**: The average size of the miss per customer. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **MAP (maximum a posteriori)**: The parameter value where the posterior density is highest. It is a single point, not a summary of uncertainty, and its location depends on how the parameters are written. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Margin m(t)**: The profit a customer brings in a period if still active. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Marginal CPI**: The cost of the next install: average CPI divided by (1 minus the spend elasticity). ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Markov assumption**: The next state depends only on the current state, not on the full history. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Master identity**: CLV = Σ S(t) · m(t) · d(t): every model in the course is a way to fill in its three legs. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Maximum likelihood**: Choosing the parameters under which the observed data are most probable. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **MBG/NBD model**: Like BG/NBD, but a customer can also drop out right after the first purchase. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **MCMC**: A sampling method that returns many plausible parameter values, so uncertainty can be measured. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Mean absolute percentage error**: The average size of forecast misses, as a percentage of the actual values. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Member-month panel**: A table with one row per membership and month, carrying revenue, visits and costs. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Mid-year convention**: Discounting each year's money from the middle of that year. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Miss**: A customer not labeled churned who never buys again. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Model risk**: The part of a forecast that depends on which model you picked rather than on the data. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Monotonic**: Order-preserving: a change that keeps "higher stays higher". ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Monte Carlo simulation**: Estimating an average by simulating many random cases and averaging them. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **MSE (mean squared error)**: The average squared miss, which most regressions minimize; it is dominated by the largest values. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Multiple-testing correction**: Adjusting p-values when running several tests, so chance findings are not mistaken for real ones (for example Bonferroni or Holm). ([3.2](../notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb))

## N

- **Negative binomial distribution (NBD)**: The pattern of purchase counts produced by Poisson buyers whose rates follow a gamma distribution. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Negative log-likelihood**: Minus the log of the probability the model gave to what actually happened; used as a training loss ("surprise"). ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Net present value (NPV)**: A sum of future amounts, each converted to today's money. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Net rate**: A price already net of the intermediary's margin, as in wholesale. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Neural network (MLP)**: Stacked weighted sums, each followed by a simple bend, with hidden layers between inputs and outputs. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Noise floor**: The error of the true expected value itself: no model can beat it. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Non-contractual business**: A business where customers simply go quiet, with no cancellation event (retail, e-commerce, hotels). ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Normalized Gini**: The Gini of a model divided by the Gini of perfect-foresight sorting. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Notice period**: The time between asking to cancel and the membership ending. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))

## O

- **Observable value axis**: A value measure the model has not already discounted for risk (such as plan margin or spend run-rate), used in value-vs-risk grids. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **On the books**: Confirmed future bookings already recorded when a forecast is made. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **One-hot encoding**: Turning a category into 0/1 columns, one per category. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **OTA**: An online travel agency that sells a hotel's rooms. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Out-of-time evaluation**: Testing a model on a later period it never saw during training. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Out-of-time validation**: Training at one cutoff date and testing on a later period. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Overlapping axes**: A value axis that already contains the risk axis (such as CLV, which embeds P(alive)), so crossing the two in a quadrant counts the risk twice. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))

## P

- **P(alive)**: A model's probability that a customer has not yet dropped out, given that dropout is never observed directly. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Parameter recovery check**: Simulating from known parameters, refitting, and checking that the estimates scatter around the truth. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Pareto/NBD model**: A BTYD model in which a customer can drop out at any moment in calendar time. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Partial-window check**: Comparing actual and predicted revenue over the part of a cohort's year already observed. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Partner-reported installs**: An ad partner's own install count, usually higher than the studio's own attribution. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Payback period**: The first month in which a new customer's running discounted margin covers what it cost to acquire them. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Penalizer**: The L2 penalty lifetimes adds to the average negative log-likelihood (penalizer_coef times the sum of squared parameters). Its effect depends on the units of the data, so the course sets it to 0 unless a lesson says otherwise and checks the fit instead. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Perfect foresight**: Sorting customers by their actual outcomes: the best ranking possible. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Per-segment model**: A separate model fitted on each segment. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Personal key**: A contact value, such as an email or phone, found on a few profiles of one person; safe to link on. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Placeholder profile**: A generic front-desk profile under which many unrelated stays are recorded. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Poisson distribution**: The standard model for counts of random events at a steady rate. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Poisson process**: Purchases arriving at random moments at a steady average rate. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Poisson regression**: A regression for counts, with the number of customers at risk as the exposure. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Pooled model**: One model fitted on all customers together. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Posterior**: Beliefs about parameters after combining the prior with the data. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Precision (of a list)**: The share of listed customers who turn out positive. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Predictive CLV**: A forecast of future value that exposes levers: a steering wheel. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Predictive interval (band)**: A range covering a stated share of simulated futures, including luck. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Prior**: A starting belief about a parameter, expressed as a distribution and updated by the data. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Prior sensitivity check**: Refitting under different priors to see how much the answer depends on them. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Proportional-hazards assumption**: The Cox model's assumption that each feature multiplies the leaving rate by the same factor at every tenure. ([3.3](../notebooks/03_survival_contractual/03_cox_model_driver_analysis.ipynb))
- **Pull-forward**: A campaign moving a purchase earlier that would have happened anyway. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Purchase frequency**: Orders per year per active customer. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Purchase occasion**: All orders by one customer on one day, counted as a single purchase. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))

## Q

- **QQ plot**: Sorted values plotted against what a reference distribution would give; a straight diagonal means the shape fits. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Quantile**: The amount a customer stays below with a given probability. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))

## R

- **R²**: The share of the variation in the label that a model explains. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Random forest**: Many decision trees, each trained on a random sample, averaged together. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Random holdout**: A random set of customers kept out of training, used for checking. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Randomized test**: Comparing a treated group with a randomly chosen control group: the reliable way to measure a campaign's effect. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Rank correlation**: How closely two orderings agree: 1 means the same order, 0 means no relation. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Ranking vs finance-grade reporting**: Getting the order of customers right, versus getting the totals right. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Rate ratio**: The factor by which an event rate changes, for example after a new process. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Reactivation**: A former customer starting a new membership. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Realized value**: What actually happened, luck included. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Recalibration**: Learning a map from a model's score to an amount on held-out data, to fix its scale. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Recall**: The share of all positives who are on the list. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Recency (t_x)**: In BTYD models, the time of the last purchase measured from the first purchase (not the time since the last purchase). ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Reference level**: The category that every other category of a variable is compared with in a regression. ([3.3](../notebooks/03_survival_contractual/03_cox_model_driver_analysis.ipynb))
- **Relative noise (1 / √N)**: The typical error of a count as a share of the count; it shrinks as groups grow. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Reliability curve**: Average predicted probability plotted against the actual share of positive outcomes, in groups of customers. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Renewal business**: A contractual business where customers can leave only on renewal dates (for example annual policies). ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Repeat rate**: The share of last year's customers who bought again this year. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Residual**: Actual value minus fitted value. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Residual CLV**: The value of an existing customer from today on; past payments are not included. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Restricted mean survival time (RMST)**: The average time a customer stays during the first τ periods: the area under the survival curve up to τ. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Retention**: A customer staying; the retention rate is one minus the churn rate. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Retention lever**: A feature the business can change, read through its hazard ratio (an association, not a proven effect). ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Retransformation bias**: Exponentiating a log-scale prediction gives the typical value (a geometric mean), which sits below the average for skewed data. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Revenue to date**: Everything a customer has paid so far: a fact about the past, not a forecast. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Reward vector**: The value earned per period in each state. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **RFM**: The classic customer summary: recency, frequency and monetary value. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **R-hat**: A check that independent MCMC chains agree; values below 1.01 are wanted. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Right-censoring**: The future of customers still active when the data end is hidden, not zero. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **RMSE**: Like MAE, but large misses count more. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Run-rate**: Past spend per day carried forward as a forecast. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))

## S

- **SaaS**: Software sold as a subscription. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Sandbox receipt**: A test purchase with no store fee; a sign of an internal account. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Schoenfeld residuals**: Residuals used to check whether a feature's effect drifts over time, the standard proportional-hazards check. ([3.4](../notebooks/03_survival_contractual/04_assumptions_validation_and_leakage.ipynb))
- **Season-adjusted clock**: A time scale on which busy months count for more and quiet months for less, still adding up to 12 months a year. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Seasonal index**: Each quarter's (or month's) share of the year, used to split a yearly forecast. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Seasonality**: The regular rise and fall of activity within a year. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Seeded simulation**: A simulation that starts its random generator from a fixed number, so it produces the same data every run. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Segment**: A group of customers who share traits such as trip purpose and booking channel. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Segment check**: Computing aggregate bias inside customer groups, where errors that cancel overall can show up. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Selection bias**: A difference between groups caused by who is in each group, not by what was done to them. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Sensitivity table**: Recomputing a result while moving one assumption at a time, to see which assumptions matter most. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **SHAP value**: One feature's contribution to moving one prediction away from the model's average prediction. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Shared key**: A contact value shared by many people, such as a switchboard number or an agency mailbox; linking on it merges strangers. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Shifted-beta-geometric (sBG) model**: Each customer has a fixed personal chance of leaving at each renewal, and those chances follow a Beta distribution across customers. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Shrinkage**: Pulling a noisy individual estimate toward the population average, less so as the individual's data grow. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Silence threshold**: Declaring churn after N days without an order: an operational rule, not an observation. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Silent dropout**: A customer stops buying for good without telling anyone. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Single-stage model**: One model that outputs one number per customer. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Snapshot**: A table of features and labels built as of one date. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Softplus**: log(1 + e^x): a smooth function that is always positive, used to keep a predicted spread above zero. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Sorting effect**: High-churn customers leave first, so the observed retention rate rises with tenure even though no one's behavior changed. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Spearman rank correlation**: How well the predicted order of customers matches the actual order. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Spend elasticity**: How fast the cost per install rises as daily spend rises. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Spend skew**: The 99th-percentile customer's spend divided by the median customer's. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Staged rollout**: A release that reaches a growing share of users over several days. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Standard error**: How much an estimate would wobble if the data were drawn again. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **State (Markov)**: One of a few groups a customer can be in each period, such as a loyalty tier. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Stationary (steady-rate) assumption**: The assumption that a customer's purchase rate does not change through the year. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Stay**: One reservation or trip: the hotel's purchase occasion. ([4.4](../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb))
- **Store commission**: The share of each in-app purchase the app store keeps, returned when the purchase is refunded. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Stratification**: Giving each group of a variable its own baseline hazard instead of a single hazard ratio. ([3.4](../notebooks/03_survival_contractual/04_assumptions_validation_and_leakage.ipynb))
- **Stress test**: A deliberately pessimistic or extreme scenario reported next to the base case. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Survival curve S(t)**: The share of customers still active t periods after joining. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Survivor counts**: How many members of a cohort are still active after each renewal. ([3.8](../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb))
- **Survivor trap**: Dividing by the members still paying instead of everyone acquired, which describes a loyal survivor rather than a new member. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Survivor-only fitting**: Fitting a BTYD model on currently active customers only, which forges the dropout parameter toward zero. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **Survivorship bias**: Drawing conclusions only from the cases that passed a filter, such as customers who are still active. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))

## T

- **T (customer age)**: Time from a customer's first purchase to the end of the calibration period. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Tail probability**: The chance of spending more than a threshold; for ZILN, p × (1 − Φ((log c − μ) / σ)). ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Tenure**: Time since a customer signed up. ([1.2](../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb))
- **Tenure-standardized comparison**: Comparing rates after reweighting groups to the same mix of tenures. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Time ratio**: The factor by which a feature stretches the timeline in an AFT model. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Time-based backtest**: Fitting on what was known at a past cutoff date and comparing the forecast with what happened next. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Timing convention**: The stated rule for when payments arrive within a period and whether period 0 counts. ([1.1](../notebooks/01_foundations/01_what_clv_is.ipynb))
- **Top-k capture**: The share of the actual total held by the customers a model ranks in its top k%. ([7.1](../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb))
- **Tracking plot**: Expected vs actual cumulative (or weekly) purchases for a whole cohort over time. ([4.3](../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb))
- **Trailing window**: Retraining only on the most recent cohorts. ([case study 6](../case_studies/pixel_forge/solution.ipynb))
- **Transition matrix**: The probabilities of moving from each state to each other state in one period. ([2.1](../notebooks/02_choosing_a_model/01_choosing_a_model.ipynb))
- **Tweedie distribution**: A Poisson number of gamma-sized amounts added together: a point mass at zero plus a skewed positive part. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))
- **Two-part view**: E[CLV] = P(retained) × E[spend | retained]: the chance a customer stays or buys, times the spend if they do. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **Two-stage (hurdle) model**: A model that predicts the chance of buying anything and, separately, the spend if the customer buys, then multiplies the two. ([5.1](../notebooks/05_machine_learning/01_two_stage_ltv.ipynb))

## U

- **Uplift**: The share of would-be-lost customers that a campaign actually saves. ([7.2](../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb))
- **UTC versus business calendar**: Timestamps stored in universal time while the business counts days in its own time zone, so some events land on a different date. ([case study 6](../case_studies/pixel_forge/solution.ipynb))

## V

- **Value at acquisition**: The expected margin of a brand-new customer over a fixed horizon, first purchase included. ([case study 5](../case_studies/harbor_lane_hotels/solution.ipynb))
- **Value at risk (retention)**: The chance a customer leaves soon times what they would bring if they stayed. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))
- **Voluntary churn**: A customer leaving by choice, for example by asking to cancel. ([case study 4](../case_studies/fernhill_fitness/solution.ipynb))

## W

- **Weibull distribution**: A flexible time-to-event curve with a shape (does the leaving rate fall or rise over time?) and a scale. ([3.7](../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb))
- **Whale**: A customer whose spend is far above the rest. The threshold is set per business: lesson 5.2 uses more than $500 in a year, case study 6 at least $100 on days 8 to 365. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Windowed feature**: A count or sum over a fixed recent window, such as the last 365 days before the cutoff. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))

## X

- **XGBoost**: A popular gradient-boosting library: many small decision trees, each correcting the previous ones. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))

## Z

- **Zero-inflated lognormal (ZILN)**: A distribution where spend is exactly zero with probability 1 − p, and lognormal otherwise. ([5.2](../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb))
- **Zero-inflation**: Far more exact zeros than a smooth distribution would produce. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
- **ZILN loss**: A training loss for one network that outputs both a probability of spending and a lognormal spend distribution. ([1.3](../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb))
