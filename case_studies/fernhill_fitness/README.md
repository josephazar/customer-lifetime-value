# Case study 4. Fernhill Fitness: a subscription business

Fernhill Fitness is a fictional chain of eight gyms. It has sent us an export of its member, billing, visit and
marketing systems and six questions about what its members are worth. This page is the client brief: the business,
the questions, the rules of the exercise and a complete data dictionary. Try the questions yourself first; a worked
solution is in [solution.ipynb](solution.ipynb).

> **The data are synthetic.** They were generated to behave like a real company's data export, including its flaws; the
> generator is not published, so you cannot peek at the answer.

## The business

- **Clubs.** Eight clubs (FH01 to FH08). Two of them opened during the period covered by the extract.
- **Plans.** Three monthly plans (Basic, Plus, Premium) and a prepaid Annual plan with the same access as Plus.
  Monthly plans are sold at a standard rate, a student rate (Basic and Plus only) and a corporate rate for employees of
  partner companies. Prices are in `price_list.csv`.
- **Billing.** Monthly members are billed on the same day every month, starting on the day they join. Annual members
  pay a year in advance and renew automatically on each anniversary unless they cancel. Most new members also pay a
  joining fee; some promotions waive it.
- **Leaving and coming back.** Members can cancel, subject to the club's notice terms. The club ends a membership
  when payments keep failing. New members can cancel within 14 days for a full refund (the cooling-off period).
  Members can freeze a monthly membership for one to three months and pay a small freeze fee instead. Former members
  can rejoin later under the same member number.
- **Costs.** Serving a member costs money: card fees on every payment, a cost per visit (towels, cleaning, utilities,
  equipment wear), a monthly admin cost per member and a one-off onboarding cost. The values are in `costs.csv`.

### Two events the client wants evaluated

1. **The 2024 price increase.** On 2023-11-15 members on monthly plans were told that their price would rise by about
   10% from their first bill on or after 2024-01-01.
2. **The 2025 payment change.** On 2025-03-01 the club replaced its process for retrying failed card payments (often
   called *dunning*): more retries spread over more days, payment reminders, and a service that updates expired cards.
   It comes with a monthly platform fee (see `costs.csv`).

## The questions

1. **What is a new member worth?** Estimate the 36-month customer lifetime value (CLV) of a new member, on margin, with
   a 10% annual discount rate, by acquisition channel and by plan. Then compute the acquisition cost (CAC), CLV:CAC
   and payback period of each channel. Where should next year's marketing budget go?
2. **Annual versus monthly plans.** Model annual renewals in discrete time (shifted-beta-geometric) and the monthly
   plans in continuous time (Kaplan-Meier, Cox, Weibull AFT, restricted mean survival time). Which plan is worth more
   per member, and why?
3. **Involuntary churn.** Treat payment failure as a separate (competing) reason for leaving. What was the March 2025
   payment change worth, and what is it worth per year going forward? Say clearly what a before-and-after
   comparison can and cannot prove.
4. **The 2024 price increase.** Did it pay off for the members who were already here, counting the extra revenue
   against the value lost to extra cancellations? Use careful causal language.
5. **Who should the retention team call this month?** Rank the active members by value at risk, using correctly
   conditioned forward survival, `S(age + Δ) / S(age)`, and their recent visits. Show with a backtest that the ranking
   works.
6. **A finance-grade forecast.** Forecast the revenue that today's members will bring over the next 12 months. Backtest
   the method on the holdout period and report its aggregate bias.

## Rules of the exercise

- **Extract date:** 2025-12-31. The extract holds every member whose *first* membership started between 2021-01-01
  and 2025-06-30, with their full history up to the extract date, including any later memberships. Members who first
  joined before 2021 or after June 2025 are not in it. Marketing spend covers January 2021 to June 2025.
- **Holdout:** treat 2025-07-01 to 2025-12-31 as the holdout. Fit every model on data up to 2025-06-30, test it on
  those six months, and only then refit on all the data for the final answers.
- **Finance conventions:** value is margin, not revenue; the discount rate is 10% a year; the CLV horizon is 36
  months. State your timing convention (when a payment arrives, and whether the first one is discounted).
- **Currency:** all amounts are US dollars.

## What a good answer contains

- **A data audit before any model.** Every real export has problems. Find them, show the evidence, and state what you
  decided to do about each one.
- **Numbers that come from code.** Every figure you quote should be printed by your analysis.
- **Validation on the holdout** for every question that can be validated, with the comparison shown, not asserted.
- **Margin, discounting and timing** handled as in [lesson 1.1](../../notebooks/01_foundations/01_what_clv_is.ipynb).
- **Uncertainty.** Intervals or ranges where the answer depends on noise or on an assumption the data cannot check
  (for example, survival past the last observed month).
- **Careful causal language.** Questions 3 and 4 have no control experiment. Say what your design rules out and what it
  does not.
- **Recommendations** the client can act on, and a list of what you would check with the client before relying on them.

## Lessons that apply

| Topic | Lessons |
|---|---|
| CLV on margin, discounting, CAC, CLV:CAC, payback | [1.1](../../notebooks/01_foundations/01_what_clv_is.ipynb), [1.2](../../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb) |
| Censoring, Kaplan-Meier, comparing groups | [3.1](../../notebooks/03_survival_contractual/01_what_is_survival_analysis.ipynb), [3.2](../../notebooks/03_survival_contractual/02_kaplan_meier_and_log_rank.ipynb) |
| Cox model, hazard ratios, proportional hazards | [3.3](../../notebooks/03_survival_contractual/03_cox_model_driver_analysis.ipynb), [3.4](../../notebooks/03_survival_contractual/04_assumptions_validation_and_leakage.ipynb) |
| Landmarks, time-based splits, risk lists | [3.5](../../notebooks/03_survival_contractual/05_end_to_end_retention_project.ipynb) |
| Scoring active members: `S(age + Δ) / S(age)` | [3.6](../../notebooks/03_survival_contractual/06_age_conditioned_forward_survival_scoring.ipynb) |
| RMST, Weibull and other AFT models, survival-based CLV | [3.7](../../notebooks/03_survival_contractual/07_from_survival_curves_to_clv.ipynb) |
| Annual renewals: the shifted-beta-geometric model | [3.8](../../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb) |
| Ranking versus finance-grade accuracy, aggregate bias | [7.1](../../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) |
| A procedure for a new dataset | [7.2](../../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) |

Terms are defined in plain words in the [glossary](../../docs/glossary.md).

## Data dictionary

All files are in [data/](data/). Large tables are gzip-compressed CSV; `pandas.read_csv` reads them directly. Dates are
`YYYY-MM-DD`, months `YYYY-MM`. Empty cells are missing values.

| File | Rows | One row per |
|---|---|---|
| `clubs.csv` | 8 | club |
| `members.csv.gz` | 39,144 | member |
| `memberships.csv.gz` | 41,430 | membership (a member can have several over time) |
| `freezes.csv` | 6,940 | freeze of a membership |
| `invoices.csv.gz` | 659,462 | billing line (a charge or a refund) |
| `visits_monthly.csv.gz` | 718,385 | member, club and month with at least one check-in |
| `marketing_spend.csv` | 378 | month and channel |
| `price_list.csv` | 18 | price and the dates it applied |
| `costs.csv` | 15 | cost item and the dates it applied |

How the tables connect: `member_id` links members, memberships, invoices, freezes and visits; `membership_id` links
memberships, invoices and freezes; `club_id` links to `clubs.csv`.

### `clubs.csv`

| Column | Meaning |
|---|---|
| `club_id` | club code, FH01 to FH08 (key) |
| `club_name` | the club's name |
| `area` | part of town |
| `opened_date` | the date the club opened |

### `members.csv.gz`

| Column | Meaning |
|---|---|
| `member_id` | member number (key); it stays the same if the member leaves and rejoins |
| `created_date` | the date the member record was created: the start of their first membership |
| `home_club_id` | the club of the member's first membership |
| `birth_year` | year of birth, as entered at sign-up |
| `distance_band` | distance from the member's home postcode to their home club: `0-2 km`, `2-5 km`, `5-10 km`, `10+ km` |
| `acquisition_channel` | how the member first found Fernhill, as recorded at sign-up: `referral` (introduced by a member), `paid_social`, `paid_search`, `walk_in` (came to a club; includes local events and flyers), `corporate` (a partner employer), `deal_site` (an online deals website); empty when not recorded |

### `memberships.csv.gz`

| Column | Meaning |
|---|---|
| `membership_id` | membership number (key) |
| `member_id` | the member (links to `members`) |
| `club_id` | the club the membership was sold at |
| `plan_code` | `BASIC`, `PLUS`, `PREMIUM` or `ANNUAL` |
| `rate_type` | `standard`, `student` or `corporate` |
| `billing_cycle` | `monthly` or `annual` |
| `promo_code` | the offer applied at sign-up: `HALF1` (deals website: first month at half price, no joining fee), `REFER` (referred member: no joining fee), `NEWYEAR` (January offer: no joining fee), `CORP` (corporate partnership: no joining fee), `REJOIN` (returning member: reduced joining fee), `INT100` (internal use: 100% discount); empty when none |
| `start_date` | the first day of the membership (its first bill) |
| `end_date` | the last day of the membership; for a membership with a cancellation pending on the extract date, its scheduled last day; empty while active |
| `cancel_request_date` | the date the member asked to cancel; empty if they never did |
| `end_reason` | why the membership ended: `member_request` (the member cancelled), `payment_failure` (ended by the club after failed payments), `cooling_off` (cancelled within 14 days and refunded), `admin_close` (closed by staff); empty while active. Records closed before mid-2022 were migrated from the club's previous system |

### `freezes.csv`

| Column | Meaning |
|---|---|
| `freeze_id` | freeze number (key) |
| `membership_id`, `member_id` | the membership and member frozen |
| `freeze_start`, `freeze_end` | first and last day of the freeze; the member pays the freeze fee instead of the membership fee and cannot use the clubs |
| `freeze_months` | length of the freeze in months (1 to 3) |

### `invoices.csv.gz`

| Column | Meaning |
|---|---|
| `invoice_id` | billing line number (key) |
| `member_id`, `membership_id`, `club_id` | who was billed, for which membership, at which club |
| `invoice_date` | the date the bill was raised; for a refund, the date it was paid out |
| `line_type` | `membership_fee` (monthly fee), `annual_fee`, `freeze_fee`, `joining_fee` or `refund` |
| `list_price` | the price before any discount, USD (empty for refunds) |
| `discount` | the discount applied, USD (empty for refunds) |
| `amount_due` | what the member owed, USD; negative for refunds |
| `payment_status` | `paid` (collected on the first attempt), `paid_after_retry` (collected after one or more retries), `failed` (not collected after every retry), `waived` (nothing was due) or `refunded` (a refund line) |
| `attempts` | number of attempts to charge the card (empty for refunds) |
| `amount_collected` | what was actually collected, USD; 0 if the payment failed, negative for refunds |
| `related_invoice_id` | for a refund, the invoice it refunds |
| `refund_reason` | for a refund: `cooling_off`, `dispute` or `billing_correction` |

### `visits_monthly.csv.gz`

| Column | Meaning |
|---|---|
| `member_id` | the member |
| `club_id` | the club of the member's membership in that month |
| `month` | calendar month, `YYYY-MM` |
| `visits` | check-ins at any Fernhill club that month (from the door system) |

### `marketing_spend.csv`

| Column | Meaning |
|---|---|
| `month` | calendar month, `YYYY-MM` |
| `channel` | the six acquisition channels, plus `brand` (campaigns not tied to one channel) |
| `spend_usd` | marketing spend in the month, USD |

### `price_list.csv`

| Column | Meaning |
|---|---|
| `plan_code` | a plan, or a fee: `JOINING_FEE`, `REJOIN_FEE`, `FREEZE_FEE` |
| `rate_type` | `standard`, `student`, `corporate`, or `all` |
| `billing_cycle` | `monthly`, `annual` or `one_off` |
| `price_usd` | the price, USD (per month, per year or once) |
| `effective_from`, `effective_to` | the dates the price applied; an empty `effective_to` means it is still in force |

### `costs.csv`

| Column | Meaning |
|---|---|
| `cost_item` | `visit_cost` (cost of one check-in, by plan), `member_admin` (software, insurance and access card, per member per month), `onboarding` (key fob and induction, per new membership), `card_fee_pct` and `card_fee_fixed` (the card processor's fee on each successful payment: a share of the amount plus a fixed fee), `retry_fee` (per extra charge attempt), `dunning_platform` (the payment-recovery service, per month, for the whole chain) |
| `applies_to` | the plan it applies to, `all`, or `chain` |
| `unit` | what the value is per |
| `value_usd` | the cost, USD (or a share, for `card_fee_pct`) |
| `effective_from`, `effective_to` | the dates the cost applied; an empty `effective_to` means it is still in force |
