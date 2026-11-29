# Case study 6. Pixel Forge: a mobile game

A client brief, a warehouse export and a worked solution. You get the data of a small free-to-play
game studio, five questions its managers need answered, and the rules for judging an answer. Try the
questions yourself first; then compare with [the worked solution](solution.ipynb).

> **The data are synthetic.** They were generated to behave like a real company's data export, including
> its flaws; the generator is not published, so you cannot peek at the answer.

## The client

Pixel Forge is a small studio with one free-to-play puzzle game on iOS and Android, played worldwide.
Installing is free. The game earns money in two ways:

- **In-app purchases (IAP)**: gem packs and bundles sold through the app stores. The store keeps a
  commission on every sale and returns it when a purchase is refunded.
- **Ads**: rewarded and interstitial ads served by an ad mediation partner, which reports the revenue
  per player and day. Players who never pay still bring ad revenue.

New players come from seven **acquisition channels**: organic installs (store browsing, featuring, word
of mouth), three paid ad networks (called A, B and C here), search ads bought in the app stores, small
creators paid a weekly fee to show the game (the influencer channel), and a cross-promotion exchange
with partner studios, invoiced monthly. An attribution provider decides which channel brought each
install.

The studio's analytics warehouse stores every timestamp in UTC. The studio itself works in Pacific time
(America/Los_Angeles): install cohorts, live events, release dates and marketing spend dates all follow
the Pacific calendar.

## The questions

1. **Early value.** Seven days after an install, how much net revenue will the player bring on days 8
   to 365? Compare a simple heuristic, a two-stage model and a ZILN network, with ranking metrics and
   with money metrics, on an out-of-time test. Only cohorts that have completed 365 days can supply
   labels.
2. **The update.** Version 2.0.0, released in February 2025, changed the first week of the game and the
   ads. What does that do to a model trained on 2024 players when it scores 2025 players, and what
   should the studio do about it?
3. **Channels.** For each channel: what does an install cost, how long does it take to pay that cost
   back, and what is the 365-day value against the cost (CLV:CAC), including for the 2025 cohorts whose
   year is not over? Where should next quarter's marketing budget go?
4. **Whales.** From the first week alone, which players are likely to become whales, and how precise is
   such a list?
5. **Next quarter.** How much net revenue will the players already in the game bring in the first
   quarter of 2026? Show how well the method would have done on past quarters.

## The extract

| | |
|---|---|
| Players | everyone who installed between 1 January 2024 and 30 June 2025, in Pacific time |
| Activity, purchases, ad revenue | from each install up to the extract date |
| Extract date | 31 December 2025: every event with a UTC timestamp before 2026-01-01 00:00 UTC |
| Marketing spend | the spend behind the same install period |
| Calendars | the release notes and the live-event calendar, including the events planned for early 2026 |
| Money | US dollars |
| Personal data | none: player ids are random, and the only location is the country |

The warehouse may contain internal accounts (the QA team plays production builds). The studio keeps no
list of them, and they must be excluded from every analysis.

## Data dictionary

All files are in [`data/`](data/). CSV files have a header row; `.csv.gz` files are gzip-compressed CSV
that pandas reads directly. An empty field means the value is missing.

### `installs.csv.gz`: one row per install (54,620 rows)

| Column | Type | Meaning |
|---|---|---|
| `player_id` | text, 16 hex characters | the player; key of this table and of every player-level table |
| `install_ts_utc` | timestamp, ISO 8601, UTC | the moment of the first launch |
| `platform` | `iOS` or `Android` | |
| `app_version` | text | the game version the player installed (see `app_releases.csv`) |
| `os_version` | text | operating system version (`17.4` style on iOS, the major version on Android); empty when not reported |
| `device_tier` | `low`, `mid`, `high` | device performance class; empty when not reported |
| `device_memory_gb` | integer | device memory in GB; empty when not reported |
| `country_code` | ISO 3166-1 alpha-2 | country at install |
| `country_tier` | 1, 2 or 3 | the studio's market tiers (table below) |
| `channel` | text | acquisition channel as known when the row was written: `organic`, `ad_network_a`, `ad_network_b`, `ad_network_c`, `store_search_ads`, `influencer`, `cross_promo` |
| `campaign_id` | text | campaign within the channel; empty for organic installs |

| Tier | Countries |
|---|---|
| 1 | US, GB, DE, CA, AU, FR, JP, KR, NL, SE |
| 2 | BR, MX, TR, PL, ES, IT, SA, AE, AR, CL |
| 3 | IN, ID, PH, VN, TH, EG, PK, NG, CO, MY |

### `attribution_late.csv`: attribution results that arrived late (1,912 rows)

Some attribution results reach the warehouse after the install row was written. When a player has a
row here, it is the attribution provider's final answer and replaces `channel` and `campaign_id` in
`installs.csv.gz`.

| Column | Type | Meaning |
|---|---|---|
| `player_id` | text | the player |
| `received_ts_utc` | timestamp, UTC | when the result arrived |
| `channel`, `campaign_id` | text | the final attribution |

### `activity_daily.csv.gz`: one row per player and day with any play (822,382 rows)

The warehouse aggregates activity by **UTC calendar day**. A row should be unique by
(`player_id`, `activity_date`). Days without play have no row.

| Column | Type | Meaning |
|---|---|---|
| `player_id` | text | the player |
| `activity_date` | date, UTC | the calendar day of the activity |
| `sessions` | integer | sessions started that day |
| `minutes_played` | integer | minutes in the game |
| `levels_completed` | integer | puzzle levels completed |
| `social_actions` | integer | friend invites, gifts and chat messages sent |
| `ad_impressions` | integer | ads shown |
| `ad_revenue_usd` | decimal, USD | ad revenue estimated by the mediation partner (no store commission applies) |

### `purchases.csv.gz`: one row per store event (14,907 rows)

| Column | Type | Meaning |
|---|---|---|
| `transaction_id` | text | the store's transaction id; refunds carry the id of the purchase plus `-RF` |
| `player_id` | text | the player |
| `event_ts_utc` | timestamp, UTC | when the store recorded the event |
| `event_type` | `purchase` or `refund` | |
| `sku` | text | `gems_tiny`, `gems_small`, `gems_medium`, `gems_large`, `gems_huge`, `gems_mega`, `event_bundle`, `starter_pack` |
| `price_usd_gross` | decimal, USD | what the player paid, converted to dollars (prices differ by country); negative for refunds |
| `store_fee_usd` | decimal, USD | the app store's commission; negative for refunds, when the store returns it |
| `net_usd` | decimal, USD | `price_usd_gross − store_fee_usd`: what Pixel Forge receives |
| `refund_of` | text | for refunds, the `transaction_id` of the purchase being refunded; empty otherwise |

### `ua_spend.csv`: marketing spend (5,575 rows)

| Column | Type | Meaning |
|---|---|---|
| `date` | date, Pacific | ad networks and store search ads: the day of the spend; influencer: the Monday of the week the fee covers; cross-promotion: the invoice date |
| `channel`, `campaign_id` | text | as in `installs.csv.gz` (one campaign per influencer creator) |
| `spend_usd` | decimal, USD | spend for the row |
| `network_installs` | integer | the installs the partner itself reports for the row; empty for influencers |

### `live_events.csv`: the live-event calendar (12 rows)

`event_name`, `start_date`, `end_date`: Pacific calendar dates, both days included. Events are planned
months ahead; the file includes the events scheduled for early 2026.

### `app_releases.csv`: release notes (12 rows)

`version`, `release_date` (Pacific), `ios_rollout`, `android_rollout` (Android releases reach players
gradually), `notes`.

## Definitions and evaluation rules

- **Day numbers.** Day 1 is the UTC calendar date of the install; the first week is days 1 to 7. Each
  activity row and each purchase or refund takes the day number of its UTC calendar date.
- **Net revenue** is `net_usd` summed over purchases and refunds (refunds are negative and count on the
  UTC day they are recorded), plus `ad_revenue_usd`. No other costs and no discounting within the first
  year.
- **Question 1 target**: net revenue on days 8 to 365. A label is complete only for players whose day 365
  is on or before 31 December 2025. Features may use days 1 to 7 only, plus facts the studio knows in
  advance, such as the event calendar; a late attribution result counts only from the moment it arrives. Evaluate out of time: test on install cohorts later than the ones
  you train on. Report the **normalized Gini** and the **top-1% and top-10% capture** for ranking, the
  **aggregate bias** for money, with bootstrap intervals.
- **Cohorts** are defined by the Pacific install date; H1 is January to June, H2 July to December.
- **Channel economics.** CPI (cost per install, here the customer acquisition cost) = spend / installs
  attributed to the channel, for installs in the same period. 365-day value = average net revenue per
  install on days 1 to 365. CLV:CAC = 365-day value / CPI. Payback day = the first day since install on
  which cumulative net revenue per install reaches the CPI.
- **Whale**: a player whose net purchase revenue on days 8 to 365 is \$100 or more.
- **Question 5 target**: net revenue from the players in this extract on the UTC calendar days from
  1 January to 31 March 2026 (ad revenue exists only by UTC day, so finance accepts UTC days here).
  Backtest the method on at least one past quarter and report its aggregate bias.

## What a good answer contains

- **An audit before any model**: the problems you found in the export, and what you decided about each.
- **For each question**: the method, the answer, and a check of the answer on data the method did not
  see. Where a check is impossible yet (some 2025 labels will only be complete in 2026), say so and say
  how you would monitor it.
- **Uncertainty**: intervals, not totals to the dollar; and the assumptions that would move them.
- **Recommendations** the studio can act on next quarter, and the limitations that could change them.

## Lessons to use

| Lesson | For |
|---|---|
| [1.1 What customer lifetime value is](../../notebooks/01_foundations/01_what_clv_is.ipynb) | CAC, CLV:CAC and payback |
| [1.2 Descriptive LTV and the spreadsheet formulas](../../notebooks/01_foundations/02_descriptive_ltv_and_heuristics.ipynb) | cohort revenue curves, heuristics |
| [1.3 Why naive regression breaks](../../notebooks/01_foundations/03_why_naive_regression_breaks.ipynb) | censored labels, zeros and heavy tails |
| [5.1 Two-stage (hurdle) LTV models](../../notebooks/05_machine_learning/01_two_stage_ltv.ipynb) | the two-stage model, smearing, ranking metrics |
| [5.2 Deep LTV with the zero-inflated lognormal loss](../../notebooks/05_machine_learning/02_ziln_deep_ltv.ipynb) | the ZILN network and whale probabilities |
| [7.1 Evaluating CLV: ranking versus finance-grade accuracy](../../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) | out-of-time tests, recalibration, bootstrap intervals |
| [7.2 The CLV playbook](../../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb) | running a project from a new dataset to decisions |

## The worked solution

[`solution.ipynb`](solution.ipynb) answers the five questions, saved with its outputs. To run it again,
from this folder:

```bash
../../.venv/bin/python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=clv-course --ExecutePreprocessor.timeout=900 solution.ipynb
```

It runs in about a minute on a laptop CPU and writes its scores and key estimates to `outputs/` (not
committed).
