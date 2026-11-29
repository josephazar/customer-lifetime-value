"""Build the EDA notebook for the Dunnhumby case study.

Writes `00_EDA_and_Business_Problem.ipynb` in the dunnhumby/ folder and, unless
--no-execute is given, executes it in place so the outputs are embedded. The
notebook is generated only from this file, so edit the cells here, not in the
notebook.

The notebook walks a reader who has never seen this case study through:
    - the business problem (why customer survival matters)
    - the dataset (schema, scope, relationships)
    - exploratory analysis (frequency, gaps, departments, demographics, promotions)
    - the plan of attack (landmark analysis, pipeline stages)

No raw rows are displayed: dunnhumby's terms do not allow redistribution, so
the notebook shows schemas (columns, types, counts, ranges) and aggregates.

Run from case_studies/dunnhumby/ after the pipeline (scripts 00..09), because a
few cells read the committed artifacts:
    ../../.venv/bin/python build_eda_notebook.py --kernel clv-course
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "00_EDA_and_Business_Problem.ipynb"
PORTABLE_KERNELSPEC = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}


# ----------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------

CELLS = []


def md(text: str):
    CELLS.append(new_markdown_cell(text))


def code(src: str):
    CELLS.append(new_code_cell(src))


md("""# The Complete Journey: Business Problem, Data, and Plan of Attack

*Customer survival analysis on the Dunnhumby dataset*

This notebook is the front door to the Dunnhumby survival-analysis pipeline. It is written for a reader who has never opened the case study before. By the end you should understand:

1. **The business problem**: why churn prediction in retail matters and what question we are actually answering.
2. **The dataset**: what dunnhumby published, how the tables fit together, and why this data is richer than most public retail datasets.
3. **What the data show**: what an EDA of 2.6M transactions reveals about how households shop.
4. **The plan of attack**: the pipeline stages, where they live in the repo, and why they are structured the way they are.

If you just want the headline numbers, skip to [README.md](README.md). If you want to understand *why* the pipeline looks the way it does (and which methodology traps it avoids), read on; then see the [survival field guide](../../docs/survival_field_guide.md).

The raw files are not redistributed (dunnhumby's terms do not allow it), so this notebook shows schemas and aggregates, never raw rows.""")


md("""## 1. The business problem

### Why survival analysis, not classification

Most churn projects frame the task as binary classification: *will customer X churn in the next N days?* That works, but it throws away information. We usually want to know **when** someone is likely to leave (tomorrow, next month, next quarter), because the right marketing action for an at-risk customer depends on how imminent the risk is.

**Customer survival analysis** recasts the problem in the vocabulary of medical survival studies:

| Medical concept | Customer analogue |
|---|---|
| Patient enrollment | First purchase |
| Time-to-event | Days from the reference point (here the DAY 500 landmark) until the household's *terminal lapse* begins: its last basket in the data plus 14 days, counted only when that last basket is more than 14 days before the end of the data (DAY 711) |
| Censored observation | A household with a basket in the last 14 days of the data (DAY 697 to 711): no terminal lapse has been seen |
| Survival function *S(t)* | Probability that the terminal lapse has not begun *t* days after the reference point. Because the lapse is judged on DAY 711, this means the household still buys at some point after DAY 500 + *t* − 14, before the data end; it is not the probability of shopping during the next *t* days |
| Hazard | Instantaneous risk of the terminal lapse beginning at time *t* |

Concretely, for a grocery retailer we care about three outputs:

1. **A per-household risk score**: who is on the verge of walking away?
2. **A conditional survival curve**: "given that this household shopped in the 14 days up to DAY 500, what is the probability that its terminal lapse has not begun by DAY 530, DAY 560, DAY 590?" In plain terms: the probability that it still buys at some point after DAY 516, DAY 546 or DAY 576, before the data end.
3. **A CLV estimate**: how much will each household spend over the next six months?

### Why Dunnhumby

The Dunnhumby "The Complete Journey" dataset is unusually rich for a public retail panel:

- **Household-level identity** across two years (many public datasets only have sessions or anonymous transactions).
- **Promotional exposure**: we know which campaigns reached which household and which coupons they redeemed.
- **Demographic overlay** on 32% of households (age, income, household size, kids).
- **Product hierarchy** (department, commodity, brand, private-label flag).

That richness lets us build features that Online Retail II cannot support (coupon redemption, department concentration, campaign-type mix).""")


md("""## 2. The dataset at a glance

Eight CSV files; the cell below prints each file's size, row count and first columns. The pipeline reads six of them. The largest, `causal_data.csv` (product x store x week display and mailer records), is not used, and neither is `coupon.csv`; this notebook only lists their schemas.

| File | Grain | Role |
|---|---|---|
| `transaction_data.csv` | One line item | Every basket scan |
| `product.csv` | One product | Department / commodity / brand / private label |
| `hh_demographic.csv` | One household | Age, income, household composition, kids |
| `campaign_desc.csv` | One campaign | Campaign type (A/B/C) + active window |
| `campaign_table.csv` | Household x campaign | Which household received which campaign |
| `coupon.csv` | Coupon x product | Which coupons apply to which products, inside which campaign (not used here) |
| `coupon_redempt.csv` | Redemption event | Households that redeemed a coupon, and when |
| `causal_data.csv` | Product x store x week | In-store display and mailer flags (not used here) |""")


code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 110
plt.rcParams['figure.figsize'] = (9, 4.5)

from pathlib import Path
DATA = Path('../../data/raw/dunnhumby')
ARTIFACTS = Path('artifacts')
assert DATA.exists(), 'Data folder not found: see data/README.md'
print('Data folder found (expected at data/raw/dunnhumby in the repository root)')""")


code("""# Size, row count and the first column names of each file (no row values)
files = [
    'transaction_data.csv', 'product.csv', 'hh_demographic.csv',
    'campaign_desc.csv', 'campaign_table.csv', 'coupon.csv',
    'coupon_redempt.csv', 'causal_data.csv',
]
total_mb = 0.0
for f in files:
    cols = pd.read_csv(DATA / f, nrows=0).columns
    with open(DATA / f) as fh:
        n = sum(1 for _ in fh) - 1
    mb = (DATA / f).stat().st_size / 1e6
    total_mb += mb
    print(f'{f:24s} {mb:8.2f} MB  rows={n:>11,d}  cols={len(cols):2d}  first columns: {list(cols)[:4]}')
print(f'{len(files)} files, {total_mb:,.0f} MB in total')""")


md("""### The central fact table

`transaction_data.csv` is the spine. Every other file is either a lookup against it or an auxiliary attribute.

```
transaction_data   --(household_key)-->  hh_demographic
                   --(PRODUCT_ID)----->  product
                   --(household_key)-->  campaign_table --(CAMPAIGN)--> campaign_desc
                                                        --(CAMPAIGN)--> coupon --(COUPON_UPC)--> coupon_redempt
```

One quirk: **`DAY` is an integer 1..711**, not a date. Dunnhumby anonymized the real dates (a two-year window for a US grocery chain). For most analyses we treat `DAY` as a relative day number. For libraries like `lifetimes` that need real datetimes, we synthesize one: `DAY = 1 -> 2017-01-01`.

The next cell shows the schema of the transaction table: each column's type, how many values are missing, how many distinct values it has, and its range.""")


code("""tx_raw = pd.read_csv(DATA / 'transaction_data.csv')
print(f'rows = {len(tx_raw):,}    households = {tx_raw["household_key"].nunique():,}')
schema = pd.DataFrame({
    'dtype': tx_raw.dtypes.astype(str),
    'missing': tx_raw.isna().sum(),
    'distinct': tx_raw.nunique(),
    'min': tx_raw.min(numeric_only=True).map('{:,.2f}'.format),
    'max': tx_raw.max(numeric_only=True).map('{:,.2f}'.format),
})
schema""")


code("""# Standard cleaning pass:
#   * drop returns (non-positive QUANTITY) and zero-value lines
#   * synthesize a datetime column for lifetimes compatibility
SYNTHETIC_EPOCH = pd.Timestamp('2017-01-01')
tx = tx_raw[(tx_raw['QUANTITY'] > 0) & (tx_raw['SALES_VALUE'] > 0)].copy()
tx['INVOICE_DATE'] = SYNTHETIC_EPOCH + pd.to_timedelta(tx['DAY'] - 1, unit='D')
print(f'Kept {len(tx):,} / {len(tx_raw):,} rows ({len(tx) / len(tx_raw) * 100:.1f}%)')
print(f'Span: {tx["INVOICE_DATE"].min().date()} to {tx["INVOICE_DATE"].max().date()}  ({tx["DAY"].max()} days)')""")


md("""## 3. Exploratory data analysis

### 3.1 How often do households shop?

The first exploratory question for a **survival analysis of grocery shoppers** is: *how dense is the purchase cadence?* The answer sets both the natural time unit of the model and the threshold for calling someone "churned".""")


code("""# Basket = one (household_key, BASKET_ID). Count baskets per household.
baskets = (tx.groupby(['household_key', 'BASKET_ID'], as_index=False)
             .agg(DAY=('DAY', 'first'), SALES_VALUE=('SALES_VALUE', 'sum')))
basket_counts = baskets.groupby('household_key').size()

print(f'Baskets: {len(baskets):,}')
print(f'Baskets per household: min: {basket_counts.min()}  p25: {basket_counts.quantile(.25):.0f}'
      f'  median: {basket_counts.median():.0f}  p75: {basket_counts.quantile(.75):.0f}'
      f'  max: {basket_counts.max()}')
print(f'One-timer households (exactly 1 basket): {(basket_counts == 1).sum()}')""")


code("""fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(basket_counts, bins=60, color='#3b82f6', edgecolor='white')
ax.axvline(basket_counts.median(), color='red', linestyle='--', label=f'median = {basket_counts.median():.0f}')
ax.axvline(basket_counts.mean(), color='orange', linestyle='--', label=f'mean = {basket_counts.mean():.0f}')
ax.set_xlabel('Baskets per household over 711 days')
ax.set_ylabel('Number of households')
ax.set_title('How many times does each household shop?')
ax.legend()
plt.tight_layout(); plt.show()""")


md("""**What we learn.** Half the households shop more than 78 times over two years, a quarter shop more than 142 times, and the most frequent shopper returns 1,298 times: roughly twice a day. Only **three** households are one-timers. This shape has two consequences for the analysis:

1. **A one-time-buyer conversion model, as used for Online Retail II ("will the one-timer come back?"), is not the right question here.** There is essentially no positive class. Stage 5 asks something the data support instead: *given a household's first 90 days, will it be inactive at the end of the window?*
2. **The churn threshold needs to be calibrated to this cadence.** Online Retail II uses a 45-day inactivity window (its Kneedle elbow is 43 days). That would be far too loose for weekly grocery shoppers.

### 3.2 The gap distribution: calibrating the churn window

A candidate threshold comes from the inter-basket gap distribution. If the *typical* gap is a week, a 45-day window is far too loose; something in the 14 to 21-day range is more plausible.""")


code("""bb = baskets.sort_values(['household_key', 'DAY'])[['household_key', 'BASKET_ID', 'DAY']].drop_duplicates(['household_key', 'BASKET_ID'])
bb['prev_day'] = bb.groupby('household_key')['DAY'].shift(1)
bb['gap'] = bb['DAY'] - bb['prev_day']
gaps = bb['gap'].dropna()
print(f'Observed gaps: {len(gaps):,}')
for q in [0.50, 0.75, 0.90, 0.95, 0.99]:
    print(f'  p{int(q * 100):2d}:  {gaps.quantile(q):.0f} days')
print(f'   max: {int(gaps.max())} days')
print(f'Share of gaps of 14 days or less: {(gaps <= 14).mean():.1%}')""")


code("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

ax1.hist(gaps.clip(upper=60), bins=60, color='#10b981', edgecolor='white')
ax1.axvline(gaps.median(), color='red', linestyle='--', label=f'median = {gaps.median():.0f}d')
ax1.set_xlabel('Days between consecutive baskets (clipped at 60)')
ax1.set_ylabel('Count')
ax1.set_title('Histogram: inter-basket gaps')
ax1.legend()

max_d = 90
x = np.arange(1, max_d + 1)
cdf = np.array([(gaps <= d).mean() for d in x])
ax2.plot(x, cdf, color='#3b82f6', lw=2)
for threshold, c in [(7, '#10b981'), (14, '#ef4444'), (30, '#f59e0b'), (45, '#6b7280')]:
    p = (gaps <= threshold).mean()
    ax2.axvline(threshold, color=c, linestyle='--', alpha=0.6,
                label=f'{threshold}d covers {p * 100:.0f}% of gaps')
ax2.set_xlabel('Gap in days')
ax2.set_ylabel('P(gap <= d)')
ax2.set_title('CDF of inter-basket gaps')
ax2.legend(fontsize=8, loc='lower right')
ax2.grid(alpha=0.3)
plt.tight_layout(); plt.show()""")


md("""**What we learn.** The median gap is 2 days, 95% of all gaps are 20 days or less, and 92.4% of gaps are 14 days or less. Stage `02_churn_window_analysis.py` locates the elbow of this CDF with **Kneedle** (Satopaa et al., 2011) at 16 days, and the pipeline uses the nearest candidate window, 14 days.

*Online Retail II, by comparison, has a Kneedle elbow of 43 days and uses a 45-day window* ([survival field guide](../../docs/survival_field_guide.md), section 9). Grocery shopping is an order of magnitude tighter than e-commerce.

**A caution.** The elbow says where most ordinary gaps end; it does not prove that a longer gap is churn. About 7.6% of gaps are longer than 14 days, and two or three weeks away from a grocery store is common (holidays, a second store). The pipeline's event is *terminal* inactivity: more than 14 days without a basket at the end of the data. Stage 09 tests how fragile that label is:

- a retrospective check pretends the data end on DAY 600 and counts how many households flagged as churned then shop again before DAY 711;
- a downstream check rebuilds the landmark cohort with windows of 14, 21, 30 and 60 days and refits the same CoxPH model.""")


code("""import json
cw = json.loads((ARTIFACTS / 'churn_window' / 'summary.json').read_text())
print(f"Kneedle elbow (stage 02): {cw['elbow_kneedle_day']} days; window used: {cw['chosen_window_days']} days")
sens = pd.read_csv(ARTIFACTS / 'churn_window' / 'sensitivity.csv')
agree = pd.read_csv(ARTIFACTS / 'churn_window' / 'label_agreement.csv', index_col=0)
print(f'End-of-data label agreement, 14-day vs 21-day window: {agree.loc[14, "21"]:.1%} of repeat households')
lk = json.loads((ARTIFACTS / 'features' / 'leakage_report.json').read_text())
near = lk['events_last_basket_within_2x_window_of_max_day']
print(f"DAY 500 cohort events: {lk['n_events']}; {near['definition']}: {near['n']} ({near['share']:.1%})\\n")
view = pd.DataFrame({
    'window (days)': sens['window_days'],
    'flagged on DAY 600': (sens['label_flag_rate'] * 100).round(1).astype(str) + '%',
    'of those, shop again by DAY 711': (sens['label_share_flagged_returned'] * 100).round(1).astype(str) + '%',
    'DAY 500 cohort': sens['cohort_size'],
    'event rate': (sens['event_rate'] * 100).round(1).astype(str) + '%',
    'CoxPH test C-index': sens['coxph_ridge_test_c_index_ipcw'].round(3),
    'test households': sens['n_test'],
})
print(view.to_string(index=False))""")


md("""**Reading the sensitivity table.** The 14-day and 21-day windows give the same end-of-data label to 91.2% of repeat households, below the 95% agreement the survival field guide suggests as a sign of a stable choice. The retrospective check is the sharper warning: of the households the 14-day rule flags on DAY 600, 84.7% shop again before DAY 711, and even with a 60-day rule 72.2% come back. In this panel, most long lapses end.

So the survival event in this case study should be read as "a lapse of more than 14 days that lasts until the end of the data", not as proof that the household has left for good. It is judged on DAY 711, and 216 of the 426 events in the DAY 500 cohort (50.7%) have their last basket only 15 to 28 days before DAY 711: they become events by crossing the threshold in the last four weeks of the data, and the retrospective check suggests many of them are between trips. The downstream ranking quality moves with the window (test C-index between 0.639 and 0.737, on test folds of 359 to 449 households) without a clear trend, and the event rate falls from 23.7% at 14 days to 7.9% at 60 days. The headline survival numbers in the README are for the 14-day window only.

### 3.3 Volume over time: is the panel stationary?

We want to know whether the two-year panel drifts (for example a ramp-up or a spike that would distort population-level fits).""")


code("""weekly = tx.groupby(tx['DAY'] // 7 * 7)['SALES_VALUE'].sum()
first_day = baskets.groupby('household_key')['DAY'].min()
after = weekly[weekly.index >= 112]
print(f'First week (DAY 1-6): ${weekly.iloc[0]:,.0f};  week starting DAY 98: ${weekly.loc[98]:,.0f}')
print(f'Weeks starting DAY 112 or later: median ${after.median():,.0f}, min ${after.min():,.0f}, max ${after.max():,.0f}')
print(f'Last (partial, 5-day) week starting DAY {weekly.index[-1]}: ${weekly.iloc[-1]:,.0f}')
print(f'Households whose first basket is on or before DAY 100: {(first_day <= 100).mean():.1%}; '
      f'median first-basket day: {first_day.median():.0f}')

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(weekly.index, weekly.values, color='#8b5cf6', lw=1.2)
ax.set_xlabel('Day of observation window')
ax.set_ylabel('Total weekly sales ($)')
ax.set_title('Weekly sales volume across the 711-day panel')
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()""")


md("""**The panel is not stationary at the start.** Weekly sales climb from about $6,200 in the first (six-day) week to about $76,700 in the week starting DAY 98, because households enter the panel over the first months: the median household's first basket is on DAY 69, and 79.1% of households have appeared by DAY 100. From DAY 112 on, weekly sales stay between about $60,500 (the final, partial week) and $111,100, with a median of about $85,900.

What this means for the models:

- BG/NBD handles staggered entry through each household's own observation length `T`, so the ramp does not bias it by itself.
- The landmark (DAY 500) and the BTYD calibration end (DAY 450) are well after the ramp.
- Any feature or target window that starts before DAY 100 contains the ramp. Stage 07's time-shifted protocol trains machine learning on features up to DAY 270 and spend in DAY 271..450, so part of its feature window overlaps the ramp; stage 07 uses a fixed 270-day trailing window so that features mean the same thing at DAY 270 and at DAY 450.

### 3.4 What do households actually buy?

Department mix tells us whether this is a "pure grocery" chain or something with meaningful non-food exposure, and whether features like "grocery share" or "drug/GM share" are worth building.""")


code("""products = pd.read_csv(DATA / 'product.csv')
dept_all = (tx.merge(products[['PRODUCT_ID', 'DEPARTMENT']], on='PRODUCT_ID', how='left')
              .groupby('DEPARTMENT')['SALES_VALUE'].sum())
share = (dept_all / dept_all.sum()).nlargest(15)
print('Top 15 departments, share of total spend:')
for d, s in share.items():
    print(f'  {d:22s}  {s * 100:5.1f}%')
print(f'Top 5 together: {share.head(5).sum() * 100:.1f}% of total spend')""")


code("""fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(share.index[::-1], share.values[::-1] * 100, color='#f59e0b')
ax.set_xlabel('% of total spend')
ax.set_title('Top 15 departments')
plt.tight_layout(); plt.show()""")


md("""Grocery dominates (50.8% of spend), followed by drug/general merchandise (13.1%), produce (6.9%), meat (6.8%) and the gas kiosk (6.8%); these five departments make up 84.4% of spend. The landmark features therefore use the spend shares of the top five departments plus an "other" share, and a concentration index (HHI) that separates "pantry-focused" households from "one-stop-shop" households.

**Quantity is not an item count in every department.** The next cell compares the `QUANTITY` column across departments.""")


code("""line_dept = tx[['BASKET_ID', 'PRODUCT_ID', 'QUANTITY']].merge(products[['PRODUCT_ID', 'DEPARTMENT']], on='PRODUCT_ID', how='left')
non_item = line_dept['DEPARTMENT'].isin(['KIOSK-GAS', 'MISC SALES TRAN'])
for d in ['KIOSK-GAS', 'MISC SALES TRAN']:
    q = line_dept.loc[line_dept['DEPARTMENT'] == d, 'QUANTITY']
    print(f'{d:16s} lines: {len(q):7,d}   median quantity per line: {q.median():8,.0f}   share of lines above 100: {(q > 100).mean():.1%}')
q = line_dept.loc[~non_item, 'QUANTITY']
print(f'{"all other":16s} lines: {len(q):7,d}   median quantity per line: {q.median():8,.0f}   largest: {q.max()}')
per_basket_all = line_dept.groupby('BASKET_ID')['QUANTITY'].sum()
per_basket_items = line_dept[~non_item].groupby('BASKET_ID')['QUANTITY'].sum().reindex(per_basket_all.index, fill_value=0)
print(f'Quantity per basket, every line:        mean {per_basket_all.mean():7.1f}   max {per_basket_all.max():,}')
print(f'Quantity per basket, item lines only:   mean {per_basket_items.mean():7.1f}   max {per_basket_items.max():,}')""")


md("""Fuel lines (`KIOSK-GAS`) carry quantities around 10,000 per line, and about half of the coupon and miscellaneous lines (`MISC SALES TRAN`) are above 100 too, while the median line in all other departments is one unit. Summed over every line, one fuel purchase would outweigh hundreds of grocery items, and quantity features would mostly measure fuel. Stage 00 therefore counts basket quantity on item lines only (the last row above); spend still includes every line.

### 3.5 The promotional layer

Most retail datasets give you only the transaction stream; Dunnhumby also records which campaigns reached which household and which coupons were redeemed. That lets us build *responsiveness* features (campaigns received, coupon use) as candidate predictors next to spend and cadence.""")


code("""campaigns = pd.read_csv(DATA / 'campaign_table.csv')
campaign_desc = pd.read_csv(DATA / 'campaign_desc.csv')
coupon_redempt = pd.read_csv(DATA / 'coupon_redempt.csv')

print(f'Distinct campaigns: {campaigns["CAMPAIGN"].nunique()}')
print(f'Campaign types: {campaign_desc["DESCRIPTION"].value_counts().to_dict()}')
print(f'Households receiving any campaign: {campaigns["household_key"].nunique():,} ({campaigns["household_key"].nunique() / 2500 * 100:.0f}% of panel)')
print(f'Total coupon redemptions: {len(coupon_redempt):,}')
print(f'Households that redeemed at least 1 coupon: {coupon_redempt["household_key"].nunique():,} ({coupon_redempt["household_key"].nunique() / 2500 * 100:.0f}% of panel)')""")


code("""# How do campaign exposures spread across households?
exposure_count = campaigns.groupby('household_key')['CAMPAIGN'].nunique()
redempt_count = coupon_redempt.groupby('household_key')['COUPON_UPC'].count()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.hist(exposure_count, bins=25, color='#0891b2', edgecolor='white')
ax1.axvline(exposure_count.median(), color='red', linestyle='--', label=f'median = {exposure_count.median():.0f}')
ax1.set_xlabel('Number of distinct campaigns received')
ax1.set_ylabel('Households')
ax1.set_title('Campaign exposure per household')
ax1.legend()

ax2.hist(redempt_count.clip(upper=40), bins=30, color='#be123c', edgecolor='white')
ax2.axvline(redempt_count.median(), color='blue', linestyle='--', label=f'median = {redempt_count.median():.0f}')
ax2.set_xlabel('Coupon redemptions (clipped at 40)')
ax2.set_title('Coupon-redemption count per household')
ax2.legend()
plt.tight_layout(); plt.show()""")


md("""Exposure varies a lot: some households receive a handful of campaigns, others many more. But the retailer **chose** whom to target, so this variation is not random. Campaign features describe the targeting policy as much as the household, and their coefficients cannot be read as the causal effect of a campaign. In the feature matrix they become `n_campaigns_pre`, `n_typeA/B/C_pre` and `coupon_redempt_per_campaign_pre`.

How much do these features add? The unpenalized Cox model of stage 06 (nine curated features, standardized, training fold) gives the hazard ratios below, per one standard deviation.""")


code("""hr = pd.read_csv(ARTIFACTS / 'survival' / 'cox_hazard_ratios.csv', index_col=0)
hr.columns = ['HR', 'lower 95%', 'upper 95%', 'p']
print(hr.round({'HR': 2, 'lower 95%': 2, 'upper 95%': 2, 'p': 4}).to_string())""")


md("""Pre-landmark spend is the strongest predictor by far (HR 0.58 per SD of log spend, 95% CI 0.48 to 0.70): households that spent more before the landmark are much less likely to lapse. Larger baskets go with higher risk (HR 1.25, CI 1.08 to 1.45). The promotional features are weaker: campaigns received has HR 0.81 (CI 0.67 to 0.99, p = 0.042) and coupon use HR 0.88 (CI 0.76 to 1.02, p = 0.084), and given the targeting above, both are associations, not effects.

### 3.6 Demographics: the trade-off

Only **801 of 2,500** households (32%) have demographic data. That is a meaningful constraint. The schema below lists each demographic field with its number of categories and most common value (aggregates only).""")


code("""demo = pd.read_csv(DATA / 'hh_demographic.csv')
print(f'Households with demographics: {len(demo):,} / 2,500 ({len(demo) / 2500 * 100:.0f}%)')
fields = [c for c in demo.columns if c != 'household_key']
pd.DataFrame({
    'dtype': demo[fields].dtypes.astype(str),
    'categories': demo[fields].nunique(),
    'most common': demo[fields].mode().iloc[0],
    'share of most common': (demo[fields].apply(lambda s: s.value_counts(normalize=True).iloc[0]) * 100).round(1).astype(str) + '%',
})""")


code("""fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, col in zip(axes.flat, ['AGE_DESC', 'INCOME_DESC', 'HH_COMP_DESC', 'HOUSEHOLD_SIZE_DESC']):
    vc = demo[col].value_counts()
    ax.bar(range(len(vc)), vc.values, color='#06b6d4', edgecolor='white')
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels([str(x)[:12] for x in vc.index], rotation=45, ha='right', fontsize=8)
    ax.set_title(col)
fig.suptitle('Demographic distributions on the 801-household subset')
plt.tight_layout(); plt.show()""")


md("""**Design decision.** We have two options:

1. Train a *separate* model on the 801 demographic-rich households. Thin data, but cleaner attribution for "does income predict churn?".
2. Treat `Unknown` as a valid category, add a binary `HAS_DEMOGRAPHICS` flag, and train one unified model. Lose some interpretability, keep all 2,500 households.

We go with **Option 2**: statistical power matters more than clean attribution for a scorecard. Note that `HAS_DEMOGRAPHICS` is itself not random (the households that answered a survey), so it is a feature, not a control.""")


md("""## 4. Key insights from EDA

| Finding | Implication for modeling |
|---|---|
| Median inter-basket gap = 2 days; p95 = 20 days | Kneedle elbow at 16 days, window = 14 days (Online Retail II: elbow 43 days, window 45) |
| 85% of households flagged by the 14-day rule on DAY 600 shop again before DAY 711 | The event is "a lapse lasting to the end of the data"; read survival results with that label noise in mind |
| Only 3 one-timer households | A one-time-buyer conversion model does not apply; stage 05 is an early-behavior churn classifier instead |
| Dense shopping (median 78 baskets per household) | Survival event times are short; a 211-day follow-up after DAY 500 observes many lapses |
| Five departments make up 84% of spend | Top-five department shares and a concentration index are worth building |
| 63% of households received at least 1 campaign, chosen by the retailer | Promotional features are associations with targeting, not campaign effects |
| Only 32% have demographics | Unified model with `Unknown` imputation, not a sub-model |
| Households enter the panel over the first ~100 days | Calibration and landmark days sit after the ramp; ML features use fixed-length windows |""")


md("""## 5. The plan of attack

### Why landmark analysis?

A *landmark* (van Houwelingen, 2007) is a fixed day in the observation window (we use DAY 500). We use it to separate **"what we know about a household"** from **"what we are trying to predict"**:

- Features are built **strictly** from transactions on or before DAY 500.
- Only households active in the 14 days up to DAY 500 enter the cohort.
- The survival target is measured **from DAY 500 forward**. Event time is `last_basket_day + churn_window - landmark_day` for households whose last basket is more than 14 days before DAY 711 (a terminal lapse, judged at the end of the data), and `MAX_DAY - landmark_day = 211` for the censored households, which have a basket in the last 14 days of the data.

This design solves three problems at once:

1. **No feature leakage**: nothing in the feature matrix has seen post-landmark data, so recency and trend features cannot encode the outcome.
2. **Correct time axis**: event times start at the landmark, the same origin as the prediction we make there. Because the lapse is judged on DAY 711, S(30) answers "will this household still buy at some point after DAY 516, before the data end?", not "will it shop in the next 30 days?".
3. **Clean censoring**: households that never lapse in the follow-up window are censored at DAY 711, not at their last basket.

### Pipeline overview

```
00_data_prep             Clean + enrich + synthesize dates
01_eda                   Diagnostic plots + summary JSON
02_churn_window          Kneedle elbow -> 14-day window
03_feature_engineering   Landmark feature matrix + leakage report
04_btyd_benchmark        BG/NBD + Gamma-Gamma on the full window (scorecard information)
05_early_dropout         First-90-day features -> end-of-data churn classifier
06_survival_analysis     CoxPH / CoxNet / RSF / GBSA / XGBoost AFT
                         + conditional S(t) for the scorecard
07_clv_benchmark         ML vs BTYD on 180-day spend, DAY 451..630
08_household_scorecard   DAY 500 risk tiers + DAY 711 status, CSV export
09_churn_window          Sensitivity of labels and results to the window

tests/test_leakage_and_smoke.py: automated leakage and consistency assertions
```

Each stage writes a parquet intermediate to `processed/` and plot and metric artifacts to `artifacts/<stage>/`.

### Expected deliverables

1. **A per-household risk tier as of DAY 500** (Low / Medium / High) for the 1,794 households alive at the landmark, checked against what happened after DAY 500, plus each household's status on DAY 711.
2. **Conditional 30/60/90/180-day survival curves** for those 1,794 households.
3. **A CLV benchmark** comparing ML regressors against BTYD on 180-day forward spend, under a protocol where no model sees data after DAY 450.
4. **Automated checks** for the leakage and time-axis invariants (no post-landmark data in features, aligned event times, disjoint splits); the results are in `artifacts/tests/summary.json`. They test the pipeline's mechanics, not every claim in the README.""")


md("""## 6. Next steps

Run the pipeline end to end from `case_studies/dunnhumby/scripts/`:

```bash
cd scripts
for s in 00_data_prep 01_eda 02_churn_window_analysis 03_feature_engineering \\
         04_btyd_benchmark 05_early_dropout_model 06_customer_survival_analysis \\
         07_clv_prediction_benchmark 08_household_scorecard 09_churn_window_sensitivity; do
  ../../../.venv/bin/python $s.py
done
cd .. && ../../.venv/bin/python tests/test_leakage_and_smoke.py
```

Or read specific stages:

- [`03_feature_engineering.py`](scripts/03_feature_engineering.py): where the landmark feature matrix is built, and where the `event_time` and `event_observed` targets are defined.
- [`06_customer_survival_analysis.py`](scripts/06_customer_survival_analysis.py): the five survival models side by side, with tuning inside the training fold.
- [`07_clv_prediction_benchmark.py`](scripts/07_clv_prediction_benchmark.py): the two CLV protocols and the paired bootstrap.
- [`tests/test_leakage_and_smoke.py`](tests/test_leakage_and_smoke.py): the invariants the pipeline maintains. If you change any upstream logic, these should still pass.

For the methodology checklist this pipeline follows (feature leakage traps, event-time alignment, conditional survival in the scorecard, and the rest) see the [survival field guide](../../docs/survival_field_guide.md).""")


md("""## 7. References

- dunnhumby. *The Complete Journey* (dataset). https://www.dunnhumby.com/source-files/
- Barnwal, A., Cho, H., and Hocking, T. (2022). Survival regression with accelerated failure time model in XGBoost. *Journal of Computational and Graphical Statistics*, 31(4), 1292-1302.
- Colombo, R., and Jiang, W. (1999). A stochastic RFM model. *Journal of Interactive Marketing*, 13(3), 2-12.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society, Series B*, 34(2), 187-220.
- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). "Counting your customers" the easy way: an alternative to the Pareto/NBD model. *Marketing Science*, 24(2), 275-284.
- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). RFM and CLV: using iso-value curves for customer base analysis. *Journal of Marketing Research*, 42(4), 415-430.
- Grambsch, P. M., and Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515-526.
- Ishwaran, H., Kogalur, U. B., Blackstone, E. H., and Lauer, M. S. (2008). Random survival forests. *Annals of Applied Statistics*, 2(3), 841-860.
- Satopaa, V., Albrecht, J., Irwin, D., and Raghavan, B. (2011). Finding a "kneedle" in a haystack: detecting knee points in system behavior. *31st International Conference on Distributed Computing Systems Workshops*, 166-171.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics*, 34(1), 70-85.""")


# ---------------------------------------------------------------
# Assemble, write, execute
# ---------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel used to execute the notebook")
    ap.add_argument("--no-execute", action="store_true", help="write the notebook without executing it")
    args = ap.parse_args()

    nb = new_notebook()
    nb.cells = CELLS
    nb.metadata = {"kernelspec": dict(PORTABLE_KERNELSPEC), "language_info": {"name": "python", "version": "3.12"}}
    nbformat.write(nb, OUT_PATH)
    print(f"Wrote {OUT_PATH.name}  ({len(CELLS)} cells)")
    if args.no_execute:
        return

    from nbclient import NotebookClient
    print(f"Executing with kernel '{args.kernel}' ...")
    nb = nbformat.read(OUT_PATH, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name=args.kernel,
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    except Exception as e:
        print(f"Notebook execution FAILED: {e}")
        sys.exit(1)
    # The kernelspec stays portable whatever kernel ran the notebook.
    nb.metadata["kernelspec"] = dict(PORTABLE_KERNELSPEC)
    nbformat.write(nb, OUT_PATH)
    print("Done. Notebook executed and saved with embedded outputs.")


if __name__ == "__main__":
    main()
