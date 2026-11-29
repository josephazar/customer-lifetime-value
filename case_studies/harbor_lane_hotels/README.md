# Case study 5. Harbor Lane Hotels: a hotel group

Harbor Lane Hotels is a fictional group of six hotels with a loyalty program. Its revenue team has sent an
export of five years of bookings, bills, loyalty activity and an email test, and wants answers it can plan
with. Your job is to deliver them.

This case applies Part 4 of the course (BTYD models for customers who stop buying without telling the business) to data that look like
a real company's data export: rare stays, several booking channels with different costs, strong seasons, a loyalty
program, corporate contracts, a randomized campaign, and the flaws that come with real systems. A worked
solution is in [solution.ipynb](solution.ipynb). Try the case yourself first.

> The data are synthetic. They were generated to behave like a real company's data export, including its flaws;
> the generator is not published, so you cannot peek at the answer.

## The business

| Property | Name | Type | Opened | What drives demand |
|---|---|---|---|---|
| RIV | Harbor Lane Riverside | city hotel | 2009 | business travel on weekdays |
| CEN | Harbor Lane Central | city hotel | 2014 | business travel on weekdays, city breaks at weekends |
| AIR | Harbor Lane Airport | city hotel | 2017 | business and transit travel all year |
| BAY | Harbor Lane Bayfront Resort | resort | 2011 | beach holidays, a strong summer |
| PIN | Harbor Lane Pine Ridge Resort | resort | 2015 | ski season, a smaller summer season |
| CAN | Harbor Lane Canyon Springs Resort | resort | October 2023 | winter sun |

**How guests book.** Six channels: the group's website (`direct_web`), its call center (`call_center`), two
online travel agencies (`ota_a` and `ota_b`, which keep a commission on every stay they sell), the global
distribution system used by corporate travel agencies (`gds`), and wholesalers, tour operators who buy rooms
at net rates (`wholesale`). Each channel's costs are in `channel_costs.csv`.

**Corporate accounts.** Companies negotiate a discounted rate for their travelers. Contracts renew each
31 December; an account that does not renew loses its rate from 1 January.

**The loyalty program.** Members earn points on room revenue of stays booked direct or through the GDS, with a
bonus for higher tiers, and can redeem points for award nights. Tiers are earned by eligible nights in a
calendar year: Member below 10 nights, Silver from 10, Gold from 25, Platinum from 50. Tiers are requalified
each 1 January, and points expire after 24 months without activity. The program's numbers are in
`finance_assumptions.csv`.

**The 2024 second-stay campaign.** On 2024-04-08 the CRM team selected guest profiles with exactly one
checked-out booking, whose stay began between 2021-01-01 and 2024-03-31 and was a leisure stay by the
revenue team's rule (below), with marketing consent and an email address on file. A random 30% of the selected
profiles was held out and received nothing. On 2024-04-15 the others were emailed an offer: 20% off the room
rate (code `RETURN20`) for a direct booking made by 2024-08-31 for a stay by 2025-03-31.

**The revenue team's segment rule.** The systems have no trip-purpose field. The team classifies each booking
as **corporate** when it carries a corporate account; otherwise **business** when it is booked on the `CORP`
rate or through the `gds` channel, or when it is a stay of at most four nights by one adult arriving Sunday to
Thursday at a city hotel; otherwise **leisure**.

**Finance's definition of margin.** The contribution margin of a stay is its room revenue, minus the channel's
commission and fees, minus the accrued cost of the loyalty points the stay earned, minus the cost per occupied
night for each night, plus each other department's revenue times its margin rate (`departments.csv`).
Occupancy tax is collected for the city and is not revenue. Future margin is discounted at 10% a year.

## The questions

1. **Get the grain right.** What is one guest and what is one purchase in this export? Deduplicate guests,
   turn bookings and bills into stays, and show what goes wrong at the wrong grain.
2. **What is a guest worth over three years** (2026 to 2028), on contribution margin after channel
   commissions, by segment, by acquisition channel and by property? Deal with thin segments and with the
   seasons.
3. **Direct against OTA.** What is a guest acquired through the group's own channels worth, against one
   acquired through an online travel agency? How much could the group pay, per guest, to move OTA guests to
   direct booking?
4. **The 2024 campaign.** How many extra stays and how much extra margin did it create, did it pay back its
   cost, and for which guests does it work? A dashboard reports that guests who opened the email came back
   about 1.7 times as often as those who did not. What does that comparison measure?
5. **2026.** Forecast stays and margin for 2026 by property and segment, with uncertainty bands.

## Rules of the game

- **Extract date: 2025-12-31.** The export holds everything the systems knew at the end of that day, including
  bookings for later dates.
- **Evaluation rule: treat 2025 as the holdout year.** Before you trust any method, fit it on data up to
  2024-12-31, forecast 2025, and compare with what happened. Use only information that existed on 2024-12-31:
  for example, a contract end date after 2024-12-31 was not known then. Then refit on all the data for the
  final answers.
- **Score everyone.** Every guest in a cohort gets a forecast; report how many you scored and the aggregate
  bias next to any table.

## What a good answer contains

- A data audit that finds the export's problems from the data and states the evidence for each.
- Cleaning decisions with the assumption behind each one and what breaks if it fails.
- For each question: the method, its health checks, a validation on 2025, bands where a number feeds a
  decision, and an interpretation a revenue manager can act on.
- A clear line between what the data show (correlation) and what a decision changes (causation), especially
  for questions 3 and 4.
- Recommendations, and a clear list of limitations.

## Course material to use

- [Lesson 1.1](../../notebooks/01_foundations/01_what_clv_is.ipynb): CLV as discounted future margin.
- [Lesson 4.1](../../notebooks/04_btyd_noncontractual/01_btyd_from_zero.ipynb) and [lesson 4.2](../../notebooks/04_btyd_noncontractual/02_btyd_from_zero_pymc.ipynb): BG/NBD, its health checks, priors and MCMC diagnostics.
- [Lesson 4.3](../../notebooks/04_btyd_noncontractual/03_pareto_nbd_and_the_btyd_family.ipynb): the rest of the BTYD family.
- [Lesson 4.4](../../notebooks/04_btyd_noncontractual/04_rare_purchases_hospitality.ipynb): rare purchases, the stay grain, priors for thin segments, segment-level reporting, seasonality.
- [Lesson 3.8](../../notebooks/03_survival_contractual/08_discrete_renewals_sbg.ipynb): customers who leave at a renewal.
- [Lesson 7.1](../../notebooks/07_practice/01_evaluating_clv_ranking_vs_finance.ipynb) and [lesson 7.2](../../notebooks/07_practice/02_playbook_and_operating_procedure.ipynb): evaluation, recalibration, and the operating procedure.
- The [BTYD field guide](../../docs/btyd_field_guide.md) and the [glossary](../../docs/glossary.md).

## The data

All files are in [data/](data/), 13.7 MB in total. Amounts are in US dollars; dates are local hotel dates
(`YYYY-MM-DD`). Email addresses and phone numbers were replaced by a 16-character hash computed by the source
systems: the same string always gives the same hash. There are no names.

### `properties.csv`: one row per property

| Column | Meaning |
|---|---|
| `property_id` | property code (key) |
| `property_name` | name |
| `property_type` | `city` or `resort` |
| `opened_on` | opening date |
| `cost_per_occupied_night_usd` | finance's variable cost of one occupied room night (housekeeping, laundry, amenities, energy), USD |
| `occupancy_tax_rate` | share of the room charge collected as occupancy tax |

### `channel_costs.csv`: one row per channel and period

| Column | Meaning |
|---|---|
| `channel` | booking channel |
| `valid_from`, `valid_to` | period in which the rates apply (`valid_to` empty: still valid) |
| `commission_rate` | share of the stay's room revenue paid to the channel |
| `fee_rate` | other variable fees (payment, booking engine) as a share of room revenue |
| `fee_per_booking_usd` | fixed fee per booking, USD |
| `note` | what the cost is |

Costs apply to the room revenue of a stay, at the rates valid on the departure date.

### `departments.csv`: one row per folio department

| Column | Meaning |
|---|---|
| `department_code` | code used in `folio_lines.csv.gz` (key) |
| `description` | what the charge is |
| `revenue_type` | `room`, `tax`, `ancillary`, `adjustment` or `fee` |
| `contribution_margin_rate` | finance's margin per dollar of the department's revenue; `ROOM` is 1.00 because channel costs, points and the cost per occupied night are deducted separately |

### `finance_assumptions.csv`: one row per assumption

| Column | Meaning |
|---|---|
| `assumption` | name: the cost of a loyalty point, points earned per dollar, points per award night (city, resort), the annual discount rate, the `RETURN20` discount, and the campaign's email and fixed costs |
| `value` | the number |
| `unit` | its unit |
| `note` | what it means |

### `corporate_accounts.csv`: one row per corporate account active at some point since 2021

| Column | Meaning |
|---|---|
| `corporate_account_id` | account code (key), as on bookings |
| `industry` | the company's industry |
| `account_region` | `domestic` or `international` |
| `contract_start` | first day of the negotiated rate agreement |
| `contract_end` | last day of the agreement; empty while the account is active. An end on 2025-12-31 means the account did not renew for 2026 |
| `negotiated_discount` | discount off the best available rate |
| `primary_property_id` | the property where most of the account's travel happens |

### `guests.csv.gz`: one row per guest profile with at least one booking, charge or loyalty event in the export

| Column | Meaning |
|---|---|
| `guest_id` | profile id (key). It identifies a profile, not necessarily a person |
| `profile_type` | `individual` or `company` |
| `created_at` | date the profile was created (it can be years before the export starts) |
| `source_channel` | channel of the booking that created the profile |
| `home_country` | ISO 3166 two-letter country code; may be missing. `US` is the domestic market |
| `loyalty_member_id` | loyalty number, if the profile carries one |
| `loyalty_enrolled_at` | enrollment date of that member |
| `email_hash` | hash of the email address on the profile at the extract date; may be missing |
| `phone_hash` | hash of the phone number on the profile; may be missing |
| `marketing_opt_in` | whether the profile consented to marketing email |

### `bookings.csv.gz`: one row per booking (one room) arriving from 2021-01-01 and created by the extract date

| Column | Meaning |
|---|---|
| `booking_id` | booking id (key) |
| `guest_id` | profile the booking was made under |
| `property_id` | property |
| `created_at` | date the booking was made |
| `arrival_date`, `departure_date` | check-in and check-out dates as booked |
| `nights` | nights booked |
| `adults`, `children` | party size (`children` may be missing) |
| `channel` | `direct_web`, `call_center`, `ota_a`, `ota_b`, `gds` or `wholesale` |
| `rate_plan` | `BAR` best available rate, `ADV` advance purchase, `PKG` package with breakfast, `CORP` negotiated corporate rate, `WHL` wholesale net rate, `AWARD` loyalty award night, `CREW` airline-crew contract rate |
| `corporate_account_id` | the account the booking was made under, if any |
| `promo_code` | `RETURN20` when the 2024 campaign offer was used |
| `status` | `checked_out`, `in_house` (still in the hotel at the extract), `cancelled`, `no_show` or `confirmed` (a future arrival) |
| `cancelled_at` | cancellation date, for cancelled bookings |
| `room_revenue` | room charges at the booked rate, after any promo discount, before commission and tax, USD. For cancelled, no-show and confirmed bookings it is the amount that was booked, not earned |

### `folio_lines.csv.gz`: one row per charge posted to a guest bill, 2020-12-31 to 2025-12-31

| Column | Meaning |
|---|---|
| `line_id` | line id (key) |
| `booking_id` | the booking the charge belongs to; empty for charges not tied to a booking |
| `guest_id` | profile charged |
| `property_id` | property |
| `posting_date` | date the charge was posted |
| `department_code` | department (see `departments.csv`) |
| `amount` | USD; negative for reversals and rebates |

### `loyalty_activity.csv.gz`: one row per loyalty event, 2021-01-01 to 2025-12-31

| Column | Meaning |
|---|---|
| `activity_id` | event id (key) |
| `loyalty_member_id` | member |
| `activity_date` | date of the event |
| `activity_type` | `enroll`, `earn`, `redeem`, `expire`, `tier_change`, or `balance_forward` (the balance carried into 2021) |
| `points` | points added (positive) or removed (negative) |
| `booking_id` | the booking that earned or used the points, when it is in the export |
| `new_tier` | the member's tier after a `tier_change` |

### `campaign_assignments.csv`: one row per profile selected for the 2024 campaign

| Column | Meaning |
|---|---|
| `guest_id` | selected profile (key) |
| `campaign_id` | `SECOND_STAY_2024` |
| `assigned_at` | selection date, 2024-04-08 |
| `arm` | `treatment` (emailed) or `holdout` (randomly held out) |
| `email_domain_type` | the CRM's classification of the email domain at selection: `personal`, `ota_relay` (an address an online travel agency forwards from) or `shared_agency` (a travel company's mailbox) |
| `sent_at` | send date, for the treatment arm |
| `delivered`, `opened`, `clicked` | 1 or 0, for the treatment arm only |

## Run the solution

From the repository root, after installing the course requirements:

```bash
cd case_studies/harbor_lane_hotels
../../.venv/bin/python -m nbconvert --to notebook --execute --inplace solution.ipynb
```

The notebook reads only `data/` and writes its deliverables (guest scores, segment values, campaign effects,
the 2026 forecast) to `outputs/`, which is not committed.
