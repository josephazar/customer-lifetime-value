"""Regenerate the four synthetic CSV files used by lessons 3.1 to 3.6.

Run from the repository root:

    .venv/bin/python scripts/make_survival_lesson_data.py

The files are written to ``notebooks/03_survival_contractual/data/``. Every
customer, driver and coefficient below is invented. Each dataset draws from
one shared, seeded random generator, in a fixed order, so re-running this
script reproduces the committed CSV files byte for byte. Change the order of
the calls, or add a draw, and every later file changes.

The data-generating coefficients are also exported as plain dictionaries
(``SERVICE_CHURN_TRUE_LOG_HAZARD`` and friends) so lessons can show the true
values next to the estimates a model recovers.

How each churn time is simulated
--------------------------------
Each customer gets a constant hazard (an exponential lifetime). Its log is a
straight-line sum of the customer's attributes:

    log hazard = intercept + sum_k beta_k * x_k

In plain words: every attribute nudges the daily churn rate up or down by a
fixed percentage, and the churn time is drawn from that rate. Because the true
model is a proportional-hazards model, a Cox model fit to these data should
recover the betas (up to sampling noise and the rounding of durations to whole
days). Censoring comes from a follow-up window that is independent of the
churn time, which is the assumption the Kaplan-Meier and Cox methods need.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "03_survival_contractual" / "data"
SEED = 20260704

# True log-hazard coefficients (per day) for the service churn data in lessons 3.3 and 3.4.
# Reference levels: plan Pro, industry other than Retail.
SERVICE_CHURN_TRUE_LOG_HAZARD = {
    "intercept": -5.35,
    "plan_Basic": 0.55,
    "plan_Enterprise": -0.45,
    "login_days_30": -0.060,
    "support_tickets_30": 0.20,
    "discount_pct": -0.030,
    "training_completed": -0.42,
    "seats (capped at 80)": -0.006,
    "industry_Retail": 0.25,
    "monthly_fee": 0.0,  # no direct effect: fee matters only through plan and seats
}

# True log-hazard coefficients (per day, counted from day 30) for the retention project data
# in lessons 3.5 and 3.6. Reference levels: plan Growth, channel Organic or Outbound, region
# other than LATAM. On top of this, 4% of customers (7% on Starter) churn early, on a uniform
# day between 4 and 29.
RETENTION_PROJECT_TRUE_LOG_HAZARD = {
    "intercept": -5.15,
    "plan_Starter": 0.45,
    "plan_Scale": -0.35,
    "channel_Paid Search": 0.22,
    "channel_Partner": -0.34,
    "region_LATAM": 0.18,
    "annual_contract": -0.50,
    "first_30_logins": -0.040,
    "key_feature_events_30": -0.065,
    "support_tickets_30": 0.18,
    "payment_failures_30": 0.42,
    "onboarding_score_30": -0.018,
    "company_size": 0.0,  # no effect
}

# True log-hazard coefficients (per day) for time to activation in the product data.
ACTIVATION_TRUE_LOG_HAZARD = {
    "intercept": -3.25,
    "onboarding_Guided Setup": 0.60,
    "onboarding_Concierge": 1.05,
    "first_week_actions": 0.08,
    "invited_teammates": 0.10,
    "device_Mobile": -0.35,
}


def generate_micro_dataset(rng: np.random.Generator) -> pd.DataFrame:
    """Twelve hand-written trial customers for lesson 3.1 (no randomness)."""
    rows = [
        ("C001", "Team A", 4, 1, "Churned after onboarding friction"),
        ("C002", "Team A", 6, 1, "Churned after missing setup"),
        ("C003", "Team B", 6, 0, "Still active when data was extracted"),
        ("C004", "Team B", 9, 1, "Churned after first invoice"),
        ("C005", "Team A", 11, 0, "Still active when data was extracted"),
        ("C006", "Team C", 12, 1, "Churned after support delay"),
        ("C007", "Team C", 15, 0, "Still active when data was extracted"),
        ("C008", "Team B", 18, 1, "Churned after low usage"),
        ("C009", "Team A", 21, 0, "Still active when data was extracted"),
        ("C010", "Team C", 24, 1, "Churned after renewal reminder"),
        ("C011", "Team B", 28, 0, "Still active when data was extracted"),
        ("C012", "Team C", 30, 0, "Still active when data was extracted"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "customer_id",
            "pilot_group",
            "days_since_trial_start",
            "churn_observed",
            "plain_english_status",
        ],
    )


def generate_activation_dataset(rng: np.random.Generator) -> pd.DataFrame:
    """900 new users and their time to activation (lessons 3.1 and 3.2)."""
    n = 900
    user_id = [f"U{i:04d}" for i in range(1, n + 1)]
    path = rng.choice(["Self Serve", "Guided Setup", "Concierge"], size=n, p=[0.48, 0.37, 0.15])
    device = rng.choice(["Desktop", "Mobile"], size=n, p=[0.68, 0.32])
    team_size = rng.choice(["solo", "small_team", "department"], size=n, p=[0.45, 0.42, 0.13])
    invited_teammates = rng.poisson(
        np.select([team_size == "solo", team_size == "small_team"], [0.4, 2.2], default=6.0)
    )
    first_week_actions = rng.poisson(
        3
        + 2.5 * (path == "Guided Setup")
        + 4.2 * (path == "Concierge")
        + 0.45 * invited_teammates
        - 0.7 * (device == "Mobile")
    ).clip(0)
    b = ACTIVATION_TRUE_LOG_HAZARD
    log_rate = (
        b["intercept"]
        + b["onboarding_Guided Setup"] * (path == "Guided Setup")
        + b["onboarding_Concierge"] * (path == "Concierge")
        + b["first_week_actions"] * first_week_actions
        + b["invited_teammates"] * invited_teammates
        + b["device_Mobile"] * (device == "Mobile")
    )
    activation_time = rng.exponential(scale=1 / np.exp(log_rate))
    followup = rng.integers(28, 46, size=n)
    observed = activation_time <= followup
    duration = np.ceil(np.minimum(activation_time, followup)).astype(int).clip(1)
    return pd.DataFrame(
        {
            "user_id": user_id,
            "onboarding_path": path,
            "signup_device": device,
            "team_size": team_size,
            "invited_teammates": invited_teammates,
            "first_week_actions": first_week_actions,
            "time_to_activation_days": duration,
            "activated_observed": observed.astype(int),
            "followup_days": followup,
        }
    )


def generate_service_churn_dataset(rng: np.random.Generator) -> pd.DataFrame:
    """1,600 service customers with known churn drivers (lessons 3.3 and 3.4)."""
    n = 1600
    customer_id = [f"S{i:05d}" for i in range(1, n + 1)]
    plan = rng.choice(["Basic", "Pro", "Enterprise"], size=n, p=[0.45, 0.40, 0.15])
    industry = rng.choice(["SaaS", "Retail", "Healthcare", "Manufacturing"], size=n)
    seats = np.round(
        rng.lognormal(mean=1.2 + 0.6 * (plan == "Enterprise") + 0.2 * (plan == "Pro"), sigma=0.55)
    ).astype(int).clip(1, 200)
    monthly_fee = np.round(
        39
        + 22 * (plan == "Pro")
        + 140 * (plan == "Enterprise")
        + seats * rng.uniform(4.0, 9.5, size=n),
        2,
    )
    login_days_30 = rng.poisson(7 + 5 * (plan == "Pro") + 7 * (plan == "Enterprise"), size=n).clip(0, 30)
    support_tickets_30 = rng.poisson(0.8 + 0.8 * (plan == "Basic") + 0.25 * (seats > 20), size=n)
    discount_pct = rng.choice([0, 5, 10, 20, 30], size=n, p=[0.45, 0.18, 0.18, 0.14, 0.05])
    training_completed = rng.binomial(1, 0.35 + 0.18 * (plan != "Basic") + 0.006 * login_days_30).clip(0, 1)
    b = SERVICE_CHURN_TRUE_LOG_HAZARD
    log_rate = (
        b["intercept"]
        + b["plan_Basic"] * (plan == "Basic")
        + b["plan_Enterprise"] * (plan == "Enterprise")
        + b["login_days_30"] * login_days_30
        + b["support_tickets_30"] * support_tickets_30
        + b["discount_pct"] * discount_pct
        + b["training_completed"] * training_completed
        + b["seats (capped at 80)"] * np.minimum(seats, 80)
        + b["industry_Retail"] * (industry == "Retail")
    )
    event_time = rng.exponential(scale=1 / np.exp(log_rate))
    censor_time = rng.integers(150, 366, size=n)  # follow-up of 150 to 365 days
    observed = event_time <= censor_time
    duration = np.ceil(np.minimum(event_time, censor_time)).astype(int).clip(1)
    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "plan": plan,
            "industry": industry,
            "seats": seats,
            "monthly_fee": monthly_fee,
            "login_days_30": login_days_30,
            "support_tickets_30": support_tickets_30,
            "discount_pct": discount_pct,
            "training_completed": training_completed,
            "duration_days": duration,
            "churn_observed": observed.astype(int),
        }
    )


def generate_retention_project_dataset(rng: np.random.Generator) -> pd.DataFrame:
    """2,600 subscribers signed up during 2024, followed to 2025-06-30 (lessons 3.5 and 3.6)."""
    n = 2600
    customer_id = [f"R{i:05d}" for i in range(1, n + 1)]
    signup_start = pd.Timestamp("2024-01-01")
    signup_dates = signup_start + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
    plan = rng.choice(["Starter", "Growth", "Scale"], size=n, p=[0.50, 0.35, 0.15])
    channel = rng.choice(["Paid Search", "Partner", "Organic", "Outbound"], size=n, p=[0.33, 0.18, 0.34, 0.15])
    region = rng.choice(["North America", "Europe", "LATAM", "APAC"], size=n, p=[0.42, 0.32, 0.12, 0.14])
    company_size = rng.choice(["1-10", "11-50", "51-200", "201+"], size=n, p=[0.38, 0.36, 0.18, 0.08])
    annual_contract = rng.binomial(1, 0.16 + 0.18 * (plan == "Scale") + 0.08 * (channel == "Partner"))
    first_30_logins = rng.poisson(
        5
        + 3 * (plan == "Growth")
        + 5 * (plan == "Scale")
        + 2 * annual_contract
        + 1 * (channel == "Organic")
    ).clip(0, 30)
    key_feature_events_30 = rng.poisson(1.2 + 0.22 * first_30_logins + 1.5 * (plan == "Scale")).clip(0)
    support_tickets_30 = rng.poisson(0.7 + 0.8 * (plan == "Starter") + 0.3 * (region == "LATAM"))
    payment_failures_30 = rng.binomial(2, 0.05 + 0.03 * (channel == "Paid Search"))
    onboarding_score_30 = (
        35
        + 2.1 * first_30_logins
        + 3.0 * key_feature_events_30
        + 8 * annual_contract
        - 5 * support_tickets_30
        - 9 * payment_failures_30
        + rng.normal(0, 9, size=n)
    ).clip(0, 100).round(1)
    b = RETENTION_PROJECT_TRUE_LOG_HAZARD
    log_rate = (
        b["intercept"]
        + b["plan_Starter"] * (plan == "Starter")
        + b["plan_Scale"] * (plan == "Scale")
        + b["channel_Paid Search"] * (channel == "Paid Search")
        + b["channel_Partner"] * (channel == "Partner")
        + b["region_LATAM"] * (region == "LATAM")
        + b["annual_contract"] * annual_contract
        + b["first_30_logins"] * first_30_logins
        + b["key_feature_events_30"] * key_feature_events_30
        + b["support_tickets_30"] * support_tickets_30
        + b["payment_failures_30"] * payment_failures_30
        + b["onboarding_score_30"] * onboarding_score_30
    )
    event_time_from_day30 = rng.exponential(scale=1 / np.exp(log_rate))
    early_churn = rng.binomial(1, 0.04 + 0.03 * (plan == "Starter"))
    early_churn_time = rng.integers(4, 30, size=n)
    true_event_time_since_signup = np.where(
        early_churn == 1,
        early_churn_time,
        30 + event_time_from_day30,
    )
    study_end = pd.Timestamp("2025-06-30")
    max_followup = np.asarray((study_end - signup_dates).days)
    observed = true_event_time_since_signup <= max_followup
    duration = np.ceil(np.minimum(true_event_time_since_signup, max_followup)).astype(int).clip(1)
    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "signup_date": signup_dates,
            "plan": plan,
            "acquisition_channel": channel,
            "region": region,
            "company_size": company_size,
            "annual_contract": annual_contract,
            "first_30_logins": first_30_logins,
            "key_feature_events_30": key_feature_events_30,
            "support_tickets_30": support_tickets_30,
            "payment_failures_30": payment_failures_30,
            "onboarding_score_30": onboarding_score_30,
            "duration_days_since_signup": duration,
            "churn_observed": observed.astype(int),
            "study_end_date": study_end.date().isoformat(),
        }
    )


def build_all(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Build the four datasets in their fixed order from one generator."""
    rng = np.random.default_rng(seed)
    return {
        "tiny_customer_churn_timeline.csv": generate_micro_dataset(rng),
        "product_activation_survival.csv": generate_activation_dataset(rng),
        "service_churn_drivers.csv": generate_service_churn_dataset(rng),
        "subscription_retention_project.csv": generate_retention_project_dataset(rng),
    }


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, df in build_all().items():
        df.to_csv(DATA / name, index=False)
        print(f"wrote {DATA.relative_to(ROOT) / name} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
