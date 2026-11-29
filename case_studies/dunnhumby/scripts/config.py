"""Shared configuration for the Dunnhumby survival analysis pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # case_studies/dunnhumby
REPO_ROOT = ROOT.parent.parent                         # repository root

# Raw CSVs are not committed (dunnhumby's terms do not allow redistribution).
# Download them as described in data/README.md.
DATA_DIR = REPO_ROOT / "data" / "raw" / "dunnhumby"
PROCESSED_DIR = ROOT / "processed"                     # generated, not committed
ARTIFACTS_DIR = ROOT / "artifacts"                     # per-stage plots and metrics
OUTPUT_DIR = ROOT / "outputs"                          # generated, not committed
SCORECARD_PATH = OUTPUT_DIR / "household_survival_scorecard.csv"

for _d in (PROCESSED_DIR, ARTIFACTS_DIR, OUTPUT_DIR):
    _d.mkdir(exist_ok=True, parents=True)

SYNTHETIC_EPOCH = "2017-01-01"
MAX_DAY = 711
# Chosen via churn-window analysis (Kneedle elbow = 16d -> nearest candidate = 14d).
# See artifacts/churn_window/summary.json for the rationale and
# artifacts/churn_window/sensitivity.json for how results move with the window.
CHURN_WINDOW = 14
RANDOM_STATE = 42

# Departments whose QUANTITY is not a count of items. KIOSK-GAS (fuel) lines have
# a median quantity of about 10,000 per line, and MISC SALES TRAN (coupon and
# miscellaneous lines) has values above 100 on about half its lines. Basket-level
# QUANTITY counts item lines only, so these departments are left out of it;
# their SALES_VALUE still counts toward spend.
NON_ITEM_QUANTITY_DEPARTMENTS = ("KIOSK-GAS", "MISC SALES TRAN")

# Landmark for the survival analysis. Features are built from DAY <= LANDMARK_DAY only;
# the survival target is measured from LANDMARK_DAY forward. Chosen to leave
# MAX_DAY - LANDMARK_DAY = 211 days of follow-up, which is comfortably > CHURN_WINDOW.
LANDMARK_DAY = 500

# BTYD calibration / holdout split shared by stages 04 and 07:
# calibration DAY 1..450, holdout DAY 451..630 (180 days), DAY 631..711 unused.
CALIBRATION_END = 450
HOLDOUT_END = 630
HORIZON_DAYS = HOLDOUT_END - CALIBRATION_END           # 180
