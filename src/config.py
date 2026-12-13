"""One place for paths, column names and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_CSV = DATA_DIR / "customers.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLE_DIR = REPORTS_DIR / "tables"

SEED = 42

ID_COL = "customer_id"
TIME_COL = "snapshot_month"
TARGET = "target"            # 1 = opened a credit card in the month after the snapshot

# Campaign economics. Change these and rerun the evaluation.
CAMPAIGN = {
    "cost_per_offer": 2.50,      # $ per targeted customer
    "value_per_card": 180.00,    # $ expected first-year contribution per new card
    "budget_share": 0.20,        # starting assumption: target the top 20%
}

# Feature families, each a hypothesis about why someone opens a card.
FEATURE_FAMILIES = {
    "profile": ["age", "segment", "province", "acquisition_channel", "tenure_months"],
    "capacity": ["income", "log_income", "bureau_score", "avg_balance", "balance_trend_3m"],
    "wallet_share": ["has_chequing", "has_savings", "has_mortgage", "has_investments",
                     "has_payroll_deposit", "num_products"],
    "momentum_engagement": ["digital_logins_30d", "products_added_3m"],
    "prior_refusals": ["declined_card_offer_12m"],
}

# Business-logic monotonic constraints to test: +1 = score can only rise with the feature.
MONOTONE = {"bureau_score": 1, "income": 1, "log_income": 1, "declined_card_offer_12m": -1}

# Columns for the segment and fairness audit (age_band is derived, never a model feature).
AUDIT_COLUMNS = ["age_band", "segment", "province"]
