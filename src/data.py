"""Create, load and split the customer data.

    python -m src.data                     # writes data/customers.csv
    python -m src.data --customers 20000   # smaller file for a quick run

The fake data is a monthly panel, like real bank data: the same customers recur
month after month, profile fields barely move, behaviour fields change, and each
customer carries a hidden propensity. Customers who open a card leave the eligible
pool. The sign-up drivers are planted on purpose, so you can check whether the
model recovers them. Digital logins rise 15% in the last month to test drift checks.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

PROVINCES = ["ON", "QC", "BC", "AB", "MB", "SK", "NS", "NB", "NL", "PE"]
PROV_P = [0.395, 0.22, 0.14, 0.12, 0.035, 0.03, 0.025, 0.02, 0.01, 0.005]
SEGMENTS = ["mass", "mass_affluent", "affluent", "student"]
CHANNELS = ["branch", "online", "mobile", "phone"]
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04"]


# ---------------------------------------------------------------- generate
def _customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.integers(18, 80, n)
    segment = rng.choice(SEGMENTS, n, p=[0.55, 0.25, 0.10, 0.10])
    segment = np.where(age < 25, rng.choice(["student", "mass"], n, p=[0.6, 0.4]), segment)
    income = np.exp(rng.normal(10.9, 0.5, n)) * np.select(
        [segment == "affluent", segment == "mass_affluent", segment == "student"], [2.2, 1.4, 0.35], 1.0)
    c = pd.DataFrame({
        config.ID_COL: [f"C{i:07d}" for i in range(n)],
        "age": age,
        "province": rng.choice(PROVINCES, n, p=PROV_P),
        "segment": segment,
        "acquisition_channel": rng.choice(CHANNELS, n, p=[0.45, 0.25, 0.22, 0.08]),
        "tenure_months": rng.gamma(2.0, 30, n).clip(1, 480).round(),
        "income": income.round(-2),
        "has_chequing": (rng.random(n) < 0.92).astype(int),
        "has_savings": (rng.random(n) < 0.55).astype(int),
        "has_mortgage": ((rng.random(n) < 0.18) & (age > 27)).astype(int),
        "has_investments": (rng.random(n) < 0.22 + 0.25 * (segment == "affluent")).astype(int),
        "has_payroll_deposit": (rng.random(n) < 0.6).astype(int),
        "bureau_score": rng.normal(690, 70, n).clip(300, 900).round(),
        "declined_card_offer_12m": (rng.random(n) < 0.08).astype(int),
    })
    c["_login_rate"] = rng.gamma(2.0, np.where(age < 40, 7, 3))   # personal habit
    c["_balance_level"] = rng.normal(8.0, 1.2, n)
    c["_latent"] = rng.normal(0, 0.8, n)                          # unobserved propensity
    return c


def _snapshot(c: pd.DataFrame, k: int, month: str, rng: np.random.Generator, shift: float) -> pd.DataFrame:
    n = len(c)
    df = c.copy()
    df[config.TIME_COL] = month
    df["tenure_months"] = df["tenure_months"] + k
    df["bureau_score"] = (df["bureau_score"] + rng.normal(0, 6, n)).clip(300, 900).round()
    df["digital_logins_30d"] = rng.poisson(df["_login_rate"] * shift)
    df["avg_balance"] = np.exp(df["_balance_level"] + rng.normal(0, 0.15, n)).round(0)
    df["balance_trend_3m"] = rng.normal(0, 0.15, n).round(3)
    df["products_added_3m"] = rng.poisson(0.15, n)
    df["num_products"] = df[[x for x in df.columns if x.startswith("has_")]].sum(axis=1)

    z = (-5.0                                                            # planted signal (log-odds)
         + 0.045 * np.minimum(df.digital_logins_30d, 30)
         + 0.55 * np.log(df.income / 60000).clip(-2, 2)
         + 0.008 * (df.bureau_score - 690)
         + 0.70 * df.products_added_3m
         + 0.40 * df.has_payroll_deposit
         - 0.30 * (df.tenure_months > 240)
         + 0.45 * df.age.between(22, 35)
         + 0.60 * (df.segment == "student")
         - 1.10 * df.declined_card_offer_12m
         + 0.9 * df.balance_trend_3m
         + 0.9 * ((df.bureau_score > 720) & (df.digital_logins_30d > 15))  # interaction
         - 1.0 * (df.age > 65)                                            # threshold
         + df._latent                                                     # hidden, persistent
         + rng.normal(0, 0.4, n))
    df[config.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def generate(customers: int = 50_000, months: list[str] = MONTHS, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = _customers(customers, rng)
    frames = []
    for k, month in enumerate(months):
        snap = _snapshot(pool, k, month, rng, shift=1.15 if k == len(months) - 1 else 1.0)
        frames.append(snap)
        converted = snap.loc[snap[config.TARGET] == 1, config.ID_COL]
        pool = pool[~pool[config.ID_COL].isin(converted)]   # card holders leave the eligible pool
    df = pd.concat(frames, ignore_index=True)
    cols = [config.ID_COL, config.TIME_COL] + [c for c in df.columns
                                               if c not in (config.ID_COL, config.TIME_COL, config.TARGET)
                                               and not c.startswith("_")] + [config.TARGET]
    return df[cols]


# ---------------------------------------------------------------- load and prepare
def load(path=config.DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={config.ID_COL: str, config.TIME_COL: str})
    df["log_income"] = np.log1p(df["income"])
    return df


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    """Audit-only column; kept out of the features."""
    return df.assign(age_band=pd.cut(df["age"], [0, 24, 34, 49, 64, 200],
                                     labels=["<25", "25-34", "35-49", "50-64", "65+"]).astype(str))


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    skip = {config.ID_COL, config.TIME_COL, config.TARGET, "age_band"}
    feats = [c for c in df.columns if c not in skip]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    return num, [c for c in feats if c not in num]


def out_of_time_split(df: pd.DataFrame):
    """Latest month = test; everything earlier = train. Mirrors how the model is used."""
    test_month = sorted(df[config.TIME_COL].unique())[-1]
    return df[df[config.TIME_COL] < test_month], df[df[config.TIME_COL] == test_month], test_month


def tree_frame(df: pd.DataFrame, num: list[str], cat: list[str], categories=None):
    """Tree models take NaNs and pandas categoricals as they are."""
    X = df[num + cat].copy()
    categories = categories or {c: sorted(X[c].dropna().astype(str).unique()) for c in cat}
    for c in cat:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
    return X, categories


def linear_preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))]), cat),
    ])


def main(customers: int) -> None:
    df = generate(customers)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(config.DATA_CSV, index=False)
    mb = config.DATA_CSV.stat().st_size / 1e6
    print(f"Wrote {len(df):,} rows ({df[config.ID_COL].nunique():,} customers, {mb:.1f} MB) to {config.DATA_CSV}")
    print(df.groupby(config.TIME_COL)[config.TARGET].agg(rows="size", signup_rate="mean").round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--customers", type=int, default=50_000)
    main(p.parse_args().customers)
