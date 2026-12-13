"""Metrics that match the business decision, plus the business-case maths."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from src import config

K = config.CAMPAIGN["budget_share"]


def capture_at(y, p, k: float = K) -> float:
    """Share of all sign-ups found in the top k share of scores."""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(p))[: int(len(y) * k)]
    return y[top].sum() / max(y.sum(), 1)


def bootstrap(y, scores: dict, k: float = K, n: int = 500, seed: int = config.SEED) -> dict:
    """Paired bootstrap of capture@k: every model is scored on the same resamples."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    flags = {m: np.asarray(p) >= np.quantile(p, 1 - k) for m, p in scores.items()}
    out = {m: np.empty(n) for m in scores}
    for b in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        tot = max(yb.sum(), 1)
        for m, f in flags.items():
            out[m][b] = (yb * f[idx]).sum() / tot
    return out


def ci(a) -> str:
    lo, hi = np.percentile(a, [2.5, 97.5])
    return f"{np.mean(a):.1%} [{lo:.1%}, {hi:.1%}]"


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index; < 0.10 stable, 0.10-0.25 watch, >= 0.25 major shift."""
    edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(expected.dropna(), edges)[0] / max(expected.notna().sum(), 1), 1e-4, None)
    pa = np.clip(np.histogram(actual.dropna(), edges)[0] / max(actual.notna().sum(), 1), 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def decile_table(y, p) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=[f"D{i}" for i in range(1, 11)])
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), signups=("y", "sum"), avg_score=("p", "mean"))
    t["signup_rate"] = t.signups / t.customers
    t["lift"] = t.signup_rate / d.y.mean()
    t["cum_capture"] = t.signups.cumsum() / t.signups.sum()
    return t


def rules_score(df: pd.DataFrame):
    """A points score marketing could build without a model; income breaks ties."""
    rules = [("has_payroll_deposit", lambda s: s == 1, "payroll deposit"),
             ("digital_logins_30d", lambda s: s >= s.median(), "logins >= median"),
             ("bureau_score", lambda s: s >= 700, "bureau >= 700"),
             ("products_added_3m", lambda s: s > 0, "added a product"),
             ("age", lambda s: s.between(22, 40), "age 22-40")]
    pts = sum(cond(df[col]).astype(float) for col, cond, _ in rules if col in df)
    return (pts + df["income"].rank(pct=True) * 0.01).values, [label for col, _, label in rules if col in df]


def profit_curve(y, p, step: float = 0.05, c: dict = config.CAMPAIGN) -> pd.DataFrame:
    """Sign-ups, cost and net value as the campaign targets deeper into the ranked list."""
    y_sorted = np.asarray(y)[np.argsort(-np.asarray(p))]
    rows = []
    for s in np.arange(step, 1 + 1e-9, step):
        k = int(len(y_sorted) * s)
        signups = int(y_sorted[:k].sum())
        cost = k * c["cost_per_offer"]
        rows.append({"target_share": round(s, 2), "offers": k, "signups": signups, "cost": cost,
                     "value": signups * c["value_per_card"], "net": signups * c["value_per_card"] - cost})
    t = pd.DataFrame(rows)
    t["marginal_cost_per_signup"] = t.cost.diff().fillna(t.cost) / t.signups.diff().fillna(t.signups).replace(0, np.nan)
    return t


def campaign_case(y, p, c: dict = config.CAMPAIGN) -> pd.DataFrame:
    """Model targeting vs random targeting at the same budget."""
    y = np.asarray(y)
    k = int(len(y) * c["budget_share"])
    rows = []
    for name, signups in [("Random targeting", y.mean() * k),
                          ("Model top-scored", y[np.argsort(-np.asarray(p))[:k]].sum())]:
        cost = k * c["cost_per_offer"]
        rows.append({"strategy": name, "offers": k, "signups": round(signups), "cost": round(cost),
                     "value": round(signups * c["value_per_card"]),
                     "net": round(signups * c["value_per_card"] - cost),
                     "cost_per_signup": round(cost / max(signups, 1), 2)})
    return pd.DataFrame(rows)


def holdout_size(p_treated: float, lift: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Customers per arm to detect a relative incremental lift in sign-up rate (two-proportion z-test)."""
    p1, p2 = p_treated / (1 + lift), p_treated
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = ((za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / (p2 - p1)) ** 2
    return int(np.ceil(n))
