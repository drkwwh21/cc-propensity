"""Business evaluation of the trained models: tables and figures for the report.

    python -m src.evaluate        # needs python -m src.models first

Writes reports/tables/{deciles,campaign_case,profit_curve}.csv and
reports/figures/{gains,deciles,calibration,shap_importance,profit_curve}.png.
"""
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src import config, data, viz
from src.metrics import campaign_case, decile_table, profit_curve, rules_score

warnings.filterwarnings("ignore")
K = config.CAMPAIGN["budget_share"]


def plot_gains(y, scores: dict):
    y = np.asarray(y)
    share = np.arange(1, len(y) + 1) / len(y)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, p in scores.items():
        cum = np.cumsum(y[np.argsort(-np.asarray(p))]) / y.sum()
        ax.plot(share, cum, color=viz.MODEL_COLORS[name], label=name, linewidth=1.8,
                linestyle="--" if name == "Random" else "-")
    ax.axvline(K, color=viz.TEXT_2, linewidth=0.8, linestyle=":")
    ax.text(K, 0.03, f" budget {K:.0%}", fontsize=8, color=viz.TEXT_2)
    viz.pct(ax, "x"); viz.pct(ax, "y"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Share of customers targeted (highest scores first)")
    ax.set_ylabel("Share of sign-ups captured")
    ax.set_title("Cumulative gains, out-of-time test"); ax.legend(loc="lower right")
    return fig


def plot_deciles(dec: pd.DataFrame, base: float):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(1, 11)
    ax.bar(x, dec.signup_rate.values, color=viz.BLUE, width=0.65, edgecolor="white", linewidth=2)
    ax.axhline(base, color=viz.GREY, linestyle="--", linewidth=1)
    ax.text(10.4, base, f"base {base:.1%}", va="bottom", ha="right", fontsize=8, color=viz.TEXT_2)
    for xi in range(3):
        ax.text(xi + 1, dec.signup_rate.iloc[xi], f"{dec.lift.iloc[xi]:.1f}×", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, dec.index); viz.pct(ax, decimals=1)
    ax.set_xlabel("Score decile (D1 = highest scores)")
    ax.set_title("Sign-up rate by score decile, with lift over base")
    return fig


def plot_calibration(y, p):
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    lim = max(frac.max(), mean.max()) * 1.1
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, lim], [0, lim], color=viz.GREY, linestyle="--", linewidth=1)
    ax.plot(mean, frac, marker="o", color=viz.BLUE)
    viz.pct(ax, "x", 1); viz.pct(ax, "y", 1); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted sign-up probability (decile mean)"); ax.set_ylabel("Observed sign-up rate")
    ax.set_title("Calibration, out-of-time test")
    return fig


def shap_values(bundle: dict, df: pd.DataFrame, n: int = 5000):
    import shap
    X, _ = data.tree_frame(df.sample(min(n, len(df)), random_state=config.SEED),
                           bundle["num"], bundle["cat"], bundle["categories"])
    sv = shap.TreeExplainer(bundle["model"]).shap_values(X)
    return X, (sv[1] if isinstance(sv, list) else sv)


def plot_shap_importance(X, sv, top: int = 12):
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=viz.BLUE, height=0.6, edgecolor="white", linewidth=2)
    ax.grid(axis="x", color="#ececec"); ax.grid(axis="y", visible=False)
    ax.set_title("What drives the score: mean |SHAP value| (log-odds)")
    return fig, imp


def plot_profit(curve: pd.DataFrame):
    best = curve.loc[curve.net.idxmax()]
    money = plt.matplotlib.ticker.StrMethodFormatter("${x:,.0f}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(curve.target_share, curve.net, marker="o", markersize=4, color=viz.BLUE)
    ax.scatter([best.target_share], [best.net], s=70, color=viz.BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"peak: top {best.target_share:.0%}\n${best.net:,.0f}", (best.target_share, best.net),
                textcoords="offset points", xytext=(-12, -40), ha="right", fontsize=9)
    viz.pct(ax, "x"); ax.yaxis.set_major_formatter(money)
    ax.set_xlabel("Share of customers targeted"); ax.set_title("Net campaign value")
    ax = axes[1]
    ax.plot(curve.target_share, curve.marginal_cost_per_signup, marker="o", markersize=4, color=viz.ORANGE)
    v = config.CAMPAIGN["value_per_card"]
    ax.axhline(v, color=viz.GREY, linestyle="--", linewidth=1)
    ax.text(0.98, v, f"value per card ${v:.0f}", ha="right", va="bottom", fontsize=8, color=viz.TEXT_2,
            transform=ax.get_yaxis_transform())
    ax.set_ylim(0, v * 3); viz.pct(ax, "x"); ax.yaxis.set_major_formatter(money)
    ax.set_xlabel("Share of customers targeted"); ax.set_title("Cost of each extra sign-up (next 5% slice)")
    fig.tight_layout()
    return fig


def main() -> None:
    plt.switch_backend("Agg")
    viz.use_style()
    preds = pd.read_csv(config.TABLE_DIR / "test_predictions.csv", dtype={config.ID_COL: str})
    df = data.load()
    _, test, _ = data.out_of_time_split(df)
    test = test.merge(preds[[config.ID_COL, "p_lightgbm", "p_xgboost", "p_logistic"]], on=config.ID_COL)
    y, p = test[config.TARGET].values, test["p_lightgbm"].values

    dec = decile_table(y, p)
    curve = profit_curve(y, p)
    case = campaign_case(y, p)
    for name, t in [("deciles", dec.reset_index()), ("profit_curve", curve), ("campaign_case", case)]:
        t.round(4).to_csv(config.TABLE_DIR / f"{name}.csv", index=False)

    rule, _ = rules_score(test)
    viz.save(plot_gains(y, {"LightGBM": p, "XGBoost": test.p_xgboost.values, "Logistic": test.p_logistic.values,
                            "Rules score": rule, "Random": np.random.default_rng(0).random(len(y))}), "gains")
    viz.save(plot_deciles(dec, y.mean()), "deciles")
    viz.save(plot_calibration(y, p), "calibration")
    viz.save(plot_profit(curve), "profit_curve")
    X, sv = shap_values(joblib.load(config.MODELS_DIR / "lightgbm.joblib"), test)
    viz.save(plot_shap_importance(X, sv)[0], "shap_importance")

    best = curve.loc[curve.net.idxmax()]
    print(case.to_string(index=False))
    print(f"\nNet value peaks at the top {best.target_share:.0%} (${best.net:,.0f}); "
          f"figures in {config.FIG_DIR}, tables in {config.TABLE_DIR}")


if __name__ == "__main__":
    main()
