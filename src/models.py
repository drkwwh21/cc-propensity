"""Train the baseline and the two boosted models on an out-of-time split.

    python -m src.models

Writes models/*.joblib, reports/tables/model_comparison.csv and
reports/tables/test_predictions.csv.
"""
import time
import warnings

import joblib
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src import config, data
from src.metrics import capture_at

warnings.filterwarnings("ignore", message=".*eval_set.*")

LGBM_PARAMS = dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=config.SEED, verbose=-1)


def grouped_holdout(X, y, groups, size=0.2):
    """Early-stopping slice that holds out whole customers (they recur across months)."""
    fit, val = next(GroupShuffleSplit(1, test_size=size, random_state=config.SEED).split(X, y, groups))
    return X.iloc[fit], X.iloc[val], y.iloc[fit], y.iloc[val]


def fit_logistic(train, num, cat):
    m = Pipeline([("prep", data.linear_preprocessor(num, cat)),
                  ("model", LogisticRegression(C=0.5, max_iter=2000))])
    return m.fit(train[num + cat], train[config.TARGET])


def fit_lgbm(X, y, groups, **overrides):
    X_fit, X_val, y_fit, y_val = grouped_holdout(X, y, groups)
    m = lgb.LGBMClassifier(**{**LGBM_PARAMS, **overrides})
    m.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def fit_xgb(X, y, groups):
    X_fit, X_val, y_fit, y_val = grouped_holdout(X, y, groups)
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=5,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=1, eval_metric="aucpr",
                          early_stopping_rounds=50, random_state=config.SEED, n_jobs=-1)
    return m.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)


def train_all(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    df = data.load() if df is None else df
    num, cat = data.feature_columns(df)
    train, test, test_month = data.out_of_time_split(df)
    X_tr, cats = data.tree_frame(train, num, cat)
    X_te, _ = data.tree_frame(test, num, cat, cats)
    y_tr, y_te, g_tr = train[config.TARGET], test[config.TARGET], train[config.ID_COL]

    models, preds, rows = {}, {}, []
    for name, fit, predict in [
        ("Logistic", lambda: fit_logistic(train, num, cat), lambda m: m.predict_proba(test[num + cat])[:, 1]),
        ("LightGBM", lambda: fit_lgbm(X_tr, y_tr, g_tr), lambda m: m.predict_proba(X_te)[:, 1]),
        ("XGBoost", lambda: fit_xgb(X_tr, y_tr, g_tr), lambda m: m.predict_proba(X_te)[:, 1]),
    ]:
        t0 = time.perf_counter()
        models[name] = fit()
        seconds = time.perf_counter() - t0
        preds[name] = predict(models[name])
        rows.append({"model": name, "roc_auc": roc_auc_score(y_te, preds[name]),
                     "pr_auc": average_precision_score(y_te, preds[name]),
                     f"capture_at_{config.CAMPAIGN['budget_share']:.0%}": capture_at(y_te, preds[name]),
                     "train_seconds": seconds})
    comparison = pd.DataFrame(rows).round(4)
    predictions = pd.DataFrame({config.ID_COL: test[config.ID_COL].values, config.TARGET: y_te.values,
                                **{f"p_{k.lower()}": v for k, v in preds.items()}})
    if save:
        config.MODELS_DIR.mkdir(exist_ok=True)
        config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        for name, m in models.items():
            joblib.dump({"model": m, "num": num, "cat": cat, "categories": cats},
                        config.MODELS_DIR / f"{name.lower()}.joblib")
        comparison.to_csv(config.TABLE_DIR / "model_comparison.csv", index=False)
        predictions.to_csv(config.TABLE_DIR / "test_predictions.csv", index=False)
    return {"models": models, "preds": predictions, "comparison": comparison, "test_month": test_month,
            "train": train, "test": test, "num": num, "cat": cat, "categories": cats}


if __name__ == "__main__":
    out = train_all()
    print(f"Test month {out['test_month']}\n", out["comparison"].to_string(index=False))
