"""Evidence for DECISIONS.md: each function answers one modelling question.

    python -m src.experiments          # all, about 1 minute
    python -m src.experiments --only cv ablation

Each experiment returns (table, note) and the CLI writes reports/tables/exp_<name>.csv
plus reports/experiments.md with every table in one place.
"""
import argparse
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, KFold

from src import config, data, models
from src.metrics import K, bootstrap, capture_at, ci, psi, rules_score


def context(run: dict | None = None) -> SimpleNamespace:
    """Everything the experiments share: split, matrices, reference LightGBM and its test scores."""
    run = run or models.train_all(save=False)
    c = SimpleNamespace(**run)
    c.X_tr, _ = data.tree_frame(c.train, c.num, c.cat, c.categories)
    c.X_te, _ = data.tree_frame(c.test, c.num, c.cat, c.categories)
    c.y_tr, c.y_te, c.g_tr = c.train[config.TARGET], c.test[config.TARGET], c.train[config.ID_COL]
    c.p = c.preds["p_lightgbm"].values
    return c


def benchmarks(c):
    """Does the model beat what marketing could do without one?"""
    rule, used = rules_score(c.test)
    scores = {"Random": np.random.default_rng(config.SEED).random(len(c.test)), "Rules score": rule, "LightGBM": c.p}
    boot = bootstrap(c.y_te, scores)
    table = pd.DataFrame([{"strategy": m, f"capture_at_{K:.0%} (95% CI)": ci(boot[m]),
                           "pr_auc": round(average_precision_score(c.y_te, s), 3)} for m, s in scores.items()])
    gain = boot["LightGBM"] - boot["Rules score"]
    verdict = "clear win" if np.percentile(gain, 2.5) > 0 else "not a clear win"
    return table, f"Rules: {', '.join(used)}. LightGBM minus rules score: {ci(gain)} ({verdict})."


def validation_design(c):
    """How optimistic is each shortcut compared with the out-of-time test?"""
    res = []
    for name, splitter, groups in [("Random row split (5-fold)", KFold(5, shuffle=True, random_state=config.SEED), None),
                                   ("Customer-grouped (5-fold)", GroupKFold(5), c.g_tr)]:
        caps, prs = [], []
        for tr, va in splitter.split(c.X_tr, c.y_tr, groups):
            m = lgb.LGBMClassifier(**{**models.LGBM_PARAMS, "n_estimators": 300}).fit(c.X_tr.iloc[tr], c.y_tr.iloc[tr])
            p = m.predict_proba(c.X_tr.iloc[va])[:, 1]
            caps.append(capture_at(c.y_tr.iloc[va], p))
            prs.append(average_precision_score(c.y_tr.iloc[va], p))
        res.append((name, np.mean(caps), np.std(caps), np.mean(prs)))
    res.append((f"Out-of-time test ({c.test_month})", capture_at(c.y_te, c.p), 0.0, average_precision_score(c.y_te, c.p)))
    table = pd.DataFrame(res, columns=["scheme", f"capture_at_{K:.0%}", "fold_sd", "pr_auc"]).round(4)
    r, g, o = table.iloc[:, 1]
    return table, (f"Versus out-of-time: random split {r - o:+.1%} pts, grouped split {g - o:+.1%} pts. "
                   f"Random minus grouped ({r - g:+.1%} pts) is the repeat-customer leak; the rest is time.")


def ablation(c):
    """Drop one feature family at a time; the capture lost is that family's contribution."""
    fams = {f: [x for x in cols if x in c.X_tr.columns] for f, cols in config.FEATURE_FAMILIES.items()}
    fams = {f: cols for f, cols in fams.items() if cols}
    scores = {"All features": c.p}
    for fam, cols in fams.items():
        keep = [x for x in c.X_tr.columns if x not in cols]
        scores[fam] = models.fit_lgbm(c.X_tr[keep], c.y_tr, c.g_tr).predict_proba(c.X_te[keep])[:, 1]
    boot = bootstrap(c.y_te, scores)
    rows = []
    for fam in fams:
        d = boot["All features"] - boot[fam]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"family": fam, "columns": ", ".join(fams[fam]), "contribution_mean": d.mean(),
                     "ci_low": lo, "ci_high": hi, "verdict": "keep" if lo > 0 else "no clear gain"})
    table = pd.DataFrame(rows).sort_values("contribution_mean", ascending=False).round(4)
    return table, f"Contribution = capture@{K:.0%} lost when the family is removed (paired bootstrap)."


def monotone(c):
    """Do business-logic constraints cost accuracy?"""
    cons = [config.MONOTONE.get(col, 0) for col in c.X_tr.columns]
    m = models.fit_lgbm(c.X_tr, c.y_tr, c.g_tr, monotone_constraints=cons, monotone_constraints_method="advanced")
    boot = bootstrap(c.y_te, {"Unconstrained": c.p, "Monotonic": m.predict_proba(c.X_te)[:, 1]})
    table = pd.DataFrame([{"model": k, f"capture_at_{K:.0%} (95% CI)": ci(v)} for k, v in boot.items()])
    used = [col for col, v in zip(c.X_tr.columns, cons) if v]
    return table, f"Constrained: {', '.join(used)}. Change: {ci(boot['Monotonic'] - boot['Unconstrained'])}."


def segments(c):
    """Selection, capture and calibration by group: the fairness and segment check."""
    t = data.add_age_band(c.test).assign(p=c.p)
    t["selected"] = t.p >= np.quantile(t.p, 1 - K)
    tables = []
    for col in [x for x in config.AUDIT_COLUMNS if x in t]:
        g = t.groupby(col, observed=True).apply(lambda s: pd.Series({
            "customers": len(s), "signup_rate": s[config.TARGET].mean(), "selected_rate": s.selected.mean(),
            "capture": (s[config.TARGET] * s.selected).sum() / max(s[config.TARGET].sum(), 1),
            "calibration_ratio": s.p.mean() / max(s[config.TARGET].mean(), 1e-9)}), include_groups=False)
        tables.append(g[g.customers >= 300].reset_index().rename(columns={col: "group"}).assign(attribute=col))
    table = pd.concat(tables, ignore_index=True)[["attribute", "group", "customers", "signup_rate",
                                                  "selected_rate", "capture", "calibration_ratio"]].round(4)
    return table, "Calibration ratio = mean predicted / actual (1.00 ideal). Watch low capture or ratios far from 1."


def drift(c):
    """Which features moved between the training months and the test month?"""
    table = pd.DataFrame([{"feature": f, "psi": psi(c.train[f], c.test[f])} for f in c.num])
    table = table.sort_values("psi", ascending=False).head(10).round(4)
    table["flag"] = np.select([table.psi >= 0.25, table.psi >= 0.10], ["major shift", "watch"], "stable")
    return table, "PSI < 0.10 stable, 0.10-0.25 watch, >= 0.25 major shift."


EXPERIMENTS = {"benchmarks": benchmarks, "validation_design": validation_design, "ablation": ablation,
               "monotone": monotone, "segments": segments, "drift": drift}


def run(only=None, c=None) -> dict:
    c = c or context()
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results, md = {}, [f"# Experiment results\n\nTest month {c.test_month}. Brackets are 95% bootstrap intervals.\n"]
    for name, fn in EXPERIMENTS.items():
        if only and name not in only:
            continue
        print(f"Running {name} ...")
        table, note = fn(c)
        table.to_csv(config.TABLE_DIR / f"exp_{name}.csv", index=False)
        results[name] = (table, note)
        md += [f"## {name.replace('_', ' ').capitalize()}\n", table.to_markdown(index=False), f"\n{note}\n"]
        print(table.to_string(index=False), "\n", note, "\n")
    (config.REPORTS_DIR / "experiments.md").write_text("\n".join(md))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    run(p.parse_args().only)
