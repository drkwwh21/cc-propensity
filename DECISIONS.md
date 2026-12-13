# Decision log

One row per modelling choice: the options weighed, the choice, and the evidence behind it.
Evidence comes from the notebooks and `python -m src.pipeline` (tables in `reports/tables/`).
Numbers are from the fake dataset (50,000 customers, test month 2026-04). Brackets are 95% bootstrap intervals.

| # | Decision | Options considered | Chosen | Evidence | Trade-off accepted |
| --- | --- | --- | --- | --- | --- |
| 1 | Business metric | Accuracy, ROC AUC, PR AUC, capture@k | Capture@20% + PR AUC | Base rate 2.5%: accuracy is meaningless; the campaign acts on the top of the list | Less comparable to published AUCs |
| 2 | Bar to beat | Random, rules score, logistic | Must beat the rules score | Rules 45.2% vs LightGBM 53.9% [51.0, 56.8]; random 19.8% | Rules score is easier to explain |
| 3 | Validation design | Random CV, grouped CV, out-of-time | Out-of-time test; grouped splits inside training | Random CV 55.5%, grouped CV 56.3%, out-of-time 53.9%. Both CV schemes optimistic by 1.6-2.4 pts; the gap came from time, not repeat customers | Fewer months to train on |
| 4 | Model family | Logistic, LightGBM, XGBoost | **Open: tie** | Capture 54.2% / 53.9% / 54.8%; PR AUC 0.091 / 0.105 / 0.103. Boosted models rank the very top better; capture is a tie | Logistic is simpler to explain; boosted models catch more of the top decile |
| 5 | Imbalance handling | SMOTE, undersampling, class weights, none | None + early stopping on PR AUC | Calibration ratio 0.89-1.22 across groups, except 65+ at 1.55 (see #8). SMOTE not yet tested | Slower convergence |
| 6 | Feature families | Keep all, drop weak families | Keep capacity, engagement, profile; review wallet share and prior refusals | Drop-one contribution: capacity +7.3 pts [4.8, 9.9], engagement +3.8 [1.6, 6.3], profile +2.1 [0.2, 4.1]; wallet share +0.5 and prior refusals +0.4, both intervals span 0 | Payroll deposit is in "wallet share"; test it on its own before dropping |
| 7 | Monotonic constraints | None; on income, bureau score, refusals | Constrained | +0.6 pts [-0.5, 1.8]: no accuracy cost | Cannot learn non-monotone effects in those columns |
| 8 | Sensitive attributes | Include age, exclude, audit only | Keep age; flag for review | 65+ selected at 2.8% vs 47% for 25-34; model over-predicts 65+ (calibration 1.55) | Needs a business and compliance decision |
| 9 | Campaign cutoff | Fixed 20% budget, profit-maximising | Present both | Net value peaks at the top 70% ($114K vs $90K at 20%) under $2.50 per offer and $180 per card; the answer moves a lot with those assumptions | Deeper targeting needs more budget |
| 10 | Proving impact | Trust propensity, randomised holdout | Holdout before scaling | Detecting a 30% incremental lift needs ~3,600 customers per arm, within one month's targeted group (~9,200) | Some sign-ups forgone in the holdout |
| 11 | Drift monitoring | None, PSI, PSI + score + calibration | PSI + score distribution + calibration | A planted 15% rise in logins gave PSI 0.013: PSI alone misses mild shifts | More monitoring to maintain |
