# Experiment results

Test month 2026-04. Brackets are 95% bootstrap intervals.

## Benchmarks

| strategy    | capture_at_20% (95% CI)   |   pr_auc |
|:------------|:--------------------------|---------:|
| Random      | 19.8% [17.5%, 22.0%]      |    0.025 |
| Rules score | 45.2% [42.6%, 48.2%]      |    0.064 |
| LightGBM    | 53.9% [51.0%, 56.8%]      |    0.105 |

Rules: payroll deposit, logins >= median, bureau >= 700, added a product, age 22-40. LightGBM minus rules score: 8.7% [6.1%, 11.2%] (clear win).

## Validation design

| scheme                     |   capture_at_20% |   fold_sd |   pr_auc |
|:---------------------------|-----------------:|----------:|---------:|
| Random row split (5-fold)  |           0.5553 |    0.0104 |   0.115  |
| Customer-grouped (5-fold)  |           0.5633 |    0.0075 |   0.1153 |
| Out-of-time test (2026-04) |           0.539  |    0      |   0.1053 |

Versus out-of-time: random split +1.6% pts, grouped split +2.4% pts. Random minus grouped (-0.8% pts) is the repeat-customer leak; the rest is time.

## Ablation

| family              | columns                                                                                     |   contribution_mean |   ci_low |   ci_high | verdict       |
|:--------------------|:--------------------------------------------------------------------------------------------|--------------------:|---------:|----------:|:--------------|
| capacity            | income, log_income, bureau_score, avg_balance, balance_trend_3m                             |              0.073  |   0.0484 |    0.0987 | keep          |
| momentum_engagement | digital_logins_30d, products_added_3m                                                       |              0.0381 |   0.0155 |    0.0625 | keep          |
| profile             | age, segment, province, acquisition_channel, tenure_months                                  |              0.0208 |   0.0017 |    0.0407 | keep          |
| wallet_share        | has_chequing, has_savings, has_mortgage, has_investments, has_payroll_deposit, num_products |              0.005  |  -0.0102 |    0.0189 | no clear gain |
| prior_refusals      | declined_card_offer_12m                                                                     |              0.0042 |  -0.0086 |    0.0162 | no clear gain |

Contribution = capture@20% lost when the family is removed (paired bootstrap).

## Monotone

| model         | capture_at_20% (95% CI)   |
|:--------------|:--------------------------|
| Unconstrained | 53.9% [51.0%, 56.8%]      |
| Monotonic     | 54.5% [51.6%, 57.7%]      |

Constrained: income, bureau_score, declined_card_offer_12m, log_income. Change: 0.6% [-0.5%, 1.8%].

## Segments

| attribute   | group         |   customers |   signup_rate |   selected_rate |   capture |   calibration_ratio |
|:------------|:--------------|------------:|--------------:|----------------:|----------:|--------------------:|
| age_band    | 25-34         |        6863 |        0.0484 |          0.4705 |    0.741  |              0.8894 |
| age_band    | 35-49         |       11064 |        0.0255 |          0.1917 |    0.461  |              1.0998 |
| age_band    | 50-64         |       11344 |        0.0226 |          0.1287 |    0.3672 |              1.0777 |
| age_band    | 65+           |       11691 |        0.0103 |          0.0279 |    0.1917 |              1.5454 |
| age_band    | <25           |        4973 |        0.0356 |          0.4124 |    0.7684 |              1.081  |
| segment     | affluent      |        3865 |        0.0285 |          0.2342 |    0.5182 |              1.028  |
| segment     | mass          |       24534 |        0.023  |          0.1895 |    0.5292 |              1.1639 |
| segment     | mass_affluent |       10367 |        0.0279 |          0.1926 |    0.5433 |              0.9648 |
| segment     | student       |        7169 |        0.0283 |          0.2282 |    0.5714 |              1.0275 |
| province    | AB            |        5541 |        0.0249 |          0.1965 |    0.6014 |              1.1042 |
| province    | BC            |        6502 |        0.0246 |          0.1984 |    0.5562 |              1.1037 |
| province    | MB            |        1572 |        0.0261 |          0.1921 |    0.439  |              1.028  |
| province    | NB            |         914 |        0.0263 |          0.2046 |    0.5    |              1.0677 |
| province    | NL            |         486 |        0.0226 |          0.214  |    0.4545 |              1.215  |
| province    | NS            |        1128 |        0.0266 |          0.1968 |    0.6333 |              1.0188 |
| province    | ON            |       18236 |        0.0239 |          0.2013 |    0.5206 |              1.1503 |
| province    | QC            |        9959 |        0.0278 |          0.1983 |    0.5307 |              0.9784 |
| province    | SK            |        1365 |        0.03   |          0.2132 |    0.6098 |              0.9337 |

Calibration ratio = mean predicted / actual (1.00 ideal). Watch low capture or ratios far from 1.

## Drift

| feature            |    psi | flag   |
|:-------------------|-------:|:-------|
| digital_logins_30d | 0.0132 | stable |
| tenure_months      | 0.0061 | stable |
| bureau_score       | 0.001  | stable |
| age                | 0.001  | stable |
| balance_trend_3m   | 0.0002 | stable |
| log_income         | 0.0001 | stable |
| income             | 0.0001 | stable |
| avg_balance        | 0.0001 | stable |
| num_products       | 0      | stable |
| products_added_3m  | 0      | stable |

PSI < 0.10 stable, 0.10-0.25 watch, >= 0.25 major shift.
