"""Run the whole project end to end: data -> models -> evaluation -> experiments.

    python -m src.pipeline                 # about 2 minutes
    python -m src.pipeline --skip-data     # reuse data/customers.csv
"""
import argparse

from src import config, data, evaluate, experiments, models


def main(skip_data: bool, customers: int) -> None:
    if not (skip_data and config.DATA_CSV.exists()):
        print("1/4  Creating data ...")
        data.main(customers)
    print("2/4  Training models ...")
    run = models.train_all()
    print(run["comparison"].to_string(index=False))
    print("3/4  Evaluating ...")
    evaluate.main()
    print("4/4  Running experiments ...")
    experiments.run(c=experiments.context(run))
    print(f"\nDone. Tables in {config.TABLE_DIR}, figures in {config.FIG_DIR}, summary in reports/experiments.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--customers", type=int, default=50_000)
    a = p.parse_args()
    main(a.skip_data, a.customers)
