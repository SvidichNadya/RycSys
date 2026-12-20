"""Точка входа: валидация -> финальное обучение -> answer.csv.

    python run.py --data-dir data --out answer.csv
"""
import argparse
import json
import logging

import numpy as np

from recsys.config import Config, US_PER_HOUR
from recsys.data import load_data
from recsys.pipeline import fit_final, predict_requests, run_validation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="answer.csv")
    ap.add_argument("--history-days", type=int, default=None, help="сколько последних суток истории держать в памяти (по умолчанию из Config)")
    ap.add_argument("--report", default="validation_report.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = Config() if args.history_days is None else Config(history_days=args.history_days)
    np.random.seed(cfg.seed)
    data = load_data(args.data_dir, cfg.history_days)

    # Окно якорей для псевдо-запросов берём из теста: на каком расстоянии до среза бывают anchor-просмотры.
    lag = -data.requests["anchor_view_offset_us"].to_numpy()
    window_us = int(np.clip(np.quantile(lag, 0.99), US_PER_HOUR, 7 * 24 * US_PER_HOUR))

    report, best_iter, folds, imp = run_validation(data, cfg, window_us)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("top features by gain:\n", imp.head(10).round(1).to_string())
    with open(args.report, "w") as f:
        json.dump({"metrics": report, "best_iteration": best_iter, "anchor_window_us": window_us}, f, indent=2)

    model = fit_final(folds, best_iter, cfg)
    answer, _ = predict_requests(data, model, cfg)
    answer.to_csv(args.out, index=False, encoding="utf-8")
    print(f"saved {args.out}: {len(answer)} rows, "
          f"{(answer['item_ids'] == '').sum()} empty")


if __name__ == "__main__":
    main()
