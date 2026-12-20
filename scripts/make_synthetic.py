"""Синтетические данные той же схемы — только чтобы проверить, что код работает end-to-end.

Не заменяет реальные данные: метрики на них ни о чём не говорят.
    python scripts/make_synthetic.py --out data_synth
"""
import argparse
import os

import numpy as np
import pandas as pd

US_H = 3_600_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--users", type=int, default=6000)
    ap.add_argument("--items", type=int, default=4000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(a.out, exist_ok=True)

    item_id = rng.permutation(np.arange(-a.items, a.items))[: a.items]
    cat = pd.DataFrame({
        "item_id": item_id,
        "microcat_id": rng.integers(0, 6, a.items),
        "location_id": rng.integers(0, 30, a.items),
    })
    cat["region_id"] = cat["location_id"] // 10
    pop = rng.pareto(1.5, a.items) + 1

    rows = []
    for u in range(a.users):
        mc = rng.integers(0, 6)                                   # у юзера есть «любимая» микрокатегория
        pool = np.where(cat["microcat_id"].to_numpy() == mc)[0]
        n = rng.integers(3, 40)
        items = rng.choice(pool, n, p=pop[pool] / pop[pool].sum())
        t = np.sort(-rng.uniform(0, 14 * 24 * US_H, n)).astype(np.int64)
        for i, ti in zip(items, t):
            rows.append((u, item_id[i], "view", ti))
            if rng.random() < 0.15:
                rows.append((u, item_id[i], "favorite", ti + int(US_H * 0.1)))
            if rng.random() < 0.06:
                rows.append((u, item_id[i], "first_text_message", ti + int(US_H * rng.uniform(0.1, 30))))
    h = pd.DataFrame(rows, columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
    h = h[h["event_time_offset_us"] <= 0]                         # будущее относительно среза в историю не попадает
    h = h.merge(cat, on="item_id")
    h.to_parquet(f"{a.out}/history.parquet", index=False)
    cat.to_parquet(f"{a.out}/catalog.parquet", index=False)

    v = h[(h["event_type"] == "view") & (h["event_time_offset_us"] > -24 * US_H)]
    v = v.drop_duplicates(["user_id", "item_id"]).sample(min(3000, len(v)), random_state=0)
    req = pd.DataFrame({
        "request_id": [f"r_{u}_{i}" for u, i in zip(v["user_id"], v["item_id"])],
        "user_id": v["user_id"].to_numpy(), "anchor_item_id": v["item_id"].to_numpy(),
        "anchor_view_offset_us": v["event_time_offset_us"].to_numpy(),
    })
    req.to_parquet(f"{a.out}/requests.parquet", index=False)
    print(len(cat), len(h), len(req))


if __name__ == "__main__":
    main()
