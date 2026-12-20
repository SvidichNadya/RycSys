"""Проверка формата answer.csv: заголовок, все request_id, ≤10 уникальных айтемов в строке.

    python scripts/check_answer.py answer.csv data/requests.parquet [data/catalog.parquet]
"""
import sys

import pandas as pd

ans = pd.read_csv(sys.argv[1], dtype={"item_ids": str}, keep_default_na=False)
req = pd.read_parquet(sys.argv[2])
assert list(ans.columns) == ["request_id", "item_ids"], "неверный заголовок"
assert ans["request_id"].tolist() == req["request_id"].tolist(), "request_id не совпадают/другой порядок"
lens = ans["item_ids"].map(lambda s: len(s.split()))
assert ans["item_ids"].map(lambda s: len(set(s.split())) == len(s.split())).all(), "дубликаты в строке"
assert (lens <= 10).all()
print(f"OK: {len(ans)} запросов; ровно 10 айтемов у {(lens == 10).mean():.1%}; пустых {(lens == 0).sum()}")

if len(sys.argv) > 3:                                             # проверка ограничений: активный, та же группа, не якорь
    cat = pd.read_parquet(sys.argv[3]).set_index("item_id")
    bad = 0
    for q, s in zip(req.itertuples(), ans["item_ids"]):
        a = cat.loc[q.anchor_item_id] if q.anchor_item_id in cat.index else None
        for it in map(int, s.split()):
            ok = a is not None and it in cat.index and it != q.anchor_item_id and \
                 cat.at[it, "microcat_id"] == a["microcat_id"] and cat.at[it, "region_id"] == a["region_id"]
            bad += not ok
    assert bad == 0, f"{bad} нарушений ограничений (активность/микрокатегория/регион/якорь)"
    print("OK: ограничения выдачи соблюдены")
