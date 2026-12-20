"""Загрузка данных и общие индексы."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Тип события храним как int8 (строки на сотнях миллионов строк съедают память)
EVENT_NAMES = ["view", "favorite", "first_text_message"]
EV_VIEW, EV_FAV, EV_MSG = 0, 1, 2
HISTORY_COLS = ["user_id", "item_id", "event_type", "event_time_offset_us"]


def encode_events(s: pd.Series) -> np.ndarray:
    codes = s.astype(str).map({n: i for i, n in enumerate(EVENT_NAMES)})
    if codes.isna().any():
        raise ValueError(f"unknown event_type: {s[codes.isna()].unique()[:5]}")
    return codes.to_numpy(dtype=np.int8)


def read_history(path: str, history_days: int = 0) -> pd.DataFrame:
    """Чтение порциями и только нужных колонок; события старше history_days отбрасываются на лету."""
    min_t = -history_days * 24 * 3_600_000_000 if history_days else None
    parts = []
    for b in pq.ParquetFile(path).iter_batches(batch_size=2_000_000, columns=HISTORY_COLS):
        d = b.to_pandas()
        if min_t is not None:
            d = d[d["event_time_offset_us"] >= min_t]
        d["ev"] = encode_events(d.pop("event_type"))
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


@dataclass
class Data:
    catalog: pd.DataFrame      # только активные объявления + item_idx, group
    history: pd.DataFrame      # события + item_idx + t (offset в мкс, <= 0)
    requests: pd.DataFrame
    n_items: int
    item_ids: np.ndarray       # item_idx -> item_id
    item_group: np.ndarray     # item_idx -> код (microcat, region); -1 если объявление неактивно
    item_location: np.ndarray  # item_idx -> location_id; -1 если неактивно
    pools: dict                # group -> np.ndarray[item_idx] активных айтемов группы
    user_index: pd.Index = None  # user_id -> int32-код (в history и requests user_id уже перекодирован)


def load_data(data_dir: str, history_days: int = 0) -> Data:
    catalog = pd.read_parquet(f"{data_dir}/catalog.parquet")
    history = read_history(f"{data_dir}/history.parquet", history_days)
    requests = pd.read_parquet(f"{data_dir}/requests.parquet")
    return build_data(catalog, history, requests)


def build_data(catalog: pd.DataFrame, history: pd.DataFrame, requests: pd.DataFrame) -> Data:
    catalog = catalog.drop_duplicates("item_id").reset_index(drop=True)
    # Индекс = каталог ∪ айтемы из истории. Неактивные (вне каталога) нужны, чтобы
    # учитывать их в co-visitation и истории пользователя, но рекомендовать их нельзя.
    all_ids = pd.Index(pd.unique(np.concatenate([catalog["item_id"].to_numpy(),
                                                 history["item_id"].to_numpy()])))
    n = len(all_ids)

    catalog = catalog.assign(item_idx=all_ids.get_indexer(catalog["item_id"]))
    catalog["group"] = catalog.groupby(["microcat_id", "region_id"]).ngroup()

    item_group = np.full(n, -1, dtype=np.int64)
    item_location = np.full(n, -1, dtype=np.int64)
    item_group[catalog["item_idx"]] = catalog["group"]
    item_location[catalog["item_idx"]] = catalog["location_id"]
    pools = {g: idx.to_numpy() for g, idx in catalog.groupby("group")["item_idx"]}

    if "ev" not in history:
        history = history.assign(ev=encode_events(history["event_type"]))
    history = history[["user_id", "item_id", "ev", "event_time_offset_us"]].rename(
        columns={"event_time_offset_us": "t"})
    users = pd.Index(pd.unique(np.concatenate([history["user_id"].to_numpy(), requests["user_id"].to_numpy()])))
    history["user_id"] = users.get_indexer(history["user_id"]).astype(np.int32)
    requests = requests.assign(user_id=users.get_indexer(requests["user_id"]).astype(np.int32))
    history["item_idx"] = all_ids.get_indexer(history["item_id"]).astype(np.int32)
    history = history.drop(columns="item_id")
    return Data(catalog, history, requests, n, all_ids.to_numpy(), item_group, item_location, pools, users)
