"""Валидация (temporal split), обучение ранкера и инференс."""
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from .candidates import FEATURES, build_candidates
from .config import Config, US_PER_HOUR
from .data import EV_MSG, EV_VIEW, Data
from .metrics import mean_metric, ndcg_at_k, recall_at_k
from .snapshot import Snapshot

log = logging.getLogger("i2i")


# ------------------------------------------------------------------ псевдо-запросы
def make_pseudo_requests(data: Data, cutoff: int, window_us: int, cfg: Config) -> pd.DataFrame:
    """Имитация тестовых запросов на срезе `cutoff`: просмотры за последние window_us до среза."""
    h = data.history
    v = h[(h["ev"] == EV_VIEW) & (h["t"] <= cutoff) & (h["t"] > cutoff - window_us)]
    v = v[data.item_group[v["item_idx"].to_numpy()] >= 0]       # якорь должен быть активным
    v = v.sort_values("t").drop_duplicates(["user_id", "item_idx"], keep="last")
    if len(v) > cfg.max_requests_per_cutoff:
        v = v.sample(cfg.max_requests_per_cutoff, random_state=cfg.seed)
    return (v[["user_id", "item_idx", "t"]].rename(columns={"item_idx": "anchor_idx"})
            .sort_values(["user_id", "anchor_idx"]).reset_index(drop=True))


def future_messages(data: Data, cutoff: int, cfg: Config) -> pd.DataFrame:
    """Положительные пары (user, item): первое сообщение в (cutoff, cutoff + horizon]."""
    h = data.history
    m = h[(h["ev"] == EV_MSG) & (h["t"] > cutoff)
          & (h["t"] <= cutoff + cfg.horizon_h * US_PER_HOUR)]
    return m[["user_id", "item_idx"]].drop_duplicates().rename(columns={"item_idx": "cand"}).assign(label=1)


def attach_labels(df: pd.DataFrame, pos: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(pos, on=["user_id", "cand"], how="left")
    df["label"] = df["label"].fillna(0).astype(np.int8)
    return df


def truth_sets(req: pd.DataFrame, pos: pd.DataFrame, snap: Snapshot) -> dict:
    """R_q: допустимые айтемы с будущим сообщением (та же группа, не якорь, ещё без сообщения до среза)."""
    d = snap.data
    t = req[["qpos", "user_id", "anchor_idx"]].merge(pos[["user_id", "cand"]], on="user_id")
    t = t[(d.item_group[t["cand"]] == d.item_group[t["anchor_idx"]]) & (t["cand"] != t["anchor_idx"])
          & (d.item_group[t["cand"]] >= 0)]
    t = t[[c not in snap.user_msgd.get(u, ()) for u, c in zip(t["user_id"], t["cand"])]]
    truth = {q: set() for q in req["qpos"]}
    for q, c in zip(t["qpos"], t["cand"]):
        truth[q].add(c)
    return truth


# -------------------------------------------------------------------- датасеты
def build_fold(data: Data, cutoff: int, window_us: int, cfg: Config):
    snap = Snapshot(data, cutoff, cfg)
    req = make_pseudo_requests(data, cutoff, window_us, cfg).assign(qpos=lambda d: d.index)
    pos = future_messages(data, cutoff, cfg)
    cand = attach_labels(build_candidates(snap, req), pos)
    truth = truth_sets(req, pos, snap)
    log.info("cutoff=%d: %d requests, %d candidates, %d positives in cands, %d positives total",
             cutoff, len(req), len(cand), cand["label"].sum(), sum(len(v) for v in truth.values()))
    return None, req, cand, truth                              # snap не храним: освобождаем память


def evaluate(cand: pd.DataFrame, scores: np.ndarray, truth: dict, k=10) -> dict:
    d = cand.assign(score=scores).sort_values(["qpos", "score"], ascending=[True, False])
    ranked = d.groupby("qpos")["cand"].apply(list).to_dict()
    cand_order = cand.groupby("qpos")["cand"].apply(list).to_dict()
    return {
        f"ndcg@{k}": mean_metric(ndcg_at_k, ranked, truth, k=k),
        "recall@100_candidates": mean_metric(recall_at_k, cand_order, truth, k=100),
        "recall@10": mean_metric(recall_at_k, ranked, truth, k=10),
    }


# ---------------------------------------------------------------------- ранкер
def _lgb_dataset(df: pd.DataFrame) -> lgb.Dataset:
    # только группы с хотя бы одним позитивом: у остальных нет сигнала для lambdarank
    pos_q = df.groupby("qpos")["label"].transform("max") > 0
    d = df[pos_q]
    return lgb.Dataset(d[FEATURES], d["label"], group=d.groupby("qpos", sort=False).size().to_numpy())


def train_ranker(train: pd.DataFrame, valid: pd.DataFrame | None, cfg: Config, rounds: int | None = None):
    params = cfg.lgb_params
    if valid is not None:
        dv = _lgb_dataset(valid)
        return lgb.train(params, _lgb_dataset(train), cfg.max_rounds, valid_sets=[dv],
                         callbacks=[lgb.early_stopping(cfg.early_stopping, verbose=False)])
    return lgb.train(params, _lgb_dataset(train), rounds)


def run_validation(data: Data, cfg: Config, window_us: int):
    """Срезы: val = -H, train = -2H, -3H ... Признаки каждого среза считаются только по событиям до него."""
    H = cfg.horizon_h * US_PER_HOUR
    folds = {c: build_fold(data, c, window_us, cfg) for c in
             [-H * (i + 1) for i in range(cfg.n_train_cutoffs + 1)]}
    val_cut = -H
    _, _, val, val_truth = folds[val_cut]
    train = pd.concat([f[2].assign(qpos=f[2]["qpos"] + 10_000_000 * i)
                       for i, (c, f) in enumerate(folds.items()) if c != val_cut], ignore_index=True)

    model = train_ranker(train, val, cfg)
    report = {
        "popularity": evaluate(val, val["pop_score"].to_numpy(), val_truth),
        "item_cos(anchor)": evaluate(val, val["sim_anchor_all"].to_numpy() + 1e-9 * val["pop_score"].to_numpy(), val_truth),
        "lightgbm_ranker": evaluate(val, model.predict(val[FEATURES], num_iteration=model.best_iteration), val_truth),
    }
    imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    return report, model.best_iteration, folds, imp


# ---------------------------------------------------------------------- инференс
def fit_final(folds: dict, rounds: int, cfg: Config):
    """Финальная модель: все срезы (включая валидационный) с числом итераций из валидации."""
    train = pd.concat([f[2].assign(qpos=f[2]["qpos"] + 10_000_000 * i)
                       for i, f in enumerate(folds.values())], ignore_index=True)
    return train_ranker(train, None, cfg, rounds=max(int(rounds * 1.1), 10))


def predict_requests(data: Data, model, cfg: Config, k: int = 10):
    """Тестовые запросы на cutoff = 0. Возвращает answer-DataFrame и кандидатов."""
    snap = Snapshot(data, 0, cfg)
    req = data.requests.assign(
        anchor_idx=pd.Index(data.item_ids).get_indexer(data.requests["anchor_item_id"])
    ).reset_index(drop=True)
    req = req.assign(qpos=req.index)
    req = req[req["anchor_idx"] >= 0]
    cand = build_candidates(snap, req)
    cand["score"] = model.predict(cand[FEATURES]) if len(cand) else []
    top = (cand.sort_values(["qpos", "score", "cand"], ascending=[True, False, True])
           .groupby("qpos").head(k).groupby("qpos")["cand"].apply(list))
    all_req = data.requests.reset_index(drop=True)
    lists = []
    for q in all_req.index:
        items = top.get(q, [])
        lists.append(" ".join(str(data.item_ids[i]) for i in items))
    return pd.DataFrame({"request_id": all_req["request_id"], "item_ids": lists}), cand
