"""Кандидатогенерация + признаки пар (запрос, кандидат).

Источники кандидатов (все — строго внутри группы microcat×region якоря, без якоря
и без айтемов, по которым пользователь уже писал продавцу):
  1. anchor : item-item косинус от якорного объявления (основной источник);
  2. user   : user-CF — взвешенная близость к последним K айтемам пользователя;
  3. pop    : свежая популярность в группе (покрывает холодные айтемы и пустые строки).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .snapshot import Snapshot

STAT_FEATURES = ["view_1d", "view_7d", "view_all", "fav_7d", "fav_all",
                 "msg_1d", "msg_7d", "msg_all", "item_age_h", "msg_rate"]
FEATURES = (
    ["sim_anchor_all", "sim_anchor_int", "sim_user_all", "rank_anchor", "rank_user", "rank_pop"]
    + [f"c_{s}" for s in STAT_FEATURES]
    + ["a_view_7d", "a_msg_7d", "same_location", "pool_size", "pop_score",
       "u_view", "u_fav", "u_last_h", "user_n_items"]
)


def _lookup(M: sp.csr_matrix, rows, cols) -> np.ndarray:
    return np.asarray(M[rows, cols]).ravel().astype(np.float32)


def _ranked(M: sp.csr_matrix, r: int, g: int, anchor: int, group: np.ndarray, banned: np.ndarray) -> np.ndarray:
    """Допустимые кандидаты строки r, по убыванию близости (стабильно по item_idx)."""
    s, e = M.indptr[r], M.indptr[r + 1]
    cols, vals = M.indices[s:e], M.data[s:e]
    keep = (group[cols] == g) & (cols != anchor)
    if len(banned):
        keep &= ~np.isin(cols, banned)
    cols, vals = cols[keep], vals[keep]
    return cols[np.lexsort((cols, -vals))]


def _merge_sources(a, u, p, n_total, n_anchor, n_user):
    """Квотное объединение с дедупликацией: anchor[:n_anchor] → user до n_anchor+n_user → pop → остатки."""
    out, seen = [], set()

    def take(lst, limit):
        for x in lst:
            if len(out) >= limit:
                break
            if x not in seen:
                seen.add(x)
                out.append(x)

    take(a, n_anchor)
    take(u, n_anchor + n_user)
    take(p, n_total)
    take(a, n_total)
    take(u, n_total)
    return out


def _chunk(snap: Snapshot, req: pd.DataFrame):
    cfg, data = snap.cfg, snap.data
    req = req.reset_index(drop=True)
    n = len(req)
    anchors = req["anchor_idx"].to_numpy()

    # последние айтемы пользователя без якоря -> матрица H для user-CF
    rec = req[["user_id", "anchor_idx"]].reset_index().rename(columns={"index": "row"}).merge(
        snap.user_recent, on="user_id")
    rec = rec[rec["item_idx"] != rec["anchor_idx"]]
    needed = np.unique(np.concatenate([anchors, rec["item_idx"].to_numpy()]))
    loc = lambda x: np.searchsorted(needed, x)

    S_all, S_int = snap.similarity(needed, "all"), snap.similarity(needed, "int")
    A = sp.csr_matrix((np.ones(n), (np.arange(n), loc(anchors))), shape=(n, len(needed)))
    H = sp.csr_matrix((rec["w"].to_numpy(), (rec["row"].to_numpy(), loc(rec["item_idx"].to_numpy()))),
                      shape=(n, len(needed)))
    anchor_all, anchor_int, user_all = (A @ S_all).tocsr(), (A @ S_int).tocsr(), (H @ S_all).tocsr()

    rows_out, cand_out, ra, ru, rp = [], [], [], [], []
    for r in range(n):
        g = data.item_group[anchors[r]]
        if g < 0:
            continue                                            # якорь неактивен/вне каталога
        banned = np.fromiter(snap.user_msgd.get(req["user_id"].iat[r], ()), dtype=np.int64)
        a = _ranked(anchor_all, r, g, anchors[r], data.item_group, banned)
        u = _ranked(user_all, r, g, anchors[r], data.item_group, banned)
        p = snap.pop_top[g]
        p = p[(p != anchors[r]) & ~np.isin(p, banned)]
        cands = _merge_sources(a.tolist(), u.tolist(), p.tolist(),
                               cfg.n_cand_total, cfg.n_cand_anchor, cfg.n_cand_user)
        pos = lambda lst: {x: i for i, x in enumerate(lst[:cfg.n_cand_total])}
        pa, pu, pp = pos(a.tolist()), pos(u.tolist()), pos(p.tolist())
        rows_out += [r] * len(cands)
        cand_out += cands
        ra += [pa.get(c, np.nan) for c in cands]
        ru += [pu.get(c, np.nan) for c in cands]
        rp += [pp.get(c, np.nan) for c in cands]

    rows, cands = np.asarray(rows_out, dtype=np.int64), np.asarray(cand_out, dtype=np.int64)
    df = pd.DataFrame({
        "qpos": req["qpos"].to_numpy()[rows], "user_id": req["user_id"].to_numpy()[rows],
        "anchor_idx": anchors[rows], "cand": cands,
        "rank_anchor": ra, "rank_user": ru, "rank_pop": rp,
        "sim_anchor_all": _lookup(anchor_all, rows, cands),
        "sim_anchor_int": _lookup(anchor_int, rows, cands),
        "sim_user_all": _lookup(user_all, rows, cands),
    })
    return df


def build_candidates(snap: Snapshot, req: pd.DataFrame) -> pd.DataFrame:
    """req: колонки user_id, anchor_idx (+ любые). Возвращает кандидатов с признаками."""
    cfg, data, st = snap.cfg, snap.data, snap.item_stats
    req = req.reset_index(drop=True).assign(qpos=lambda d: d.index)
    parts = [_chunk(snap, req.iloc[s:s + cfg.request_chunk]) for s in range(0, len(req), cfg.request_chunk)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    c, a = df["cand"].to_numpy(), df["anchor_idx"].to_numpy()
    for s in STAT_FEATURES:
        df[f"c_{s}"] = st[s][c]
    df["a_view_7d"], df["a_msg_7d"] = st["view_7d"][a], st["msg_7d"][a]
    df["same_location"] = (data.item_location[c] == data.item_location[a]).astype(np.int8)
    df["pool_size"] = pd.Series(data.item_group[a]).map({g: len(p) for g, p in data.pools.items()}).to_numpy()
    df["pop_score"] = snap.pop_score[c]

    # история пользователя с кандидатом (были ли просмотры/избранное, как давно)
    df = df.merge(snap.user_item[["user_id", "item_idx", "u_view", "u_fav", "u_last_h"]],
                  left_on=["user_id", "cand"], right_on=["user_id", "item_idx"], how="left").drop(columns="item_idx")
    df[["u_view", "u_fav"]] = df[["u_view", "u_fav"]].fillna(0)
    df = df.merge(snap.user_n, left_on="user_id", right_index=True, how="left")
    df["user_n_items"] = df["user_n_items"].fillna(0)
    df[FEATURES] = df[FEATURES].astype(np.float32)               # вдвое меньше памяти; LightGBM всё равно биннит
    return df.sort_values(["qpos", "cand"], kind="stable").reset_index(drop=True)
