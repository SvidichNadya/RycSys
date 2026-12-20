"""Состояние мира «на момент cutoff»: всё считается ТОЛЬКО по событиям t <= cutoff.

Это единственное место, где читается история, поэтому лики исключены по построению:
и в обучении (cutoff в прошлом), и в проде (cutoff = момент сбора) используется один код.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import Config, US_PER_HOUR
from .data import EV_FAV, EV_MSG, EV_VIEW, EVENT_NAMES, Data


class Snapshot:
    def __init__(self, data: Data, cutoff: int, cfg: Config):
        self.data, self.cutoff, self.cfg = data, cutoff, cfg
        h = data.history
        self.hist = h[h["t"] <= cutoff]                       # единственный вход из будущего-в-прошлое
        self.age_h = ((cutoff - self.hist["t"].to_numpy()) / US_PER_HOUR).astype(np.float32)
        self._build_item_stats()
        self._build_user_state()
        self._build_covisitation()
        self._build_popularity()

    # ------------------------------------------------------------------ items
    def _build_item_stats(self):
        n, h = self.data.n_items, self.hist
        et = h["ev"].to_numpy()
        it = h["item_idx"].to_numpy()
        age = self.age_h
        st = {}
        for name, etype, win in [("view_1d", EV_VIEW, 24), ("view_7d", EV_VIEW, 168), ("view_all", EV_VIEW, None),
                                 ("fav_7d", EV_FAV, 168), ("fav_all", EV_FAV, None),
                                 ("msg_1d", EV_MSG, 24), ("msg_7d", EV_MSG, 168),
                                 ("msg_all", EV_MSG, None)]:
            m = et == etype
            if win is not None:
                m &= age <= win
            st[name] = np.bincount(it[m], minlength=n).astype(np.float32)
        # «возраст» айтема = время с самого раннего события по нему (NaN для холодных)
        first = np.full(n, np.nan, dtype=np.float32)
        oldest = pd.Series(age).groupby(it).max()
        first[oldest.index.to_numpy()] = oldest.to_numpy()
        st["item_age_h"] = first
        # Сглаженный «msg/view» — прокси качества айтема (байесовское сглаживание к глобальному среднему).
        g = st["msg_all"].sum() / max(st["view_all"].sum(), 1)
        st["msg_rate"] = (st["msg_all"] + 20 * g) / (st["view_all"] + 20)
        self.item_stats = st

    # ------------------------------------------------------------------ users
    def _build_user_state(self):
        h, cfg = self.hist, self.cfg
        d = pd.DataFrame({"user_id": h["user_id"].to_numpy(), "item_idx": h["item_idx"].to_numpy(),
                          "t": h["t"].to_numpy(),
                          "is_view": (h["ev"] == EV_VIEW).to_numpy(np.int8),
                          "is_fav": (h["ev"] == EV_FAV).to_numpy(np.int8),
                          "is_msg": (h["ev"] == EV_MSG).to_numpy(np.int8)})
        ui = d.groupby(["user_id", "item_idx"], sort=False).agg(
            u_view=("is_view", "sum"), u_fav=("is_fav", "sum"), u_msg=("is_msg", "sum"),
            u_last_t=("t", "max"),
        ).reset_index()
        del d
        ui["u_last_h"] = (self.cutoff - ui["u_last_t"]) / US_PER_HOUR
        self.user_item = ui.drop(columns="u_last_t")
        self.user_msgd = {u: set(g) for u, g in ui.loc[ui["u_msg"] > 0].groupby("user_id")["item_idx"]}
        self.user_n = ui.groupby("user_id")["item_idx"].size().rename("user_n_items")

        # последние K айтемов юзера -> источник для user-CF
        rec = ui.sort_values(["user_id", "u_last_h"]).groupby("user_id").head(cfg.user_recent_k + 1)
        rec = rec.assign(w=np.exp(-rec["u_last_h"] / cfg.user_tau_h))
        self.user_recent = rec[["user_id", "item_idx", "w"]]

    # ---------------------------------------------------------- co-visitation
    def _build_covisitation(self):
        """Item-item косинус по матрице user×item с затуханием по времени.

        Два варианта: по всем событиям и только по «сильным» (избранное/сообщение).
        Пользователи с длинной историей получают меньший вес (1/log(2+deg)) и обрезаются
        до max_user_items последних айтемов.
        """
        cfg, h = self.cfg, self.hist
        tau = cfg.covis_tau_h
        wcode = np.array([cfg.event_weights[n] for n in EVENT_NAMES], dtype=np.float32)
        intent_codes = [EVENT_NAMES.index(n) for n in cfg.intent_events]
        ev = h["ev"].to_numpy()
        w = wcode[ev] * np.exp(-self.age_h / tau)
        base = pd.DataFrame({"user_id": h["user_id"].to_numpy(), "item_idx": h["item_idx"].to_numpy(),
                             "w": w, "t": h["t"].to_numpy(),
                             "intent": np.isin(ev, intent_codes)})
        agg = base.groupby(["user_id", "item_idx"], sort=False).agg(w=("w", "sum"), t=("t", "max")).reset_index()
        # вес «сильных» событий считаем отдельно (векторно, без lambda в groupby)
        w_int = base[base["intent"]].groupby(["user_id", "item_idx"], sort=False)["w"].sum().rename("w_int")
        agg = agg.merge(w_int, on=["user_id", "item_idx"], how="left").fillna({"w_int": 0.0})
        # ограничение длины истории
        agg = agg.sort_values(["user_id", "t"], ascending=[True, False])
        agg = agg[agg.groupby("user_id").cumcount() < cfg.max_user_items]

        u_codes, _ = pd.factorize(agg["user_id"])
        deg = np.bincount(u_codes)
        scale = (1.0 / np.log2(2 + deg))[u_codes]
        shape = (u_codes.max() + 1 if len(u_codes) else 0, self.data.n_items)
        self.sim_mats = {}
        for name, col in [("all", "w"), ("int", "w_int")]:
            vals = agg[col].to_numpy() * scale
            keep = vals > 0
            X = sp.csr_matrix((vals[keep], (u_codes[keep], agg["item_idx"].to_numpy()[keep])), shape=shape)
            norm = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel()) + 1e-9
            self.sim_mats[name] = (X.tocsc(), norm)

    def similarity(self, items: np.ndarray, kind: str) -> sp.csr_matrix:
        """Косинусная близость строк `items` ко всем айтемам (sparse, len(items) × n_items)."""
        X, norm = self.sim_mats[kind]
        A = X[:, items].T.tocsr()
        C = A @ X.tocsr()
        return (sp.diags(1.0 / norm[items]) @ C @ sp.diags(1.0 / norm)).tocsr()

    # -------------------------------------------------------------- popularity
    def _build_popularity(self):
        """Топ айтемов в каждой группе (microcat×region) по свежей взвешенной популярности."""
        st, cfg = self.item_stats, self.cfg
        score = st["view_7d"] + 3 * st["fav_7d"] + 8 * st["msg_7d"] + 0.2 * st["view_1d"]
        self.pop_score = score
        self.pop_top = {}
        for g, pool in self.data.pools.items():
            order = np.argsort(-score[pool], kind="stable")[: cfg.pop_pool_size]
            self.pop_top[g] = pool[order]
