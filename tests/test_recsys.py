import numpy as np
import pandas as pd
import pytest

from recsys.candidates import FEATURES, build_candidates
from recsys.config import Config
from recsys.data import build_data
from recsys.metrics import ndcg_at_k, recall_at_k
from recsys.snapshot import Snapshot

H = 3_600_000_000


def test_ndcg_matches_definition():
    # один релевантный на 2-й позиции, |R|=1 -> (1/log2(3)) / 1
    assert ndcg_at_k([5, 7, 9], {7}, k=10) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([7], {7, 8}, k=10) == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert recall_at_k([1, 2, 3], {2, 9}, k=2) == 0.5


def _toy():
    cat = pd.DataFrame({"item_id": [1, 2, 3, 4], "microcat_id": [1, 1, 1, 2],
                        "location_id": [1, 1, 2, 1], "region_id": [1, 1, 1, 1]})
    ev = [(10, 1, "view", -5 * H), (10, 2, "view", -4 * H), (11, 1, "view", -3 * H), (11, 3, "view", -2 * H),
          (11, 2, "first_text_message", -1 * H), (12, 4, "view", -1 * H)]
    hist = pd.DataFrame(ev, columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
    req = pd.DataFrame({"request_id": ["r1"], "user_id": [10], "anchor_item_id": [1],
                        "anchor_view_offset_us": [-5 * H]})
    return cat, hist, req


def test_snapshot_ignores_future_events():
    """Добавление событий после cutoff не должно менять ни одного признака (нет ликов)."""
    cat, hist, req = _toy()
    cfg = Config()
    cutoff = -2 * H
    future = pd.DataFrame([(10, 3, "first_text_message", -1 * H), (10, 3, "view", -H // 2)],
                          columns=hist.columns)

    def frame(h):
        d = build_data(cat, h, req)
        r = pd.DataFrame({"user_id": [int(d.user_index.get_loc(10))], "anchor_idx": [int(np.where(d.item_ids == 1)[0][0])]})
        return build_candidates(Snapshot(d, cutoff, cfg), r)[["cand"] + FEATURES].sort_values("cand")

    a, b = frame(hist), frame(pd.concat([hist, future], ignore_index=True))
    # item_idx могут сдвинуться при появлении новых айтемов — здесь новых нет
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_candidates_respect_group_and_exclusions():
    cat, hist, req = _toy()
    d = build_data(cat, hist, req)
    snap = Snapshot(d, 0, Config())
    r = pd.DataFrame({"user_id": [int(d.user_index.get_loc(11))], "anchor_idx": [int(np.where(d.item_ids == 1)[0][0])]})
    got = set(d.item_ids[build_candidates(snap, r)["cand"]])
    # якорь (1) исключён, item 4 из другой микрокатегории, item 2 — пользователь 11 уже писал по нему
    assert got == {3}
