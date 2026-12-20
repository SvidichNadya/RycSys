"""Метрики по определениям из задания."""
import numpy as np


def ndcg_at_k(ranked, relevant, k=10) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(ranked[:k]) if it in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg


def recall_at_k(ranked, relevant, k=100) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mean_metric(fn, rankings: dict, truth: dict, **kw) -> float:
    """Среднее по запросам, у которых есть хотя бы один релевантный айтем."""
    vals = [fn(rankings.get(q, []), rel, **kw) for q, rel in truth.items() if rel]
    return float(np.mean(vals)) if vals else float("nan")
