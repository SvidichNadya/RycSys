"""Все гиперпараметры в одном месте, чтобы запуск был воспроизводимым."""
from dataclasses import dataclass, field

US_PER_HOUR = 3_600_000_000


@dataclass(frozen=True)
class Config:
    seed: int = 42

    # Хранить в памяти только события за последние N суток (0 = всё). Главный рычаг по памяти:
    # при затухании τ=7 сут события старше ~2 недель почти не влияют на сходство.
    history_days: int = 14

    # --- Временная схема -------------------------------------------------
    # Таргет: первое сообщение продавцу в течение horizon_h после момента отсечения.
    horizon_h: int = 24
    # Сколько "исторических" срезов используем для обучения ранкера (кроме валидационного).
    n_train_cutoffs: int = 2
    # Максимум псевдо-запросов на один срез (ограничивает время работы).
    max_requests_per_cutoff: int = 30_000

    # --- Co-visitation ---------------------------------------------------
    # Вес события и период полураспада по времени (экспоненциальное затухание).
    event_weights: dict = field(
        default_factory=lambda: {"view": 1.0, "favorite": 3.0, "first_text_message": 6.0}
    )
    intent_events: tuple = ("favorite", "first_text_message")
    covis_tau_h: float = 24.0 * 7
    max_user_items: int = 100          # режем «тяжёлых» пользователей: иначе O(n^2) пар
    user_recent_k: int = 5             # сколько последних айтемов юзера идёт в user-CF
    user_tau_h: float = 24.0

    # --- Кандидатогенерация ----------------------------------------------
    n_cand_anchor: int = 60
    n_cand_user: int = 20
    n_cand_total: int = 100
    pop_pool_size: int = 200
    request_chunk: int = 500

    # --- Ранкер ----------------------------------------------------------
    lgb_params: dict = field(
        default_factory=lambda: dict(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[10],
            learning_rate=0.05,
            num_leaves=63,
            min_data_in_leaf=50,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambdarank_truncation_level=20,
            seed=42,
            deterministic=True,
            force_row_wise=True,
            num_threads=4,
            verbosity=-1,
        )
    )
    max_rounds: int = 600
    early_stopping: int = 50
