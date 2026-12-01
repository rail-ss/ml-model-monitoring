"""Синтетические наборы для быстрых тестов."""

import numpy as np
import pandas as pd

from src import config

FAST_PARAMS = {
    **config.CATBOOST_PARAMS,
    "iterations": 30,
    "depth": 3,
    "thread_count": 1,
}


def make_processed(n=400, seed=0, repeated=6):
    """Синтетические данные в формате подготовленных выборок.

    Последние строки копируют входные признаки первых строк с другими ID,
    SEX и target, образуя повторяющиеся наборы входных признаков.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        config.ID_COLUMN: np.arange(1, n + 1),
        "LIMIT_BAL": rng.integers(1, 50, n) * 10000,
        config.SEX_COLUMN: rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(21, 70, n),
        **{c: rng.integers(-2, 9, n) for c in config.PAY_STATUS_COLUMNS},
        **{c: rng.integers(-1000, 100000, n) for c in config.BILL_AMOUNT_COLUMNS},
        **{c: rng.integers(0, 20000, n) for c in config.PAY_AMOUNT_COLUMNS},
    })
    signal = df["PAY_0"] + rng.normal(0, 2, n)
    df[config.TARGET_COLUMN] = (signal > 1.5).astype("int64")
    for i in range(repeated):
        copy_of = i
        target_row = n - 1 - i
        df.loc[target_row, config.MODEL_FEATURES] = df.loc[copy_of, config.MODEL_FEATURES]
        df.loc[target_row, config.SEX_COLUMN] = 3 - df.loc[copy_of, config.SEX_COLUMN]
        df.loc[target_row, config.TARGET_COLUMN] = 1 - df.loc[copy_of, config.TARGET_COLUMN]
    return df[config.PROCESSED_COLUMNS].astype("int64")


def to_raw(processed):
    return processed.rename(columns={config.TARGET_COLUMN: config.RAW_TARGET_COLUMN})


# Порог синтетической модели в тестах сценариев дрейфа.
DRIFT_THRESHOLD = 0.37
