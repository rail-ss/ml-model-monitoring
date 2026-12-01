"""Сценарии дрейфа S0–S3 на основе Current: формирование, параметры и инварианты.

Все функции возвращают новые DataFrame и не изменяют входной. Каждый сценарий
строится из исходной выборки, а не из результата другого сценария.
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd

from src import config


class DriftParameterError(ValueError):
    """Параметр сценария или входная выборка не позволяют сформировать сценарий."""


def _is_number(value):
    return not isinstance(value, bool) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def validate_rate(value, name, low_inclusive=True, high_inclusive=True):
    """Доля как float из [0, 1]; границы включаются согласно флагам."""
    if not _is_number(value):
        raise DriftParameterError(
            f"{name} должен быть числом, получено {value!r} ({type(value).__name__})"
        )
    rate = float(value)
    if not math.isfinite(rate):
        raise DriftParameterError(f"{name} должен быть конечным числом, получено {value!r}")
    low_ok = rate >= 0.0 if low_inclusive else rate > 0.0
    high_ok = rate <= 1.0 if high_inclusive else rate < 1.0
    if not (low_ok and high_ok):
        interval = ("[" if low_inclusive else "(") + "0, 1" + ("]" if high_inclusive else ")")
        raise DriftParameterError(f"{name} должен лежать в {interval}, получено {value!r}")
    return rate


def rate_percent(value, name):
    """Доля в целых процентах по десятичной записи float: 0.3 -> 30, а не 29.

    Fraction(0.3) — двоичное значение float чуть меньше 3/10, поэтому усечение
    Fraction(rate) * 100 давало бы 29; доля вне целых процентов — ошибка, а не усечение.
    """
    percent = Fraction(repr(validate_rate(value, name))) * 100
    if percent.denominator != 1:
        raise DriftParameterError(
            f"{name} должен задавать целое число процентов, получено {value!r}"
        )
    return int(percent)


def validate_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DriftParameterError(
            f"{name} должен быть целым числом, получено {value!r} ({type(value).__name__})"
        )
    return int(value)


def validate_random_state(value):
    state = validate_integer(value, "random_state")
    if not 0 <= state <= config.RANDOM_STATE_MAX:
        raise DriftParameterError(
            f"random_state должен лежать в [0, {config.RANDOM_STATE_MAX}], получено {value!r}"
        )
    return state


def validate_corruption_columns(columns):
    if isinstance(columns, str) or not isinstance(columns, (list, tuple)):
        raise DriftParameterError("Искажаемые признаки задаются списком имён столбцов")
    columns = list(columns)
    if not columns:
        raise DriftParameterError("Список искажаемых признаков пуст")
    unknown = [c for c in columns if c not in config.PAY_STATUS_COLUMNS]
    if unknown:
        raise DriftParameterError(
            f"Искажать разрешено только {config.PAY_STATUS_COLUMNS}, получено {unknown}"
        )
    if len(set(columns)) != len(columns):
        raise DriftParameterError(f"Искажаемые признаки повторяются: {columns}")
    return columns


def validate_current(df):
    """Проверяет, что выборка имеет схему подготовленных данных и пригодна для сценариев."""
    if not isinstance(df, pd.DataFrame):
        raise DriftParameterError(f"Ожидался pandas.DataFrame, получено {type(df).__name__}")
    if list(df.columns) != config.PROCESSED_COLUMNS:
        missing = [c for c in config.PROCESSED_COLUMNS if c not in df.columns]
        extra = [c for c in df.columns if c not in config.PROCESSED_COLUMNS]
        raise DriftParameterError(
            f"Неверная структура Current: отсутствуют {missing}, лишние {extra}, "
            f"порядок {list(df.columns)}"
        )
    if df.empty:
        raise DriftParameterError("Выборка Current пуста")
    if df.isna().any().any():
        raise DriftParameterError("В Current есть пропущенные значения")
    if not all(pd.api.types.is_integer_dtype(t) for t in df.dtypes):
        raise DriftParameterError("Все столбцы Current должны быть целочисленными")
    if not df[config.ID_COLUMN].is_unique:
        raise DriftParameterError("ID в Current повторяются")
    if not set(df[config.TARGET_COLUMN]) <= {config.NEGATIVE_CLASS, config.POSITIVE_CLASS}:
        raise DriftParameterError("target в Current вне множества {0, 1}")
    return df


def describe_numeric(series):
    """Минимум, максимум, среднее, медиана, std (ddof=1) и квартили."""
    values = series.astype("float64")
    count = int(len(values))
    if count == 0:
        return {"count": 0}
    return {
        "count": count,
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)) if count > 1 else None,
        "std_ddof": 1,
        "q25": float(values.quantile(0.25)),
        "q50": float(values.quantile(0.50)),
        "q75": float(values.quantile(0.75)),
    }


def class_balance(df):
    target = df[config.TARGET_COLUMN]
    rows = int(len(target))
    positive = int((target == config.POSITIVE_CLASS).sum())
    negative = int((target == config.NEGATIVE_CLASS).sum())
    return {
        "rows": rows,
        "class_0": negative,
        "class_1": positive,
        "class_0_share": negative / rows if rows else None,
        "class_1_share": positive / rows if rows else None,
    }


def feature_statistics(df, columns=config.SOURCE_FEATURES):
    return {column: describe_numeric(df[column]) for column in columns}


def value_counts(series):
    return {int(k): int(v) for k, v in series.value_counts().sort_index().items()}


def _same_structure(first, second):
    return list(first.columns) == list(second.columns) and list(first.dtypes) == list(
        second.dtypes
    )


def _round_half_up(value):
    return math.floor(Fraction(value) + Fraction(1, 2))


# --- S0 -------------------------------------------------------------------------------


def make_s0(current):
    """Полная копия Current без изменений."""
    validate_current(current)
    return current.copy(deep=True)


def check_s0(current, s0):
    return {
        "frame_equal": bool(current.equals(s0)),
        "same_columns_and_dtypes": _same_structure(current, s0),
        "same_row_order": bool(
            np.array_equal(current[config.ID_COLUMN].to_numpy(), s0[config.ID_COLUMN].to_numpy())
        ),
        "rows_equal": len(current) == len(s0),
    }


# --- S1 -------------------------------------------------------------------------------


def validate_age_shift(current, age_shift):
    shift = validate_integer(age_shift, "age_shift")
    low, high = config.AGE_VALID_RANGE
    new_min = int(current["AGE"].min()) + shift
    new_max = int(current["AGE"].max()) + shift
    if new_min < low or new_max > high:
        raise DriftParameterError(
            f"age_shift={shift} даёт возраст {new_min}–{new_max} вне допустимого "
            f"диапазона [{low}, {high}]"
        )
    return shift


def shift_age(current, age_shift=config.DEFAULT_AGE_SHIFT):
    """AGE_new = AGE + age_shift для каждого наблюдения; остальные столбцы без изменений."""
    validate_current(current)
    shift = validate_age_shift(current, age_shift)
    result = current.copy(deep=True)
    result["AGE"] = (result["AGE"] + shift).astype(current["AGE"].dtype)
    return result


def check_s1(current, s1, age_shift):
    others = [c for c in current.columns if c != "AGE"]
    return {
        "age_shift_exact_for_every_row": bool(
            ((s1["AGE"] - current["AGE"]) == age_shift).all()
        ),
        "other_columns_unchanged": bool(current[others].equals(s1[others])),
        "id_sex_target_unchanged": bool(
            current[[config.ID_COLUMN, config.SEX_COLUMN, config.TARGET_COLUMN]].equals(
                s1[[config.ID_COLUMN, config.SEX_COLUMN, config.TARGET_COLUMN]]
            )
        ),
        "rows_equal": len(current) == len(s1),
        "same_columns_and_dtypes": _same_structure(current, s1),
        "age_in_valid_range": bool(
            s1["AGE"].between(*config.AGE_VALID_RANGE).all()
        ),
    }


# --- S2 -------------------------------------------------------------------------------


def target_drift_counts(positives, negatives, target_rate):
    """Число объектов каждого класса для заданной доли класса 1.

    Класс, доля которого должна вырасти, сохраняется полностью; второй класс
    уменьшается. Его размер — одно из двух целых, соседних с точным значением,
    дающее долю класса 1, ближайшую к target_rate (при равенстве — большее).
    Расчёт выполняется в рациональных числах без ошибок округления float.
    """
    rate = validate_rate(target_rate, "target_rate", low_inclusive=False, high_inclusive=False)
    positives, negatives = int(positives), int(negatives)
    if positives <= 0 or negatives <= 0:
        raise DriftParameterError(
            f"Для изменения баланса нужны оба класса: класс 1 — {positives}, класс 0 — {negatives}"
        )
    r = Fraction(rate)
    keep_positives = r >= Fraction(positives, positives + negatives)
    if keep_positives:
        exact, limit = positives * (1 - r) / r, negatives
    else:
        exact, limit = negatives * r / (1 - r), positives

    def share(count):
        pos, neg = (positives, count) if keep_positives else (count, negatives)
        return Fraction(pos, pos + neg)

    candidates = sorted({min(math.floor(exact), limit), min(math.ceil(exact), limit)})
    count = min(candidates, key=lambda c: (abs(share(c) - r), -c))
    if count == 0:
        reduced = "класса 0" if keep_positives else "класса 1"
        raise DriftParameterError(
            f"Доля target_rate={rate!r} недостижима: для неё потребовалось бы оставить "
            f"0 объектов {reduced}"
        )
    if keep_positives:
        return {"class_1": positives, "class_0": count}
    return {"class_1": count, "class_0": negatives}


def resample_target(current, target_rate=config.DEFAULT_TARGET_RATE,
                    random_state=config.RANDOM_STATE):
    """Отбор существующих строк без возвращения до доли класса 1 = target_rate.

    Значения признаков и метки не изменяются, порядок строк Current сохраняется.
    """
    validate_current(current)
    rate = validate_rate(target_rate, "target_rate", low_inclusive=False, high_inclusive=False)
    state = validate_random_state(random_state)
    target = current[config.TARGET_COLUMN].to_numpy()
    positions = {
        cls: np.flatnonzero(target == cls)
        for cls in (config.NEGATIVE_CLASS, config.POSITIVE_CLASS)
    }
    counts = target_drift_counts(len(positions[1]), len(positions[0]), rate)
    rng = np.random.default_rng(state)
    kept = []
    for cls, key in ((config.NEGATIVE_CLASS, "class_0"), (config.POSITIVE_CLASS, "class_1")):
        available = positions[cls]
        if counts[key] == len(available):
            kept.append(available)
        else:
            kept.append(rng.choice(available, size=counts[key], replace=False))
    kept = np.sort(np.concatenate(kept))
    return current.iloc[kept].reset_index(drop=True)


def check_s2(current, s2):
    ids = s2[config.ID_COLUMN]
    source = current.set_index(config.ID_COLUMN)
    in_source = ids.isin(source.index)
    rows_match = bool(in_source.all()) and bool(
        source.loc[ids].reset_index()[list(current.columns)].equals(s2)
    )
    source_order = current[config.ID_COLUMN].reset_index().set_index(config.ID_COLUMN)["index"]
    balance = class_balance(s2)
    return {
        "ids_unique": bool(ids.is_unique),
        "all_rows_from_current": bool(in_source.all()),
        "rows_identical_to_current_by_id": rows_match,
        "source_row_order_preserved": bool(
            in_source.all() and source_order.loc[ids].is_monotonic_increasing
        ),
        "same_columns_and_dtypes": _same_structure(current, s2),
        "both_classes_present": balance["class_0"] > 0 and balance["class_1"] > 0,
    }


# --- S3 -------------------------------------------------------------------------------


def corruption_order(current, random_state=config.RANDOM_STATE):
    """Единая воспроизводимая перестановка позиций строк для отбора искажаемых объектов.

    Зависит только от числа строк и random_state; target и прогнозы модели не используются.
    Уровень с долей rate искажает префикс перестановки, поэтому наборы вложены.
    """
    state = validate_random_state(random_state)
    return np.random.default_rng(state).permutation(len(current))


def selected_count(rows, corruption_rate):
    """Число выбранных строк: round_half_up(rate × rows) в рациональных числах."""
    rate = validate_rate(corruption_rate, "corruption_rate")
    return _round_half_up(Fraction(rate) * rows)


def corrupt_pay_status(current, corruption_rate=config.DEFAULT_CORRUPTION_RATE,
                       random_state=config.RANDOM_STATE, columns=("PAY_0",), order=None):
    """Заменяет значения columns на CORRUPTION_VALUE у префикса перестановки.

    Возвращает (DataFrame, сведения об искажении). order — заранее рассчитанная
    перестановка corruption_order; если не задана, рассчитывается по random_state.
    """
    validate_current(current)
    rate = validate_rate(corruption_rate, "corruption_rate")
    state = validate_random_state(random_state)
    columns = validate_corruption_columns(columns)
    if order is None:
        order = corruption_order(current, state)
    rows = len(current)
    if sorted(np.asarray(order).tolist()) != list(range(rows)):
        raise DriftParameterError("order должен быть перестановкой позиций строк Current")
    n_selected = selected_count(rows, rate)
    selected = np.zeros(rows, dtype=bool)
    selected[np.asarray(order)[:n_selected]] = True

    result = current.copy(deep=True)
    before = current[columns].to_numpy()
    for column in columns:
        result.loc[selected, column] = config.CORRUPTION_VALUE
    result[columns] = result[columns].astype(current[columns].dtypes.to_dict())
    changed = before != result[columns].to_numpy()
    changed_rows = int(changed.any(axis=1).sum())
    changed_cells = int(changed.sum())
    selected_cells = n_selected * len(columns)
    info = {
        "columns": columns,
        "replacement_value": config.CORRUPTION_VALUE,
        "random_state": state,
        "requested_rate": rate,
        "rows": rows,
        "selected_rows": n_selected,
        "selected_share": n_selected / rows,
        "rows_actually_changed": changed_rows,
        "rows_actually_changed_share": changed_rows / rows,
        "selected_rows_already_equal_value": n_selected - changed_rows,
        "cells_in_corrupted_columns": rows * len(columns),
        "cells_actually_changed": changed_cells,
        "cells_actually_changed_share": changed_cells / (rows * len(columns)),
        "selected_cells": selected_cells,
        "selected_cells_actually_changed_share": (
            changed_cells / selected_cells if selected_cells else 0.0
        ),
        "changed_cells_by_column": {
            column: int(changed[:, i].sum()) for i, column in enumerate(columns)
        },
        "selected_ids": result.loc[selected, config.ID_COLUMN].to_numpy(),
    }
    return result, info


def check_s3(current, s3, info):
    columns = info["columns"]
    selected = current[config.ID_COLUMN].isin(info["selected_ids"]).to_numpy()
    others = [c for c in current.columns if c not in columns]
    return {
        "rows_ids_and_order_unchanged": bool(
            np.array_equal(current[config.ID_COLUMN].to_numpy(), s3[config.ID_COLUMN].to_numpy())
        ),
        "target_unchanged": bool(current[config.TARGET_COLUMN].equals(s3[config.TARGET_COLUMN])),
        "other_columns_unchanged": bool(current[others].equals(s3[others])),
        "unselected_rows_unchanged": bool(
            current.loc[~selected, columns].equals(s3.loc[~selected, columns])
        ),
        "selected_rows_equal_replacement_value": bool(
            (s3.loc[selected, columns] == config.CORRUPTION_VALUE).all().all()
        ),
        "same_columns_and_dtypes": _same_structure(current, s3),
    }


def check_nested(selected_ids_by_level):
    """True, если каждый следующий уровень содержит все объекты предыдущего."""
    sets = [set(np.asarray(ids).tolist()) for ids in selected_ids_by_level]
    return all(first <= second for first, second in zip(sets, sets[1:]))


# --- Оценка деградации ------------------------------------------------------------------


def f1_drop(f1_base, f1_level):
    """Абсолютное снижение F1 относительно S0: положительное значение — ухудшение."""
    return float(f1_base) - float(f1_level)


def meets_min_drop(drop, min_drop=config.MIN_F1_DROP):
    return bool(drop >= min_drop)
