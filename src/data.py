"""Загрузка, валидация, предобработка и групповое разделение датасета UCI."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config


class DataValidationError(ValueError):
    """Исходные или подготовленные данные не соответствуют ожидаемой структуре."""


def load_raw_dataset(path=config.RAW_DATA_PATH):
    """Читает лист Data исходного XLS и проверяет обе строки заголовков."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Исходный файл не найден: {path}. Поместите оригинальный XLS UCI "
            f"в каталог data/raw/ под именем «{config.DATASET_INFO['file_name']}»."
        )
    try:
        sheet = pd.read_excel(
            path, sheet_name=config.RAW_SHEET_NAME, header=None, engine="xlrd"
        )
    except ValueError as error:
        raise DataValidationError(
            f"Не удалось прочитать лист «{config.RAW_SHEET_NAME}» из {path}: {error}"
        ) from error
    except Exception as error:  # xlrd сообщает о повреждённом файле разными исключениями
        raise DataValidationError(f"Файл {path} не читается как XLS: {error}") from error

    if sheet.shape[0] <= config.RAW_HEADER_ROW:
        raise DataValidationError(f"В файле {path} нет строк с данными")
    codes = sheet.iloc[0, 1:].tolist()
    if codes != config.RAW_CODE_ROW:
        raise DataValidationError(
            "Первая строка листа должна содержать коды X1..X23 и Y, "
            f"получено: {codes}"
        )
    header = sheet.iloc[config.RAW_HEADER_ROW].tolist()
    data = sheet.iloc[config.RAW_HEADER_ROW + 1 :].reset_index(drop=True)
    data.columns = header
    validate_raw_dataset(data)
    return data.astype("int64")


def validate_raw_dataset(df):
    """Проверяет состав столбцов, типы, идентификаторы и допустимые значения."""
    columns = list(df.columns)
    missing = [c for c in config.RAW_COLUMNS if c not in columns]
    unexpected = [c for c in columns if c not in config.RAW_COLUMNS]
    if missing or unexpected:
        raise DataValidationError(
            f"Неверный состав столбцов: отсутствуют {missing}, лишние {unexpected}"
        )
    if columns != config.RAW_COLUMNS:
        raise DataValidationError(f"Неверный порядок столбцов: {columns}")
    if df.empty:
        raise DataValidationError("Датасет не содержит наблюдений")

    problems = []
    for column in config.RAW_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        missing_count = int(values.isna().sum())
        if missing_count:
            problems.append(f"{column}: {missing_count} пустых или нечисловых значений")
            continue
        fractional = int((values != np.floor(values)).sum())
        if fractional:
            problems.append(f"{column}: {fractional} нецелых значений")
            continue
        allowed = config.ALLOWED_VALUES.get(column)
        if allowed is not None:
            invalid = sorted(set(values.astype("int64")) - allowed)
            if invalid:
                problems.append(f"{column}: недопустимые значения {invalid}")
    if problems:
        raise DataValidationError("Некорректные значения: " + "; ".join(problems))

    ids = df[config.ID_COLUMN].astype("int64")
    if not ids.is_unique:
        raise DataValidationError(
            f"Повторяющиеся ID: {int(ids.duplicated().sum())} записей"
        )
    if (ids <= 0).any():
        raise DataValidationError("ID должны быть положительными целыми числами")
    if (df["AGE"].astype("int64") <= 0).any():
        raise DataValidationError("AGE должен быть положительным")
    if (df["LIMIT_BAL"].astype("int64") <= 0).any():
        raise DataValidationError("LIMIT_BAL должен быть положительным")
    if (df[config.PAY_AMOUNT_COLUMNS].astype("int64") < 0).any().any():
        raise DataValidationError("PAY_AMT* не могут быть отрицательными")
    target_classes = set(df[config.RAW_TARGET_COLUMN].astype("int64"))
    if target_classes != {config.NEGATIVE_CLASS, config.POSITIVE_CLASS}:
        raise DataValidationError(
            f"Целевая переменная должна содержать оба класса, получено {target_classes}"
        )


def _value_counts(series):
    return {int(k): int(v) for k, v in series.value_counts().sort_index().items()}


def _class_balance(target):
    counts = _value_counts(target)
    total = int(len(target))
    positive = counts.get(config.POSITIVE_CLASS, 0)
    return {
        "rows": total,
        "class_0": counts.get(config.NEGATIVE_CLASS, 0),
        "class_1": positive,
        "class_1_share": positive / total if total else 0.0,
    }


def describe_raw_dataset(raw):
    """Фактические характеристики исходного файла для отчёта."""
    without_id = raw.drop(columns=[config.ID_COLUMN])
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "source_features": len(config.SOURCE_FEATURES),
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "missing_values": int(raw.isna().sum().sum()),
        "id": {
            "unique": bool(raw[config.ID_COLUMN].is_unique),
            "min": int(raw[config.ID_COLUMN].min()),
            "max": int(raw[config.ID_COLUMN].max()),
        },
        "exact_duplicates_excluding_id_before_normalization": int(
            without_id.duplicated().sum()
        ),
        "target": _class_balance(raw[config.RAW_TARGET_COLUMN]),
        "sex": _value_counts(raw[config.SEX_COLUMN]),
        "education": _value_counts(raw["EDUCATION"]),
        "marriage": _value_counts(raw["MARRIAGE"]),
        "pay_status": {c: _value_counts(raw[c]) for c in config.PAY_STATUS_COLUMNS},
        "age": {
            "min": int(raw["AGE"].min()),
            "max": int(raw["AGE"].max()),
            "mean": float(raw["AGE"].mean()),
            "median": float(raw["AGE"].median()),
        },
    }


def normalize_dataset(raw):
    """Переименовывает целевой столбец и объединяет редкие категории.

    Значения PAY_* (включая −2 и 0), AGE, SEX, ID и метки классов не изменяются.
    """
    df = raw.rename(columns={config.RAW_TARGET_COLUMN: config.TARGET_COLUMN}).copy()
    for column, mapping in config.CATEGORY_MAPPING.items():
        df[column] = df[column].replace(mapping)
    return df[config.PROCESSED_COLUMNS].astype("int64")


def remove_exact_duplicates(df):
    """Удаляет строки, совпадающие во всех столбцах, кроме ID; остаётся наименьший ID."""
    subset = [c for c in config.PROCESSED_COLUMNS if c != config.ID_COLUMN]
    ordered = df.sort_values(config.ID_COLUMN, kind="mergesort")
    duplicated = ordered.duplicated(subset=subset, keep="first")
    removed_ids = ordered.loc[duplicated, config.ID_COLUMN].tolist()
    return ordered.loc[~duplicated].reset_index(drop=True), removed_ids


def feature_groups(df, features=config.MODEL_FEATURES):
    """Номер группы идентичных наборов входных признаков (без ID, SEX и target)."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise DataValidationError(f"Для групп не хватает столбцов: {missing}")
    return df.groupby(list(features), sort=True).ngroup().to_numpy()


def describe_repeated_feature_sets(df):
    groups = pd.Series(feature_groups(df), index=df.index)
    sizes = groups.map(groups.value_counts())
    repeated = df.loc[sizes > 1].assign(_group=groups[sizes > 1])
    per_group = repeated.groupby("_group").agg(
        size=(config.ID_COLUMN, "size"),
        targets=(config.TARGET_COLUMN, "nunique"),
        sexes=(config.SEX_COLUMN, "nunique"),
    )
    return {
        "unique_feature_sets": int(groups.nunique()),
        "repeated_feature_sets": int(len(per_group)),
        "rows_in_repeated_feature_sets": int(per_group["size"].sum()),
        "max_group_size": int(per_group["size"].max()) if len(per_group) else 1,
        "sets_with_conflicting_target": int((per_group["targets"] > 1).sum()),
        "sets_with_different_sex": int((per_group["sexes"] > 1).sum()),
    }


def group_strata(df):
    """Группы идентичных признаков и метка страты для каждой группы.

    Метка: 0 или 1, если все строки группы относятся к одному классу,
    и 2 для групп с разными значениями target.
    """
    groups = feature_groups(df)
    table = (
        pd.DataFrame({"group": groups, "target": df[config.TARGET_COLUMN].to_numpy()})
        .groupby("group")["target"]
        .agg(["min", "max"])
    )
    labels = np.where(table["min"] == table["max"], table["min"], 2)
    return groups, table.index.to_numpy(), labels


def split_dataset(df, random_state=config.RANDOM_STATE):
    """Делит данные на Train/Reference/Current (60/20/20) без разрыва групп.

    Разделение выполняется над группами идентичных входных признаков,
    стратифицированными по метке group_strata: сначала 60% групп в Train,
    затем оставшиеся 40% поровну между Reference и Current.
    """
    df = df.sort_values(config.ID_COLUMN, kind="mergesort").reset_index(drop=True)
    groups, group_ids, labels = group_strata(df)
    shares = config.SPLIT_SHARES
    train_groups, holdout_groups, _, holdout_labels = train_test_split(
        group_ids, labels, train_size=shares["train"], stratify=labels,
        random_state=random_state,
    )
    reference_groups, current_groups = train_test_split(
        holdout_groups,
        train_size=shares["reference"] / (shares["reference"] + shares["current"]),
        stratify=holdout_labels, random_state=random_state,
    )
    assignment = {"train": train_groups, "reference": reference_groups, "current": current_groups}
    splits = {
        name: df.loc[np.isin(groups, assignment[name])].reset_index(drop=True)
        for name in config.SPLIT_NAMES
    }
    check_splits(df, splits)
    return splits


def group_stratified_folds(df, n_splits, random_state=config.RANDOM_STATE):
    """K фолдов по группам идентичных признаков со стратификацией по group_strata.

    Возвращает пары индексов строк (обучающая часть, валидационная часть).
    """
    groups, group_ids, labels = group_strata(df)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for _, valid_groups in splitter.split(group_ids, labels):
        valid = np.isin(groups, group_ids[valid_groups])
        folds.append((np.flatnonzero(~valid), np.flatnonzero(valid)))
    return folds


def check_splits(full, splits):
    """Проверяет полноту, отсутствие пересечений ID и групп и наличие обоих классов."""
    id_sets = {name: set(part[config.ID_COLUMN]) for name, part in splits.items()}
    total = sum(len(part) for part in splits.values())
    if total != len(full) or set().union(*id_sets.values()) != set(full[config.ID_COLUMN]):
        raise DataValidationError("Выборки не покрывают подготовленные данные полностью")
    all_groups = pd.Series(feature_groups(full), index=full[config.ID_COLUMN])
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            if id_sets[first] & id_sets[second]:
                raise DataValidationError(f"Пересечение ID между {first} и {second}")
            groups_first = set(all_groups.loc[list(id_sets[first])])
            groups_second = set(all_groups.loc[list(id_sets[second])])
            if groups_first & groups_second:
                raise DataValidationError(
                    f"Группы идентичных признаков пересекаются: {first} и {second}"
                )
    for name, part in splits.items():
        if set(part[config.TARGET_COLUMN]) != {0, 1}:
            raise DataValidationError(f"Выборка {name} не содержит оба класса")


def describe_splits(splits):
    total = sum(len(part) for part in splits.values())
    return {
        name: {**_class_balance(part[config.TARGET_COLUMN]), "share": len(part) / total}
        for name, part in splits.items()
    }


def save_splits(splits, directory=config.PROCESSED_DIR):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, part in splits.items():
        path = directory / f"{name}.csv"
        # LF и в Windows: SHA-256 выборок совпадают на разных ОС (по умолчанию os.linesep).
        part[config.PROCESSED_COLUMNS].to_csv(path, index=False, lineterminator="\n")
        paths[name] = path
    return paths


def load_split(path):
    """Читает подготовленную выборку и проверяет её схему."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Подготовленная выборка не найдена: {path}. "
            "Сначала выполните python -m src.prepare_data."
        )
    df = pd.read_csv(path)
    if list(df.columns) != config.PROCESSED_COLUMNS:
        raise DataValidationError(
            f"Неверный состав столбцов в {path}: {list(df.columns)}"
        )
    if df.isna().any().any():
        raise DataValidationError(f"В {path} есть пропущенные значения")
    if not all(pd.api.types.is_integer_dtype(t) for t in df.dtypes):
        raise DataValidationError(f"В {path} есть нецелочисленные столбцы")
    if not set(df[config.TARGET_COLUMN]) <= {0, 1}:
        raise DataValidationError(f"Целевая переменная в {path} вне множества {{0, 1}}")
    return df.astype("int64")
