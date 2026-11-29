"""Признаки, обучение CatBoost, кросс-валидация, подбор порога и загрузка модели."""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src import config
from src.artifacts import read_json, write_json
from src.data import feature_groups, group_stratified_folds


class FeatureValidationError(ValueError):
    """Набор входных признаков не соответствует контракту модели."""


def validate_feature_spec(features, categorical):
    forbidden = [c for c in features if c in config.EXCLUDED_FROM_FEATURES]
    if forbidden:
        raise FeatureValidationError(f"Запрещённые входные признаки: {forbidden}")
    if len(set(features)) != len(features):
        raise FeatureValidationError("Входные признаки повторяются")
    unknown = [c for c in categorical if c not in features]
    if unknown:
        raise FeatureValidationError(f"Категориальные признаки вне списка: {unknown}")


def prepare_features(df, features=config.MODEL_FEATURES, categorical=config.CATEGORICAL_FEATURES):
    """Явно выбирает признаки в заданном порядке и приводит их типы.

    Категориальные значения передаются CatBoost строками целых чисел ("1", "2"),
    числовые — как float64. Одинаковое приведение применяется при обучении
    и после чтения CSV.
    """
    features = list(features)
    categorical = list(categorical)
    validate_feature_spec(features, categorical)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise FeatureValidationError(f"Во входных данных нет признаков: {missing}")
    X = df[features].copy()
    if X.isna().any().any():
        columns = X.columns[X.isna().any()].tolist()
        raise FeatureValidationError(f"Пропущенные значения в признаках: {columns}")
    for column in features:
        values = pd.to_numeric(X[column], errors="coerce")
        if values.isna().any():
            raise FeatureValidationError(f"Нечисловые значения в признаке {column}")
        if column in categorical:
            if (values != np.floor(values)).any():
                raise FeatureValidationError(f"Нецелые коды категорий в {column}")
            X[column] = values.astype("int64").astype(str)
        else:
            X[column] = values.astype("float64")
    return X


def build_model(params=None, categorical=config.CATEGORICAL_FEATURES):
    params = dict(config.CATBOOST_PARAMS if params is None else params)
    return CatBoostClassifier(**params, cat_features=list(categorical))


def fit_model(train_df, params=None, features=config.MODEL_FEATURES,
              categorical=config.CATEGORICAL_FEATURES):
    model = build_model(params, categorical)
    model.fit(prepare_features(train_df, features, categorical), train_df[config.TARGET_COLUMN])
    return model


def positive_class_proba(model, X):
    """Вероятность класса 1; индекс столбца определяется по model.classes_."""
    classes = [int(c) for c in model.classes_]
    if sorted(classes) != [config.NEGATIVE_CLASS, config.POSITIVE_CLASS]:
        raise FeatureValidationError(f"Модель обучена на классах {classes}, ожидались 0 и 1")
    proba = model.predict_proba(X)[:, classes.index(config.POSITIVE_CLASS)]
    if not np.all(np.isfinite(proba)) or proba.min() < 0 or proba.max() > 1:
        raise FeatureValidationError("Вероятности вне диапазона [0, 1] или не конечны")
    return proba


def predict_labels(proba, threshold):
    """Единое правило классификации: класс 1, если вероятность >= порога."""
    return (np.asarray(proba) >= threshold).astype("int64")


def binary_metrics(y_true, proba, threshold):
    y_true = np.asarray(y_true)
    labels = predict_labels(proba, threshold)
    matrix = confusion_matrix(y_true, labels, labels=[config.NEGATIVE_CLASS, config.POSITIVE_CLASS])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    return {
        "threshold": float(threshold),
        "threshold_rule": config.THRESHOLD_RULE,
        "rows": int(len(y_true)),
        "class_1_share": float(y_true.mean()),
        "f1": float(f1_score(y_true, labels, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, labels, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, labels, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, labels)),
        "predicted_class_1_share": float(labels.mean()),
        "confusion_matrix": {
            "labels": [config.NEGATIVE_CLASS, config.POSITIVE_CLASS],
            "layout": "строки — истинный класс, столбцы — предсказанный класс",
            "matrix": matrix.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def cv_folds(train_df, n_splits=config.CV_FOLDS, random_state=config.RANDOM_STATE):
    """Групповые стратифицированные фолды внутри Train.

    Строки с одинаковым набором входных признаков попадают в один валидационный фолд.
    """
    groups = feature_groups(train_df)
    folds = group_stratified_folds(train_df, n_splits, random_state)
    seen = np.zeros(len(train_df), dtype="int64")
    for fit_idx, valid_idx in folds:
        if set(groups[fit_idx]) & set(groups[valid_idx]):
            raise FeatureValidationError("Группы признаков пересекаются между частями фолда")
        if np.intersect1d(fit_idx, valid_idx).size:
            raise FeatureValidationError("Строки пересекаются между частями фолда")
        seen[valid_idx] += 1
    if not np.all(seen == 1):
        raise FeatureValidationError("Каждая строка Train должна быть ровно в одном фолде")
    return folds


def summarize(values):
    """Описательная статистика по фолдам; std — выборочное (ddof=1)."""
    values = np.asarray(values, dtype="float64")
    return {
        "values": values.tolist(),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "std_ddof": 1,
        "min": float(values.min()),
        "max": float(values.max()),
        "range": [float(values.min()), float(values.max())],
        "range_width": float(values.max() - values.min()),
    }


def cross_validate(train_df, params=None, n_splits=config.CV_FOLDS,
                   random_state=config.RANDOM_STATE):
    """Обучает отдельную модель на каждом фолде и собирает OOF-вероятности."""
    folds = cv_folds(train_df, n_splits, random_state)
    y = train_df[config.TARGET_COLUMN].to_numpy()
    oof = np.full(len(train_df), np.nan)
    oof_fold = np.full(len(train_df), -1)
    fold_reports = []
    for fold, (fit_idx, valid_idx) in enumerate(folds):
        fit_part = train_df.iloc[fit_idx]
        valid_part = train_df.iloc[valid_idx]
        model = fit_model(fit_part, params)
        proba = positive_class_proba(model, prepare_features(valid_part))
        if not np.all(np.isnan(oof[valid_idx])):
            raise FeatureValidationError("Повторный OOF-прогноз для строки Train")
        oof[valid_idx] = proba
        oof_fold[valid_idx] = fold
        labels = predict_labels(proba, config.DEFAULT_THRESHOLD)
        fold_reports.append({
            "fold": fold,
            "fit_rows": int(len(fit_idx)),
            "valid_rows": int(len(valid_idx)),
            "valid_class_1_share": float(y[valid_idx].mean()),
            "f1_at_0_5": float(f1_score(y[valid_idx], labels, pos_label=1, zero_division=0)),
            "roc_auc": float(roc_auc_score(y[valid_idx], proba)),
        })
    if np.isnan(oof).any() or (oof_fold < 0).any():
        raise FeatureValidationError("Не для всех строк Train получен OOF-прогноз")
    oof_frame = pd.DataFrame({
        config.ID_COLUMN: train_df[config.ID_COLUMN].to_numpy(),
        "fold": oof_fold,
        config.TARGET_COLUMN: y,
        "proba": oof,
    })
    return fold_reports, oof_frame


def select_threshold(y_true, proba, reference=config.DEFAULT_THRESHOLD):
    """Порог, максимизирующий F1 класса 1 на объединённых OOF-прогнозах.

    Кандидаты — все уникальные значения вероятностей; класс 1 назначается при
    proba >= порога. При равном F1 выбирается порог, ближайший к 0,5, а при
    равном расстоянии — больший из них.
    """
    y_true = np.asarray(y_true).astype("int64")
    proba = np.asarray(proba, dtype="float64")
    if len(y_true) != len(proba) or not np.all(np.isfinite(proba)):
        raise FeatureValidationError("OOF-вероятности некорректны")
    positives = int(y_true.sum())
    if positives == 0:
        raise FeatureValidationError("Для подбора порога нужен хотя бы один объект класса 1")
    order = np.argsort(-proba, kind="mergesort")
    sorted_proba = proba[order]
    true_positive = np.cumsum(y_true[order])
    last = np.r_[np.flatnonzero(np.diff(sorted_proba)), len(sorted_proba) - 1]
    candidates = sorted_proba[last]
    predicted_positive = last + 1
    f1_values = 2 * true_positive[last] / (predicted_positive + positives)

    best = np.flatnonzero(f1_values == f1_values.max())
    distance = np.abs(candidates[best] - reference)
    closest = best[distance == distance.min()]
    chosen = closest[np.argmax(candidates[closest])]
    threshold = float(candidates[chosen])

    labels_default = predict_labels(proba, reference)
    labels_best = predict_labels(proba, threshold)
    f1_default = float(f1_score(y_true, labels_default, pos_label=1, zero_division=0))
    f1_best = float(f1_score(y_true, labels_best, pos_label=1, zero_division=0))
    if not np.isclose(f1_best, f1_values[chosen], rtol=0, atol=1e-12):
        raise FeatureValidationError("Расчёт F1 при выбранном пороге не согласован")
    return {
        "method": "перебор всех уникальных OOF-вероятностей как порогов",
        "threshold_rule": config.THRESHOLD_RULE,
        "tie_break": "максимальный F1; затем минимальное |порог - 0.5|; затем больший порог",
        "candidates": int(len(candidates)),
        "tied_best_candidates": int(len(best)),
        "default_threshold": float(reference),
        "f1_at_default": f1_default,
        "precision_at_default": float(precision_score(y_true, labels_default, zero_division=0)),
        "recall_at_default": float(recall_score(y_true, labels_default, zero_division=0)),
        "selected_threshold": threshold,
        "f1_at_selected": f1_best,
        "precision_at_selected": float(precision_score(y_true, labels_best, zero_division=0)),
        "recall_at_selected": float(recall_score(y_true, labels_best, zero_division=0)),
        "f1_absolute_change": f1_best - f1_default,
    }


def save_model(model, metadata, models_dir=config.MODELS_DIR):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / config.MODEL_FILE_NAME
    model.save_model(str(model_path), format="cbm")
    write_json(models_dir / config.METADATA_FILE_NAME, metadata)
    return model_path


class LoadedModel:
    """Модель из .cbm вместе с метаданными: порядок признаков, типы и порог."""

    def __init__(self, model, metadata):
        self.model = model
        self.metadata = metadata
        features = metadata["features"]
        self.features = list(features["order"])
        self.categorical = list(features["categorical"])
        self.threshold = float(metadata["threshold"]["value"])
        if metadata["threshold"]["rule"] != config.THRESHOLD_RULE:
            raise FeatureValidationError(
                f"Неизвестное правило порога: {metadata['threshold']['rule']}"
            )
        validate_feature_spec(self.features, self.categorical)
        if list(model.feature_names_) != self.features:
            raise FeatureValidationError(
                "Порядок признаков модели не совпадает с метаданными: "
                f"{list(model.feature_names_)}"
            )
        model_categorical = [self.features[i] for i in model.get_cat_feature_indices()]
        if model_categorical != self.categorical:
            raise FeatureValidationError(
                f"Категориальные признаки модели {model_categorical} "
                f"не совпадают с метаданными {self.categorical}"
            )

    def features_frame(self, df):
        return prepare_features(df, self.features, self.categorical)

    def predict_proba(self, df):
        return positive_class_proba(self.model, self.features_frame(df))

    def predict(self, df):
        return predict_labels(self.predict_proba(df), self.threshold)


def load_model(models_dir=config.MODELS_DIR):
    models_dir = Path(models_dir)
    model_path = models_dir / config.MODEL_FILE_NAME
    metadata_path = models_dir / config.METADATA_FILE_NAME
    for path in (model_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Артефакт модели не найден: {path}. Сначала выполните python -m src.train."
            )
    model = CatBoostClassifier()
    model.load_model(str(model_path), format="cbm")
    return LoadedModel(model, read_json(metadata_path))
