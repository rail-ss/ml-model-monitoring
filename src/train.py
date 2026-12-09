"""Сценарий обучения и оценки: python -m src.train.

Использует только Train для кросс-валидации, подбора порога и итогового
обучения. Reference применяется один раз для эталонных метрик; Current
сценарий не читает.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.artifacts import environment_versions, read_json, relative_path, sha256_file, write_json
from src.data import DataValidationError, load_split
from src.modeling import (
    FeatureValidationError,
    binary_metrics,
    cross_validate,
    fit_model,
    load_model,
    positive_class_proba,
    predict_labels,
    prepare_features,
    save_model,
    select_threshold,
    summarize,
)


def _check_split_files(preparation, processed_dir):
    """Сверяет CSV с контрольными суммами из отчёта подготовки данных."""
    for name in ("train", "reference"):
        path = Path(processed_dir) / f"{name}.csv"
        expected = preparation["split"]["files"][name]["sha256"]
        if sha256_file(path) != expected:
            raise DataValidationError(
                f"{path} не совпадает с отчётом data_preparation.json; "
                "повторите python -m src.prepare_data"
            )


def build_metadata(model, preparation, threshold_report, params, train_rows, fit_seconds):
    all_params = model.get_all_params()
    return {
        "model_file": config.MODEL_FILE_NAME,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": preparation["dataset"],
        "environment": environment_versions(),
        "random_state": config.RANDOM_STATE,
        "model": {
            "class": "catboost.CatBoostClassifier",
            "params": {**params, "cat_features": config.CATEGORICAL_FEATURES},
            "all_params": all_params,
            "tree_count": int(model.tree_count_),
        },
        "class_imbalance": {
            "method": "auto_class_weights=Balanced",
            "description": (
                "CatBoost вычисляет веса классов по данным, переданным в fit: "
                "по обучающей части каждого фолда и по всей Train для итоговой модели"
            ),
            "final_model_class_weights": all_params.get("class_weights"),
        },
        "features": {
            "order": config.MODEL_FEATURES,
            "types": {
                c: "categorical" if c in config.CATEGORICAL_FEATURES else "numeric"
                for c in config.MODEL_FEATURES
            },
            "dtypes": {
                c: "str" if c in config.CATEGORICAL_FEATURES else "float64"
                for c in config.MODEL_FEATURES
            },
            "categorical": config.CATEGORICAL_FEATURES,
            "numeric": config.NUMERIC_FEATURES,
            "excluded": config.EXCLUDED_FROM_FEATURES,
            "preparation": "src.modeling.prepare_features",
        },
        "target": {
            "column": config.TARGET_COLUMN,
            "source_column": config.RAW_TARGET_COLUMN,
            "positive_class": config.POSITIVE_CLASS,
            "negative_class": config.NEGATIVE_CLASS,
        },
        "threshold": {
            "value": threshold_report["selected_threshold"],
            "rule": config.THRESHOLD_RULE,
            "selected_on": "объединённые OOF-прогнозы Train",
            "source": "reports/threshold_selection.json",
        },
        "split": preparation["split"],
        "cross_validation": {
            "method": config.CV_METHOD,
            "n_splits": config.CV_FOLDS,
            "shuffle": True,
            "random_state": config.RANDOM_STATE,
        },
        "training": {"train_rows": int(train_rows), "fit_seconds": fit_seconds},
    }


def verify_in_process(models_dir, reference, expected_proba, expected_labels):
    """Загружает модель в новый экземпляр и сравнивает прогнозы с исходными."""
    loaded = load_model(models_dir)
    proba = loaded.predict_proba(reference)
    labels = loaded.predict(reference)
    max_abs_diff = float(np.max(np.abs(proba - expected_proba)))
    result = {
        "rows": int(len(reference)),
        "probabilities_exactly_equal": bool(np.array_equal(proba, expected_proba)),
        "max_abs_probability_diff": max_abs_diff,
        "tolerance": 1e-12,
        "labels_equal": bool(np.array_equal(labels, expected_labels)),
        "threshold_from_metadata": loaded.threshold,
        "feature_order_matches": list(loaded.model.feature_names_) == config.MODEL_FEATURES,
    }
    result["passed"] = (
        max_abs_diff <= result["tolerance"] and result["labels_equal"]
        and result["feature_order_matches"]
    )
    return result


def run(processed_dir, models_dir, reports_dir, params=None, verify_subprocess=True):
    params = dict(config.CATBOOST_PARAMS if params is None else params)
    processed_dir, models_dir, reports_dir = Path(processed_dir), Path(models_dir), Path(reports_dir)
    preparation_path = reports_dir / "data_preparation.json"
    if not preparation_path.is_file():
        raise FileNotFoundError(
            f"Отчёт подготовки данных не найден: {preparation_path}. "
            "Сначала выполните python -m src.prepare_data."
        )
    preparation = read_json(preparation_path)
    train = load_split(processed_dir / "train.csv")
    reference = load_split(processed_dir / "reference.csv")
    _check_split_files(preparation, processed_dir)

    started = time.perf_counter()
    fold_reports, oof = cross_validate(train, params)
    cv_seconds = time.perf_counter() - started
    if not np.array_equal(oof[config.ID_COLUMN].to_numpy(), train[config.ID_COLUMN].to_numpy()):
        raise FeatureValidationError("OOF-прогнозы не сопоставлены строкам Train")
    oof.to_csv(reports_dir / "oof_predictions.csv", index=False, lineterminator="\n")

    cv_report = {
        "method": config.CV_METHOD,
        "n_splits": config.CV_FOLDS,
        "random_state": config.RANDOM_STATE,
        "threshold_for_fold_f1": config.DEFAULT_THRESHOLD,
        "threshold_rule": config.THRESHOLD_RULE,
        "params": params,
        "folds": fold_reports,
        "f1_at_0_5": summarize([f["f1_at_0_5"] for f in fold_reports]),
        "roc_auc": summarize([f["roc_auc"] for f in fold_reports]),
        "oof": {
            "rows": int(len(oof)),
            "train_rows": int(len(train)),
            "one_prediction_per_row": bool(oof[config.ID_COLUMN].is_unique),
            "min_proba": float(oof["proba"].min()),
            "max_proba": float(oof["proba"].max()),
            "roc_auc": binary_metrics(oof[config.TARGET_COLUMN], oof["proba"],
                                      config.DEFAULT_THRESHOLD)["roc_auc"],
        },
        "interval_note": (
            "Диапазон min–max и среднее ± std описывают разброс между пятью фолдами "
            "и не являются формальным 95%-м доверительным интервалом"
        ),
        "seconds": cv_seconds,
    }
    write_json(reports_dir / "cross_validation.json", cv_report)

    threshold_report = select_threshold(oof[config.TARGET_COLUMN], oof["proba"])
    threshold_report["data"] = "объединённые OOF-прогнозы Train; Reference и Current не использовались"
    threshold_report["note"] = "Оптимизированный OOF-F1 не является независимой оценкой качества"
    write_json(reports_dir / "threshold_selection.json", threshold_report)
    threshold = threshold_report["selected_threshold"]

    started = time.perf_counter()
    model = fit_model(train, params)
    fit_seconds = time.perf_counter() - started

    reference_proba = positive_class_proba(model, prepare_features(reference))
    reference_labels = predict_labels(reference_proba, threshold)
    reference_report = {
        "split": "reference",
        "model": relative_path(models_dir / config.MODEL_FILE_NAME, config.PROJECT_ROOT),
        **binary_metrics(reference[config.TARGET_COLUMN], reference_proba, threshold),
    }
    write_json(reports_dir / "reference_metrics.json", reference_report)
    pd.DataFrame({
        config.ID_COLUMN: reference[config.ID_COLUMN],
        "proba": reference_proba,
        "prediction": reference_labels,
    }).to_csv(reports_dir / "reference_predictions.csv", index=False, lineterminator="\n")

    metadata = build_metadata(model, preparation, threshold_report, params, len(train), fit_seconds)
    save_model(model, metadata, models_dir)
    verification = {"in_process": verify_in_process(
        models_dir, reference, reference_proba, reference_labels)}
    write_json(reports_dir / "model_verification.json", verification)
    if not verification["in_process"]["passed"]:
        raise FeatureValidationError("Прогнозы загруженной модели не совпали с исходными")

    if verify_subprocess:
        command = [sys.executable, "-m", "src.verify_model",
                   "--processed-dir", str(processed_dir.resolve()),
                   "--models-dir", str(models_dir.resolve()),
                   "--reports-dir", str(reports_dir.resolve())]
        completed = subprocess.run(command, cwd=config.PROJECT_ROOT, check=False)
        if completed.returncode != 0:
            raise FeatureValidationError("Проверка модели в отдельном процессе не прошла")

    return {
        "cv": cv_report,
        "threshold": threshold_report,
        "reference": reference_report,
        "verification": verification,
        "fit_seconds": fit_seconds,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Кросс-валидация, порог и итоговая модель")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path)
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--reports-dir", default=config.REPORTS_DIR, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.reports_dir)
    except (FileNotFoundError, DataValidationError, FeatureValidationError) as error:
        print(f"Ошибка обучения: {error}", file=sys.stderr)
        return 1
    cv, threshold, reference = result["cv"], result["threshold"], result["reference"]
    print(f"CV F1@0.5: {cv['f1_at_0_5']['mean']:.4f} ± {cv['f1_at_0_5']['std']:.4f}, "
          f"ROC-AUC: {cv['roc_auc']['mean']:.4f} ± {cv['roc_auc']['std']:.4f}")
    print(f"Порог: {threshold['selected_threshold']!r}, OOF F1 {threshold['f1_at_default']:.4f} "
          f"-> {threshold['f1_at_selected']:.4f}")
    print(f"Reference: F1 {reference['f1']:.4f}, ROC-AUC {reference['roc_auc']:.4f}, "
          f"Precision {reference['precision']:.4f}, Recall {reference['recall']:.4f}, "
          f"Accuracy {reference['accuracy']:.4f}")
    print(f"Обучение итоговой модели: {result['fit_seconds']:.1f} с; "
          f"CV: {cv['seconds']:.1f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
