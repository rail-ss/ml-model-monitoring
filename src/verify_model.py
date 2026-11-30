"""Проверка сохранённой модели в отдельном процессе: python -m src.verify_model.

Загружает .cbm и метаданные, рассчитывает прогнозы Reference без переобучения
и сравнивает их с прогнозами, сохранёнными сценарием обучения до записи модели.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.artifacts import read_json, write_json
from src.data import DataValidationError, load_split
from src.modeling import FeatureValidationError, ModelMetadataError, load_model, validate_threshold

TOLERANCE = 1e-12


def run(processed_dir, models_dir, reports_dir):
    reports_dir = Path(reports_dir)
    loaded = load_model(models_dir)
    reference = load_split(Path(processed_dir) / "reference.csv")
    expected = pd.read_csv(
        reports_dir / "reference_predictions.csv", float_precision="round_trip"
    )
    if not np.array_equal(expected[config.ID_COLUMN], reference[config.ID_COLUMN]):
        raise DataValidationError("ID в reference_predictions.csv не совпадают с Reference")
    selection_path = reports_dir / "threshold_selection.json"
    try:
        selected = read_json(selection_path, strict=True)["selected_threshold"]
    except (ValueError, KeyError, TypeError) as error:
        raise DataValidationError(
            f"{selection_path} повреждён или не содержит selected_threshold: {error!r}"
        ) from error
    # Порог отчёта проверяется до инференса: обычное сравнение float с bool
    # (0.0 == False) дало бы ложное совпадение.
    try:
        selected = validate_threshold(selected)
    except ModelMetadataError as error:
        raise DataValidationError(
            f"{selection_path}: недопустимый selected_threshold: {error}"
        ) from error
    if loaded.threshold != selected:
        raise DataValidationError(
            f"Порог модели {loaded.threshold!r} из метаданных не совпадает "
            f"с selected_threshold {selected!r} в {selection_path}"
        )

    proba = loaded.predict_proba(reference)
    labels = loaded.predict(reference)
    max_abs_diff = float(np.max(np.abs(proba - expected["proba"].to_numpy())))
    result = {
        "rows": int(len(reference)),
        "probabilities_exactly_equal": bool(np.array_equal(proba, expected["proba"].to_numpy())),
        "max_abs_probability_diff": max_abs_diff,
        "tolerance": TOLERANCE,
        "labels_equal": bool(np.array_equal(labels, expected["prediction"].to_numpy())),
        "threshold_from_metadata": loaded.threshold,
        "threshold_matches_selection": loaded.threshold == selected,
    }
    result["passed"] = (
        max_abs_diff <= TOLERANCE and result["labels_equal"]
        and result["threshold_matches_selection"]
    )
    path = reports_dir / "model_verification.json"
    report = read_json(path) if path.is_file() else {}
    report["separate_process"] = result
    write_json(path, report)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка загрузки сохранённой модели")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path)
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--reports-dir", default=config.REPORTS_DIR, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.reports_dir)
    except (FileNotFoundError, DataValidationError, FeatureValidationError) as error:
        print(f"Ошибка проверки модели: {error}", file=sys.stderr)
        return 1
    print(f"Отдельный процесс: строк {result['rows']}, "
          f"максимальное расхождение вероятностей {result['max_abs_probability_diff']:.3g}, "
          f"прогнозы совпали: {result['labels_equal']}, порог {result['threshold_from_metadata']!r}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
