"""Сценарий подготовки данных: python -m src.prepare_data."""

import argparse
import sys
from pathlib import Path

from src import config
from src.artifacts import relative_path, sha256_file, write_json
from src.data import (
    DataValidationError,
    describe_raw_dataset,
    describe_repeated_feature_sets,
    describe_splits,
    load_raw_dataset,
    normalize_dataset,
    remove_exact_duplicates,
    save_splits,
    split_dataset,
)


def run(raw_path, processed_dir, reports_dir, random_state=config.RANDOM_STATE):
    raw_path = Path(raw_path)
    raw = load_raw_dataset(raw_path)
    normalized = normalize_dataset(raw)
    deduplicated, removed_ids = remove_exact_duplicates(normalized)
    splits = split_dataset(deduplicated, random_state=random_state)
    paths = save_splits(splits, processed_dir)

    report = {
        "dataset": {**config.DATASET_INFO, "path": relative_path(raw_path, config.PROJECT_ROOT),
                    "sha256": sha256_file(raw_path)},
        "raw": describe_raw_dataset(raw),
        "preprocessing": {
            "target_column": config.TARGET_COLUMN,
            "target_source_column": config.RAW_TARGET_COLUMN,
            "category_mapping": config.CATEGORY_MAPPING,
            "education_after": normalized["EDUCATION"].value_counts().sort_index().to_dict(),
            "marriage_after": normalized["MARRIAGE"].value_counts().sort_index().to_dict(),
            "target_unchanged": bool(
                (normalized[config.TARGET_COLUMN] == raw[config.RAW_TARGET_COLUMN]).all()
            ),
            "pay_status_unchanged": bool(
                (normalized[config.PAY_STATUS_COLUMNS] == raw[config.PAY_STATUS_COLUMNS]).all().all()
            ),
        },
        "duplicates": {
            "rule": "совпадение всех столбцов, кроме ID, после нормализации; остаётся наименьший ID",
            "exact_duplicates_removed": len(removed_ids),
            "removed_ids": removed_ids,
            "rows_after": int(len(deduplicated)),
            **describe_repeated_feature_sets(deduplicated),
            "grouping_rule": config.GROUPING_RULE,
            "leakage_prevention": (
                "группы строк с идентичным набором входных признаков целиком попадают "
                "в одну выборку и в один валидационный фолд"
            ),
        },
        "features": {
            "model_features": config.MODEL_FEATURES,
            "count": len(config.MODEL_FEATURES),
            "categorical": config.CATEGORICAL_FEATURES,
            "numeric": config.NUMERIC_FEATURES,
            "excluded": config.EXCLUDED_FROM_FEATURES,
        },
        "split": {
            "method": config.SPLIT_METHOD,
            "random_state": random_state,
            "target_shares": config.SPLIT_SHARES,
            "sets": describe_splits(splits),
            "files": {
                name: {"path": relative_path(path, config.PROJECT_ROOT), "sha256": sha256_file(path)}
                for name, path in paths.items()
            },
        },
    }
    write_json(Path(reports_dir) / "data_preparation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Подготовка выборок Train/Reference/Current")
    parser.add_argument("--raw", default=config.RAW_DATA_PATH, type=Path)
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path)
    parser.add_argument("--reports-dir", default=config.REPORTS_DIR, type=Path)
    args = parser.parse_args(argv)
    try:
        report = run(args.raw, args.processed_dir, args.reports_dir)
    except (FileNotFoundError, DataValidationError) as error:
        print(f"Ошибка подготовки данных: {error}", file=sys.stderr)
        return 1
    duplicates = report["duplicates"]
    print(f"Исходных строк: {report['raw']['rows']}, SHA-256: {report['dataset']['sha256']}")
    print(f"Удалено точных дубликатов: {duplicates['exact_duplicates_removed']}, "
          f"осталось строк: {duplicates['rows_after']}")
    print(f"Повторяющихся наборов входных признаков: {duplicates['repeated_feature_sets']}")
    for name, info in report["split"]["sets"].items():
        print(f"{name}: {info['rows']} строк, доля {info['share']:.4f}, "
              f"класс 1 — {info['class_1_share']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
