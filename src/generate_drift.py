"""Формирование сценариев дрейфа S0–S3 и оценка деградации F1: python -m src.generate_drift.

Все сценарии строятся независимо из data/processed/current.csv, контрольная сумма
которой сверяется с метаданными модели. Используются сохранённая модель CatBoost
и порог из её метаданных; модель не переобучается, порог не подбирается.
Reference в сценариях и прогнозах не используется: файл читается только для
контрольной суммы.

Комплект результатов (CSV и JSON) сначала формируется во временных каталогах,
проверяется и только затем заменяет прежний комплект; при ошибке прежний
комплект сохраняется или восстанавливается.
"""

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.artifacts import (
    environment_versions,
    read_json,
    relative_path,
    sha256_file,
    to_jsonable,
    write_json,
)
from src.data import DataValidationError, load_split
from src.drift import (
    DriftParameterError,
    check_nested,
    check_s0,
    check_s1,
    check_s2,
    check_s3,
    class_balance,
    corrupt_pay_status,
    corruption_order,
    f1_drop,
    feature_statistics,
    make_s0,
    meets_min_drop,
    resample_target,
    shift_age,
    target_drift_counts,
    validate_age_shift,
    validate_current,
    validate_integer,
    validate_random_state,
    validate_rate,
    value_counts,
)
from src.modeling import FeatureValidationError, binary_metrics, load_model

INFO_FIELDS_EXCLUDED_FROM_REPORT = ("selected_ids",)
SCENARIO_FILE_NAMES = ("s0.csv", "s1.csv", "s2.csv", "s3.csv")
ORDER_FILE_NAME = "s3_selection_order.csv"
REPORT_FILE_NAMES = ("scenarios.json", "degradation_experiment.json")
STAGING_PREFIX = ".drift-staging-"
BACKUP_PREFIX = ".drift-backup-"
CURRENT_SHA256_KEY = "split.files.current.sha256"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class DriftOutputError(RuntimeError):
    """Комплект результатов нельзя сохранить или заменить согласованно."""


def _rel(path):
    return relative_path(path, config.PROJECT_ROOT)


def _level_file_name(variant, level):
    return f"s3_{variant}_{level.lower()}.csv"


def _all_csv_names():
    levels = [_level_file_name(variant, level)
              for variant in config.CORRUPTION_VARIANTS for level in config.CORRUPTION_LEVELS]
    return [*SCENARIO_FILE_NAMES, ORDER_FILE_NAME, *levels]


# --- Происхождение Current ----------------------------------------------------------------


def expected_current_sha256(metadata):
    """SHA-256 Current из метаданных модели (split.files.current.sha256, запись src.train)."""
    try:
        value = metadata["split"]["files"]["current"]["sha256"]
    except (KeyError, TypeError) as error:
        raise DataValidationError(
            f"В метаданных модели нет {CURRENT_SHA256_KEY}: соответствие Current выборке, "
            "подготовленной вместе с моделью, подтвердить нельзя. Используйте модель, "
            "обученную штатным python -m src.train"
        ) from error
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise DataValidationError(
            f"Некорректное значение {CURRENT_SHA256_KEY} в метаданных модели: {value!r}; "
            "ожидается 64 шестнадцатеричных символа в нижнем регистре"
        )
    return value


def verify_current_checksum(path, metadata):
    """Отклоняет файл, SHA-256 которого не совпадает с Current из метаданных модели."""
    expected = expected_current_sha256(metadata)
    actual = sha256_file(path)
    if actual != expected:
        raise DataValidationError(
            f"{path}: SHA-256 {actual} не совпадает с {expected} из {CURRENT_SHA256_KEY} "
            "метаданных модели; файл не является выборкой Current, подготовленной "
            "для этой модели"
        )
    return actual


# --- Выходные пути и согласованная замена комплекта ---------------------------------------


def _missing_dirs(directory):
    """Отсутствующие каталоги от ближайшего существующего предка; предок должен быть каталогом."""
    missing, path = [], Path(directory)
    while not path.exists() and not path.is_symlink():
        missing.append(path)
        path = path.parent
    if not path.is_dir():
        raise DriftOutputError(
            f"Выходной каталог {directory} нельзя использовать: {path} существует "
            "и не является каталогом"
        )
    return list(reversed(missing))


def check_output_paths(output_dir, reports_dir, protected):
    """Проверяет выходные пути до изменения файлов.

    Каталоги должны быть каталогами или создаваемыми путями; итоговые файлы
    не должны быть каталогами, совпадать друг с другом или указывать
    (в том числе через символьные ссылки) на защищаемые входные артефакты.
    Итоговые файлы не могут быть символьными ссылками, в том числе повреждёнными:
    отчёт записал бы путь цели ссылки, а os.replace заменил бы саму ссылку.
    """
    output_dir, reports_dir = Path(output_dir), Path(reports_dir)
    _missing_dirs(output_dir)
    _missing_dirs(reports_dir)
    protected = {Path(path).resolve() for path in protected}
    targets = ([output_dir / name for name in _all_csv_names()]
               + [reports_dir / name for name in REPORT_FILE_NAMES])
    resolved = [target.resolve() for target in targets]
    for target, real in zip(targets, resolved):
        if real in protected:
            raise DriftOutputError(
                f"Выходной файл {target} указывает на исходный артефакт {real}"
            )
        if target.is_symlink():
            raise DriftOutputError(
                f"Выходной файл {target} является символьной ссылкой на "
                f"{os.readlink(target)}; ссылки в именах результатов не поддерживаются, "
                "удалите ссылку или укажите другой каталог"
            )
        if target.is_dir():
            raise DriftOutputError(f"Выходной путь {target} является каталогом")
    if len(set(resolved)) != len(resolved):
        raise DriftOutputError("Выходные файлы сценариев указывают на один и тот же путь")


def _remove_dirs(directories):
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def replace_output_set(pairs, stale):
    """Заменяет прежний комплект новым; при ошибке восстанавливает прежний.

    pairs — пары (временный файл, итоговый путь), stale — итоговые файлы,
    которые в новом комплекте отсутствуют. Сначала все существующие итоговые и
    устаревшие файлы переносятся в резервные каталоги рядом с ними, затем новые
    файлы переносятся на место. os.replace атомарен для отдельного файла в
    пределах одной файловой системы; атомарность комплекта обеспечивается
    восстановлением резервных копий при обрабатываемой ошибке.
    """
    backups, moved, placed = {}, [], []
    try:
        for final in [final for _, final in pairs] + list(stale):
            if not (final.exists() or final.is_symlink()):
                continue
            if final.parent not in backups:
                backups[final.parent] = Path(
                    tempfile.mkdtemp(prefix=BACKUP_PREFIX, dir=final.parent)
                )
            backup = backups[final.parent] / final.name
            os.replace(final, backup)
            moved.append((final, backup))
        for staged, final in pairs:
            os.replace(staged, final)
            placed.append(final)
    except BaseException as error:
        problems = []
        for final in reversed(placed):
            try:
                final.unlink()
            except OSError as exc:
                problems.append(f"{final}: {exc}")
        for final, backup in reversed(moved):
            try:
                os.replace(backup, final)
            except OSError as exc:
                problems.append(f"{final}: {exc}")
        if problems:
            kept = []
            for directory in backups.values():
                try:
                    directory.rmdir()  # удаляется, только если всё восстановлено
                except OSError:
                    kept.append(str(directory))
            kept = ", ".join(kept)
            raise DriftOutputError(
                f"Не удалось заменить комплект результатов ({error}); прежний комплект "
                f"восстановлен не полностью: {problems}. Резервные копии сохранены: {kept}"
            ) from error
        _remove_dirs(backups.values())
        if isinstance(error, OSError):
            raise DriftOutputError(
                f"Не удалось заменить комплект результатов: {error}. "
                "Прежний комплект восстановлен"
            ) from error
        raise
    _remove_dirs(backups.values())


def _referenced_files(scenarios, degradation):
    items = scenarios["scenarios"]
    files = [item["file"] for item in items.values()]
    files.append(items["S3"]["selection_order_file"])
    files += [degradation["baseline"]["file"], degradation["main_s3"]["file"]]
    files += [level["file"] for variant in degradation["variants"] for level in variant["levels"]]
    return files


def verify_staged_set(result, staging_data, staging_reports, output_dir, reports_dir):
    """Проверяет полноту и взаимную согласованность нового комплекта до замены."""
    scenarios, degradation = result["scenarios"], result["degradation"]
    expected_csv = {*SCENARIO_FILE_NAMES, ORDER_FILE_NAME} | {
        _level_file_name(variant["variant"], level["level"])
        for variant in degradation["variants"] for level in variant["levels"]
    }
    staged_csv = {path.name for path in staging_data.iterdir()}
    staged_reports = {path.name for path in staging_reports.iterdir()}
    if staged_csv != expected_csv or staged_reports != set(REPORT_FILE_NAMES):
        raise DriftOutputError(
            f"Неполный комплект: CSV {sorted(staged_csv ^ expected_csv)}, "
            f"JSON {sorted(staged_reports ^ set(REPORT_FILE_NAMES))}"
        )
    for name, data in zip(REPORT_FILE_NAMES, (scenarios, degradation)):
        if read_json(staging_reports / name, strict=True) != to_jsonable(data):
            raise DriftOutputError(f"{name} не совпадает с результатами запуска")
    referenced = set()
    for item in _referenced_files(scenarios, degradation):
        name = Path(item["path"]).name
        if item["path"] != _rel(Path(output_dir) / name):
            raise DriftOutputError(f"Отчёт ссылается на файл вне комплекта: {item['path']}")
        if sha256_file(staging_data / name) != item["sha256"]:
            raise DriftOutputError(f"SHA-256 {name} не совпадает с отчётом")
        referenced.add(name)
    if referenced != expected_csv:
        raise DriftOutputError(f"Отчёты не описывают файлы {sorted(expected_csv - referenced)}")
    s3, main = scenarios["scenarios"]["S3"], degradation["main_s3"]
    consistent = (
        s3["file"] == main["file"]
        and scenarios["scenarios"]["S0"]["file"] == degradation["baseline"]["file"]
        and s3["metrics"]["f1"] == main["f1"]
        and s3["parameters"]["corruption_rate"] == main["corruption_rate"]
        == degradation["parameters"]["corruption_rate"]
        and scenarios["parameters"]["random_state"] == degradation["parameters"]["random_state"]
        and scenarios["source"] == degradation["source"]
    )
    if not consistent:
        raise DriftOutputError("scenarios.json и degradation_experiment.json не согласованы")


def _guarded_inputs(processed_dir, models_dir, raw_path):
    """Файлы, которые сценарий не должен изменять; отсутствующие необязательные пропускаются."""
    required = [
        Path(processed_dir) / "current.csv",
        Path(models_dir) / config.MODEL_FILE_NAME,
        Path(models_dir) / config.METADATA_FILE_NAME,
    ]
    optional = [Path(raw_path), Path(processed_dir) / "train.csv",
                Path(processed_dir) / "reference.csv"]
    return required + [path for path in optional if path.is_file()]


def _checksums(paths):
    return {_rel(path): sha256_file(path) for path in paths if Path(path).is_file()}


def _save_frame(frame, out, name):
    """Пишет CSV во временный каталог и проверяет чтение штатным загрузчиком.

    out — пара (временный каталог, итоговый каталог); в отчёт записывается итоговый путь.
    """
    staging_dir, final_dir = out
    path = staging_dir / name
    frame.to_csv(path, index=False, lineterminator="\n")
    reloaded = load_split(path)
    if not reloaded.equals(frame):
        raise DataValidationError(f"Сохранённый файл {name} не совпадает с исходным сценарием")
    return reloaded, {"path": _rel(final_dir / name), "sha256": sha256_file(path)}


def _evaluate(loaded, frame):
    """F1 и сопутствующие метрики при пороге из метаданных модели."""
    proba = loaded.predict_proba(frame)
    labels = loaded.predict(frame)
    metrics = binary_metrics(frame[config.TARGET_COLUMN], proba, loaded.threshold)
    if int(labels.sum()) != metrics["confusion_matrix"]["tp"] + metrics["confusion_matrix"]["fp"]:
        raise FeatureValidationError("Прогнозы LoadedModel.predict не согласованы с порогом")
    keys = ("rows", "class_1_share", "f1", "precision", "recall", "roc_auc", "accuracy",
            "predicted_class_1_share", "confusion_matrix")
    return {key: metrics[key] for key in keys}


def _cell_changes(current, frame):
    changed = current.to_numpy() != frame.to_numpy()
    return {
        "rows_changed": int(changed.any(axis=1).sum()),
        "cells_changed": int(changed.sum()),
        "cells_changed_by_column": {
            column: int(changed[:, i].sum())
            for i, column in enumerate(current.columns) if changed[:, i].any()
        },
    }


def _require_checks(scenario, checks):
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise DriftParameterError(f"Сценарий {scenario}: не выполнены проверки {failed}")
    return True


def _public_info(info):
    return {k: v for k, v in info.items() if k not in INFO_FIELDS_EXCLUDED_FROM_REPORT}


def _run_variant(variant, columns, current, order, random_state, loaded, f1_base, s0,
                 out, min_f1_drop):
    """Пять уровней E0–E4 для одного набора искажаемых признаков."""
    levels, selected, saved = [], [], []
    for level, rate in config.CORRUPTION_LEVELS.items():
        frame, info = corrupt_pay_status(current, rate, random_state, columns, order=order)
        checks = check_s3(current, frame, info)
        _require_checks(f"S3/{variant}/{level}", checks)
        reloaded, file_info = _save_frame(frame, out, _level_file_name(variant, level))
        saved.append(reloaded)
        metrics = _evaluate(loaded, reloaded)
        drop = f1_drop(f1_base, metrics["f1"])
        selected.append(info["selected_ids"])
        levels.append({
            "level": level,
            **_public_info(info),
            "value_counts_after": {c: value_counts(frame[c]) for c in columns},
            "statistics_after": feature_statistics(frame, columns),
            "checks": checks,
            "file": file_info,
            "metrics": metrics,
            "f1": metrics["f1"],
            "f1_drop": drop,
            "meets_min_f1_drop": meets_min_drop(drop, min_f1_drop),
        })
    best = max(levels, key=lambda item: item["f1_drop"])
    nested = check_nested(selected)
    e0_equals_s0 = bool(saved[0].equals(s0))
    _require_checks(f"S3/{variant}", {"nested_selection": nested, "e0_equals_s0": e0_equals_s0})
    return {
        "variant": variant,
        "columns": list(columns),
        "value_counts_before": {c: value_counts(current[c]) for c in columns},
        "statistics_before": feature_statistics(current, columns),
        "nested_selection": nested,
        "e0_equals_s0": e0_equals_s0,
        "levels": levels,
        "max_f1_drop": best["f1_drop"],
        "level_with_max_f1_drop": best["level"],
        "meets_min_f1_drop": any(item["meets_min_f1_drop"] for item in levels),
    }


def validate_parameters(age_shift, target_rate, corruption_rate, random_state):
    """Проверки, не требующие данных; диапазон возраста проверяется после загрузки Current."""
    return {
        "age_shift": validate_integer(age_shift, "age_shift"),
        "target_rate": validate_rate(target_rate, "target_rate", low_inclusive=False,
                                     high_inclusive=False),
        "corruption_rate": validate_rate(corruption_rate, "corruption_rate"),
        "random_state": validate_random_state(random_state),
    }


def run(processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
        output_dir=config.DRIFT_DATA_DIR, reports_dir=config.DRIFT_REPORTS_DIR,
        age_shift=config.DEFAULT_AGE_SHIFT, target_rate=config.DEFAULT_TARGET_RATE,
        corruption_rate=config.DEFAULT_CORRUPTION_RATE, random_state=config.RANDOM_STATE,
        raw_path=config.RAW_DATA_PATH, min_f1_drop=config.MIN_F1_DROP):
    params = validate_parameters(age_shift, target_rate, corruption_rate, random_state)
    processed_dir, models_dir = Path(processed_dir), Path(models_dir)
    output_dir, reports_dir = Path(output_dir), Path(reports_dir)
    current_path = processed_dir / "current.csv"

    # Все проверки входных данных, параметров и путей выполняются до записи файлов.
    current = validate_current(load_split(current_path))
    loaded = load_model(models_dir)
    current_sha = verify_current_checksum(current_path, loaded.metadata)
    validate_age_shift(current, params["age_shift"])
    before = class_balance(current)
    expected = target_drift_counts(before["class_1"], before["class_0"], params["target_rate"])
    guarded = _guarded_inputs(processed_dir, models_dir, raw_path)
    check_output_paths(output_dir, reports_dir, guarded)
    checksums_before = _checksums(guarded)
    if checksums_before[_rel(current_path)] != current_sha:
        raise DataValidationError(f"{current_path} изменился во время проверки")
    source = {"path": _rel(current_path), "sha256": current_sha,
              "expected_sha256_source": f"{config.METADATA_FILE_NAME}: {CURRENT_SHA256_KEY}",
              "matches_model_metadata": True}
    context = {"current": current, "loaded": loaded, "params": params, "before": before,
               "expected": expected, "guarded": guarded, "checksums_before": checksums_before,
               "source": source, "models_dir": models_dir, "min_f1_drop": min_f1_drop}

    created, staging, completed = [], [], False
    try:
        for directory in (output_dir, reports_dir):
            for missing in _missing_dirs(directory):
                missing.mkdir()
                created.append(missing)
        for directory in (output_dir, reports_dir):
            staging.append(Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=directory)))
        result = _generate(context, (staging[0], output_dir), (staging[1], reports_dir))
        verify_staged_set(result, staging[0], staging[1], output_dir, reports_dir)
        csv_names = sorted(os.listdir(staging[0]))
        # Сначала CSV, затем JSON: отчёты появляются последними.
        pairs = ([(staging[0] / name, output_dir / name) for name in csv_names]
                 + [(staging[1] / name, reports_dir / name) for name in REPORT_FILE_NAMES])
        stale = [output_dir / name for name in _all_csv_names() if name not in csv_names]
        replace_output_set(pairs, stale)
        completed = True
    except OSError as error:
        raise DriftOutputError(
            f"Не удалось сформировать комплект результатов: {error}. "
            "Ранее сохранённые результаты не изменены"
        ) from error
    finally:
        _remove_dirs(staging)
        if not completed:
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except OSError:
                    pass
    return result


def _generate(context, data_out, reports_out):
    """Формирует сценарии и отчёты во временных каталогах data_out[0] и reports_out[0]."""
    current, loaded, params = context["current"], context["loaded"], context["params"]
    before, expected, source = context["before"], context["expected"], context["source"]
    guarded, checksums_before = context["guarded"], context["checksums_before"]
    models_dir, min_f1_drop = context["models_dir"], context["min_f1_drop"]
    current_snapshot = current.copy(deep=True)

    # S0 — контроль и база сравнения F1.
    s0 = make_s0(current)
    s0_checks = check_s0(current, s0)
    _require_checks("S0", s0_checks)
    s0_saved, s0_file = _save_frame(s0, data_out, "s0.csv")
    s0_metrics = _evaluate(loaded, s0_saved)
    f1_base = s0_metrics["f1"]

    # S1 — сдвиг возраста.
    s1 = shift_age(current, params["age_shift"])
    s1_checks = check_s1(current, s1, params["age_shift"])
    _require_checks("S1", s1_checks)
    s1_saved, s1_file = _save_frame(s1, data_out, "s1.csv")

    # S2 — изменение баланса классов отбором без возвращения.
    s2 = resample_target(current, params["target_rate"], params["random_state"])
    s2_checks = check_s2(current, s2)
    _require_checks("S2", s2_checks)
    s2_saved, s2_file = _save_frame(s2, data_out, "s2.csv")
    after = class_balance(s2)
    if (after["class_0"], after["class_1"]) != (expected["class_0"], expected["class_1"]):
        raise DriftParameterError(
            f"S2: фактический баланс {after} не совпал с расчётным {expected}"
        )

    # S3 — искажение PAY_* по единой перестановке; уровни E0–E4 вложены.
    order = corruption_order(current, params["random_state"])
    pd.DataFrame({
        "position": np.arange(len(order)),
        config.ID_COLUMN: current[config.ID_COLUMN].to_numpy()[order],
    }).to_csv(data_out[0] / ORDER_FILE_NAME, index=False, lineterminator="\n")
    order_file = {"path": _rel(data_out[1] / ORDER_FILE_NAME),
                  "sha256": sha256_file(data_out[0] / ORDER_FILE_NAME)}

    variants = [_run_variant("pay0", config.CORRUPTION_VARIANTS["pay0"], current, order,
                             params["random_state"], loaded, f1_base, s0, data_out,
                             min_f1_drop)]
    if variants[0]["meets_min_f1_drop"]:
        reached = [item["level"] for item in variants[0]["levels"] if item["meets_min_f1_drop"]]
        extension = {
            "performed": False,
            "reason": (f"искажение одного PAY_0 снижает F1 не менее чем на {min_f1_drop} "
                       f"на уровнях {', '.join(reached)}"),
        }
    else:
        extension = {
            "performed": True,
            "reason": (f"ни один уровень искажения PAY_0 не снизил F1 на {min_f1_drop}; "
                       f"максимальное снижение {variants[0]['max_f1_drop']!r}"),
        }
        variants.append(_run_variant("pay_all", config.CORRUPTION_VARIANTS["pay_all"], current,
                                     order, params["random_state"], loaded, f1_base, s0,
                                     data_out, min_f1_drop))

    main_variant = variants[-1]
    s3, s3_info = corrupt_pay_status(current, params["corruption_rate"], params["random_state"],
                                     main_variant["columns"], order=order)
    s3_checks = check_s3(current, s3, s3_info)
    _require_checks("S3", s3_checks)
    s3_saved, s3_file = _save_frame(s3, data_out, "s3.csv")
    s3_metrics = _evaluate(loaded, s3_saved)
    s3_drop = f1_drop(f1_base, s3_metrics["f1"])
    same_level = [item["level"] for item in main_variant["levels"]
                  if item["file"]["sha256"] == s3_file["sha256"]]

    if not current.equals(current_snapshot):
        raise DriftParameterError("Исходный DataFrame Current изменён при формировании сценариев")
    checksums_after = _checksums(guarded)
    inputs_unchanged = checksums_before == checksums_after
    if not inputs_unchanged:
        raise DriftParameterError("Контрольные суммы исходных артефактов изменились")

    model_info = {
        "model_file": _rel(models_dir / config.MODEL_FILE_NAME),
        "model_sha256": checksums_before[_rel(models_dir / config.MODEL_FILE_NAME)],
        "metadata_file": _rel(models_dir / config.METADATA_FILE_NAME),
        "metadata_sha256": checksums_before[_rel(models_dir / config.METADATA_FILE_NAME)],
        "model_created_at": loaded.metadata.get("created_at"),
        "threshold": loaded.threshold,
        "threshold_rule": config.THRESHOLD_RULE,
        "threshold_source": "metadata.threshold.value",
        "retrained": False,
    }
    s0_stats = feature_statistics(current)
    scenarios = {
        "source": source,
        "reference_role": ("Reference не используется для формирования сценариев и расчёта "
                           "прогнозов; файл читается только для контрольной суммы и не изменяется"),
        "parameters": params,
        "source_artifacts": {"sha256_before": checksums_before, "sha256_after": checksums_after,
                             "unchanged": inputs_unchanged},
        "current_dataframe_unchanged": True,
        "scenarios": {
            "S0": {
                "type": "control",
                "description": "полная копия Current без изменений",
                "source": source["path"],
                "parameters": {},
                "changed_features": [],
                "class_balance": class_balance(s0),
                "statistics": s0_stats,
                "changes": _cell_changes(current, s0),
                "checks": s0_checks,
                "file": s0_file,
                "metrics": s0_metrics,
            },
            "S1": {
                "type": "data_drift",
                "description": "AGE_new = AGE + age_shift для каждого наблюдения",
                "source": source["path"],
                "parameters": {"age_shift": params["age_shift"],
                               "age_valid_range": list(config.AGE_VALID_RANGE)},
                "changed_features": ["AGE"],
                "class_balance": class_balance(s1),
                "statistics": {"AGE": {"before": s0_stats["AGE"],
                                       "after": feature_statistics(s1, ["AGE"])["AGE"]}},
                "changes": _cell_changes(current, s1),
                "checks": s1_checks,
                "file": s1_file,
                "metrics": _evaluate(loaded, s1_saved),
            },
            "S2": {
                "type": "target_drift",
                "description": (
                    "отбор существующих строк Current без возвращения до заданной доли класса 1; "
                    "класс, доля которого растёт, сохраняется полностью"
                ),
                "source": source["path"],
                "parameters": {"target_rate": params["target_rate"],
                               "random_state": params["random_state"],
                               "rounding": ("число объектов уменьшаемого класса — соседнее "
                                            "целое к точному значению с ближайшей к target_rate "
                                            "долей класса 1; при равенстве — большее")},
                "changed_features": [],
                "class_balance_before": before,
                "class_balance_target": {"class_1_share": params["target_rate"], **expected},
                "class_balance": after,
                "class_1_share_deviation": abs(after["class_1_share"] - params["target_rate"]),
                "excluded_rows": {"class_0": before["class_0"] - after["class_0"],
                                  "class_1": before["class_1"] - after["class_1"],
                                  "total": before["rows"] - after["rows"]},
                "statistics": {"before": s0_stats, "after": feature_statistics(s2)},
                "note": "отбор по target меняет и распределения входных признаков",
                "checks": s2_checks,
                "file": s2_file,
                "metrics": _evaluate(loaded, s2_saved),
            },
            "S3": {
                "type": "quality_degradation",
                "description": (f"значения {main_variant['columns']} заменены на "
                                f"{config.CORRUPTION_VALUE} у выбранной доли наблюдений"),
                "source": source["path"],
                "variant": main_variant["variant"],
                "parameters": {"corruption_rate": params["corruption_rate"],
                               "random_state": params["random_state"],
                               "columns": main_variant["columns"]},
                "variant_reason": (
                    "PAY_0 обеспечивает снижение F1 не менее ориентира"
                    if not extension["performed"]
                    else "расширенный набор PAY_*: искажение одного PAY_0 недостаточно"
                ),
                "changed_features": main_variant["columns"],
                "corruption": _public_info(s3_info),
                "same_data_as_level": same_level[0] if same_level else None,
                "class_balance": class_balance(s3),
                "statistics": {"before": feature_statistics(current, main_variant["columns"]),
                               "after": feature_statistics(s3, main_variant["columns"])},
                "changes": _cell_changes(current, s3),
                "checks": s3_checks,
                "file": s3_file,
                "selection_order_file": order_file,
                "metrics": s3_metrics,
            },
        },
    }
    degradation = {
        "model": model_info,
        "environment": environment_versions(),
        "source": source,
        "parameters": {"corruption_rate": params["corruption_rate"],
                       "random_state": params["random_state"],
                       "replacement_value": config.CORRUPTION_VALUE,
                       "levels": config.CORRUPTION_LEVELS,
                       "selection": ("единая перестановка позиций Current по random_state; "
                                     "уровень искажает префикс round_half_up(rate × rows); "
                                     "target и прогнозы для отбора не используются")},
        "f1_definition": "F1 класса 1 при proba >= threshold из метаданных модели",
        "f1_drop_definition": "f1_S0 - f1_level; положительное значение — снижение качества",
        "min_f1_drop": min_f1_drop,
        "baseline": {"scenario": "S0", "f1": f1_base, "file": s0_file},
        "variants": variants,
        "extension": extension,
        "main_s3": {
            "variant": main_variant["variant"],
            "columns": main_variant["columns"],
            "corruption_rate": params["corruption_rate"],
            "same_data_as_level": same_level[0] if same_level else None,
            "file": s3_file,
            "f1": s3_metrics["f1"],
            "f1_drop": s3_drop,
            "meets_min_f1_drop": meets_min_drop(s3_drop, min_f1_drop),
        },
        "degradation_confirmed": any(v["meets_min_f1_drop"] for v in variants),
    }
    write_json(reports_out[0] / "scenarios.json", scenarios)
    write_json(reports_out[0] / "degradation_experiment.json", degradation)
    return {"scenarios": scenarios, "degradation": degradation}


def _print_summary(result):
    scenarios = result["scenarios"]["scenarios"]
    degradation = result["degradation"]
    for name, item in scenarios.items():
        balance = item["class_balance"]
        print(f"{name}: {balance['rows']} строк, доля класса 1 {balance['class_1_share']:.4f}, "
              f"F1 {item['metrics']['f1']:.4f}")
    print(f"Порог модели: {degradation['model']['threshold']!r}; F1 S0: "
          f"{degradation['baseline']['f1']:.4f}")
    for variant in degradation["variants"]:
        for level in variant["levels"]:
            print(f"  {variant['variant']} {level['level']}: выбрано {level['selected_share']:.4f}, "
                  f"изменено строк {level['rows_actually_changed_share']:.4f}, "
                  f"F1 {level['f1']:.4f}, снижение {level['f1_drop']:+.4f}")
    main = degradation["main_s3"]
    print(f"Основной S3 ({main['variant']}, {main['corruption_rate']}): F1 {main['f1']:.4f}, "
          f"снижение {main['f1_drop']:+.4f}")
    status = "подтверждено" if degradation["degradation_confirmed"] else "НЕ подтверждено"
    print(f"Снижение F1 не менее {degradation['min_f1_drop']}: {status}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сценарии дрейфа S0–S3 и оценка деградации F1")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path,
                        help="каталог с current.csv (по умолчанию data/processed)")
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--output-dir", default=config.DRIFT_DATA_DIR, type=Path,
                        help="каталог CSV сценариев (по умолчанию data/processed/drift)")
    parser.add_argument("--reports-dir", default=config.DRIFT_REPORTS_DIR, type=Path,
                        help="каталог JSON-отчётов (по умолчанию reports/drift)")
    parser.add_argument("--age-shift", default=config.DEFAULT_AGE_SHIFT, type=int)
    parser.add_argument("--target-rate", default=config.DEFAULT_TARGET_RATE, type=float)
    parser.add_argument("--corruption-rate", default=config.DEFAULT_CORRUPTION_RATE, type=float)
    parser.add_argument("--random-state", default=config.RANDOM_STATE, type=int)
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.output_dir, args.reports_dir,
                     age_shift=args.age_shift, target_rate=args.target_rate,
                     corruption_rate=args.corruption_rate, random_state=args.random_state)
    except (FileNotFoundError, DataValidationError, FeatureValidationError,
            DriftParameterError, DriftOutputError) as error:
        print(f"Ошибка формирования сценариев: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
