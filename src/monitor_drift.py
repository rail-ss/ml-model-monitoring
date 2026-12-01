"""Мониторинг Data Drift и Target Drift с помощью Evidently: python -m src.monitor_drift.

Каждый сценарий S0–S3 и каждый уровень эксперимента S3 сравнивается с неизменной
Reference встроенным PSI Evidently с едиными порогами из config. Анализируются
22 входных признака модели (без ID и SEX); целевая переменная анализируется
отдельно и не входит в долю признаков с дрейфом.

Пути, контрольные суммы и F1 сценариев берутся из отчётов src.generate_drift
и сверяются с фактическими файлами, Reference и моделью: PSI и F1 разных
экспериментов не объединяются. HTML-отчёты S0–S3 и JSON с результатами
формируются во временном каталоге, проверяются и только затем заменяют прежний
комплект.
"""

import argparse
import math
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from evidently import DataDefinition, Dataset, Report
from evidently.legacy.metrics import DataDriftTable
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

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
from src.generate_drift import DriftOutputError, _level_file_name, replace_output_set

SCHEMA_VERSION = 1
MAIN_SCENARIOS = ("S0", "S1", "S2", "S3")
HTML_FILE_NAMES = {name: f"{name.lower()}_drift_report.html" for name in MAIN_SCENARIOS}
RESULTS_FILE_NAME = "drift_monitoring.json"
SCENARIOS_REPORT = "scenarios.json"
DEGRADATION_REPORT = "degradation_experiment.json"
STAGING_PREFIX = ".evidently-staging-"
ANALYZED_COLUMNS = [*config.MODEL_FEATURES, config.TARGET_COLUMN]
# Статус теста Evidently при обнаруженном дрейфе (ValueDrift и DriftedColumnsCount).
DRIFT_STATUS = "FAIL"
COLUMN_TYPES = {"num": "numerical", "cat": "categorical"}


class MonitoringInputError(ValueError):
    """Входные артефакты мониторинга отсутствуют в отчётах или не согласованы."""


class MonitoringResultError(RuntimeError):
    """Результат Evidently не соответствует заданным настройкам мониторинга."""


def _rel(path):
    return relative_path(path, config.PROJECT_ROOT)


def _resolve(path_text):
    """Путь из отчёта: относительный — от корня проекта, абсолютный — как есть."""
    path = Path(path_text)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def monitoring_settings():
    """Единые настройки для всех сравнений; записываются в JSON результатов."""
    return {
        "method": config.DRIFT_METHOD,
        "method_name": "Population Stability Index, встроенный stattest Evidently",
        "feature_threshold": config.FEATURE_DRIFT_THRESHOLD,
        "dataset_drift_share": config.DATASET_DRIFT_SHARE,
        "target_threshold": config.TARGET_DRIFT_THRESHOLD,
        "feature_drift_rule": "psi >= feature_threshold",
        "dataset_drift_rule": "drifted_features_count / number_of_features >= dataset_drift_share",
        "target_drift_rule": "psi >= target_threshold",
        "features": list(config.MODEL_FEATURES),
        "number_of_features": len(config.MODEL_FEATURES),
        "numerical_features": list(config.NUMERIC_FEATURES),
        "categorical_features": list(config.CATEGORICAL_FEATURES),
        "excluded_columns": [config.ID_COLUMN, config.SEX_COLUMN],
        "target": {"column": config.TARGET_COLUMN, "type": "categorical",
                   "included_in_dataset_drift": False},
        "binning": ("числовой признак с более чем 20 уникальными значениями в Reference — "
                    "гистограмма Sturges по объединённым Reference и сравниваемой выборке; "
                    "остальные числовые и категориальные — доли отдельных значений; "
                    "пустые интервалы заменяются малой долей"),
        "purpose": ("технические пороги обнаружения изменений распределений, "
                    "а не пороги деградации качества модели"),
    }


# --- Расчёт дрейфа Evidently ----------------------------------------------------------------


def _dataset(frame, name):
    missing = [column for column in ANALYZED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"{name}: отсутствуют столбцы {missing}")
    if frame.empty:
        raise DataValidationError(f"{name}: выборка не содержит наблюдений")
    if frame[ANALYZED_COLUMNS].isna().any().any():
        raise DataValidationError(f"{name}: есть пропущенные значения")
    definition = DataDefinition(
        numerical_columns=list(config.NUMERIC_FEATURES),
        categorical_columns=[*config.CATEGORICAL_FEATURES, config.TARGET_COLUMN],
    )
    # ID, SEX и прочие столбцы в Evidently не передаются.
    return Dataset.from_pandas(frame[ANALYZED_COLUMNS].copy(), data_definition=definition)


def build_report():
    """DataDriftPreset по 22 входным признакам и отдельный ValueDrift целевой переменной."""
    return Report([
        DataDriftPreset(columns=list(config.MODEL_FEATURES), method=config.DRIFT_METHOD,
                        threshold=config.FEATURE_DRIFT_THRESHOLD,
                        drift_share=config.DATASET_DRIFT_SHARE),
        ValueDrift(column=config.TARGET_COLUMN, method=config.DRIFT_METHOD,
                   threshold=config.TARGET_DRIFT_THRESHOLD),
    ], include_tests=True)


def _applied_stattests(snapshot):
    """Фактические stattest, тип и результат по столбцам для перекрёстной проверки.

    Выполняет отдельный legacy-расчёт DataDriftTable Evidently с тем же методом и порогами
    по тем же данным; содержимое HTML-отчёта не читается.
    """
    thresholds = {column: config.FEATURE_DRIFT_THRESHOLD for column in config.MODEL_FEATURES}
    thresholds[config.TARGET_COLUMN] = config.TARGET_DRIFT_THRESHOLD
    table = snapshot.context.get_legacy_metric(
        DataDriftTable(columns=ANALYZED_COLUMNS, stattest=config.DRIFT_METHOD,
                       per_column_stattest_threshold=thresholds),
        None, None,
    )[0]
    return table.drift_by_columns


def extract_results(snapshot):
    """PSI, флаги дрейфа столбцов, дрейф датасета и целевой переменной из снимка Evidently.

    Значения и решения берутся из метрик и тестов Evidently; соответствие методу,
    порогам, типам столбцов и правилам сравнения дополнительно проверяется.
    """
    data = snapshot.dict()
    statuses = {(test["metric_config"]["metric_id"], test["id"]): test["status"]
                for test in data["tests"]}
    columns, counts = {}, []
    for metric in data["metrics"]:
        settings = metric["config"]
        kind = settings["type"].rsplit(":", 1)[-1]
        if kind == "ValueDrift":
            column = settings["column"]
            if column in columns:
                raise MonitoringResultError(f"Повторный расчёт дрейфа столбца {column}")
            columns[column] = {
                "method": settings["method"],
                "threshold": settings["threshold"],
                "psi": float(metric["value"]),
                "drift_detected": statuses[(metric["id"], "drift")] == DRIFT_STATUS,
            }
        elif kind == "DriftedColumnsCount":
            counts.append((metric, statuses[(metric["id"], "lt")]))
    if sorted(columns) != sorted(ANALYZED_COLUMNS) or len(counts) != 1:
        raise MonitoringResultError(
            f"Отчёт Evidently содержит столбцы {sorted(columns)} и {len(counts)} метрик "
            f"DriftedColumnsCount; ожидались {ANALYZED_COLUMNS} и одна метрика"
        )

    applied = _applied_stattests(snapshot)
    expected_types = {**{c: "numerical" for c in config.NUMERIC_FEATURES},
                      **{c: "categorical" for c in config.CATEGORICAL_FEATURES},
                      config.TARGET_COLUMN: "categorical"}
    for column, item in columns.items():
        threshold = (config.TARGET_DRIFT_THRESHOLD if column == config.TARGET_COLUMN
                     else config.FEATURE_DRIFT_THRESHOLD)
        fact = applied[column]
        item["column_type"] = COLUMN_TYPES.get(fact.column_type, fact.column_type)
        item["stattest"] = fact.stattest_name
        problems = [
            item["method"] != config.DRIFT_METHOD and "метод",
            fact.stattest_name != "PSI" and f"stattest {fact.stattest_name}",
            item["threshold"] != threshold and "порог",
            fact.stattest_threshold != threshold and "порог stattest",
            item["column_type"] != expected_types[column] and f"тип {item['column_type']}",
            not math.isclose(fact.drift_score, item["psi"], rel_tol=1e-12, abs_tol=1e-15)
            and "значение PSI",
            item["drift_detected"] != (item["psi"] >= threshold) and "правило psi >= порог",
            bool(fact.drift_detected) != item["drift_detected"] and "решение о дрейфе",
        ]
        problems = [problem for problem in problems if problem]
        if problems:
            raise MonitoringResultError(f"Столбец {column}: не соответствует настройкам {problems}")

    features = {column: columns[column] for column in config.MODEL_FEATURES}
    drifted = [column for column in config.MODEL_FEATURES if features[column]["drift_detected"]]
    number = len(config.MODEL_FEATURES)
    metric, status = counts[0]
    share = len(drifted) / number
    detected = status == DRIFT_STATUS
    if (metric["value"]["count"] != len(drifted)
            or not math.isclose(metric["value"]["share"], share, rel_tol=1e-12)
            or detected != (share >= config.DATASET_DRIFT_SHARE)):
        raise MonitoringResultError(
            f"DriftedColumnsCount {metric['value']} и статус {status} не согласованы "
            f"с {len(drifted)} признаками с дрейфом из {number}"
        )
    target = columns[config.TARGET_COLUMN]
    return {
        "features": features,
        "drifted_features": drifted,
        "dataset_drift": {
            "number_of_features": number,
            "drifted_features_count": len(drifted),
            "drifted_features_share": share,
            "drift_share_threshold": config.DATASET_DRIFT_SHARE,
            "detected": detected,
        },
        "target_drift": {
            "column": config.TARGET_COLUMN,
            "column_type": target["column_type"],
            "method": target["method"],
            "stattest": target["stattest"],
            "psi": target["psi"],
            "threshold": target["threshold"],
            "detected": target["drift_detected"],
        },
    }


def compare(reference, current):
    """Сравнивает выборку с Reference; возвращает (снимок Evidently, результаты)."""
    snapshot = build_report().run(reference_data=_dataset(reference, "Reference"),
                                  current_data=_dataset(current, "Сравниваемая выборка"))
    return snapshot, {"reference_rows": int(len(reference)), "current_rows": int(len(current)),
                      **extract_results(snapshot)}


# --- Входные артефакты ----------------------------------------------------------------------


def _read_report(path, hint):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден {path}. Сначала выполните {hint}")
    try:
        return read_json(path, strict=True)
    except ValueError as error:
        raise MonitoringInputError(f"{path} не читается как JSON: {error}") from error


def _check_file(entry, source):
    """Файл из отчёта существует и совпадает по SHA-256 с записанным значением."""
    path = _resolve(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Файл {entry['path']} из {source} не найден")
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        raise MonitoringInputError(
            f"{entry['path']}: SHA-256 {actual} не совпадает с {entry['sha256']} из {source}; "
            "файл изменён после формирования сценариев"
        )
    return path


def _scenario_plans(scenarios, degradation):
    items, main = scenarios["scenarios"], degradation["main_s3"]
    plans = []
    for name in MAIN_SCENARIOS:
        item = items[name]
        plan = {
            "id": name, "kind": "scenario", "scenario": name,
            "type": item["type"], "description": item["description"],
            "parameters": item["parameters"], "changed_features": list(item["changed_features"]),
            "file": item["file"], "rows": item["class_balance"]["rows"],
            "model_quality": {"f1": item["metrics"]["f1"],
                              "source": f"{SCENARIOS_REPORT}: scenarios.{name}.metrics.f1"},
            "html_report": HTML_FILE_NAMES[name],
        }
        if name == "S3":
            plan["experiment"] = {key: main[key] for key in
                                  ("variant", "columns", "corruption_rate", "same_data_as_level")}
            plan["model_quality"]["f1_drop"] = main["f1_drop"]
        plans.append(plan)
    return plans


def _level_plans(degradation):
    expected = list(config.CORRUPTION_LEVELS.items())
    plans = []
    for variant in degradation["variants"]:
        name, columns = variant["variant"], list(variant["columns"])
        if config.CORRUPTION_VARIANTS.get(name) != columns:
            raise MonitoringInputError(f"Вариант S3 {name!r} с признаками {columns} не предусмотрен")
        levels = [(level["level"], level["requested_rate"]) for level in variant["levels"]]
        if levels != expected:
            raise MonitoringInputError(
                f"Вариант S3 {name}: уровни {levels} не совпадают с предусмотренными {expected}"
            )
        for level in variant["levels"]:
            # Контракт generate_drift: файл уровня называется s3_{variant}_{level}.csv,
            # иначе PSI одного уровня был бы сопоставлен с F1 другого.
            expected_name = _level_file_name(name, level["level"])
            if Path(level["file"]["path"]).name != expected_name:
                raise MonitoringInputError(
                    f"{DEGRADATION_REPORT}: файл {level['file']['path']} не соответствует "
                    f"уровню {level['level']} варианта {name}; ожидается {expected_name}"
                )
            plans.append({
                "id": f"S3_{name}_{level['level']}", "kind": "s3_level", "scenario": "S3",
                "changed_features": columns,
                "experiment": {
                    "variant": name, "level": level["level"], "columns": columns,
                    **{key: level[key] for key in (
                        "requested_rate", "random_state", "replacement_value", "selected_rows",
                        "selected_share", "rows_actually_changed",
                        "rows_actually_changed_share", "cells_actually_changed_share")},
                },
                "file": level["file"], "rows": level["rows"],
                "model_quality": {
                    "f1": level["f1"], "f1_drop": level["f1_drop"],
                    "source": (f"{DEGRADATION_REPORT}: variants[{name}]."
                               f"levels[{level['level']}].f1"),
                },
                "html_report": None,
            })
    return plans


def _check_consistency(scenarios, degradation, model_metadata, model_files, reference):
    """Сценарии и F1 получены из Current этой модели, этой моделью и согласованы между отчётами."""
    current_sha = model_metadata["split"]["files"]["current"]["sha256"]
    if scenarios["source"]["sha256"] != current_sha:
        raise MonitoringInputError(
            f"{SCENARIOS_REPORT}: сценарии сформированы не из Current, подготовленной "
            "вместе с моделью (SHA-256 источника не совпадает с метаданными модели)"
        )
    if scenarios["source"] != degradation["source"]:
        raise MonitoringInputError(
            f"{SCENARIOS_REPORT} и {DEGRADATION_REPORT} описывают разные источники Current")
    model = degradation["model"]
    for key, path in model_files.items():
        if model[f"{key}_sha256"] != sha256_file(path):
            raise MonitoringInputError(
                f"{DEGRADATION_REPORT}: F1 рассчитаны не текущей моделью — SHA-256 {path.name} "
                "не совпадает; повторите python -m src.generate_drift"
            )
    before = scenarios["source_artifacts"]["sha256_before"]
    if before.get(_rel(reference["path"]), reference["sha256"]) != reference["sha256"]:
        raise MonitoringInputError(
            f"{SCENARIOS_REPORT}: при формировании сценариев использовалась другая Reference")
    items, main = scenarios["scenarios"], degradation["main_s3"]
    variants = {variant["variant"]: variant for variant in degradation["variants"]}
    main_levels = {level["level"]: level for level in variants[main["variant"]]["levels"]}
    same_level = main_levels.get(main["same_data_as_level"])
    consistent = (
        items["S0"]["file"] == degradation["baseline"]["file"]
        and items["S0"]["metrics"]["f1"] == degradation["baseline"]["f1"]
        and items["S3"]["file"] == main["file"]
        and items["S3"]["metrics"]["f1"] == main["f1"]
        and items["S3"]["variant"] == main["variant"]
        and (same_level is None or (same_level["file"]["sha256"] == main["file"]["sha256"]
                                    and same_level["f1"] == main["f1"]))
    )
    if not consistent:
        raise MonitoringInputError(f"{SCENARIOS_REPORT} и {DEGRADATION_REPORT} не согласованы")


def collect_inputs(processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
                   drift_reports_dir=config.DRIFT_REPORTS_DIR):
    """Reference, план сравнений и защищаемые файлы; все проверки выполняются до расчёта."""
    processed_dir, models_dir = Path(processed_dir), Path(models_dir)
    drift_reports_dir = Path(drift_reports_dir)
    model_files = {"model": models_dir / config.MODEL_FILE_NAME,
                   "metadata": models_dir / config.METADATA_FILE_NAME}
    if not model_files["model"].is_file():
        raise FileNotFoundError(
            f"Не найдена модель {model_files['model']}. Сначала выполните python -m src.train")
    model_metadata = _read_report(model_files["metadata"], "python -m src.train")
    scenarios_path = drift_reports_dir / SCENARIOS_REPORT
    degradation_path = drift_reports_dir / DEGRADATION_REPORT
    scenarios = _read_report(scenarios_path, "python -m src.generate_drift")
    degradation = _read_report(degradation_path, "python -m src.generate_drift")

    reference_path = processed_dir / "reference.csv"
    reference_frame = load_split(reference_path)
    try:
        expected_reference = model_metadata["split"]["files"]["reference"]["sha256"]
    except (KeyError, TypeError) as error:
        raise MonitoringInputError(
            "В метаданных модели нет split.files.reference.sha256: соответствие Reference "
            "модели подтвердить нельзя"
        ) from error
    reference = {"path": reference_path, "sha256": sha256_file(reference_path)}
    if reference["sha256"] != expected_reference:
        raise MonitoringInputError(
            f"{reference_path}: SHA-256 {reference['sha256']} не совпадает с "
            f"{expected_reference} из метаданных модели; файл не является Reference, "
            "подготовленной вместе с моделью"
        )

    try:
        _check_consistency(scenarios, degradation, model_metadata, model_files, reference)
        plans = _scenario_plans(scenarios, degradation) + _level_plans(degradation)
        sources = {"scenarios": SCENARIOS_REPORT, "degradation": DEGRADATION_REPORT}
        for plan in plans:
            source = sources["degradation" if plan["kind"] == "s3_level" else "scenarios"]
            plan["path"] = _check_file(plan["file"], source)
        threshold = model_metadata["threshold"]["value"]
    except (KeyError, TypeError, IndexError) as error:
        raise MonitoringInputError(
            f"Отчёты сценариев или метаданные модели имеют неверную структуру: нет {error}. "
            "Повторите python -m src.generate_drift"
        ) from error

    guarded = [reference_path, *model_files.values(), scenarios_path, degradation_path,
               *dict.fromkeys(plan["path"] for plan in plans)]
    return {
        "reference": reference_frame,
        "reference_info": {
            "path": _rel(reference_path), "sha256": reference["sha256"],
            "rows": int(len(reference_frame)),
            "expected_sha256_source": f"{config.METADATA_FILE_NAME}: split.files.reference.sha256",
            "matches_model_metadata": True,
        },
        "model": {
            "model_file": _rel(model_files["model"]),
            "model_sha256": sha256_file(model_files["model"]),
            "metadata_file": _rel(model_files["metadata"]),
            "metadata_sha256": sha256_file(model_files["metadata"]),
            "threshold": threshold,
            "matches_degradation_experiment": True,
        },
        "sources": {
            "scenarios_report": {"path": _rel(scenarios_path),
                                 "sha256": sha256_file(scenarios_path)},
            "degradation_report": {"path": _rel(degradation_path),
                                   "sha256": sha256_file(degradation_path)},
        },
        "plans": plans,
        "guarded": guarded,
    }


# --- Комплект результатов -------------------------------------------------------------------


def _output_names():
    return [*HTML_FILE_NAMES.values(), RESULTS_FILE_NAME]


def check_output_paths(output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise DriftOutputError(f"Выходной путь {output_dir} не является каталогом")
    for name in _output_names():
        target = output_dir / name
        if target.is_symlink():
            raise DriftOutputError(
                f"Выходной файл {target} является символьной ссылкой; укажите другой каталог")
        if target.is_dir():
            raise DriftOutputError(f"Выходной путь {target} является каталогом")


def _checksums(paths):
    return {_rel(path): sha256_file(path) for path in paths}


def _record(plan, drift, output_dir):
    record = {key: plan[key] for key in ("id", "kind", "scenario")}
    for key in ("type", "description", "parameters", "experiment"):
        if key in plan:
            record[key] = plan[key]
    features = drift["features"]
    record.update({
        "reference_rows": drift["reference_rows"],
        "current": {"path": plan["file"]["path"], "sha256": plan["file"]["sha256"],
                    "rows": drift["current_rows"]},
        "changed_features": plan["changed_features"],
        "changed_features_psi": {column: features[column]["psi"]
                                 for column in plan["changed_features"] if column in features},
        "features": features,
        "drifted_features": drift["drifted_features"],
        "dataset_drift": drift["dataset_drift"],
        "target_drift": drift["target_drift"],
        "model_quality": plan["model_quality"],
        "html_report": (_rel(Path(output_dir) / plan["html_report"])
                        if plan["html_report"] else None),
    })
    return record


def _s3_levels(comparisons):
    """Сопоставление PSI и F1 уровней S3 по варианту, уровню и файлу данных."""
    rows = []
    for record in comparisons.values():
        if record["kind"] != "s3_level":
            continue
        experiment = record["experiment"]
        rows.append({
            "id": record["id"],
            "variant": experiment["variant"],
            "level": experiment["level"],
            "requested_rate": experiment["requested_rate"],
            "rows_actually_changed_share": experiment["rows_actually_changed_share"],
            "file": record["current"]["path"],
            "sha256": record["current"]["sha256"],
            "changed_features_psi": record["changed_features_psi"],
            "drifted_features": record["drifted_features"],
            "drifted_features_count": record["dataset_drift"]["drifted_features_count"],
            "dataset_drift": record["dataset_drift"]["detected"],
            "target_psi": record["target_drift"]["psi"],
            "f1": record["model_quality"]["f1"],
            "f1_drop": record["model_quality"]["f1_drop"],
        })
    return rows


def _verify_staged(staging, result):
    names = {path.name for path in staging.iterdir()}
    if names != set(_output_names()):
        raise DriftOutputError(f"Неполный комплект отчётов: {sorted(names ^ set(_output_names()))}")
    if read_json(staging / RESULTS_FILE_NAME, strict=True) != to_jsonable(result):
        raise DriftOutputError(f"{RESULTS_FILE_NAME} не совпадает с результатами запуска")
    for name in HTML_FILE_NAMES.values():
        if (staging / name).stat().st_size == 0:
            raise DriftOutputError(f"HTML-отчёт {name} пуст")
    expected = {f"S3_{variant}_{level}" for variant in result["s3_variants"]
                for level in config.CORRUPTION_LEVELS}
    present = {row["id"] for row in result["s3_levels"]}
    if set(result["comparisons"]) != {*MAIN_SCENARIOS, *expected} or present != expected:
        raise DriftOutputError("Результаты содержат не все сценарии и уровни S3")


def run(processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
        drift_reports_dir=config.DRIFT_REPORTS_DIR, output_dir=config.EVIDENTLY_REPORTS_DIR):
    inputs = collect_inputs(processed_dir, models_dir, drift_reports_dir)
    output_dir = Path(output_dir)
    check_output_paths(output_dir)
    reference = inputs["reference"]
    reference_snapshot = reference.copy(deep=True)
    checksums_before = _checksums(inputs["guarded"])

    output_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=output_dir))
    try:
        comparisons = {}
        for plan in inputs["plans"]:
            current = load_split(plan["path"])
            if len(current) != plan["rows"]:
                raise MonitoringInputError(
                    f"{plan['file']['path']}: {len(current)} строк, в отчёте {plan['rows']}")
            snapshot, drift = compare(reference, current)
            if plan["html_report"]:
                snapshot.save_html(str(staging / plan["html_report"]))
            comparisons[plan["id"]] = _record(plan, drift, output_dir)

        checksums_after = _checksums(inputs["guarded"])
        if checksums_after != checksums_before or not reference.equals(reference_snapshot):
            raise MonitoringInputError("Входные артефакты изменились во время мониторинга")
        result = {
            "schema_version": SCHEMA_VERSION,
            "evidently_version": version("evidently"),
            "environment": {**environment_versions(), "evidently": version("evidently")},
            "settings": monitoring_settings(),
            "reference": inputs["reference_info"],
            "model": inputs["model"],
            "sources": inputs["sources"],
            "scenarios": list(MAIN_SCENARIOS),
            "s3_variants": list(dict.fromkeys(
                record["experiment"]["variant"] for record in comparisons.values()
                if record["kind"] == "s3_level")),
            "html_reports": {name: comparisons[name]["html_report"] for name in MAIN_SCENARIOS},
            "comparisons": comparisons,
            "s3_levels": _s3_levels(comparisons),
            "input_artifacts": {"sha256_before": checksums_before,
                                "sha256_after": checksums_after, "unchanged": True},
        }
        write_json(staging / RESULTS_FILE_NAME, result)
        _verify_staged(staging, result)
        # HTML переносятся первыми, JSON с результатами — последним.
        pairs = [(staging / name, output_dir / name) for name in _output_names()]
        replace_output_set(pairs, [])
    except OSError as error:
        raise DriftOutputError(
            f"Не удалось сформировать отчёты мониторинга: {error}. "
            "Ранее сохранённые отчёты не изменены"
        ) from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result


def _print_summary(result):
    print(f"Evidently {result['evidently_version']}, метод {result['settings']['method']}, "
          f"порог признака {result['settings']['feature_threshold']}, доля признаков "
          f"{result['settings']['dataset_drift_share']}, порог target "
          f"{result['settings']['target_threshold']}")
    print("Сравнение | PSI AGE | PSI PAY_0 | PSI target | Признаков с дрейфом | "
          "Dataset Drift | Target Drift | F1")
    for record in result["comparisons"].values():
        features, dataset = record["features"], record["dataset_drift"]
        print(f"{record['id']} | {features['AGE']['psi']:.4f} | {features['PAY_0']['psi']:.4f} | "
              f"{record['target_drift']['psi']:.4f} | {dataset['drifted_features_count']}/"
              f"{dataset['number_of_features']} | {'да' if dataset['detected'] else 'нет'} | "
              f"{'да' if record['target_drift']['detected'] else 'нет'} | "
              f"{record['model_quality']['f1']:.4f}")
    print("HTML: " + ", ".join(result["html_reports"].values()))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Мониторинг Data Drift и Target Drift сценариев S0–S3 с помощью Evidently")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path,
                        help="каталог с reference.csv (по умолчанию data/processed)")
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--drift-reports-dir", default=config.DRIFT_REPORTS_DIR, type=Path,
                        help="каталог отчётов src.generate_drift (по умолчанию reports/drift)")
    parser.add_argument("--output-dir", default=config.EVIDENTLY_REPORTS_DIR, type=Path,
                        help="каталог отчётов мониторинга (по умолчанию reports/evidently)")
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.drift_reports_dir, args.output_dir)
    except (FileNotFoundError, DataValidationError, MonitoringInputError,
            MonitoringResultError, DriftOutputError) as error:
        print(f"Ошибка мониторинга дрейфа: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
