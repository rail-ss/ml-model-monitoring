"""Мониторинг дрейфа Evidently: отчёты, настройки PSI, сопоставление с F1 и обнаружение дрейфа."""

import json
import math
import shutil

import pytest

import src.generate_drift as generate_drift
import src.monitor_drift as monitor_drift
from src import config
from src.artifacts import read_json, sha256_file, write_json
from src.data import load_split, save_splits, split_dataset
from src.drift import shift_age
from src.modeling import fit_model, save_model
from src.train import build_metadata
from tests.synthetic import DRIFT_THRESHOLD, FAST_PARAMS, make_processed

MAIN = ["S0", "S1", "S2", "S3"]
PROJECT_DRIFT = config.DRIFT_DATA_DIR
HAS_PROJECT_SCENARIOS = all(
    path.is_file() for path in (config.PROCESSED_DIR / "reference.csv",
                                  PROJECT_DRIFT / "s0.csv", PROJECT_DRIFT / "s1.csv",
                                  PROJECT_DRIFT / "s2.csv"))


def _args(root, out=None, processed=None, reports=None):
    return ["--processed-dir", str(processed or root / "processed"),
            "--models-dir", str(root / "models"),
            "--drift-reports-dir", str(reports or root / "drift_reports"),
            "--output-dir", str(out or root / "evidently")]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Синтетический проект: Reference, Current, модель, сценарии generate_drift и мониторинг.

    Как и src.train, метаданные модели содержат SHA-256 Reference и Current.
    """
    root = tmp_path_factory.mktemp("monitoring")
    splits = split_dataset(make_processed(n=1500, seed=21, repeated=10))
    model = fit_model(splits["train"], FAST_PARAMS)
    paths = save_splits({name: splits[name] for name in ("reference", "current")},
                        root / "processed")
    preparation = {
        "dataset": {"sha256": "synthetic"},
        "split": {"method": "test", "files": {
            name: {"path": f"processed/{name}.csv", "sha256": sha256_file(path)}
            for name, path in paths.items()}},
    }
    metadata = build_metadata(model, preparation, {"selected_threshold": DRIFT_THRESHOLD},
                              FAST_PARAMS, len(splits["train"]), 0.0)
    save_model(model, metadata, root / "models")
    generate_drift.run(root / "processed", root / "models", root / "drift",
                       root / "drift_reports", raw_path=root / "missing.xls")
    sources = {path: sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}
    assert monitor_drift.main(_args(root)) == 0
    result = read_json(root / "evidently" / monitor_drift.RESULTS_FILE_NAME, strict=True)
    return {"root": root, "result": result, "sources": sources}


def _report(root, name):
    return read_json(root / "drift_reports" / name)


# --- Группа 1. Формирование отчётов -------------------------------------------------------


def test_creates_html_and_json_for_all_scenarios_and_s3_levels(project):
    root, result = project["root"], project["result"]
    out = root / "evidently"
    expected = {*monitor_drift.HTML_FILE_NAMES.values(), monitor_drift.RESULTS_FILE_NAME}
    assert {path.name for path in out.iterdir()} == expected  # без временных каталогов
    for name in MAIN:
        html = (out / monitor_drift.HTML_FILE_NAMES[name]).read_text(encoding="utf-8")
        assert "<html" in html[:1000].lower()
        assert "PSI" in html and "AGE" in html and "PAY_0" in html
        assert result["html_reports"][name].endswith(monitor_drift.HTML_FILE_NAMES[name])

    text = (out / monitor_drift.RESULTS_FILE_NAME).read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda c: pytest.fail(f"константа {c} в JSON"))
    assert result["evidently_version"] == "0.7.23"
    assert result["schema_version"] == monitor_drift.SCHEMA_VERSION
    degradation = _report(root, "degradation_experiment.json")
    levels = [f"S3_{v['variant']}_{lvl['level']}" for v in degradation["variants"]
              for lvl in v["levels"]]
    assert list(result["comparisons"]) == MAIN + levels
    assert result["reference"]["sha256"] == sha256_file(root / "processed" / "reference.csv")
    assert result["input_artifacts"]["unchanged"]
    for record in result["comparisons"].values():
        assert record["reference_rows"] == result["reference"]["rows"]
        assert record["current"]["rows"] == len(load_split(root / "drift" / record["current"]
                                                           ["path"].rsplit("/", 1)[-1]))
        for key in ("features", "drifted_features", "dataset_drift", "target_drift",
                    "model_quality", "changed_features_psi"):
            assert key in record
    # Исходные выборки, модель, сценарии и их отчёты не изменились.
    assert {path: sha256_file(path) for path in project["sources"]} == project["sources"]


def test_analyzes_exactly_22_features_and_target_separately(project):
    result = project["result"]
    settings = result["settings"]
    assert settings["features"] == config.MODEL_FEATURES and len(config.MODEL_FEATURES) == 22
    assert settings["excluded_columns"] == ["ID", "SEX"]
    types = {**{c: "numerical" for c in config.NUMERIC_FEATURES},
             **{c: "categorical" for c in config.CATEGORICAL_FEATURES}}
    assert types["EDUCATION"] == types["MARRIAGE"] == "categorical"
    for record in result["comparisons"].values():
        features = record["features"]
        assert list(features) == config.MODEL_FEATURES
        assert not {"ID", "SEX", "target"} & set(features)
        assert {c: item["column_type"] for c, item in features.items()} == types
        dataset = record["dataset_drift"]
        drifted = [c for c, item in features.items() if item["drift_detected"]]
        assert record["drifted_features"] == drifted
        assert dataset["number_of_features"] == 22
        assert dataset["drifted_features_count"] == len(drifted)
        assert dataset["drifted_features_share"] == len(drifted) / 22
        assert dataset["detected"] == (len(drifted) / 22 >= 0.5)
        target = record["target_drift"]
        assert (target["column"], target["column_type"]) == ("target", "categorical")
        assert "target" not in record["drifted_features"]


def test_same_psi_settings_for_all_comparisons(project):
    result = project["result"]
    settings = result["settings"]
    assert (settings["method"], settings["feature_threshold"], settings["dataset_drift_share"],
            settings["target_threshold"]) == ("psi", 0.1, 0.5, 0.1)
    for record in result["comparisons"].values():
        assert record["dataset_drift"]["drift_share_threshold"] == 0.5
        items = [*record["features"].values(), record["target_drift"]]
        for item in items:
            assert (item["method"], item["stattest"], item["threshold"]) == ("psi", "PSI", 0.1)
            assert math.isfinite(item["psi"]) and item["psi"] >= 0
        for item in record["features"].values():
            assert item["drift_detected"] == (item["psi"] >= 0.1)
        target = record["target_drift"]
        assert target["detected"] == (target["psi"] >= 0.1)


def test_psi_matches_f1_by_variant_level_and_file(project):
    root, result = project["root"], project["result"]
    scenarios = _report(root, "scenarios.json")["scenarios"]
    degradation = _report(root, "degradation_experiment.json")
    comparisons = result["comparisons"]
    for name in MAIN:
        assert comparisons[name]["current"]["sha256"] == scenarios[name]["file"]["sha256"]
        assert comparisons[name]["model_quality"]["f1"] == scenarios[name]["metrics"]["f1"]
    table = {row["id"]: row for row in result["s3_levels"]}
    for variant in degradation["variants"]:
        for level in variant["levels"]:
            key = f"S3_{variant['variant']}_{level['level']}"
            record, row = comparisons[key], table[key]
            assert record["current"]["path"] == level["file"]["path"] == row["file"]
            assert record["current"]["sha256"] == level["file"]["sha256"] == row["sha256"]
            assert record["experiment"]["requested_rate"] == level["requested_rate"]
            assert row["f1"] == record["model_quality"]["f1"] == level["f1"]
            assert row["f1_drop"] == level["f1_drop"]
            assert set(row["changed_features_psi"]) == set(variant["columns"])
            for column, value in row["changed_features_psi"].items():
                assert value == record["features"][column]["psi"]
    assert len(table) == len(config.CORRUPTION_LEVELS) * len(degradation["variants"])
    # Основной S3 — те же данные, что и уровень same_data_as_level: PSI и F1 совпадают.
    main = degradation["main_s3"]
    same = comparisons[f"S3_{main['variant']}_{main['same_data_as_level']}"]
    assert comparisons["S3"]["features"] == same["features"]
    assert comparisons["S3"]["model_quality"]["f1"] == same["model_quality"]["f1"] == main["f1"]
    assert comparisons["S3"]["model_quality"]["f1_drop"] == main["f1_drop"]


def test_psi_of_corrupted_features_for_all_s3_levels(project):
    result = project["result"]
    comparisons = result["comparisons"]
    for variant in result["s3_variants"]:
        values = [comparisons[f"S3_{variant}_{level}"]["changed_features_psi"]
                  for level in config.CORRUPTION_LEVELS]
        # E0 совпадает с S0; на E4 изменённые признаки дрейфуют сильнее, чем на E0.
        for column in values[0]:
            assert values[0][column] == comparisons["S0"]["features"][column]["psi"]
            assert all(math.isfinite(value[column]) for value in values)
            assert values[-1][column] >= config.FEATURE_DRIFT_THRESHOLD
            assert values[-1][column] > values[0][column]


def test_target_drift_detected_in_s2_and_not_counted_as_feature(project):
    comparisons = project["result"]["comparisons"]
    s2 = comparisons["S2"]
    assert s2["target_drift"]["detected"] and s2["target_drift"]["psi"] >= 0.1
    assert not comparisons["S0"]["target_drift"]["detected"]
    assert s2["dataset_drift"]["drifted_features_count"] == len(s2["drifted_features"])
    assert "target" not in s2["features"]


# --- Группа 2. Обнаружение Data Drift --------------------------------------------------------


def test_age_drift_detected_when_simulating_s1():
    # Сравнение выборки с собой исключает выборочный шум: дрейф вызывает только сдвиг AGE.
    sample = make_processed(n=600, seed=5)
    _, control = monitor_drift.compare(sample, sample)
    _, shifted = monitor_drift.compare(sample, shift_age(sample, 5))
    assert control["features"]["AGE"]["psi"] == 0 and not control["drifted_features"]
    assert shifted["features"]["AGE"]["drift_detected"]
    assert shifted["features"]["AGE"]["psi"] >= config.FEATURE_DRIFT_THRESHOLD
    assert "AGE" in shifted["drifted_features"]
    # Остальные признаки и target не изменялись: их PSI совпадает с контрольным сравнением.
    for column in config.MODEL_FEATURES:
        if column != "AGE":
            assert shifted["features"][column] == control["features"][column]
    assert shifted["target_drift"] == control["target_drift"]


def test_age_drift_detected_in_s1_report(project):
    comparisons = project["result"]["comparisons"]
    assert comparisons["S1"]["features"]["AGE"]["drift_detected"]
    assert "AGE" in comparisons["S1"]["drifted_features"]
    # В малой синтетической выборке естественный PSI S0 может превышать порог;
    # сдвиг возраста увеличивает его.
    assert comparisons["S1"]["features"]["AGE"]["psi"] > comparisons["S0"]["features"]["AGE"]["psi"]


@pytest.mark.skipif(not HAS_PROJECT_SCENARIOS, reason="сценарии дрейфа проекта не сформированы")
def test_drift_detection_on_project_scenarios():
    reference = load_split(config.PROCESSED_DIR / "reference.csv")
    results = {name: monitor_drift.compare(reference, load_split(PROJECT_DRIFT / f"{name}.csv"))[1]
               for name in ("s0", "s1", "s2")}
    assert results["s1"]["features"]["AGE"]["drift_detected"]
    assert results["s2"]["target_drift"]["detected"]
    assert not results["s0"]["target_drift"]["detected"]
    assert not results["s0"]["features"]["AGE"]["drift_detected"]


# --- Ошибки входных данных и согласованность комплекта -----------------------------------------


def _copy(project, tmp_path, name):
    target = tmp_path / name
    shutil.copytree(project["root"] / name, target)
    return target


def _missing_reference(project, tmp_path):
    return {"processed": tmp_path / "empty"}


def _missing_reports(project, tmp_path):
    return {"reports": tmp_path / "empty"}


def _reference_replaced_by_current(project, tmp_path):
    processed = _copy(project, tmp_path, "processed")
    shutil.copy(processed / "current.csv", processed / "reference.csv")
    return {"processed": processed}


def _scenario_file_changed(project, tmp_path):
    reports = _copy(project, tmp_path, "drift_reports")
    changed = tmp_path / "s1.csv"
    frame = load_split(project["root"] / "drift" / "s1.csv")
    frame.loc[0, "AGE"] += 1
    frame.to_csv(changed, index=False)
    scenarios = read_json(reports / "scenarios.json")
    scenarios["scenarios"]["S1"]["file"]["path"] = changed.as_posix()
    write_json(reports / "scenarios.json", scenarios)
    return {"reports": reports}


def _f1_from_other_model(project, tmp_path):
    reports = _copy(project, tmp_path, "drift_reports")
    degradation = read_json(reports / "degradation_experiment.json")
    degradation["model"]["model_sha256"] = "0" * 64
    write_json(reports / "degradation_experiment.json", degradation)
    return {"reports": reports}


def _main_s3_f1_mismatch(project, tmp_path):
    reports = _copy(project, tmp_path, "drift_reports")
    degradation = read_json(reports / "degradation_experiment.json")
    degradation["main_s3"]["f1"] += 0.01
    write_json(reports / "degradation_experiment.json", degradation)
    return {"reports": reports}


def _missing_s3_level(project, tmp_path):
    reports = _copy(project, tmp_path, "drift_reports")
    degradation = read_json(reports / "degradation_experiment.json")
    degradation["variants"][0]["levels"].pop()
    write_json(reports / "degradation_experiment.json", degradation)
    return {"reports": reports}


@pytest.mark.parametrize("damage, message", [
    (_missing_reference, "Подготовленная выборка не найдена"),
    (_missing_reports, "Сначала выполните python -m src.generate_drift"),
    (_reference_replaced_by_current, "не является Reference"),
    (_scenario_file_changed, "файл изменён после формирования сценариев"),
    (_f1_from_other_model, "F1 рассчитаны не текущей моделью"),
    (_main_s3_f1_mismatch, "не согласованы"),
    (_missing_s3_level, "не совпадают с предусмотренными"),
])
def test_cli_rejects_missing_or_inconsistent_inputs(project, tmp_path, capsys, damage, message):
    paths = damage(project, tmp_path)
    out = tmp_path / "out"
    code = monitor_drift.main(_args(project["root"], out=out, processed=paths.get("processed"),
                                    reports=paths.get("reports")))
    assert code == 1
    assert message in capsys.readouterr().err
    assert not out.exists()  # ошибка обнаружена до расчёта и записи отчётов


def test_swapped_level_files_are_rejected_and_previous_reports_kept(project, tmp_path, capsys):
    # Согласованная перестановка path и sha256 уровней E1 и E3 сопоставила бы PSI E3 с F1 E1.
    reports = _copy(project, tmp_path, "drift_reports")
    degradation = read_json(reports / "degradation_experiment.json")
    levels = {level["level"]: level for level in degradation["variants"][0]["levels"]}
    levels["E1"]["file"], levels["E3"]["file"] = levels["E3"]["file"], levels["E1"]["file"]
    write_json(reports / "degradation_experiment.json", degradation)
    out = _copy(project, tmp_path, "evidently")
    previous = {path.name: sha256_file(path) for path in out.iterdir()}

    assert monitor_drift.main(_args(project["root"], out=out, reports=reports)) == 1
    error = capsys.readouterr().err
    assert "не соответствует уровню E1" in error and "s3_pay0_e1.csv" in error
    assert {path.name: sha256_file(path) for path in out.iterdir()} == previous


def test_failure_during_monitoring_keeps_previous_reports(project, tmp_path, monkeypatch, capsys):
    out = _copy(project, tmp_path, "evidently")
    previous = {path.name: sha256_file(path) for path in out.iterdir()}
    original, calls = monitor_drift.compare, []

    def failing(reference, current):
        calls.append(1)
        if len(calls) == 2:  # после записи HTML S0 во временный каталог
            raise monitor_drift.MonitoringResultError("сбой расчёта")
        return original(reference, current)

    monkeypatch.setattr(monitor_drift, "compare", failing)
    assert monitor_drift.main(_args(project["root"], out=out)) == 1
    assert "сбой расчёта" in capsys.readouterr().err
    assert {path.name: sha256_file(path) for path in out.iterdir()} == previous


def test_compare_rejects_frame_without_required_column():
    frame = make_processed(n=100)
    with pytest.raises(monitor_drift.DataValidationError, match="PAY_0"):
        monitor_drift.compare(frame, frame.drop(columns=["PAY_0"]))
