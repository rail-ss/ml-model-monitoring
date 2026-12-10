"""Мониторинг качества: расчёт и экспорт F1, эксперименты F1 от PSI, правила Prometheus."""

import json
import logging
import math
import shutil
import subprocess
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml
from prometheus_client import generate_latest, start_http_server
from prometheus_client.parser import text_string_to_metric_families

import src.generate_drift as generate_drift
import src.metrics_exporter as exporter
import src.quality_experiment as quality
from src import config, monitoring_check
from src.artifacts import read_json, sha256_file, write_json
from src.data import load_split, save_splits, split_dataset
from src.drift import DriftParameterError, corruption_order, rate_percent, selected_count
from src.modeling import fit_model, load_model, save_model
from src.monitor_drift import compare
from src.train import build_metadata
from tests.synthetic import DRIFT_THRESHOLD, FAST_PARAMS, make_processed

MONITORING = config.PROJECT_ROOT / "monitoring"
METRICS = (exporter.SCORE_METRIC, exporter.REFERENCE_METRIC, exporter.THRESHOLD_METRIC)


def _synthetic_project(root, prepare_current=None, **drift_options):
    """Модель и сценарии штатного src.generate_drift на синтетических данных.

    prepare_current(current) возвращает изменённую Current до сохранения выборок.
    """
    splits = split_dataset(make_processed(n=1500, seed=21, repeated=10))
    if prepare_current is not None:
        splits["current"] = prepare_current(splits["current"].copy())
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
                       root / "drift_reports", raw_path=root / "missing.xls", **drift_options)
    return root


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Синтетический проект: модель, сценарии src.generate_drift и эксперимент F1 от PSI."""
    root = _synthetic_project(tmp_path_factory.mktemp("quality"))
    sources = {path: sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}
    result = _run_experiment(root)
    return {"root": root, "result": result, "sources": sources}


def _run_experiment(root):
    return quality.run(root / "processed", root / "models", root / "drift_reports",
                       root / "no_evidently", root / "no_training_reports",
                       root / "quality_data", root / "quality_reports")


def _collector(root, scenario_file=None, **dirs):
    return exporter.ModelQualityCollector(
        scenario_file or root / "active_scenario.json", dirs.get("processed", root / "processed"),
        dirs.get("models", root / "models"), root / "drift_reports", root / "quality_reports")


def _samples(collector):
    text = generate_latest(exporter.build_registry(collector)).decode()
    return [sample for family in text_string_to_metric_families(text)
            for sample in family.samples if sample.name.startswith("ml_model_")]


def _values(collector):
    return {sample.name: (sample.labels, sample.value) for sample in _samples(collector)}


def _hand_f1(y_true, proba, threshold):
    predicted = proba >= threshold
    tp = int((predicted & (y_true == 1)).sum())
    fp = int((predicted & (y_true == 0)).sum())
    fn = int((~predicted & (y_true == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn)


# --- Группа 1. Расчёт F1 и экспорт метрик ---------------------------------------------------


def test_f1_on_known_labels_uses_positive_class_1():
    class Stub:
        def predict(self, frame):
            return np.array([1, 0, 1, 0, 1])

    frame = {config.TARGET_COLUMN: np.array([1, 1, 0, 0, 1])}
    # TP = 2, FP = 1, FN = 1: F1 класса 1 = 4 / 6; для класса 0 было бы 0.5.
    assert exporter.f1_score_for(Stub(), frame) == pytest.approx(2 / 3, abs=1e-15)


@pytest.mark.parametrize("threshold", [None, 0.2, 0.6])
def test_exported_f1_uses_threshold_from_metadata(project, tmp_path, threshold):
    root = project["root"]
    models = root / "models"
    if threshold is not None:
        models = tmp_path / "models"
        shutil.copytree(root / "models", models)
        metadata = read_json(models / config.METADATA_FILE_NAME)
        metadata["threshold"]["value"] = threshold
        write_json(models / config.METADATA_FILE_NAME, metadata)
        # Отчёты сценариев сверяются только по SHA-256 .cbm, он не изменился.
    exporter.write_scenario(tmp_path / "scenario.json", "S0")
    loaded = load_model(models)
    expected_threshold = DRIFT_THRESHOLD if threshold is None else threshold
    assert loaded.threshold == expected_threshold
    values = _values(_collector(root, tmp_path / "scenario.json", models=models))
    for name, path in (("ml_model_f1_score", root / "drift" / "s0.csv"),
                       ("ml_model_f1_reference", root / "processed" / "reference.csv")):
        frame = load_split(path)
        expected = _hand_f1(frame[config.TARGET_COLUMN].to_numpy(),
                            loaded.predict_proba(frame), expected_threshold)
        assert values[name][1] == pytest.approx(expected, abs=1e-12)
    assert values["ml_model_f1_threshold"] == ({}, config.F1_ALERT_THRESHOLD)


def test_metrics_endpoint_serves_three_gauges(project, tmp_path):
    root = project["root"]
    exporter.write_scenario(tmp_path / "scenario.json", "S0")
    registry = exporter.build_registry(_collector(root, tmp_path / "scenario.json"))
    server, thread = start_http_server(0, "127.0.0.1", registry)
    try:
        url = f"http://127.0.0.1:{server.server_port}/metrics"
        with urllib.request.urlopen(url, timeout=10) as response:
            text = response.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
    families = {family.name: family for family in text_string_to_metric_families(text)}
    assert all(families[name].type == "gauge" for name in METRICS)
    score = families[exporter.SCORE_METRIC].samples
    assert len(score) == 1 and score[0].labels == {"scenario": "S0", "intensity": ""}
    scenarios = read_json(root / "drift_reports" / "scenarios.json")
    assert score[0].value == scenarios["scenarios"]["S0"]["metrics"]["f1"]


@pytest.mark.parametrize("scenario, intensity", [
    ("S0", None), ("S1", None), ("S2", None), ("S3", None), ("S3", 0), ("S3", 30), ("S3", 100),
])
def test_switching_scenarios_and_s3_intensity(project, tmp_path, scenario, intensity):
    root = project["root"]
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S0")
    collector = _collector(root, scenario_file)
    _samples(collector)
    assert exporter.main(["switch", scenario, "--scenario-file", str(scenario_file)]
                         + ([] if intensity is None else ["--intensity", str(intensity)])) == 0
    scores = [s for s in _samples(collector) if s.name == exporter.SCORE_METRIC]
    if intensity is None:
        expected = read_json(root / "drift_reports" / "scenarios.json")["scenarios"][scenario]
        expected_f1 = expected["metrics"]["f1"]
        main_rate = read_json(root / "drift_reports" / "degradation_experiment.json")[
            "main_s3"]["corruption_rate"]
        label = str(round(main_rate * 100)) if scenario == "S3" else ""
    else:
        levels = project["result"]["experiments"]["S3"]["levels"]
        expected_f1 = next(r["f1"] for r in levels if r["intensity_percent"] == intensity)
        label = str(intensity)
    # Публикуется ровно одно значение — активного сценария, без прежних рядов.
    assert [(s.labels, s.value) for s in scores] == [
        ({"scenario": scenario, "intensity": label}, expected_f1)]


def _damage_scenario(root, scenario_file, tmp_path, kind):
    """Создаёт ошибку и возвращает функцию, которая её устраняет."""
    if kind == "missing_file":
        scenario_file.unlink()
        return lambda: exporter.write_scenario(scenario_file, "S3", 50)
    if kind in ("broken_json", "unknown_scenario", "unsupported_intensity",
                "intensity_without_s3", "extra_key"):
        text = {"broken_json": "{scenario: S3",
                "unknown_scenario": '{"scenario": "S9"}',
                "unsupported_intensity": '{"scenario": "S3", "intensity_percent": 55}',
                "intensity_without_s3": '{"scenario": "S1", "intensity_percent": 50}',
                "extra_key": '{"scenario": "S3", "intensity_percent": 50, "f1": 0.9}'}[kind]
        scenario_file.write_text(text, encoding="utf-8")
        return lambda: exporter.write_scenario(scenario_file, "S3", 50)
    path = root / "quality_data" / "s3_pay0_i050.csv"
    backup = tmp_path / "backup.csv"
    shutil.copy2(path, backup)
    if kind == "modified_data":
        frame = load_split(path)
        frame.loc[0, config.TARGET_COLUMN] = 1 - frame.loc[0, config.TARGET_COLUMN]
        frame.to_csv(path, index=False)
    else:  # missing_data
        path.unlink()
    return lambda: shutil.copy2(backup, path)


@pytest.mark.parametrize("kind", ["missing_file", "broken_json", "unknown_scenario",
                                  "unsupported_intensity", "intensity_without_s3", "extra_key",
                                  "modified_data", "missing_data"])
def test_error_removes_f1_and_publication_recovers(project, tmp_path, kind):
    root = project["root"]
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S3", 50)
    collector = _collector(root, scenario_file)
    before = _values(collector)
    assert before[exporter.SCORE_METRIC][0] == {"scenario": "S3", "intensity": "50"}
    repair = _damage_scenario(root, scenario_file, tmp_path, kind)
    try:
        damaged = _values(collector)
        # Прежний F1 не публикуется и не заменяется нулём; порог и Reference остаются.
        assert exporter.SCORE_METRIC not in damaged
        assert damaged[exporter.REFERENCE_METRIC] == before[exporter.REFERENCE_METRIC]
        assert damaged[exporter.THRESHOLD_METRIC] == before[exporter.THRESHOLD_METRIC]
    finally:
        repair()
    assert _values(collector)[exporter.SCORE_METRIC] == before[exporter.SCORE_METRIC]
    assert sha256_file(root / "quality_data" / "s3_pay0_i050.csv") == \
        project["result"]["experiments"]["S3"]["levels"][5]["file"]["sha256"]


def test_inference_repeated_only_after_change(project, tmp_path):
    root = project["root"]
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S0")
    collector = _collector(root, scenario_file)
    first = _values(collector)
    calculations = collector.calculations
    assert calculations == 2  # Reference и S0
    for _ in range(3):
        assert _values(collector) == first
    assert collector.calculations == calculations
    exporter.write_scenario(scenario_file, "S2")
    assert _values(collector)[exporter.SCORE_METRIC][0]["scenario"] == "S2"
    assert collector.calculations == calculations + 1


def test_switch_rejects_invalid_scenario_without_changing_file(project, tmp_path, capsys):
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S0")
    before = scenario_file.read_bytes()
    for argv in (["S3", "--intensity", "55"], ["S2", "--intensity", "50"]):
        assert exporter.main(["switch", *argv, "--scenario-file", str(scenario_file)]) == 1
    assert "Ошибка переключения сценария" in capsys.readouterr().err
    assert scenario_file.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["scenario.json"]  # без временных файлов


def test_rate_percent_is_exact_for_all_s3_levels():
    # Fraction(0.3) * 100 < 30: прежнее усечение давало 29, 59 и 69 для 0.3, 0.6 и 0.7.
    assert [rate_percent(p / 100, "rate") for p in config.QUALITY_S3_INTENSITIES] == \
        list(config.QUALITY_S3_INTENSITIES)
    for value in (0.305, 0.001, 1.5, "0.3", True):
        with pytest.raises(DriftParameterError):
            rate_percent(value, "rate")


def _main_s3_reports(project, tmp_path, change=None):
    """Копия отчётов src.generate_drift с изменением, которое вносит change(scenarios, degr)."""
    reports = tmp_path / "drift_reports"
    shutil.copytree(project["root"] / "drift_reports", reports)
    scenarios = read_json(reports / "scenarios.json")
    degradation = read_json(reports / "degradation_experiment.json")
    if change is not None:
        change(scenarios["scenarios"]["S3"], degradation)
    write_json(reports / "scenarios.json", scenarios)
    write_json(reports / "degradation_experiment.json", degradation)
    return reports, degradation["model"]["model_sha256"]


def _set_main_rate(rate):
    """Согласованная доля основного S3 во всех местах отчётов.

    Файл S3 не меняется и по-прежнему совпадает по данным с тем же уровнем E0–E4,
    поэтому same_data_as_level сохраняется: совпадение данных не требует равных долей.
    """
    def change(s3, degradation):
        s3["parameters"]["corruption_rate"] = rate
        degradation["parameters"]["corruption_rate"] = rate
        degradation["main_s3"]["corruption_rate"] = rate
    return change


@pytest.mark.parametrize("rate, label", [(0.3, "30"), (0.6, "60"), (0.7, "70"), (0.305, None)])
def test_exporter_main_s3_intensity_label_is_exact(project, tmp_path, rate, label):
    reports, model_sha256 = _main_s3_reports(project, tmp_path, _set_main_rate(rate))
    args = ({"scenario": "S3", "intensity_percent": None}, reports,
            project["root"] / "quality_reports", model_sha256)
    if label is None:  # дробный процент — ошибка, а не молчаливое усечение
        with pytest.raises(exporter.ScenarioError, match="целое число процентов"):
            exporter.resolve_sample(*args)
    else:
        assert exporter.resolve_sample(*args)["labels"] == {"scenario": "S3", "intensity": label}


def _level_of(degradation, name):
    return next(level for variant in degradation["variants"] for level in variant["levels"]
                if level["level"] == name)


INCONSISTENT_MAIN_S3 = {
    # Доля изменена только в degradation_experiment.json: файл 50% получил бы метку 30%.
    "rate_only_in_degradation":
        lambda s3, d: d["main_s3"].update(corruption_rate=0.3),
    "file_sha256": lambda s3, d: s3["file"].update(sha256="0" * 64),
    "file_path": lambda s3, d: s3["file"].update(path="data/processed/drift/s3_pay0_e1.csv"),
    "variant": lambda s3, d: s3.update(variant="pay_all"),
    "level_rate": lambda s3, d: _level_of(d, d["main_s3"]["same_data_as_level"]).update(
        requested_rate=0.3),
    "level_sha256": lambda s3, d: _level_of(d, d["main_s3"]["same_data_as_level"])[
        "file"].update(sha256="0" * 64),
    # Ссылка на уровень с другими данными и отсутствие ссылки при совпадающих данных.
    "level_reference_other": lambda s3, d: (s3.update(same_data_as_level="E3"),
                                            d["main_s3"].update(same_data_as_level="E3")),
    "level_reference_missing": lambda s3, d: (s3.update(same_data_as_level=None),
                                              d["main_s3"].update(same_data_as_level=None)),
    "level_definition": lambda s3, d: d["parameters"]["levels"].update(
        {d["main_s3"]["same_data_as_level"]: 0.3}),
    "f1": lambda s3, d: d["main_s3"].update(f1=0.99),
}


@pytest.mark.parametrize("kind", sorted(INCONSISTENT_MAIN_S3))
def test_inconsistent_main_s3_reports_hide_f1_until_fixed(project, tmp_path, kind):
    root = project["root"]
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S3")
    reports, model_sha256 = _main_s3_reports(project, tmp_path, INCONSISTENT_MAIN_S3[kind])
    collector = exporter.ModelQualityCollector(
        scenario_file, root / "processed", root / "models", reports, root / "quality_reports")
    with pytest.raises(exporter.ScenarioError, match="не согласован"):
        exporter.resolve_sample({"scenario": "S3", "intensity_percent": None}, reports,
                                root / "quality_reports", model_sha256)
    values = _values(collector)
    assert exporter.SCORE_METRIC not in values  # недостоверная метка не публикуется
    assert exporter.REFERENCE_METRIC in values and exporter.THRESHOLD_METRIC in values
    # Согласованные отчёты возвращают публикацию без перезапуска экспортёра.
    for name in ("scenarios.json", "degradation_experiment.json"):
        shutil.copy2(root / "drift_reports" / name, reports / name)
    expected = read_json(root / "drift_reports" / "scenarios.json")["scenarios"]["S3"]
    assert _values(collector)[exporter.SCORE_METRIC] == (
        {"scenario": "S3", "intensity": "50"}, expected["metrics"]["f1"])


def _http_scores(root, scenario="S3"):
    """Ряды ml_model_f1_score, полученные по HTTP /metrics экспортёра для проекта root."""
    scenario_file = root / "scenario.json"
    exporter.write_scenario(scenario_file, scenario)
    collector = exporter.ModelQualityCollector(scenario_file, root / "processed", root / "models",
                                               root / "drift_reports", root / "quality_reports")
    server, thread = start_http_server(0, "127.0.0.1", exporter.build_registry(collector))
    try:
        url = f"http://127.0.0.1:{server.server_port}/metrics"
        with urllib.request.urlopen(url, timeout=10) as response:
            text = response.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
    return [(sample.labels, sample.value) for family in text_string_to_metric_families(text)
            for sample in family.samples if sample.name == exporter.SCORE_METRIC]


def _pay0_only_in_first_quarter(current):
    """Ненулевой PAY_0 только у строк первых 25% перестановки отбора, у остальных — 0.

    Уровни E1–E4 тогда искажают одни и те же ненулевые строки и дают одинаковый CSV.
    """
    order = corruption_order(current, config.RANDOM_STATE)
    first = order[:selected_count(len(current), config.CORRUPTION_LEVELS["E1"])]
    column = current.columns.get_loc("PAY_0")
    current.iloc[:, column] = 0
    current.iloc[first, column] = 2
    return current


@pytest.fixture(scope="module")
def same_data_project(tmp_path_factory):
    return _synthetic_project(tmp_path_factory.mktemp("same_data"),
                              _pay0_only_in_first_quarter, min_f1_drop=0.0)


def test_main_s3_with_same_data_as_lower_level_is_published(same_data_project, tmp_path):
    root = same_data_project
    degradation = read_json(root / "drift_reports" / "degradation_experiment.json")
    main, levels = degradation["main_s3"], degradation["variants"][-1]["levels"]
    s3 = read_json(root / "drift_reports" / "scenarios.json")["scenarios"]["S3"]
    # Штатный генератор: основной S3 50% совпал по данным с E1 25%, а не с E2.
    assert main["corruption_rate"] == 0.5 and main["same_data_as_level"] == "E1"
    assert {level["level"]: level["requested_rate"] for level in levels}["E1"] == 0.25
    assert len({level["file"]["sha256"] for level in levels if level["level"] != "E0"}) == 1
    # Выбрано больше строк, чем изменено: у части выбранных PAY_0 уже 0.
    assert s3["corruption"]["selected_rows"] > s3["corruption"]["rows_actually_changed"]
    assert _http_scores(root) == [({"scenario": "S3", "intensity": "50"}, main["f1"])]
    # Ссылка на совпадающий, но не первый уровень противоречит генератору.
    reports, _ = _main_s3_reports({"root": root}, tmp_path, lambda item, d: (
        item.update(same_data_as_level="E2"), d["main_s3"].update(same_data_as_level="E2")))
    collector = exporter.ModelQualityCollector(root / "scenario.json", root / "processed",
                                               root / "models", reports, root / "quality_reports")
    assert exporter.SCORE_METRIC not in _values(collector)


@pytest.mark.parametrize("rate, level, label", [(0.0, "E0", "0"), (1.0, "E4", "100")])
def test_boundary_main_s3_rates_from_generator(tmp_path, rate, level, label):
    root = _synthetic_project(tmp_path, corruption_rate=rate, min_f1_drop=0.0)
    main = read_json(root / "drift_reports" / "degradation_experiment.json")["main_s3"]
    assert main["same_data_as_level"] == level
    assert _http_scores(root) == [({"scenario": "S3", "intensity": label}, main["f1"])]


def test_main_s3_rate_outside_quality_levels_passes_monitoring_check(tmp_path):
    """--corruption-rate 0.25: экспортёр публикует intensity="25", и src.monitoring_check
    принимает его /metrics, а не считает метку нарушением контракта экспортёра."""
    root = _synthetic_project(tmp_path, corruption_rate=0.25, min_f1_drop=0.0)
    main = read_json(root / "drift_reports" / "degradation_experiment.json")["main_s3"]
    assert 25 not in config.QUALITY_S3_INTENSITIES
    scenario_file = root / "scenario.json"
    exporter.write_scenario(scenario_file, "S3")
    collector = exporter.ModelQualityCollector(scenario_file, root / "processed", root / "models",
                                               root / "drift_reports", root / "quality_reports")
    server, thread = start_http_server(0, "127.0.0.1", exporter.build_registry(collector))
    try:
        state, _ = monitoring_check.exporter_metrics(f"http://127.0.0.1:{server.server_port}",
                                                     monitoring_check.Deadline(30))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
    assert (state.scenario, state.intensity) == ("S3", "25")
    assert state.f1 == pytest.approx(main["f1"])


def test_quality_level_with_inconsistent_rate_is_not_published(project, tmp_path):
    root = project["root"]
    reports = tmp_path / "quality_reports"
    shutil.copytree(root / "quality_reports", reports)
    result = read_json(reports / quality.RESULTS_JSON)
    level = next(row for row in result["experiments"]["S3"]["levels"]
                 if row["intensity_percent"] == 30)
    level["requested_rate"] = 0.5
    write_json(reports / quality.RESULTS_JSON, result)
    with pytest.raises(exporter.ScenarioError, match="не согласована"):
        exporter.resolve_sample({"scenario": "S3", "intensity_percent": 30},
                                root / "drift_reports", reports, result["model"]["model_sha256"])


def _flaky_load_split(monkeypatch, name, failures):
    """load_split, который падает с OSError для файла name, пока state["failures"] > 0."""
    real, state = exporter.load_split, {"attempts": 0, "failures": failures}

    def load(path):
        if Path(path).name == name:
            state["attempts"] += 1
            if state["failures"] > 0:
                state["failures"] -= 1
                raise OSError(f"временная ошибка чтения {name}")
        return real(path)

    monkeypatch.setattr(exporter, "load_split", load)
    return state


@pytest.mark.parametrize("name, metric", [("s0.csv", exporter.SCORE_METRIC),
                                          ("reference.csv", exporter.REFERENCE_METRIC)])
def test_metric_recovers_after_transient_read_error(project, tmp_path, monkeypatch, caplog,
                                                    name, metric):
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S0")
    state = _flaky_load_split(monkeypatch, name, failures=1)
    collector = _collector(project["root"], scenario_file)
    caplog.set_level(logging.INFO, logger="metrics_exporter")
    assert metric not in _values(collector)  # во время сбоя метрики нет, нуля тоже
    polls = [_values(collector) for _ in range(20)]
    # Файлы не менялись: расчёт повторён при следующем сборе, затем результат кэшируется.
    assert all(metric in values for values in polls)
    assert state["attempts"] == 2
    assert polls[-1][metric] == polls[0][metric]
    messages = [record.getMessage() for record in caplog.records]
    assert sum("недоступен" in message for message in messages) == 1
    assert sum("снова рассчитывается" in message for message in messages) == 1


def test_persistent_error_retries_without_stale_value_or_log_flood(project, tmp_path,
                                                                    monkeypatch, caplog):
    scenario_file = tmp_path / "scenario.json"
    exporter.write_scenario(scenario_file, "S0")
    collector = _collector(project["root"], scenario_file)
    published = _values(collector)[exporter.SCORE_METRIC]
    exporter.write_scenario(scenario_file, "S2")  # новый расчёт; чтение S2 устойчиво падает
    state = _flaky_load_split(monkeypatch, "s2.csv", failures=10 ** 6)
    caplog.set_level(logging.INFO, logger="metrics_exporter")
    frames = []
    for _ in range(10):
        assert exporter.SCORE_METRIC not in _values(collector)  # прежний S0 не публикуется
        with pytest.raises(OSError) as error:
            collector.scenario_f1()
        frames.append(len(traceback.extract_tb(error.value.__traceback__)))
    assert state["attempts"] == 10 + 10  # каждый сбор и каждый прямой вызов — новая попытка
    assert len(set(frames)) == 1  # traceback не накапливается
    errors = [r for r in caplog.records if "недоступен" in r.getMessage()]
    assert len(errors) == 1  # одинаковая ошибка записана один раз
    state["failures"] = 0  # сбой устранён, файлы не менялись
    expected = read_json(project["root"] / "drift_reports" / "scenarios.json")
    assert _values(collector)[exporter.SCORE_METRIC] == (
        {"scenario": "S2", "intensity": ""}, expected["scenarios"]["S2"]["metrics"]["f1"])
    assert published[0] == {"scenario": "S0", "intensity": ""}


# --- Эксперименты F1 от PSI: воспроизводимость и согласованность ---------------------------


def test_experiment_samples_follow_contract(project):
    root, result = project["root"], project["result"]
    current = load_split(root / "processed" / "current.csv")
    s2 = result["experiments"]["S2"]
    assert [row["target_rate"] for row in s2["levels"]] == list(config.QUALITY_S2_TARGET_RATES)
    for row in s2["levels"]:
        frame = load_split(root / "quality_data" / quality.s2_file_name(row["target_rate"]))
        assert len(frame) == row["rows"] == s2["sample_size"]
        assert row["positives"] == round(row["target_rate"] * s2["sample_size"])
        # Существующие строки без повторов и без изменения меток и признаков.
        assert frame[config.ID_COLUMN].is_unique
        source = current.set_index(config.ID_COLUMN).loc[frame[config.ID_COLUMN]]
        assert source.reset_index()[list(current.columns)].equals(frame)

    s3 = result["experiments"]["S3"]
    assert [row["intensity_percent"] for row in s3["levels"]] == \
        list(config.QUALITY_S3_INTENSITIES)
    previous = set()
    for row in s3["levels"]:
        frame = load_split(root / "quality_data" / quality.s3_file_name("pay0", row[
            "intensity_percent"]))
        changed = set(frame.loc[frame["PAY_0"] != current["PAY_0"], config.ID_COLUMN])
        assert row["rows_actually_changed"] == len(changed) <= row["selected_rows"]
        assert changed >= previous  # вложенный отбор
        previous = changed
        assert frame[config.TARGET_COLUMN].equals(current[config.TARGET_COLUMN])
        assert row["f1_change"] == row["f1"] - result["baseline"]["f1"]
        assert row["f1_drop"] == result["baseline"]["f1"] - row["f1"]
    # Уровни 0%, 50% и 100% совпадают с E0, E2, E4 src.generate_drift по файлу и F1.
    assert [(c["intensity_percent"], c["level"], c["same_file_sha256"], c["same_f1"])
            for c in result["comparability"]["levels"]] == [
        (0, "E0", True, True), (50, "E2", True, True), (100, "E4", True, True)]


def test_psi_and_f1_belong_to_the_same_file(project):
    root, result = project["root"], project["result"]
    loaded = load_model(root / "models")
    reference = load_split(root / "processed" / "reference.csv")
    s2_row = result["experiments"]["S2"]["levels"][2]
    s3_row = result["experiments"]["S3"]["levels"][7]
    for row, psi, recorded in ((s2_row, lambda d: d["target_drift"]["psi"], s2_row["psi_target"]),
                               (s3_row, lambda d: d["features"]["PAY_0"]["psi"],
                                s3_row["psi"]["PAY_0"])):
        path = root / "quality_data" / row["file"]["path"].rsplit("/", 1)[-1]
        assert sha256_file(path) == row["file"]["sha256"]
        frame = load_split(path)
        f1 = _hand_f1(frame[config.TARGET_COLUMN].to_numpy(), loaded.predict_proba(frame),
                      loaded.threshold)
        assert row["f1"] == pytest.approx(f1, abs=1e-12)
        _, drift = compare(reference, frame)
        assert math.isclose(psi(drift), recorded, rel_tol=1e-12, abs_tol=1e-15)


def test_repeated_experiment_gives_identical_files_and_keeps_inputs(project):
    root = project["root"]
    out = [root / "quality_data", root / "quality_reports"]
    before = {p: sha256_file(p) for d in out for p in sorted(d.iterdir())}
    _run_experiment(root)
    after = {p: sha256_file(p) for d in out for p in sorted(d.iterdir())}
    assert after == before
    # Выборки, модель и отчёты предыдущих этапов не изменились.
    assert {p: sha256_file(p) for p in project["sources"]} == project["sources"]
    csv_rows = (root / "quality_reports" / quality.S3_CSV).read_text().splitlines()
    assert len(csv_rows) == 1 + len(config.QUALITY_S3_INTENSITIES)


def test_threshold_must_separate_s0_and_main_s3():
    levels = [{"intensity_percent": 0, "f1": 0.55, "psi": {"PAY_0": 0.002}},
              {"intensity_percent": 50, "f1": 0.51, "psi": {"PAY_0": 0.3}}]
    s2 = [{"target_rate": 0.4, "f1": 0.64}]
    main = {"variant": "pay0", "intensity_percent": 50, "file": {}, "f1": 0.51}
    ok = quality.threshold_analysis(0.53, 0.546, None, 0.55, main, s2, levels)
    assert ok["checks"]["separates_s0_and_main_s3"] and ok["matches_selection_rule"]
    assert ok["first_s3_level_below_threshold"]["intensity_percent"] == 50
    for threshold in (0.50, 0.56):
        bad = quality.threshold_analysis(threshold, 0.546, None, 0.55, main, s2, levels)
        assert not bad["checks"]["separates_s0_and_main_s3"]


def test_experiment_accepts_main_s3_at_30_percent(project, tmp_path):
    root, other = project["root"], tmp_path
    for name in ("processed", "models"):
        shutil.copytree(root / name, other / name)
    generate_drift.run(other / "processed", other / "models", other / "drift",
                       other / "drift_reports", corruption_rate=0.3,
                       raw_path=other / "missing.xls", min_f1_drop=0.0)
    result = _run_experiment(other)
    assert result["experiments"]["S3"]["main_s3_intensity_percent"] == 30
    main = next(row for row in result["experiments"]["S3"]["levels"]
                if row["intensity_percent"] == 30)
    degradation = read_json(other / "drift_reports" / "degradation_experiment.json")
    assert main["file"]["sha256"] == degradation["main_s3"]["file"]["sha256"]
    # Доля 0.3 не совпадает ни с одним уровнем E0–E4; экспортёр публикует метку 30.
    assert degradation["main_s3"]["same_data_as_level"] is None
    assert _http_scores(other) == [({"scenario": "S3", "intensity": "30"},
                                    degradation["main_s3"]["f1"])]


HAS_PROJECT_QUALITY = (config.QUALITY_REPORTS_DIR / quality.RESULTS_JSON).is_file()


@pytest.mark.skipif(not HAS_PROJECT_QUALITY, reason="нет reports/quality: выполните "
                    "python -m src.quality_experiment")
def test_exporter_on_project_data_separates_s0_and_s3(tmp_path):
    result = read_json(config.QUALITY_REPORTS_DIR / quality.RESULTS_JSON)
    assert result["thresholds"]["threshold"] == config.F1_ALERT_THRESHOLD
    assert result["thresholds"]["checks"]["separates_s0_and_main_s3"]
    scenario_file = tmp_path / "scenario.json"
    collector = exporter.ModelQualityCollector(scenario_file)
    values = {}
    for scenario in ("S0", "S3"):
        exporter.write_scenario(scenario_file, scenario)
        values[scenario] = _values(collector)[exporter.SCORE_METRIC][1]
    assert values["S0"] == result["baseline"]["f1"] >= config.F1_ALERT_THRESHOLD
    assert values["S3"] == result["thresholds"]["inputs"]["f1_main_s3"] < \
        config.F1_ALERT_THRESHOLD


# --- Группа 2. Правила Prometheus -----------------------------------------------------------


def test_alert_rules_use_single_threshold_source():
    rules = yaml.safe_load((MONITORING / "rules" / "model_alerts.yml").read_text())
    by_name = {rule["alert"]: rule for rule in rules["groups"][0]["rules"]}
    assert set(by_name) == {"ModelF1Degradation", "ModelMetricsUnavailable"}
    degradation = by_name["ModelF1Degradation"]["expr"]
    assert "ml_model_f1_score{job=\"model\"}" in degradation
    assert "ml_model_f1_threshold{job=\"model\"}" in degradation
    assert str(config.F1_ALERT_THRESHOLD) not in json.dumps(rules)  # порог не дублируется
    unavailable = by_name["ModelMetricsUnavailable"]["expr"]
    assert "up{job=\"model\"} == 0" in unavailable
    assert "absent(ml_model_f1_score{job=\"model\"})" in unavailable
    prometheus = yaml.safe_load((MONITORING / "prometheus.yml").read_text())
    jobs = {job["job_name"]: job for job in prometheus["scrape_configs"]}
    assert jobs["model"]["static_configs"][0]["targets"] == [
        f"model-exporter:{config.EXPORTER_PORT}"]


@pytest.mark.skipif(shutil.which("promtool") is None, reason="promtool не найден в PATH")
def test_promtool_checks_rules_and_unit_tests():
    for command in (["promtool", "check", "rules", "monitoring/rules/model_alerts.yml"],
                    ["promtool", "test", "rules", "monitoring/tests/model_alerts_test.yml"]):
        completed = subprocess.run(command, cwd=config.PROJECT_ROOT, capture_output=True,
                                   text=True, check=False)
        assert completed.returncode == 0, completed.stdout + completed.stderr
