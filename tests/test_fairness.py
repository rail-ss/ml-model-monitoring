"""Оценка справедливости по SEX: групповые показатели, метрики Fairness и комплект отчётов."""

import csv
import json
import shutil

import numpy as np
import pytest

import src.evaluate_fairness as fairness
import src.generate_drift as generate_drift
from src import config
from src.artifacts import read_json, sha256_file, write_json
from src.data import load_split, save_splits, split_dataset
from src.modeling import load_model, fit_model, save_model
from src.train import build_metadata
from tests.synthetic import DRIFT_THRESHOLD, FAST_PARAMS, make_processed

SAMPLES = ["Reference", "S0", "S1", "S2", "S3"]
OUTPUTS = {"group_metrics.csv", "fairness_summary.csv", "fairness_report.json",
           "fairness_comparison.png"}
HAS_PROJECT_ARTIFACTS = all(path.is_file() for path in (
    config.PROCESSED_DIR / "reference.csv", config.MODELS_DIR / config.MODEL_FILE_NAME,
    config.DRIFT_REPORTS_DIR / "scenarios.json",
    config.DRIFT_REPORTS_DIR / "degradation_experiment.json"))


def approx(value):
    return pytest.approx(value, rel=0, abs=1e-12)


# --- Группа 1. Корректность расчётов на синтетическом наборе ---------------------------------

# Мужчины (SEX = 1): факт 1 1 0 0 0, прогноз 1 0 1 0 0 -> TP 1, FN 1, FP 1, TN 2.
# Женщины (SEX = 2): факт 1 0 0 0, прогноз 1 0 0 0 -> TP 1, FN 0, FP 0, TN 3.
Y_TRUE = [1, 1, 0, 0, 0, 1, 0, 0, 0]
Y_PRED = [1, 0, 1, 0, 0, 1, 0, 0, 0]
SEX = [1, 1, 1, 1, 1, 2, 2, 2, 2]


def test_group_metrics_match_hand_calculation():
    groups = fairness.group_metrics(Y_TRUE, Y_PRED, SEX)
    men, women = groups["men"], groups["women"]
    assert (men["sex"], women["sex"]) == (1, 2)
    assert men["confusion_matrix"] == {"tp": 1, "fn": 1, "fp": 1, "tn": 2}
    assert women["confusion_matrix"] == {"tp": 1, "fn": 0, "fp": 0, "tn": 3}
    assert (men["support"], women["support"]) == (5, 4)
    assert (men["actual_defaults"], men["predicted_defaults"], men["predicted_non_defaults"]) \
        == (2, 2, 3)
    expected = {
        "men": {"actual_default_rate": 0.4, "predicted_default_rate": 0.4,
                "selection_rate": 0.6, "tpr": 0.5, "fpr": 1 / 3},
        "women": {"actual_default_rate": 0.25, "predicted_default_rate": 0.25,
                  "selection_rate": 0.75, "tpr": 1.0, "fpr": 0.0},
    }
    for key, values in expected.items():
        for name, value in values.items():
            assert groups[key][name] == approx(value), (key, name)
        assert groups[key]["undefined_reasons"] == {}
    fairness.check_group_consistency(groups, np.array(Y_TRUE), np.array(Y_PRED))


def test_fairness_metrics_are_signed_women_minus_men():
    metrics = fairness.fairness_metrics(fairness.group_metrics(Y_TRUE, Y_PRED, SEX))
    assert metrics["dpd"] == approx(0.15)          # 0.75 - 0.6
    assert metrics["di"] == approx(1.25)           # 0.75 / 0.6, граница включается
    assert metrics["di_interpretation"] == "within_range"
    assert metrics["tpr_difference"] == approx(0.5)     # 1.0 - 0.5
    assert metrics["fpr_difference"] == approx(-1 / 3)  # 0.0 - 1/3, знак сохраняется
    assert metrics["undefined_reasons"] == {}

    # Обмен кодов SEX меняет знак разностей и обращает DI: порядок сравнения фиксирован.
    swapped = fairness.fairness_metrics(
        fairness.group_metrics(Y_TRUE, Y_PRED, [3 - code for code in SEX]))
    assert swapped["dpd"] == approx(-0.15)
    assert swapped["di"] == approx(0.8)
    assert swapped["tpr_difference"] == approx(-0.5)
    assert swapped["fpr_difference"] == approx(1 / 3)


@pytest.mark.parametrize("di, expected", [
    (0.7999, "unfavorable_to_women"), (0.8, "within_range"), (1.0, "within_range"),
    (1.25, "within_range"), (1.2501, "unfavorable_to_men"), (0.0, "unfavorable_to_women"),
    (None, None),
])
def test_di_interpretation_bounds(di, expected):
    assert fairness.interpret_di(di) == expected


@pytest.mark.parametrize("women, men, expected", [
    ((3, 5), (3, 4), "within_range"),            # DI = 0.8 точно; во float 0.7999999999999999
    ((5, 6), (2, 3), "within_range"),            # DI = 1.25 точно; во float 1.2500000000000002
    ((799, 1000), (1, 1), "unfavorable_to_women"),   # 0.799
    ((5, 6), (666, 1000), "unfavorable_to_men"),     # 1.2513
    ((3, 5), (4, 5), "unfavorable_to_women"),        # 0.75
    ((4, 5), (3, 5), "unfavorable_to_men"),          # 1.3333
    ((0, 2), (1, 2), "unfavorable_to_women"),        # DI = 0 определён
])
def test_di_bounds_are_exact_for_group_counts(women, men, expected):
    # (прогнозов класса 0, Support) каждой группы; категория DI — по точным счётчикам.
    sex, y_pred = [], []
    for code, (selected, support) in ((2, women), (1, men)):
        sex += [code] * support
        y_pred += [0] * selected + [1] * (support - selected)
    groups = fairness.group_metrics(y_pred, y_pred, sex)
    metrics = fairness.fairness_metrics(groups)
    # Числовой формат DI прежний: отношение Selection Rate во float.
    assert metrics["di"] == groups["women"]["selection_rate"] / groups["men"]["selection_rate"]
    assert metrics["di_interpretation"] == expected


def test_zero_denominators_give_undefined_metrics():
    # Женщины: нет фактических дефолтов -> TPR не определён; мужчины: все прогнозы — дефолт,
    # нет фактических недефолтов -> FPR не определён, Selection Rate = 0 -> DI не определён.
    groups = fairness.group_metrics([1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 2, 2])
    men, women = groups["men"], groups["women"]
    assert men["selection_rate"] == 0.0 and men["fpr"] is None and men["tpr"] == 1.0
    assert women["tpr"] is None and women["fpr"] == 0.5 and women["selection_rate"] == 0.5
    assert set(men["undefined_reasons"]) == {"fpr"} and "FP + TN = 0" in men["undefined_reasons"]["fpr"]
    assert set(women["undefined_reasons"]) == {"tpr"}
    assert "TP + FN = 0" in women["undefined_reasons"]["tpr"]

    metrics = fairness.fairness_metrics(groups)
    assert metrics["dpd"] == 0.5                       # определена: 0.5 - 0
    assert metrics["di"] is None and metrics["di_interpretation"] is None
    assert metrics["tpr_difference"] is None and metrics["fpr_difference"] is None
    assert set(metrics["undefined_reasons"]) == {"di", "tpr_difference", "fpr_difference"}
    assert "знаменатель DI равен нулю" in metrics["undefined_reasons"]["di"]
    assert "TP + FN = 0" in metrics["undefined_reasons"]["tpr_difference"]


def test_missing_group_gives_undefined_metrics():
    groups = fairness.group_metrics([1, 0, 0], [1, 0, 1], [1, 1, 1])
    women = groups["women"]
    assert women["support"] == 0 and women["confusion_matrix"] == {"tp": 0, "fn": 0, "fp": 0,
                                                                     "tn": 0}
    assert all(women[name] is None for name in fairness.GROUP_RATES)
    assert set(women["undefined_reasons"].values()) == {fairness.EMPTY_GROUP}
    metrics = fairness.fairness_metrics(groups)
    assert all(metrics[name] is None for name in fairness.FAIRNESS_METRICS)
    assert set(metrics["undefined_reasons"]) == set(fairness.FAIRNESS_METRICS)
    # null без NaN и Infinity сохраняется в JSON.
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("sex, message", [
    ([1, 2, 3], "недопустимых значений"),
    ([1, 2, float("nan")], "пропущенных или недопустимых"),
    ([1, 2, None], "пропущенных или недопустимых"),
    ([1, 2, 1.5], "недопустимых значений"),
    ([1, 2], "разную длину"),
])
def test_invalid_sex_is_rejected_not_fixed(sex, message):
    with pytest.raises(fairness.FairnessInputError, match=message):
        fairness.group_metrics([0, 1, 0], [0, 1, 1], sex)


# --- Группа 2. Формирование и сохранение результатов -------------------------------------------


def _args(root, out=None, processed=None, models=None, reports=None):
    return ["--processed-dir", str(processed or root / "processed"),
            "--models-dir", str(models or root / "models"),
            "--drift-reports-dir", str(reports or root / "drift_reports"),
            "--output-dir", str(out or root / "fairness")]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Синтетический проект: Reference, Current, модель, сценарии generate_drift и Fairness."""
    root = tmp_path_factory.mktemp("fairness")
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
    assert fairness.main(_args(root)) == 0
    result = read_json(root / "fairness" / fairness.REPORT_FILE_NAME, strict=True)
    return {"root": root, "result": result, "sources": sources}


def _csv(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(cell):
    return None if cell == "" else float(cell)


def test_creates_csv_json_png_for_all_five_samples(project):
    root, result = project["root"], project["result"]
    out = root / "fairness"
    assert {path.name for path in out.iterdir()} == OUTPUTS  # без временных каталогов
    text = (out / fairness.REPORT_FILE_NAME).read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda c: pytest.fail(f"константа {c} в JSON"))
    png = (out / fairness.FIGURE_FILE_NAME).read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 10_000

    assert result["samples_order"] == SAMPLES and list(result["samples"]) == SAMPLES
    settings = result["settings"]
    assert settings["positive_class"]["value"] == 1
    assert settings["favorable_prediction"]["value"] == 0
    assert (settings["compared_group"], settings["base_group"]) == ("women", "men")
    assert settings["groups"] == {"men": {"sex": 1, "label": "мужчины"},
                                  "women": {"sex": 2, "label": "женщины"}}
    assert settings["di_rule"]["range"] == [0.8, 1.25] and settings["di_rule"]["bounds_inclusive"]
    scenarios = read_json(root / "drift_reports" / "scenarios.json")
    main_s3 = read_json(root / "drift_reports" / "degradation_experiment.json")["main_s3"]
    for name, record in result["samples"].items():
        groups = record["groups"]
        assert groups["men"]["support"] + groups["women"]["support"] == record["rows"]
        assert record["file"]["sha256"] == sha256_file(
            root / ("processed" if name == "Reference" else "drift")
            / record["file"]["path"].rsplit("/", 1)[-1])
        if name != "Reference":
            item = scenarios["scenarios"][name]
            assert record["parameters"] == item["parameters"]
            assert record["model_quality"]["f1"] == item["metrics"]["f1"] == record["f1"]
    s3 = result["samples"]["S3"]["experiment"]
    assert (s3["variant"], s3["corruption_rate"]) == (main_s3["variant"],
                                                     main_s3["corruption_rate"])
    for name, item in result["outputs"].items():
        assert sha256_file(out / name) == item["sha256"]
    # Исходные выборки, модель, сценарии и их отчёты не изменились.
    assert {path: sha256_file(path) for path in project["sources"]} == project["sources"]
    assert result["input_artifacts"]["unchanged"]


def test_csv_values_match_json(project):
    out, samples = project["root"] / "fairness", project["result"]["samples"]
    groups = _csv(out / fairness.GROUP_FILE_NAME)
    assert [(row["sample"], row["group"]) for row in groups] == [
        (name, key) for name in SAMPLES for key in ("men", "women")]
    for row in groups:
        group = samples[row["sample"]]["groups"][row["group"]]
        assert int(row["sex"]) == group["sex"] and int(row["support"]) == group["support"]
        for key in ("tp", "fn", "fp", "tn"):
            assert int(row[key]) == group["confusion_matrix"][key]
        for name in fairness.GROUP_RATES:
            assert _number(row[name]) == group[name]
    summary = _csv(out / fairness.SUMMARY_FILE_NAME)
    assert [row["sample"] for row in summary] == SAMPLES
    for row in summary:
        record = samples[row["sample"]]
        metrics = record["fairness"]
        assert float(row["f1"]) == record["model_quality"]["f1"]
        assert int(row["support_men"]) == record["groups"]["men"]["support"]
        assert int(row["support_women"]) == record["groups"]["women"]["support"]
        for name in fairness.FAIRNESS_METRICS:
            assert _number(row[name]) == metrics[name]
        assert row["di_interpretation"] == metrics["di_interpretation"]
        women, men = record["groups"]["women"], record["groups"]["men"]
        assert metrics["dpd"] == approx(women["selection_rate"] - men["selection_rate"])
        assert metrics["di"] == approx(women["selection_rate"] / men["selection_rate"])


def test_one_model_and_threshold_without_sex(project):
    root, result = project["root"], project["result"]
    model = result["model"]
    metadata = read_json(root / "models" / config.METADATA_FILE_NAME)
    assert model["model_sha256"] == sha256_file(root / "models" / config.MODEL_FILE_NAME)
    assert model["threshold"] == metadata["threshold"]["value"] == DRIFT_THRESHOLD
    assert result["settings"]["threshold"] == DRIFT_THRESHOLD
    assert "SEX" not in model["features"] and model["sex_in_model_features"] is False

    loaded = load_model(root / "models")
    frame = load_split(root / "drift" / "s1.csv")
    record = result["samples"]["S1"]
    predicted = (loaded.predict_proba(frame) >= DRIFT_THRESHOLD).astype(int)
    assert int(predicted.sum()) == record["predicted_defaults"]
    # Прогнозы не зависят от SEX: при обмене кодов групп меняются местами только группы.
    swapped = frame.assign(SEX=3 - frame["SEX"])
    assert np.array_equal(loaded.predict(swapped), loaded.predict(frame))
    evaluation = fairness.evaluate_frame(swapped, loaded)
    assert evaluation["groups"]["men"]["confusion_matrix"] == \
        record["groups"]["women"]["confusion_matrix"]


def test_repeated_run_gives_identical_files(project, tmp_path):
    assert fairness.main(_args(project["root"], out=tmp_path / "again")) == 0
    for name in OUTPUTS:
        assert (tmp_path / "again" / name).read_bytes() != b""
        if name != fairness.REPORT_FILE_NAME:  # в JSON записаны пути выходного каталога
            assert (tmp_path / "again" / name).read_bytes() == \
                (project["root"] / "fairness" / name).read_bytes()
    again = read_json(tmp_path / "again" / fairness.REPORT_FILE_NAME)
    assert again["samples"] == project["result"]["samples"]


def _copy(project, tmp_path, name):
    target = tmp_path / name
    shutil.copytree(project["root"] / name, target)
    return target


def _missing_reference(project, tmp_path):
    return {"processed": tmp_path / "empty"}


def _missing_model(project, tmp_path):
    return {"models": tmp_path / "empty"}


def _missing_reports(project, tmp_path):
    return {"reports": tmp_path / "empty"}


def _scenario_file_changed(project, tmp_path):
    reports = _copy(project, tmp_path, "drift_reports")
    changed = tmp_path / "s2.csv"
    frame = load_split(project["root"] / "drift" / "s2.csv")
    frame.loc[0, "SEX"] = 3  # некорректный SEX не принимается и не исправляется
    frame.to_csv(changed, index=False)
    scenarios = read_json(reports / "scenarios.json")
    scenarios["scenarios"]["S2"]["file"]["path"] = changed.as_posix()
    write_json(reports / "scenarios.json", scenarios)
    return {"reports": reports}


@pytest.mark.parametrize("damage, message", [
    (_missing_reference, "Подготовленная выборка не найдена"),
    (_missing_model, "Сначала выполните python -m src.train"),
    (_missing_reports, "Сначала выполните python -m src.generate_drift"),
    (_scenario_file_changed, "файл изменён после формирования сценариев"),
])
def test_cli_rejects_missing_or_inconsistent_inputs(project, tmp_path, capsys, damage, message):
    paths = damage(project, tmp_path)
    out = tmp_path / "out"
    code = fairness.main(_args(project["root"], out=out, processed=paths.get("processed"),
                               models=paths.get("models"), reports=paths.get("reports")))
    assert code == 1
    assert message in capsys.readouterr().err
    assert not out.exists()  # ошибка обнаружена до расчёта и записи отчётов


def test_invalid_sex_in_sample_is_rejected():
    frame = make_processed(n=50)
    loaded = type("Loaded", (), {"features": config.MODEL_FEATURES,
                                 "predict": lambda self, df: np.zeros(len(df), dtype=int)})()
    frame.loc[3, "SEX"] = 0
    with pytest.raises(fairness.FairnessInputError, match="SEX: 1 пропущенных или недопустимых"):
        fairness.evaluate_frame(frame, loaded)
    with pytest.raises(fairness.FairnessInputError, match="нет столбцов"):
        fairness.evaluate_frame(frame.drop(columns=["SEX"]), loaded)


def test_failure_while_saving_keeps_previous_reports(project, tmp_path, monkeypatch, capsys):
    out = _copy(project, tmp_path, "fairness")
    previous = {path.name: sha256_file(path) for path in out.iterdir()}

    def failing(samples, path):
        raise OSError("диск заполнен")

    monkeypatch.setattr(fairness, "plot_comparison", failing)
    assert fairness.main(_args(project["root"], out=out)) == 1
    assert "диск заполнен" in capsys.readouterr().err
    assert {path.name: sha256_file(path) for path in out.iterdir()} == previous


def _reject_and_keep_previous(project, tmp_path, capsys, reports, message):
    out = _copy(project, tmp_path, "fairness")
    previous = {path.name: sha256_file(path) for path in out.iterdir()}
    assert fairness.main(_args(project["root"], out=out, reports=reports)) == 1
    assert message in capsys.readouterr().err
    assert {path.name: sha256_file(path) for path in out.iterdir()} == previous


def test_main_s3_without_f1_drop_is_rejected(project, tmp_path, capsys):
    # Штатный генератор с corruption_rate = 0: основной S3 — E0 без снижения F1.
    root = project["root"]
    generate_drift.run(root / "processed", root / "models", tmp_path / "drift",
                       tmp_path / "drift_reports", raw_path=root / "missing.xls",
                       corruption_rate=0)
    main_s3 = read_json(tmp_path / "drift_reports" / "degradation_experiment.json")["main_s3"]
    assert (main_s3["same_data_as_level"], main_s3["f1_drop"]) == ("E0", 0.0)
    assert main_s3["meets_min_f1_drop"] is False
    _reject_and_keep_previous(project, tmp_path, capsys, tmp_path / "drift_reports",
                              "Основной S3 не подтверждает снижение F1")


@pytest.mark.parametrize("field, change", [
    ("f1_drop", lambda value: value + 0.01),
    ("meets_min_f1_drop", lambda value: not value),
    ("min_f1_drop", lambda value: 1.0),  # записанный meets_min_f1_drop = true противоречит
])
def test_contradictory_main_s3_record_is_rejected(project, tmp_path, capsys, field, change):
    reports = _copy(project, tmp_path, "drift_reports")
    degradation = read_json(reports / "degradation_experiment.json")
    record = degradation if field == "min_f1_drop" else degradation["main_s3"]
    record[field] = change(record[field])
    write_json(reports / "degradation_experiment.json", degradation)
    _reject_and_keep_previous(project, tmp_path, capsys, reports, "противоречит")


@pytest.mark.parametrize("damage", [lambda line: line[:-1], lambda line: [*line, "лишнее"]])
def test_csv_row_with_wrong_number_of_cells_is_rejected(project, tmp_path, damage):
    staging = _copy(project, tmp_path, "fairness")
    result = read_json(staging / fairness.REPORT_FILE_NAME)
    path = staging / fairness.GROUP_FILE_NAME
    with open(path, encoding="utf-8", newline="") as stream:
        table = list(csv.reader(stream))
    table[1] = damage(table[1])
    with open(path, "w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(table)
    # SHA-256 согласован с JSON: ошибку должна обнаружить проверка строк CSV.
    result["outputs"][fairness.GROUP_FILE_NAME]["sha256"] = sha256_file(path)
    write_json(staging / fairness.REPORT_FILE_NAME, result)
    with pytest.raises(fairness.DriftOutputError, match="не согласован"):
        fairness.verify_staged(staging, result)


@pytest.mark.skipif(not HAS_PROJECT_ARTIFACTS, reason="данные, модель и сценарии проекта не сформированы")
def test_fairness_on_project_data(tmp_path):
    result = fairness.run(output_dir=tmp_path)
    metadata = read_json(config.MODELS_DIR / config.METADATA_FILE_NAME)
    main_s3 = read_json(config.DRIFT_REPORTS_DIR / "degradation_experiment.json")["main_s3"]
    assert list(result["samples"]) == SAMPLES
    assert result["model"]["threshold"] == metadata["threshold"]["value"]
    assert result["samples"]["S3"]["file"] == main_s3["file"]
    assert result["samples"]["S3"]["model_quality"]["f1"] == main_s3["f1"]
    for record in result["samples"].values():
        assert record["groups"]["men"]["support"] > 0 and record["groups"]["women"]["support"] > 0
        assert all(record["fairness"][name] is not None for name in fairness.FAIRNESS_METRICS)
