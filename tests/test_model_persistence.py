"""Группа 3: сохранение и загрузка CatBoost, совпадение вероятностей и прогнозов."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import config
from src.artifacts import read_json, sha256_file, write_json
from src.data import load_split, save_splits, split_dataset
from src.modeling import (
    FeatureValidationError,
    LoadedModel,
    ModelMetadataError,
    fit_model,
    load_model,
    positive_class_proba,
    predict_labels,
    prepare_features,
    save_model,
)
from src.train import build_metadata, run as run_training
from src.verify_model import main as verify_main
from tests.synthetic import FAST_PARAMS, make_processed

# Дочерний процесс выводит сообщения в UTF-8 и вывод читается в UTF-8 на любой ОС: в Windows
# кодировка по умолчанию (cp1251, cp1252) не совпадала бы или не вмещала кириллицу.
UTF8_RUN = {"encoding": "utf-8", "env": {**os.environ, "PYTHONUTF8": "1"}}
THRESHOLD = 0.37


@pytest.fixture
def trained(tmp_path):
    df = make_processed(n=600, seed=11)
    splits = split_dataset(df)
    model = fit_model(splits["train"], FAST_PARAMS)
    preparation = {"dataset": {"sha256": "synthetic"}, "split": {"method": "test"}}
    threshold = {"selected_threshold": THRESHOLD}
    metadata = build_metadata(model, preparation, threshold, FAST_PARAMS,
                              len(splits["train"]), 0.0)
    save_model(model, metadata, tmp_path / "models")
    return model, splits, tmp_path


def test_saved_model_reloads_with_feature_contract(trained):
    _, _, tmp_path = trained
    assert (tmp_path / "models" / config.MODEL_FILE_NAME).is_file()
    loaded = load_model(tmp_path / "models")
    assert loaded.features == config.MODEL_FEATURES
    assert list(loaded.model.feature_names_) == config.MODEL_FEATURES
    assert loaded.categorical == config.CATEGORICAL_FEATURES
    assert loaded.metadata["features"]["types"]["EDUCATION"] == "categorical"
    assert loaded.metadata["features"]["types"]["AGE"] == "numeric"
    assert loaded.threshold == THRESHOLD


def test_reloaded_model_matches_probabilities_and_labels(trained):
    model, splits, tmp_path = trained
    reference = splits["reference"]
    expected = positive_class_proba(model, prepare_features(reference))
    csv_path = tmp_path / "reference.csv"
    save_splits({"reference": reference}, tmp_path)
    reloaded_reference = load_split(csv_path)
    loaded = load_model(tmp_path / "models")
    proba = loaded.predict_proba(reloaded_reference)
    np.testing.assert_array_equal(proba, expected)
    np.testing.assert_array_equal(loaded.predict(reloaded_reference),
                                  predict_labels(expected, THRESHOLD))


def test_predictions_use_threshold_from_metadata(trained):
    _, splits, tmp_path = trained
    metadata_path = tmp_path / "models" / config.METADATA_FILE_NAME
    proba = load_model(tmp_path / "models").predict_proba(splits["reference"])
    for value in (float(np.median(proba)), 0.9):
        metadata = read_json(metadata_path)
        metadata["threshold"]["value"] = value
        write_json(metadata_path, metadata)
        labels = load_model(tmp_path / "models").predict(splits["reference"])
        np.testing.assert_array_equal(labels, (proba >= value).astype(int))


def test_metadata_with_wrong_feature_order_is_rejected(trained):
    _, _, tmp_path = trained
    metadata_path = tmp_path / "models" / config.METADATA_FILE_NAME
    metadata = read_json(metadata_path)
    metadata["features"]["order"] = list(reversed(metadata["features"]["order"]))
    write_json(metadata_path, metadata)
    with pytest.raises(FeatureValidationError, match="Порядок признаков"):
        load_model(tmp_path / "models")


def test_missing_feature_is_rejected(trained):
    _, splits, tmp_path = trained
    loaded = load_model(tmp_path / "models")
    with pytest.raises(FeatureValidationError, match="PAY_0"):
        loaded.predict_proba(splits["reference"].drop(columns=["PAY_0"]))


def test_metadata_is_strict_json(trained):
    _, _, tmp_path = trained
    text = (tmp_path / "models" / config.METADATA_FILE_NAME).read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda name: pytest.fail(f"невалидная константа {name}"))


def test_training_pipeline_verifies_model_in_separate_process(tmp_path):
    splits = split_dataset(make_processed(n=600, seed=12, repeated=10))
    processed_dir, reports_dir = tmp_path / "processed", tmp_path / "reports"
    paths = save_splits(splits, processed_dir)
    write_json(reports_dir / "data_preparation.json", {
        "dataset": {"sha256": "synthetic"},
        "split": {"files": {name: {"sha256": sha256_file(path)} for name, path in paths.items()}},
    })
    result = run_training(processed_dir, tmp_path / "models", reports_dir, params=FAST_PARAMS)
    verification = read_json(reports_dir / "model_verification.json")
    assert verification["in_process"]["passed"]
    assert verification["separate_process"]["passed"]
    assert verification["separate_process"]["probabilities_exactly_equal"]
    metadata = read_json(tmp_path / "models" / config.METADATA_FILE_NAME)
    assert metadata["threshold"]["value"] == result["threshold"]["selected_threshold"]
    assert result["reference"]["threshold"] == metadata["threshold"]["value"]

    completed = subprocess.run(
        [sys.executable, "-m", "src.verify_model", "--processed-dir", str(processed_dir),
         "--models-dir", str(tmp_path / "models"), "--reports-dir", str(reports_dir)],
        cwd=config.PROJECT_ROOT, capture_output=True, check=False, **UTF8_RUN,
    )
    assert completed.returncode == 0, completed.stderr
    assert "прогнозы совпали: True" in completed.stdout


class _StubModel:
    def __init__(self, classes, proba):
        self.classes_ = np.array(classes)
        self._proba = np.array(proba)

    def predict_proba(self, X):
        return self._proba


@pytest.mark.parametrize("classes, expected", [([0, 1], [0.1, 0.8, 0.35]),
                                               ([1, 0], [0.9, 0.2, 0.65])])
def test_positive_class_proba_selects_class_one_column(classes, expected):
    model = _StubModel(classes, [[0.9, 0.1], [0.2, 0.8], [0.65, 0.35]])
    np.testing.assert_array_equal(positive_class_proba(model, None), expected)


def test_positive_class_proba_rejects_unexpected_classes():
    with pytest.raises(FeatureValidationError, match="классах"):
        positive_class_proba(_StubModel([0, 2], [[0.5, 0.5]]), None)


def _corrupt_threshold(metadata, value):
    metadata["threshold"]["value"] = value


@pytest.mark.parametrize("change, message", [
    (lambda m: _corrupt_threshold(m, 2.0), r"\[0, 1\]"),
    (lambda m: _corrupt_threshold(m, -1.0), r"\[0, 1\]"),
    (lambda m: _corrupt_threshold(m, "NaN"), "числом"),
    (lambda m: _corrupt_threshold(m, "0.5"), "числом"),
    (lambda m: _corrupt_threshold(m, None), "числом"),
    (lambda m: _corrupt_threshold(m, True), "числом"),
    (lambda m: _corrupt_threshold(m, [0.5]), "числом"),
    (lambda m: m["threshold"].pop("value"), "threshold.value"),
    (lambda m: m.pop("threshold"), "metadata.threshold"),
    (lambda m: m["threshold"].update(rule="proba > threshold"), "правило"),
    (lambda m: m.update(threshold=0.5), "threshold"),
    (lambda m: m["features"].pop("order"), "features.order"),
    (lambda m: m["features"].update(categorical="EDUCATION"), "features.categorical"),
])
def test_invalid_metadata_is_rejected(trained, change, message):
    _, splits, tmp_path = trained
    metadata_path = tmp_path / "models" / config.METADATA_FILE_NAME
    metadata = read_json(metadata_path)
    change(metadata)
    write_json(metadata_path, metadata)
    with pytest.raises(ModelMetadataError, match=message):
        load_model(tmp_path / "models").predict(splits["reference"])


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_threshold_in_json_is_rejected(trained, token):
    _, _, tmp_path = trained
    metadata_path = tmp_path / "models" / config.METADATA_FILE_NAME
    metadata = read_json(metadata_path)
    metadata["threshold"]["value"] = 0.123456
    text = json.dumps(metadata, ensure_ascii=False).replace("0.123456", token)
    metadata_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelMetadataError, match="корректным JSON"):
        load_model(tmp_path / "models")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_threshold_in_memory_is_rejected(trained, value):
    model, _, tmp_path = trained
    metadata = read_json(tmp_path / "models" / config.METADATA_FILE_NAME)
    metadata["threshold"]["value"] = value
    with pytest.raises(ModelMetadataError, match="конечным"):
        LoadedModel(model, metadata)


def _write_verification_inputs(root, splits, model_threshold, selected):
    """Полный набор артефактов для verify_model; selected пишется в JSON как есть."""
    metadata_path = root / "models" / config.METADATA_FILE_NAME
    metadata = read_json(metadata_path)
    metadata["threshold"]["value"] = model_threshold
    write_json(metadata_path, metadata)
    save_splits({"reference": splits["reference"]}, root / "processed")
    loaded = load_model(root / "models")
    reference = load_split(root / "processed" / "reference.csv")
    proba = loaded.predict_proba(reference)
    pd.DataFrame({
        config.ID_COLUMN: reference[config.ID_COLUMN],
        "proba": proba,
        "prediction": predict_labels(proba, model_threshold),
    }).to_csv(root / "reports" / "reference_predictions.csv", index=False)
    (root / "reports" / "threshold_selection.json").write_text(
        json.dumps({"selected_threshold": selected}), encoding="utf-8"
    )


def _verify_args(root):
    return ["--models-dir", str(root / "models"), "--processed-dir", str(root / "processed"),
            "--reports-dir", str(root / "reports")]


@pytest.fixture
def verifiable(trained):
    _, splits, root = trained
    (root / "reports").mkdir()
    return splits, root


def test_corrupted_metadata_json_is_rejected(verifiable, capsys):
    splits, root = verifiable
    _write_verification_inputs(root, splits, THRESHOLD, THRESHOLD)
    # Все остальные артефакты корректны: до повреждения проверка проходит.
    assert verify_main(_verify_args(root)) == 0
    capsys.readouterr()
    metadata_path = root / "models" / config.METADATA_FILE_NAME
    metadata_path.write_text('{"threshold": {"value": 0.5', encoding="utf-8")
    with pytest.raises(ModelMetadataError, match="корректным JSON"):
        load_model(root / "models")
    assert verify_main(_verify_args(root)) == 1
    stderr = capsys.readouterr().err
    assert config.METADATA_FILE_NAME in stderr
    assert "не является корректным JSON" in stderr
    assert "reference.csv" not in stderr


@pytest.mark.parametrize("threshold", [0.0, 0.3, 1.0])
def test_verify_accepts_matching_threshold(verifiable, threshold):
    splits, root = verifiable
    _write_verification_inputs(root, splits, threshold, threshold)
    assert verify_main(_verify_args(root)) == 0
    result = read_json(root / "reports" / "model_verification.json")["separate_process"]
    assert result["passed"] and result["threshold_from_metadata"] == threshold


@pytest.mark.parametrize("model_threshold, selected, message", [
    (0.0, False, "числом"),
    (1.0, True, "числом"),
    (0.0, 0, None),
    (THRESHOLD, str(THRESHOLD), "числом"),
    (THRESHOLD, None, "числом"),
    (THRESHOLD, [THRESHOLD], "числом"),
    (THRESHOLD, 1.5, "конечным"),
    (THRESHOLD, -0.1, "конечным"),
    (THRESHOLD, 0.3, "не совпадает"),
    (0.0, 1e-300, "не совпадает"),
])
def test_verify_rejects_invalid_or_mismatched_threshold(verifiable, monkeypatch, capsys,
                                                        model_threshold, selected, message):
    splits, root = verifiable
    _write_verification_inputs(root, splits, model_threshold, selected)
    if message is None:
        # Целое 0 в JSON — допустимое число, равное порогу 0.0.
        assert verify_main(_verify_args(root)) == 0
        return

    def no_inference(*args, **kwargs):
        pytest.fail("прогноз выполнен при недопустимом пороге")

    monkeypatch.setattr(LoadedModel, "predict_proba", no_inference)
    monkeypatch.setattr(LoadedModel, "predict", no_inference)
    assert verify_main(_verify_args(root)) == 1
    stderr = capsys.readouterr().err
    assert "selected_threshold" in stderr and message in stderr
    assert not (root / "reports" / "model_verification.json").exists()


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_verify_rejects_non_finite_selected_threshold(verifiable, capsys, token):
    splits, root = verifiable
    _write_verification_inputs(root, splits, THRESHOLD, THRESHOLD)
    (root / "reports" / "threshold_selection.json").write_text(
        f'{{"selected_threshold": {token}}}', encoding="utf-8"
    )
    assert verify_main(_verify_args(root)) == 1
    assert "threshold_selection.json" in capsys.readouterr().err


def test_verify_cli_rejects_boolean_threshold(verifiable):
    splits, root = verifiable
    _write_verification_inputs(root, splits, 0.0, False)
    completed = subprocess.run(
        [sys.executable, "-m", "src.verify_model", *_verify_args(root)],
        cwd=config.PROJECT_ROOT, capture_output=True, check=False, **UTF8_RUN,
    )
    assert completed.returncode == 1
    assert "недопустимый selected_threshold" in completed.stderr
    assert "числом" in completed.stderr
