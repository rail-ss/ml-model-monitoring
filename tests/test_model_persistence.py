"""Группа 3: сохранение и загрузка CatBoost, совпадение вероятностей и прогнозов."""

import json
import subprocess
import sys

import numpy as np
import pytest

from src import config
from src.artifacts import read_json, sha256_file, write_json
from src.data import load_split, save_splits, split_dataset
from src.modeling import (
    FeatureValidationError,
    fit_model,
    load_model,
    positive_class_proba,
    predict_labels,
    prepare_features,
    save_model,
)
from src.train import build_metadata, run as run_training
from tests.synthetic import FAST_PARAMS, make_processed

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
        cwd=config.PROJECT_ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "прогнозы совпали: True" in completed.stdout
