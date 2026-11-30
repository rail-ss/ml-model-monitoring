"""Группа 2: воспроизводимость разделения, фолдов, порядка признаков и порога."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import load_raw_dataset, normalize_dataset, remove_exact_duplicates, split_dataset
from src.modeling import (
    FeatureValidationError,
    ModelMetadataError,
    cv_folds,
    prepare_features,
    select_threshold,
)
from tests.synthetic import make_processed


def _ids(splits):
    return {name: part[config.ID_COLUMN].tolist() for name, part in splits.items()}


def test_split_is_reproducible_and_independent_of_row_order():
    df = make_processed(n=800, seed=3, repeated=20)
    first = split_dataset(df)
    second = split_dataset(df.sample(frac=1, random_state=7))
    assert _ids(first) == _ids(second)
    for name in config.SPLIT_NAMES:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert _ids(split_dataset(df, random_state=0)) != _ids(first)


def test_split_of_original_dataset_is_reproducible():
    prepared, _ = remove_exact_duplicates(normalize_dataset(load_raw_dataset()))
    first = split_dataset(prepared)
    second = split_dataset(prepared)
    for name in config.SPLIT_NAMES:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_cv_folds_are_reproducible():
    train = split_dataset(make_processed(n=800, seed=4, repeated=20))["train"]
    first, second = cv_folds(train), cv_folds(train)
    for (fit_a, valid_a), (fit_b, valid_b) in zip(first, second):
        assert np.array_equal(fit_a, fit_b)
        assert np.array_equal(valid_a, valid_b)


def test_feature_order_does_not_depend_on_column_order(processed):
    shuffled = processed[list(reversed(processed.columns))]
    X_a, X_b = prepare_features(processed), prepare_features(shuffled)
    assert list(X_a.columns) == list(X_b.columns) == config.MODEL_FEATURES
    pd.testing.assert_frame_equal(X_a, X_b)
    for column in config.MODEL_FEATURES:
        expected = object if column in config.CATEGORICAL_FEATURES else np.float64
        assert X_a[column].dtype == expected


def test_threshold_selection_is_deterministic():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.3 + rng.uniform(0, 0.7, 500), 0, 1)
    first, second = select_threshold(y, proba), select_threshold(y, proba)
    assert first == second
    assert first["selected_threshold"] in set(proba)
    assert first["candidates"] == len(set(proba))


def test_threshold_tie_prefers_closest_to_half_then_larger():
    # Пороги 0.9 и 0.45 дают одинаковый F1 = 2/3; 0.45 ближе к 0.5.
    y = np.array([1, 0, 0, 1])
    result = select_threshold(y, np.array([0.9, 0.6, 0.5, 0.45]))
    assert result["tied_best_candidates"] == 2
    assert result["selected_threshold"] == 0.45
    assert result["f1_at_selected"] == pytest.approx(2 / 3)
    # Равноудалённые от 0.5 пороги 0.75 и 0.25 с одинаковым F1 — выбирается больший.
    result = select_threshold(y, np.array([0.75, 0.6, 0.4, 0.25]))
    assert result["tied_best_candidates"] == 2
    assert result["selected_threshold"] == 0.75


def test_threshold_rule_includes_equal_probability():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.7, 0.7, 0.2, 0.2])
    result = select_threshold(y, proba)
    assert result["selected_threshold"] == 0.7
    assert result["f1_at_selected"] == 1.0


def test_threshold_tie_uses_exact_distance_to_half():
    # Оба крайних порога дают F1 = 2/3; в float |p - 0.5| округляются одинаково,
    # но 0.12500000000000003 точно ближе к 0.5, чем 0.875.
    y = np.array([1, 0, 0, 1])
    proba = np.array([0.875, 0.6, 0.4, 0.12500000000000003])
    assert abs(proba[0] - 0.5) == abs(proba[3] - 0.5)
    result = select_threshold(y, proba)
    assert result["tied_best_candidates"] == 2
    assert result["selected_threshold"] == 0.12500000000000003
    assert result["f1_at_selected"] == pytest.approx(2 / 3)


def test_equal_probabilities_form_one_candidate():
    result = select_threshold(np.array([1, 0]), np.array([0.7, 0.7]))
    assert result["candidates"] == 1
    assert result["selected_threshold"] == 0.7
    assert result["f1_at_selected"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("y, proba, message", [
    ([1, 0], [0.5, np.nan], "конечными"),
    ([1, 0], [0.5, np.inf], "конечными"),
    ([1, 0], [0.5, 1.5], r"\[0, 1\]"),
    ([1, 0], [-0.1, 0.5], r"\[0, 1\]"),
    ([1, 0, 1], [0.5, 0.4], "одной длины"),
    ([[1, 0]], [[0.5, 0.4]], "одномерными"),
    ([], [], "непустые"),
    ([1, 2], [0.5, 0.4], "0 и 1"),
    ([0, 0], [0.5, 0.4], "класса 1"),
])
def test_threshold_selection_rejects_invalid_input(y, proba, message):
    with pytest.raises(FeatureValidationError, match=message):
        select_threshold(np.array(y), np.array(proba, dtype="float64"))


@pytest.mark.parametrize("reference", [0.25, np.float16(0.25), np.float32(0.25), np.float64(0.25)])
def test_threshold_selection_accepts_numpy_scalar_reference(reference):
    result = select_threshold(np.array([0, 1]), np.array([0.1, 0.9]), reference=reference)
    assert result["selected_threshold"] == 0.9
    assert type(result["default_threshold"]) is float
    assert result["default_threshold"] == 0.25
    assert "|порог - 0.25|" in result["tie_break"]


def test_threshold_tie_uses_given_reference():
    # Пороги 0.9 и 0.45 дают одинаковый F1 = 2/3: к 0.5 ближе 0.45, к 0.8 — 0.9.
    y = np.array([1, 0, 0, 1])
    proba = np.array([0.9, 0.6, 0.5, 0.45])
    default = select_threshold(y, proba)
    assert default["selected_threshold"] == 0.45
    assert "|порог - 0.5|" in default["tie_break"]
    shifted = select_threshold(y, proba, reference=np.float32(0.8))
    assert shifted["tied_best_candidates"] == 2
    assert shifted["selected_threshold"] == 0.9
    assert shifted["default_threshold"] == float(np.float32(0.8))
    assert shifted["f1_at_selected"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("reference", [True, "0.5", None, [0.5], np.nan, np.inf, 1.5, -0.1])
def test_threshold_selection_rejects_invalid_reference(reference):
    with pytest.raises(ModelMetadataError, match="Порог должен быть"):
        select_threshold(np.array([0, 1]), np.array([0.1, 0.9]), reference=reference)
