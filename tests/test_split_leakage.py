"""Группа 1: разделение данных, отсутствие пересечений и утечки, полнота OOF."""

import numpy as np
import pytest

from src import config, modeling
from src.data import feature_groups, load_split, split_dataset
from src.modeling import cross_validate, cv_folds, prepare_features
from tests.synthetic import FAST_PARAMS, make_processed


@pytest.fixture
def large():
    return make_processed(n=1000, seed=1, repeated=40)


def _groups_by_id(df):
    return dict(zip(df[config.ID_COLUMN], feature_groups(df)))


def test_splits_do_not_share_ids_or_feature_groups(large):
    splits = split_dataset(large)
    groups = _groups_by_id(large)
    for first, second in [("train", "reference"), ("train", "current"), ("reference", "current")]:
        ids_a = set(splits[first][config.ID_COLUMN])
        ids_b = set(splits[second][config.ID_COLUMN])
        assert not ids_a & ids_b
        assert not {groups[i] for i in ids_a} & {groups[i] for i in ids_b}


def test_splits_are_complete_and_balanced(large):
    splits = split_dataset(large)
    ids = np.concatenate([part[config.ID_COLUMN].to_numpy() for part in splits.values()])
    assert len(ids) == len(large)
    assert set(ids) == set(large[config.ID_COLUMN])
    total_share = large[config.TARGET_COLUMN].mean()
    for name, part in splits.items():
        assert set(part[config.TARGET_COLUMN]) == {0, 1}
        assert abs(len(part) / len(large) - config.SPLIT_SHARES[name]) < 0.02
        assert abs(part[config.TARGET_COLUMN].mean() - total_share) < 0.03


def test_repeated_feature_sets_with_different_id_sex_target_stay_together(large):
    splits = split_dataset(large)
    location = {i: name for name, part in splits.items() for i in part[config.ID_COLUMN]}
    for i in range(40):
        original_id = i + 1
        copy_id = len(large) - i
        assert location[original_id] == location[copy_id]


def test_prepared_splits_keep_identifiers_and_sensitive_columns(large):
    for part in split_dataset(large).values():
        assert list(part.columns) == config.PROCESSED_COLUMNS
        for column in (config.ID_COLUMN, config.SEX_COLUMN, "AGE", config.TARGET_COLUMN):
            assert column in part.columns


def test_model_input_excludes_id_sex_target(large):
    X = prepare_features(large)
    assert list(X.columns) == config.MODEL_FEATURES
    assert not {config.ID_COLUMN, config.SEX_COLUMN, config.TARGET_COLUMN} & set(X.columns)


def test_cv_folds_keep_groups_in_one_validation_fold(large):
    train = split_dataset(large)["train"]
    groups = feature_groups(train)
    counts = np.zeros(len(train), dtype=int)
    for fit_idx, valid_idx in cv_folds(train):
        assert not set(groups[fit_idx]) & set(groups[valid_idx])
        assert set(train[config.TARGET_COLUMN].iloc[valid_idx]) == {0, 1}
        counts[valid_idx] += 1
    assert np.all(counts == 1)


def test_oof_predictions_are_complete_and_out_of_fold(large):
    train = split_dataset(large)["train"]
    folds, oof = cross_validate(train, FAST_PARAMS)
    assert len(folds) == config.CV_FOLDS
    assert oof[config.ID_COLUMN].tolist() == train[config.ID_COLUMN].tolist()
    assert oof[config.ID_COLUMN].is_unique
    assert np.all(np.isfinite(oof["proba"]))
    assert oof["proba"].between(0, 1).all()
    assert oof[config.TARGET_COLUMN].tolist() == train[config.TARGET_COLUMN].tolist()
    for fold, (fit_idx, valid_idx) in enumerate(cv_folds(train)):
        assert (oof["fold"].iloc[valid_idx] == fold).all()
        assert folds[fold]["fit_rows"] == len(fit_idx)
        assert folds[fold]["valid_rows"] == len(valid_idx)


def test_cross_validation_fits_only_on_fold_training_part(large, monkeypatch):
    train = split_dataset(large)["train"]
    groups = dict(zip(train[config.ID_COLUMN], feature_groups(train)))
    fitted_ids = []
    original_fit = modeling.fit_model

    def recording_fit(fit_part, *args, **kwargs):
        fitted_ids.append(fit_part[config.ID_COLUMN].tolist())
        return original_fit(fit_part, *args, **kwargs)

    monkeypatch.setattr(modeling, "fit_model", recording_fit)
    _, oof = cross_validate(train, FAST_PARAMS)
    folds = cv_folds(train)
    assert len(fitted_ids) == len(folds)
    ids = train[config.ID_COLUMN].to_numpy()
    for fold, ((fit_idx, valid_idx), used) in enumerate(zip(folds, fitted_ids)):
        assert sorted(used) == sorted(ids[fit_idx].tolist())
        valid_ids = set(oof.loc[oof["fold"] == fold, config.ID_COLUMN])
        assert valid_ids == set(ids[valid_idx].tolist())
        assert not valid_ids & set(used)
        assert not {groups[i] for i in valid_ids} & {groups[i] for i in used}


@pytest.mark.skipif(not (config.PROCESSED_DIR / "train.csv").is_file(),
                    reason="подготовленные выборки ещё не сформированы")
def test_saved_splits_have_no_leakage():
    splits = {name: load_split(config.PROCESSED_DIR / f"{name}.csv")
              for name in config.SPLIT_NAMES}
    keys = {name: set(map(tuple, part[config.MODEL_FEATURES].to_numpy()))
            for name, part in splits.items()}
    ids = {name: set(part[config.ID_COLUMN]) for name, part in splits.items()}
    for first, second in [("train", "reference"), ("train", "current"), ("reference", "current")]:
        assert not ids[first] & ids[second]
        assert not keys[first] & keys[second]
