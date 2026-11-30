"""Загрузка, валидация и предобработка исходного датасета."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.artifacts import sha256_file
from src.data import (
    DataValidationError,
    load_raw_dataset,
    load_split,
    normalize_dataset,
    remove_exact_duplicates,
    validate_raw_dataset,
)
from src.prepare_data import main as prepare_main

RAW_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"


@pytest.fixture(scope="module")
def original():
    return load_raw_dataset(config.RAW_DATA_PATH)


def test_original_file_is_unchanged_and_loads(original):
    assert sha256_file(config.RAW_DATA_PATH) == RAW_SHA256
    assert list(original.columns) == config.RAW_COLUMNS
    assert original.shape == (30000, 25)
    assert len(config.SOURCE_FEATURES) == 23
    assert original.isna().sum().sum() == 0
    assert original[config.ID_COLUMN].is_unique


def test_model_features_are_22_without_id_sex_target():
    assert len(config.MODEL_FEATURES) == 22
    assert not set(config.EXCLUDED_FROM_FEATURES) & set(config.MODEL_FEATURES)
    assert "AGE" in config.MODEL_FEATURES
    assert set(config.CATEGORICAL_FEATURES) == {"EDUCATION", "MARRIAGE"}


def test_missing_file_reports_error(tmp_path, capsys):
    missing = tmp_path / "absent.xls"
    with pytest.raises(FileNotFoundError, match="не найден"):
        load_raw_dataset(missing)
    code = prepare_main(["--raw", str(missing), "--processed-dir", str(tmp_path / "p"),
                         "--reports-dir", str(tmp_path / "r")])
    assert code == 1
    assert "Исходный файл не найден" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


def test_non_xls_file_reports_error(tmp_path):
    broken = tmp_path / "broken.xls"
    broken.write_text("ID,LIMIT_BAL\n1,2\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_raw_dataset(broken)


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(columns=["AGE"]), "отсутствуют"),
    (lambda df: df.assign(EXTRA=1), "лишние"),
    (lambda df: df[[*config.RAW_COLUMNS[1:], config.ID_COLUMN]], "порядок"),
    (lambda df: df.assign(EDUCATION=df["EDUCATION"].replace({1: 7})), "EDUCATION"),
    (lambda df: df.assign(PAY_0=df["PAY_0"].replace({8: 9})), "PAY_0"),
    (lambda df: df.assign(AGE=df["AGE"].astype("float64").where(df.index != 3)), "AGE"),
    (lambda df: df.assign(ID=df[config.ID_COLUMN].replace({2: 1})), "ID"),
    (lambda df: df.assign(**{config.RAW_TARGET_COLUMN: 0}), "оба класса"),
])
def test_invalid_structure_is_rejected(raw, change, message):
    with pytest.raises(DataValidationError, match=message):
        validate_raw_dataset(change(raw))


def test_category_normalization_keeps_other_values(raw):
    raw = raw.copy()
    raw.loc[:5, "EDUCATION"] = [0, 5, 6, 4, 1, 3]
    raw.loc[:3, "MARRIAGE"] = [0, 1, 2, 3]
    raw.loc[:2, "PAY_0"] = [-2, 0, -1]
    normalized = normalize_dataset(raw)
    assert normalized.loc[:5, "EDUCATION"].tolist() == [4, 4, 4, 4, 1, 3]
    assert normalized.loc[:3, "MARRIAGE"].tolist() == [3, 1, 2, 3]
    assert normalized.loc[:2, "PAY_0"].tolist() == [-2, 0, -1]
    assert list(normalized.columns) == config.PROCESSED_COLUMNS
    untouched = [c for c in config.PROCESSED_COLUMNS
                 if c not in ("EDUCATION", "MARRIAGE", config.TARGET_COLUMN)]
    pd.testing.assert_frame_equal(normalized[untouched], raw[untouched])
    assert normalized[config.TARGET_COLUMN].tolist() == raw[config.RAW_TARGET_COLUMN].tolist()


def test_original_pay_values_and_target_survive_preprocessing(original):
    normalized = normalize_dataset(original)
    for column in config.PAY_STATUS_COLUMNS:
        assert {-2, 0} <= set(normalized[column])
        assert normalized[column].equals(original[column])
    assert normalized[config.TARGET_COLUMN].equals(original[config.RAW_TARGET_COLUMN])
    assert set(normalized["EDUCATION"]) == {1, 2, 3, 4}
    assert set(normalized["MARRIAGE"]) == {1, 2, 3}


def test_exact_duplicates_removed_after_normalization(raw):
    raw = raw.copy()
    raw.loc[10, "EDUCATION"] = 6
    duplicate = raw.iloc[[10]].assign(ID=1000, EDUCATION=5)
    raw = pd.concat([duplicate, raw], ignore_index=True)
    deduplicated, removed = remove_exact_duplicates(normalize_dataset(raw))
    assert removed == [1000]
    assert len(deduplicated) == len(raw) - 1
    assert 11 in set(deduplicated[config.ID_COLUMN])
    assert deduplicated[config.ID_COLUMN].is_monotonic_increasing


def test_duplicate_rule_separates_exact_sex_only_and_target_only_copies(processed):
    base = processed.iloc[[20]]
    exact = base.assign(ID=2001)
    sex_only = base.assign(ID=2002, SEX=3 - base[config.SEX_COLUMN])
    target_only = base.assign(ID=2003, target=1 - base[config.TARGET_COLUMN])
    df = pd.concat([processed, exact, sex_only, target_only], ignore_index=True)
    deduplicated, removed = remove_exact_duplicates(df)
    assert removed == [2001]
    kept = set(deduplicated[config.ID_COLUMN])
    assert {21, 2002, 2003} <= kept
    assert len(deduplicated) == len(processed) + 2
    labels = deduplicated.set_index(config.ID_COLUMN)[config.TARGET_COLUMN]
    assert labels[2003] == 1 - labels[21]


def test_rows_differing_in_sex_or_target_are_kept(processed):
    deduplicated, removed = remove_exact_duplicates(processed)
    assert removed == []
    assert len(deduplicated) == len(processed)
    assert deduplicated[config.TARGET_COLUMN].sum() == processed[config.TARGET_COLUMN].sum()


def test_load_split_validates_schema(tmp_path, processed):
    path = tmp_path / "train.csv"
    processed.drop(columns=[config.SEX_COLUMN]).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="столбцов"):
        load_split(path)
    processed.to_csv(path, index=False)
    loaded = load_split(path)
    pd.testing.assert_frame_equal(loaded, processed)
    assert np.issubdtype(loaded["EDUCATION"].dtype, np.integer)
