"""Сценарии дрейфа S0–S3, оценка деградации F1 и сценарий src.generate_drift."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src import config
from src.artifacts import read_json, sha256_file
from src.data import load_split, save_splits, split_dataset
from src.drift import (
    DriftParameterError,
    check_nested,
    check_s0,
    check_s1,
    check_s2,
    check_s3,
    corrupt_pay_status,
    corruption_order,
    f1_drop,
    make_s0,
    meets_min_drop,
    resample_target,
    selected_count,
    shift_age,
    target_drift_counts,
)
from src.generate_drift import main as drift_main, run as run_drift
from src.modeling import fit_model, load_model, predict_labels, save_model
from src.train import build_metadata
from tests.synthetic import FAST_PARAMS, make_processed

THRESHOLD = 0.37
LEVELS = list(config.CORRUPTION_LEVELS.items())
CURRENT_PATH = config.PROCESSED_DIR / "current.csv"
HAS_CURRENT = CURRENT_PATH.is_file()
HAS_MODEL = (config.MODELS_DIR / config.MODEL_FILE_NAME).is_file()


@pytest.fixture
def current():
    return make_processed(n=401, seed=3)


@pytest.fixture
def untouched(current):
    return current.copy(deep=True)


# --- Группа 1. S0 ------------------------------------------------------------------------


def test_s0_equals_current_with_same_dtypes_and_order(current, untouched):
    s0 = make_s0(current)
    pd.testing.assert_frame_equal(s0, current, check_exact=True)
    assert list(s0.columns) == config.PROCESSED_COLUMNS
    assert list(s0.dtypes) == list(current.dtypes)
    assert s0[config.ID_COLUMN].tolist() == current[config.ID_COLUMN].tolist()
    assert all(check_s0(current, s0).values())
    pd.testing.assert_frame_equal(current, untouched)


def test_s0_is_independent_copy(current, untouched):
    s0 = make_s0(current)
    s0.loc[0, "AGE"] = 99
    pd.testing.assert_frame_equal(current, untouched)
    assert not check_s0(current, s0)["frame_equal"]


# --- Группа 2. S1 ------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [config.DEFAULT_AGE_SHIFT, 10, -3, 0])
def test_s1_shifts_age_of_every_row_and_keeps_other_columns(current, untouched, shift):
    s1 = shift_age(current, shift)
    assert ((s1["AGE"] - current["AGE"]) == shift).all()
    others = [c for c in config.PROCESSED_COLUMNS if c != "AGE"]
    pd.testing.assert_frame_equal(s1[others], current[others])
    for column in (config.ID_COLUMN, config.SEX_COLUMN, config.TARGET_COLUMN):
        assert s1[column].tolist() == current[column].tolist()
    assert len(s1) == len(current)
    assert s1["AGE"].dtype == current["AGE"].dtype == np.dtype("int64")
    assert all(check_s1(current, s1, shift).values())
    pd.testing.assert_frame_equal(current, untouched)


def test_s1_default_shift_is_five(current):
    assert config.DEFAULT_AGE_SHIFT == 5
    assert ((shift_age(current)["AGE"] - current["AGE"]) == 5).all()


@pytest.mark.parametrize("shift", [2.5, 5.0, True, "5", None, float("nan")])
def test_s1_rejects_non_integer_shift(current, shift):
    with pytest.raises(DriftParameterError, match="age_shift должен быть целым"):
        shift_age(current, shift)


@pytest.mark.parametrize("shift", [-10, 200])
def test_s1_rejects_shift_leading_to_invalid_age(current, shift):
    with pytest.raises(DriftParameterError, match="вне допустимого диапазона"):
        shift_age(current, shift)


# --- Группа 3. S2 ------------------------------------------------------------------------


def test_target_drift_counts_for_project_current():
    # Current: 1 328 объектов класса 1 и 4 665 класса 0.
    assert target_drift_counts(1328, 4665, 0.40) == {"class_1": 1328, "class_0": 1992}


def test_s2_reaches_default_rate_without_duplicates_or_changes(current, untouched):
    s2 = resample_target(current)
    positives = int(current[config.TARGET_COLUMN].sum())
    negatives = len(current) - positives
    expected = target_drift_counts(positives, negatives, config.DEFAULT_TARGET_RATE)
    assert int(s2[config.TARGET_COLUMN].sum()) == expected["class_1"]
    assert int((s2[config.TARGET_COLUMN] == 0).sum()) == expected["class_0"]
    assert abs(s2[config.TARGET_COLUMN].mean() - 0.40) < 1 / len(s2)
    assert s2[config.ID_COLUMN].is_unique
    assert set(s2[config.ID_COLUMN]) <= set(current[config.ID_COLUMN])
    source = current.set_index(config.ID_COLUMN).loc[s2[config.ID_COLUMN]].reset_index()
    pd.testing.assert_frame_equal(source[config.PROCESSED_COLUMNS], s2)
    assert all(check_s2(current, s2).values())
    pd.testing.assert_frame_equal(current, untouched)


@pytest.mark.parametrize("rate", [0.10, 0.30, 0.40, 0.50, 0.75])
def test_s2_alternative_rates(current, rate):
    s2 = resample_target(current, rate)
    share = s2[config.TARGET_COLUMN].mean()
    assert abs(share - rate) < 1 / len(s2)
    original_share = current[config.TARGET_COLUMN].mean()
    kept_class = 1 if rate >= original_share else 0
    # Класс, доля которого должна вырасти, сохраняется полностью.
    assert (s2[config.TARGET_COLUMN] == kept_class).sum() == (
        current[config.TARGET_COLUMN] == kept_class).sum()
    assert all(check_s2(current, s2).values())


def test_s2_at_original_rate_keeps_all_rows(current):
    rate = float(current[config.TARGET_COLUMN].mean())
    pd.testing.assert_frame_equal(resample_target(current, rate), current)


def test_s2_rounds_to_nearest_achievable_share():
    # 3 положительных, 0,4: точное число отрицательных 4,5; 3/8 ближе к 0,4, чем 3/7.
    assert target_drift_counts(3, 10, 0.4) == {"class_1": 3, "class_0": 5}
    # Уменьшение доли: 10 отрицательных, 0,2 → 2,5 положительных; 3/13 ближе к 0,2, чем 2/12.
    assert target_drift_counts(10, 10, 0.2) == {"class_1": 3, "class_0": 10}


def test_s2_is_reproducible_and_depends_on_random_state(current):
    first = resample_target(current, 0.6, random_state=42)
    pd.testing.assert_frame_equal(first, resample_target(current, 0.6, random_state=42))
    other = resample_target(current, 0.6, random_state=7)
    assert len(other) == len(first)
    assert set(other[config.ID_COLUMN]) != set(first[config.ID_COLUMN])


@pytest.mark.parametrize("positives, negatives, rate", [(5, 1000, 0.9999), (100, 10, 0.0001)])
def test_s2_rejects_unachievable_rate(positives, negatives, rate):
    with pytest.raises(DriftParameterError, match="недостижима"):
        target_drift_counts(positives, negatives, rate)


@pytest.mark.parametrize("rate", [0, 0.0, 1, 1.0, -0.1, 1.5, float("nan"), float("inf"),
                                  "0.4", None, True])
def test_s2_rejects_invalid_rate(current, rate):
    with pytest.raises(DriftParameterError, match="target_rate"):
        resample_target(current, rate)


def test_s2_rejects_single_class_current(current):
    single = current.assign(**{config.TARGET_COLUMN: 0})
    with pytest.raises(DriftParameterError, match="оба класса"):
        resample_target(single, 0.4)


# --- Группа 4. S3 ------------------------------------------------------------------------


@pytest.mark.parametrize("level, rate", LEVELS)
def test_s3_levels_select_prefix_and_change_only_pay0(current, untouched, level, rate):
    frame, info = corrupt_pay_status(current, rate, 42, ["PAY_0"])
    expected_selected = {"E0": 0, "E1": 100, "E2": 201, "E3": 301, "E4": 401}[level]
    assert info["selected_rows"] == expected_selected == selected_count(len(current), rate)
    order = corruption_order(current, 42)
    selected_ids = current[config.ID_COLUMN].to_numpy()[order[:expected_selected]]
    assert sorted(info["selected_ids"].tolist()) == sorted(selected_ids.tolist())
    selected = current[config.ID_COLUMN].isin(selected_ids)
    assert (frame.loc[selected, "PAY_0"] == 0).all()
    pd.testing.assert_series_equal(frame.loc[~selected, "PAY_0"], current.loc[~selected, "PAY_0"])
    others = [c for c in config.PROCESSED_COLUMNS if c != "PAY_0"]
    pd.testing.assert_frame_equal(frame[others], current[others])
    assert all(check_s3(current, frame, info).values())
    pd.testing.assert_frame_equal(current, untouched)


def test_s3_e0_equals_s0(current):
    frame, info = corrupt_pay_status(current, 0.0, 42, ["PAY_0"])
    pd.testing.assert_frame_equal(frame, make_s0(current))
    assert info["selected_rows"] == info["rows_actually_changed"] == 0


def test_s3_levels_are_nested(current):
    selections = [corrupt_pay_status(current, rate, 42)[1]["selected_ids"] for _, rate in LEVELS]
    assert check_nested(selections)
    sets = [set(ids.tolist()) for ids in selections]
    assert all(a < b for a, b in zip(sets, sets[1:]))
    assert not check_nested([selections[2], selections[1]])


def test_s3_counts_original_zeros_as_selected_but_not_changed(current):
    frame, info = corrupt_pay_status(current, 0.5, 42)
    selected = current[config.ID_COLUMN].isin(info["selected_ids"])
    already_zero = int((current.loc[selected, "PAY_0"] == 0).sum())
    assert already_zero > 0
    assert info["selected_rows_already_equal_value"] == already_zero
    assert info["rows_actually_changed"] == info["selected_rows"] - already_zero
    assert info["rows_actually_changed"] == int((frame["PAY_0"] != current["PAY_0"]).sum())
    assert info["cells_actually_changed"] == info["rows_actually_changed"]


def test_s3_distinguishes_requested_and_actual_intensity(current):
    _, info = corrupt_pay_status(current, 0.5, 42)
    assert info["requested_rate"] == 0.5
    assert info["selected_rows"] == 201
    assert info["selected_share"] == 201 / 401 != 0.5
    assert info["rows_actually_changed_share"] < info["selected_share"]
    assert info["selected_cells_actually_changed_share"] == (
        info["cells_actually_changed"] / info["selected_cells"])


def test_s3_is_reproducible_and_depends_on_random_state(current):
    first, info = corrupt_pay_status(current, 0.5, 42)
    again, info_again = corrupt_pay_status(current, 0.5, 42)
    pd.testing.assert_frame_equal(first, again)
    assert info["selected_ids"].tolist() == info_again["selected_ids"].tolist()
    _, other = corrupt_pay_status(current, 0.5, 7)
    assert set(other["selected_ids"].tolist()) != set(info["selected_ids"].tolist())


def test_s3_selection_does_not_use_target(current):
    flipped = current.assign(**{config.TARGET_COLUMN: 1 - current[config.TARGET_COLUMN]})
    _, info = corrupt_pay_status(current, 0.5, 42)
    _, info_flipped = corrupt_pay_status(flipped, 0.5, 42)
    assert info["selected_ids"].tolist() == info_flipped["selected_ids"].tolist()


def test_s3_alternative_intensity(current):
    frame, info = corrupt_pay_status(current, 0.3, 42)
    assert info["selected_rows"] == 120  # round_half_up(0,3 × 401 = 120,3)
    _, e1 = corrupt_pay_status(current, 0.25, 42)
    _, e2 = corrupt_pay_status(current, 0.5, 42)
    assert check_nested([e1["selected_ids"], info["selected_ids"], e2["selected_ids"]])
    assert all(check_s3(current, frame, info).values())


def test_s3_corrupts_several_pay_columns(current, untouched):
    columns = config.PAY_STATUS_COLUMNS
    frame, info = corrupt_pay_status(current, 0.75, 42, columns)
    selected = current[config.ID_COLUMN].isin(info["selected_ids"])
    assert (frame.loc[selected, columns] == 0).all().all()
    pd.testing.assert_frame_equal(frame.loc[~selected, columns], current.loc[~selected, columns])
    others = [c for c in config.PROCESSED_COLUMNS if c not in columns]
    pd.testing.assert_frame_equal(frame[others], current[others])
    changed = frame[columns] != current[columns]
    assert info["changed_cells_by_column"] == {c: int(changed[c].sum()) for c in columns}
    assert info["cells_actually_changed"] == int(changed.to_numpy().sum())
    assert info["rows_actually_changed"] == int(changed.any(axis=1).sum())
    assert info["cells_in_corrupted_columns"] == len(current) * len(columns)
    assert all(check_s3(current, frame, info).values())
    pd.testing.assert_frame_equal(current, untouched)


@pytest.mark.parametrize("kwargs, message", [
    ({"columns": ["AGE"]}, "разрешено только"),
    ({"columns": []}, "пуст"),
    ({"columns": "PAY_0"}, "списком"),
    ({"columns": ["PAY_0", "PAY_0"]}, "повторяются"),
    ({"corruption_rate": 1.5}, "corruption_rate"),
    ({"corruption_rate": -0.1}, "corruption_rate"),
    ({"corruption_rate": float("nan")}, "конечным"),
    ({"corruption_rate": float("inf")}, "конечным"),
    ({"corruption_rate": "0.5"}, "числом"),
    ({"random_state": -1}, "random_state"),
    ({"random_state": 2**32}, "random_state"),
    ({"random_state": 1.5}, "целым"),
    ({"random_state": True}, "целым"),
    ({"random_state": "42"}, "целым"),
    ({"order": np.zeros(401, dtype=int)}, "перестановкой"),
])
def test_s3_rejects_invalid_parameters(current, kwargs, message):
    with pytest.raises(DriftParameterError, match=message):
        corrupt_pay_status(current, **kwargs)


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(columns=["PAY_0"]), "структура"),
    (lambda df: df.iloc[0:0], "пуста"),
    (lambda df: df.assign(ID=1), "ID"),
    (lambda df: df.assign(AGE=df["AGE"].astype(float)), "целочисленными"),
])
def test_scenarios_reject_invalid_current(current, change, message):
    broken = change(current)
    for build in (make_s0, shift_age, resample_target, corrupt_pay_status):
        with pytest.raises(DriftParameterError, match=message):
            build(broken)


# --- Оценка деградации F1 ---------------------------------------------------------------


def test_f1_drop_sign_and_min_drop():
    assert f1_drop(0.55, 0.50) == pytest.approx(0.05)
    assert f1_drop(0.50, 0.55) < 0
    assert meets_min_drop(0.03)
    assert meets_min_drop(0.031)
    assert not meets_min_drop(0.0299)
    assert not meets_min_drop(-0.05)
    assert config.MIN_F1_DROP == 0.03


@pytest.fixture
def drift_inputs(tmp_path):
    """Синтетическая модель с порогом THRESHOLD и current.csv в отдельном каталоге."""
    splits = split_dataset(make_processed(n=1500, seed=21, repeated=10))
    model = fit_model(splits["train"], FAST_PARAMS)
    preparation = {"dataset": {"sha256": "synthetic"}, "split": {"method": "test"}}
    metadata = build_metadata(model, preparation, {"selected_threshold": THRESHOLD},
                              FAST_PARAMS, len(splits["train"]), 0.0)
    save_model(model, metadata, tmp_path / "models")
    save_splits({"current": splits["current"]}, tmp_path / "processed")
    return tmp_path


def _run(root, **kwargs):
    return run_drift(root / "processed", root / "models", root / "out", root / "reports",
                     raw_path=root / "missing.xls", **kwargs)


def test_generate_drift_saves_files_and_uses_model_threshold(drift_inputs):
    root = drift_inputs
    current_sha = sha256_file(root / "processed" / "current.csv")
    result = _run(root)
    degradation = result["degradation"]
    assert degradation["model"]["threshold"] == THRESHOLD
    assert degradation["model"]["retrained"] is False

    current = load_split(root / "processed" / "current.csv")
    loaded = load_model(root / "models")
    labels = predict_labels(loaded.predict_proba(current), THRESHOLD)
    expected_f1 = f1_score(current[config.TARGET_COLUMN], labels, pos_label=1)
    assert degradation["baseline"]["f1"] == pytest.approx(expected_f1, abs=1e-15)

    variant = degradation["variants"][0]
    assert variant["variant"] == "pay0" and variant["columns"] == ["PAY_0"]
    assert variant["nested_selection"] and variant["e0_equals_s0"]
    assert [lvl["level"] for lvl in variant["levels"]] == list(config.CORRUPTION_LEVELS)
    for level in variant["levels"]:
        frame = load_split(root / "out" / f"s3_pay0_{level['level'].lower()}.csv")
        level_labels = predict_labels(loaded.predict_proba(frame), THRESHOLD)
        f1 = f1_score(frame[config.TARGET_COLUMN], level_labels, pos_label=1)
        assert level["f1"] == pytest.approx(f1, abs=1e-15)
        assert level["f1_drop"] == degradation["baseline"]["f1"] - level["f1"]
        assert level["meets_min_f1_drop"] == (level["f1_drop"] >= config.MIN_F1_DROP)
        assert frame[config.TARGET_COLUMN].equals(current[config.TARGET_COLUMN])
    assert variant["levels"][0]["f1_drop"] == 0.0
    assert degradation["degradation_confirmed"] == any(
        lvl["meets_min_f1_drop"] for v in degradation["variants"] for lvl in v["levels"])

    for name in ("s0", "s1", "s2", "s3", "s3_selection_order"):
        assert (root / "out" / f"{name}.csv").is_file()
    pd.testing.assert_frame_equal(load_split(root / "out" / "s0.csv"), current)
    for name in ("scenarios.json", "degradation_experiment.json"):
        text = (root / "reports" / name).read_text(encoding="utf-8")
        json.loads(text, parse_constant=lambda c: pytest.fail(f"константа {c} в {name}"))
    scenarios = read_json(root / "reports" / "scenarios.json")
    for scenario in scenarios["scenarios"].values():
        assert all(scenario["checks"].values())
        path = root / "out" / f"{scenario['file']['path'].rsplit('/', 1)[-1]}"
        assert sha256_file(path) == scenario["file"]["sha256"]
    assert scenarios["scenarios"]["S3"]["same_data_as_level"] == "E2"
    assert scenarios["source_artifacts"]["unchanged"]
    assert sha256_file(root / "processed" / "current.csv") == current_sha


def test_generate_drift_extends_to_all_pay_columns_only_when_needed(drift_inputs):
    root = drift_inputs
    # Недостижимый ориентир: PAY_0 не снижает F1 на 1,0, поэтому выполняется расширение.
    extended = _run(root, min_f1_drop=1.0)["degradation"]
    assert extended["extension"]["performed"]
    assert [v["variant"] for v in extended["variants"]] == ["pay0", "pay_all"]
    assert extended["variants"][1]["columns"] == config.PAY_STATUS_COLUMNS
    assert extended["main_s3"]["variant"] == "pay_all"
    assert not extended["degradation_confirmed"]
    pay0_files = {lvl["file"]["sha256"] for lvl in extended["variants"][0]["levels"]}
    for level in config.CORRUPTION_LEVELS:
        assert (root / "out" / f"s3_pay0_{level.lower()}.csv").is_file()
        assert (root / "out" / f"s3_pay_all_{level.lower()}.csv").is_file()
    s3 = load_split(root / "out" / "s3.csv")
    current = load_split(root / "processed" / "current.csv")
    changed = (s3 != current).any()
    assert set(changed[changed].index) <= set(config.PAY_STATUS_COLUMNS)

    # Ориентир 0 достигается уже на E0: расширение не выполняется, файлы pay_all удаляются,
    # результаты PAY_0 совпадают с предыдущим запуском.
    basic = _run(root, min_f1_drop=0.0)["degradation"]
    assert not basic["extension"]["performed"]
    assert [v["variant"] for v in basic["variants"]] == ["pay0"]
    assert {lvl["file"]["sha256"] for lvl in basic["variants"][0]["levels"]} == pay0_files
    assert not list((root / "out").glob("s3_pay_all_*.csv"))


def test_generate_drift_is_reproducible(drift_inputs, capsys):
    root = drift_inputs
    args = _cli_args(root, "--age-shift", "10", "--target-rate", "0.30",
                     "--corruption-rate", "0.75", "--random-state", "42")
    assert drift_main(args) == 0
    assert "Основной S3 (pay" in capsys.readouterr().out
    files = sorted((root / "out").glob("*.csv")) + sorted((root / "reports").glob("*.json"))
    first = {path.name: path.read_bytes() for path in files}
    assert drift_main(args) == 0
    assert {path.name: path.read_bytes() for path in files} == first
    scenarios = read_json(root / "reports" / "scenarios.json")
    assert scenarios["parameters"] == {"age_shift": 10, "target_rate": 0.3,
                                       "corruption_rate": 0.75, "random_state": 42}
    assert scenarios["scenarios"]["S3"]["same_data_as_level"] == "E3"


def _cli_args(root, *extra):
    return ["--processed-dir", str(root / "processed"), "--models-dir", str(root / "models"),
            "--output-dir", str(root / "out"), "--reports-dir", str(root / "reports"), *extra]


@pytest.mark.parametrize("extra, message", [
    (["--target-rate", "nan"], "target_rate должен быть конечным"),
    (["--target-rate", "1"], "target_rate должен лежать в (0, 1)"),
    (["--corruption-rate", "inf"], "corruption_rate должен быть конечным"),
    (["--corruption-rate", "1.5"], "corruption_rate должен лежать в [0, 1]"),
    (["--random-state", "-1"], "random_state должен лежать"),
    (["--age-shift", "200"], "вне допустимого диапазона"),
    (["--target-rate", "0.9999"], "недостижима"),
])
def test_cli_rejects_invalid_parameters(drift_inputs, capsys, extra, message):
    root = drift_inputs
    assert drift_main(_cli_args(root, *extra)) == 1
    assert message in capsys.readouterr().err
    # Ошибка параметров обнаруживается до записи результатов.
    assert not (root / "out").exists()
    assert not (root / "reports").exists()


def test_cli_rejects_non_numeric_parameter(drift_inputs):
    with pytest.raises(SystemExit) as error:
        drift_main(_cli_args(drift_inputs, "--age-shift", "abc"))
    assert error.value.code == 2


@pytest.mark.parametrize("damage, message", [
    (lambda root: (root / "processed" / "current.csv").unlink(), "current.csv"),
    (lambda root: (root / "models" / config.MODEL_FILE_NAME).unlink(), config.MODEL_FILE_NAME),
    (lambda root: (root / "models" / config.METADATA_FILE_NAME).write_text("{", encoding="utf-8"),
     "корректным JSON"),
    (lambda root: load_split(root / "processed" / "current.csv").drop(columns=["PAY_0"]).to_csv(
        root / "processed" / "current.csv", index=False), "Неверный состав столбцов"),
    # CSV только с заголовком отклоняет штатный load_split: пустые столбцы не целочисленные.
    (lambda root: load_split(root / "processed" / "current.csv").iloc[0:0].to_csv(
        root / "processed" / "current.csv", index=False), "нецелочисленные столбцы"),
])
def test_cli_reports_missing_or_broken_inputs(drift_inputs, capsys, damage, message):
    root = drift_inputs
    damage(root)
    assert drift_main(_cli_args(root)) == 1
    assert message in capsys.readouterr().err


# --- Фактические данные проекта --------------------------------------------------------


@pytest.mark.skipif(not HAS_CURRENT, reason="подготовленные выборки ещё не сформированы")
def test_scenarios_on_project_current():
    current = load_split(CURRENT_PATH)
    untouched = current.copy(deep=True)
    assert len(current) == 5993
    assert int(current[config.TARGET_COLUMN].sum()) == 1328
    assert all(check_s0(current, make_s0(current)).values())
    s1 = shift_age(current)
    assert all(check_s1(current, s1, 5).values())
    s2 = resample_target(current)
    assert (int(s2[config.TARGET_COLUMN].sum()), len(s2)) == (1328, 3320)
    assert s2[config.TARGET_COLUMN].mean() == 0.4
    assert all(check_s2(current, s2).values())
    counts = [corrupt_pay_status(current, rate)[1]["selected_rows"] for _, rate in LEVELS]
    assert counts == [0, 1498, 2997, 4495, 5993]
    pd.testing.assert_frame_equal(current, untouched)


@pytest.mark.skipif(not (HAS_CURRENT and HAS_MODEL), reason="модель или выборки не сформированы")
def test_degradation_on_project_model(tmp_path):
    before = sha256_file(CURRENT_PATH)
    model_before = sha256_file(config.MODELS_DIR / config.MODEL_FILE_NAME)
    result = run_drift(output_dir=tmp_path / "out", reports_dir=tmp_path / "reports")
    degradation = result["degradation"]
    assert degradation["model"]["threshold"] == load_model().threshold
    assert degradation["degradation_confirmed"]
    assert max(lvl["f1_drop"] for v in degradation["variants"]
               for lvl in v["levels"]) >= config.MIN_F1_DROP
    assert sha256_file(CURRENT_PATH) == before
    assert sha256_file(config.MODELS_DIR / config.MODEL_FILE_NAME) == model_before
