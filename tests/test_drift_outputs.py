"""Согласованность комплекта результатов generate_drift и проверка происхождения Current."""

import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

import src.generate_drift as generate_drift
from src import config
from src.artifacts import read_json, sha256_file, write_json
from src.data import split_dataset
from tests.synthetic import make_processed


def _symlinks_supported():
    with tempfile.TemporaryDirectory() as temp:
        try:
            (Path(temp) / "link").symlink_to(Path(temp) / "target")
        except (OSError, NotImplementedError):
            return False
    return True


# Защита от записи через символьные ссылки проверяется там, где их можно создать. В Windows без
# режима разработчика или прав администратора символьные ссылки не создаются — ни тестом, ни
# пользователем, поэтому и подмена файла результатов ссылкой там невозможна.
requires_symlinks = pytest.mark.skipif(not _symlinks_supported(),
                                       reason="создание символьных ссылок недоступно")

ALTERNATIVE = ["--age-shift", "10", "--target-rate", "0.30", "--corruption-rate", "0.75"]
TEMPORARY_PREFIXES = (".drift-staging-", ".drift-backup-")


def _args(root, *extra, reports=None):
    return ["--processed-dir", str(root / "processed"), "--models-dir", str(root / "models"),
            "--output-dir", str(root / "out"),
            "--reports-dir", str(reports or root / "reports"), *extra]


def _generate(root, *extra, reports=None):
    return generate_drift.main(_args(root, *extra, reports=reports))


def _result_files(root):
    """SHA-256 всех CSV и JSON комплекта (без временных каталогов)."""
    files = {}
    for directory in (root / "out", root / "reports"):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    files[f"{directory.name}/{path.name}"] = sha256_file(path)
    return files


def _source_files(root):
    paths = [root / "processed" / "current.csv", root / "models" / config.MODEL_FILE_NAME,
             root / "models" / config.METADATA_FILE_NAME]
    return {path.name: sha256_file(path) for path in paths}


def _leftovers(root):
    return [path for directory in (root / "out", root / "reports") if directory.is_dir()
            for path in directory.iterdir() if path.name.startswith(TEMPORARY_PREFIXES)]


def _report_path(value):
    """Путь из отчёта: относительный — от корня проекта, абсолютный — как есть."""
    path = Path(value)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def _assert_consistent(root):
    """Отчёты описывают ровно те CSV, что лежат в каталоге, и согласованы между собой.

    Каждый CSV открывается по полному пути из отчёта; путь должен вести в каталог
    результатов, а SHA-256 файла по этому пути — совпадать с отчётом.
    """
    scenarios = read_json(root / "reports" / "scenarios.json", strict=True)
    degradation = read_json(root / "reports" / "degradation_experiment.json", strict=True)
    items = [item["file"] for item in scenarios["scenarios"].values()]
    items.append(scenarios["scenarios"]["S3"]["selection_order_file"])
    items += [degradation["baseline"]["file"], degradation["main_s3"]["file"]]
    items += [level["file"] for variant in degradation["variants"] for level in variant["levels"]]
    referenced = {}
    for item in items:
        path = _report_path(item["path"])
        assert path.parent == (root / "out").resolve(), item["path"]
        assert sha256_file(path) == item["sha256"], item["path"]
        assert referenced.setdefault(path.name, item["sha256"]) == item["sha256"]
    on_disk = {path.name: sha256_file(path) for path in (root / "out").glob("*.csv")}
    assert on_disk == referenced
    assert scenarios["scenarios"]["S3"]["file"] == degradation["main_s3"]["file"]
    assert scenarios["scenarios"]["S3"]["metrics"]["f1"] == degradation["main_s3"]["f1"]
    assert (scenarios["parameters"]["corruption_rate"]
            == degradation["parameters"]["corruption_rate"]
            == degradation["main_s3"]["corruption_rate"])
    return scenarios, degradation


def _first_run(root, capsys):
    assert _generate(root, *ALTERNATIVE) == 0
    capsys.readouterr()
    _assert_consistent(root)
    return _result_files(root), _source_files(root)


# --- Замечание 1: согласованность комплекта ---------------------------------------------


def test_reports_path_pointing_to_file_keeps_previous_set(drift_inputs, capsys):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)
    code = _generate(root, "--age-shift", "5", reports=root / "reports" / "scenarios.json")
    assert code == 1
    assert "не является каталогом" in capsys.readouterr().err
    assert _result_files(root) == previous
    _assert_consistent(root)
    assert _source_files(root) == sources
    assert not _leftovers(root)


@requires_symlinks
def test_output_file_linked_to_source_is_rejected(drift_inputs, capsys):
    root = drift_inputs
    sources = _source_files(root)
    (root / "out").mkdir()
    (root / "out" / "s0.csv").symlink_to(root / "processed" / "current.csv")
    assert _generate(root) == 1
    assert "указывает на исходный артефакт" in capsys.readouterr().err
    assert _source_files(root) == sources
    assert [path.name for path in (root / "out").iterdir()] == ["s0.csv"]
    assert not (root / "reports").exists()


def _move_to_archive(root, relative):
    """Переносит файл комплекта в archive/ и оставляет на его месте символьную ссылку."""
    link, archived = root / relative, root / "archive" / relative
    archived.parent.mkdir(parents=True, exist_ok=True)
    os.replace(link, archived)
    link.symlink_to(archived)
    return link, archived


def _assert_link_rejected(root, link, target, previous, sources, capsys):
    """Отказ с кодом 1 без изменения комплекта, ссылки и файла, на который она указывает."""
    target_sha = sha256_file(target) if target.exists() else None
    assert _generate(root) == 1
    error = capsys.readouterr().err
    assert "символьной ссылкой" in error and str(link) in error
    assert link.is_symlink() and Path(os.readlink(link)) == target
    assert (sha256_file(target) if target.exists() else None) == target_sha
    assert _result_files(root) == previous
    assert _source_files(root) == sources
    assert not _leftovers(root)


@requires_symlinks
def test_output_csv_linked_to_archive_is_rejected(drift_inputs, capsys):
    # Прежний дефект: s3.csv — ссылка на архивный E0; запуск по умолчанию формирует E2,
    # заменяет ссылку обычным файлом, а в отчёт записывает путь архивного E0.
    root = drift_inputs
    assert _generate(root, "--corruption-rate", "0") == 0
    capsys.readouterr()
    link, archived = _move_to_archive(root, "out/s3.csv")
    previous, sources = _result_files(root), _source_files(root)
    _assert_link_rejected(root, link, archived, previous, sources, capsys)
    scenarios, _ = _assert_consistent(root)
    assert scenarios["scenarios"]["S3"]["same_data_as_level"] == "E0"


@requires_symlinks
def test_broken_output_link_is_rejected(drift_inputs, capsys):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)
    link, missing = root / "out" / "s1.csv", root / "archive" / "s1.csv"
    link.unlink()
    link.symlink_to(missing)
    assert not link.exists()  # повреждённая ссылка: Path.exists() возвращает False
    previous.pop("out/s1.csv")
    _assert_link_rejected(root, link, missing, previous, sources, capsys)
    assert not missing.exists() and not missing.parent.exists()


@requires_symlinks
def test_report_linked_to_archive_is_rejected(drift_inputs, capsys):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)
    link, archived = _move_to_archive(root, "reports/degradation_experiment.json")
    _assert_link_rejected(root, link, archived, previous, sources, capsys)
    _assert_consistent(root)


def test_failure_writing_last_json_keeps_previous_set(drift_inputs, capsys, monkeypatch):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)

    def failing_write(path, data):
        if path.name == "degradation_experiment.json":
            raise PermissionError(f"нет доступа: {path}")
        write_json(path, data)

    monkeypatch.setattr(generate_drift, "write_json", failing_write)
    assert _generate(root, "--corruption-rate", "0") == 1
    assert "Ранее сохранённые результаты не изменены" in capsys.readouterr().err
    assert _result_files(root) == previous
    _assert_consistent(root)
    assert _source_files(root) == sources
    assert not _leftovers(root)


def _fail_replace(monkeypatch, fail):
    original = os.replace

    def replace(src, dst):
        if fail(str(src), str(dst)):
            raise OSError(f"сбой замены {dst}")
        return original(src, dst)

    monkeypatch.setattr(os, "replace", replace)


def test_failure_during_replacement_restores_previous_set(drift_inputs, capsys, monkeypatch):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)
    # Сбой на переносе последнего файла: все CSV и первый JSON уже заменены новыми.
    _fail_replace(monkeypatch, lambda src, dst: ".drift-staging-" in src
                  and dst.endswith("degradation_experiment.json"))
    assert _generate(root) == 1
    assert "Прежний комплект восстановлен" in capsys.readouterr().err
    assert _result_files(root) == previous
    _assert_consistent(root)
    assert _source_files(root) == sources
    assert not _leftovers(root)


def test_failed_restore_keeps_backups_and_reports_it(drift_inputs, capsys, monkeypatch):
    root = drift_inputs
    previous, _ = _first_run(root, capsys)
    _fail_replace(monkeypatch, lambda src, dst: (
        (".drift-staging-" in src and dst.endswith("scenarios.json"))
        or (".drift-backup-" in src and dst.endswith("s1.csv"))))
    assert _generate(root) == 1
    error = capsys.readouterr().err
    assert "восстановлен не полностью" in error and "Резервные копии сохранены" in error
    backups = [path for path in _leftovers(root) if path.name.startswith(".drift-backup-")]
    assert len(backups) == 1
    assert sha256_file(backups[0] / "s1.csv") == previous["out/s1.csv"]


def test_failed_first_run_leaves_no_partial_set(drift_inputs, capsys, monkeypatch):
    root = drift_inputs

    def failing_write(path, data):
        if path.name == "degradation_experiment.json":
            raise OSError("диск заполнен")
        write_json(path, data)

    monkeypatch.setattr(generate_drift, "write_json", failing_write)
    assert _generate(root) == 1
    assert "диск заполнен" in capsys.readouterr().err
    # Созданные запуском каталоги удаляются, неполный комплект не остаётся.
    assert not (root / "out").exists()
    assert not (root / "reports").exists()


def test_rerun_with_other_parameters_updates_whole_set(drift_inputs, capsys):
    root = drift_inputs
    previous, sources = _first_run(root, capsys)
    assert _generate(root) == 0
    scenarios, degradation = _assert_consistent(root)
    assert scenarios["parameters"] == {"age_shift": 5, "target_rate": 0.4,
                                       "corruption_rate": 0.5, "random_state": 42}
    assert scenarios["scenarios"]["S3"]["same_data_as_level"] == "E2"
    current = _result_files(root)
    for name in ("out/s1.csv", "out/s2.csv", "out/s3.csv", "reports/scenarios.json",
                 "reports/degradation_experiment.json"):
        assert current[name] != previous[name]
    for name in ("out/s0.csv", "out/s3_pay0_e2.csv", "out/s3_selection_order.csv"):
        assert current[name] == previous[name]
    assert _source_files(root) == sources
    assert not _leftovers(root)
    # Повторный запуск с теми же параметрами воспроизводит комплект побайтно.
    assert _generate(root) == 0
    assert _result_files(root) == current
    assert not _leftovers(root)


# --- Замечание 2: соответствие Current метаданным модели ---------------------------------


def _replace_current(root, frame):
    frame.to_csv(root / "processed" / "current.csv", index=False)


def test_current_checksum_is_recorded_on_success(drift_inputs, capsys):
    root = drift_inputs
    assert _generate(root) == 0
    source = read_json(root / "reports" / "scenarios.json")["source"]
    metadata = read_json(root / "models" / config.METADATA_FILE_NAME)
    assert source["sha256"] == metadata["split"]["files"]["current"]["sha256"]
    assert source["matches_model_metadata"] is True


@pytest.mark.parametrize("substitute", ["reference", "modified"])
def test_other_sample_under_current_name_is_rejected(drift_inputs, capsys, substitute):
    root = drift_inputs
    previous, _ = _first_run(root, capsys)
    if substitute == "reference":
        # Та же синтетическая выборка, что в drift_inputs; Reference вместо Current.
        frame = split_dataset(make_processed(n=1500, seed=21, repeated=10))["reference"]
    else:
        frame = pd.read_csv(root / "processed" / "current.csv")
        frame.loc[0, "AGE"] += 1
    _replace_current(root, frame)
    assert _generate(root) == 1
    error = capsys.readouterr().err
    assert "не совпадает" in error and "split.files.current.sha256" in error
    assert _result_files(root) == previous


def test_current_check_runs_before_creating_outputs(drift_inputs, capsys):
    root = drift_inputs
    frame = pd.read_csv(root / "processed" / "current.csv")
    _replace_current(root, frame.iloc[:-1])
    assert _generate(root) == 1
    assert "не совпадает" in capsys.readouterr().err
    assert not (root / "out").exists()
    assert not (root / "reports").exists()


def _set_metadata_checksum(root, value, remove=False):
    path = root / "models" / config.METADATA_FILE_NAME
    metadata = read_json(path)
    if remove:
        del metadata["split"]["files"]
    else:
        metadata["split"]["files"]["current"]["sha256"] = value
    write_json(path, metadata)


def test_missing_checksum_in_metadata_is_rejected(drift_inputs, capsys):
    root = drift_inputs
    _set_metadata_checksum(root, None, remove=True)
    assert _generate(root) == 1
    assert "нет split.files.current.sha256" in capsys.readouterr().err
    assert not (root / "out").exists()


@pytest.mark.parametrize("value", [None, 123, "abc", "A" * 64, "g" * 64])
def test_invalid_checksum_in_metadata_is_rejected(drift_inputs, capsys, value):
    root = drift_inputs
    _set_metadata_checksum(root, value)
    assert _generate(root) == 1
    assert "Некорректное значение split.files.current.sha256" in capsys.readouterr().err
    assert not (root / "out").exists()


@pytest.mark.skipif(
    not ((config.PROCESSED_DIR / "reference.csv").is_file()
         and (config.MODELS_DIR / config.MODEL_FILE_NAME).is_file()),
    reason="модель или выборки не сформированы")
def test_project_reference_under_current_name_is_rejected(tmp_path, capsys):
    (tmp_path / "processed").mkdir()
    shutil.copyfile(config.PROCESSED_DIR / "reference.csv", tmp_path / "processed" / "current.csv")
    code = generate_drift.main([
        "--processed-dir", str(tmp_path / "processed"), "--models-dir", str(config.MODELS_DIR),
        "--output-dir", str(tmp_path / "out"), "--reports-dir", str(tmp_path / "reports")])
    assert code == 1
    assert "не совпадает" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
