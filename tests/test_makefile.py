"""Makefile: порядок этапов make all, остановка при ошибке, проверка датасета, мониторинг без обучения.

Вместо Python окружения подставляется исполняемый файл, который записывает вызванный модуль
и завершается с ошибкой на модуле из FAIL_MODULE. Модули проекта при этом не запускаются.
"""

import shutil
import subprocess

import pytest

from src import config

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make не найден в PATH")

STAGES = ["src.prepare_data", "src.train", "src.verify_model", "src.generate_drift",
          "src.monitor_drift", "src.evaluate_fairness", "src.quality_experiment"]
TRAINING = ("src.prepare_data", "src.train")
SUCCESS = "Полный цикл завершён"


@pytest.fixture
def fake_python(tmp_path):
    log = tmp_path / "calls.log"
    script = tmp_path / "python"
    script.write_text('#!/bin/sh\n'
                      f'echo "$2" >> "{log}"\n'
                      '[ "$2" = "$FAIL_MODULE" ] && exit 3\n'
                      'exit 0\n')
    script.chmod(0o755)
    return script, log


def make(*args, env=None):
    return subprocess.run(["make", "-C", str(config.PROJECT_ROOT), *args], capture_output=True,
                          text=True, env=env, timeout=60)


def calls(log):
    return log.read_text().split() if log.exists() else []


@pytest.mark.parametrize("flags", [[], ["-j4"]])
def test_all_runs_stages_in_order(fake_python, flags):
    script, log = fake_python
    result = make(*flags, "all", f"PY={script}")
    assert result.returncode == 0, result.stderr
    assert calls(log) == STAGES
    assert "default of credit card clients.xls: OK" in result.stdout
    assert SUCCESS in result.stdout


@pytest.mark.parametrize("flags", [[], ["-k"], ["-j4", "-k"]])
def test_all_stops_after_failed_stage(fake_python, flags, monkeypatch):
    script, log = fake_python
    monkeypatch.setenv("FAIL_MODULE", "src.generate_drift")
    result = make(*flags, "all", f"PY={script}")
    assert result.returncode != 0
    assert calls(log) == STAGES[:STAGES.index("src.generate_drift") + 1]
    assert "ОШИБКА [5/8]" in result.stderr and "кодом 3" in result.stderr
    assert SUCCESS not in result.stdout


def test_stage_targets_require_environment(tmp_path):
    for target in ("all", "train", "monitoring", "test", "switch"):
        result = make(target, f"PY={tmp_path / 'missing' / 'python'}")
        assert result.returncode != 0
        assert "make setup" in result.stderr


def test_dataset_check_rejects_modified_file(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(config.RAW_DATA_PATH.parent / "SHA256SUMS", raw)
    (raw / config.RAW_DATA_PATH.name).write_bytes(b"not the original dataset")
    result = make("dataset", f"RAW_DIR={raw}")
    assert result.returncode != 0
    assert "исходный файл отсутствует или изменён" in result.stderr
    assert make("dataset").returncode == 0


def test_monitoring_does_not_train():
    recipe = make("-n", "monitoring", "PY=.venv/bin/python")
    assert recipe.returncode == 0, recipe.stderr
    assert "docker compose up -d" in recipe.stdout
    assert not any(module in recipe.stdout for module in TRAINING)


def test_stop_keeps_volumes():
    recipe = make("-n", "stop")
    assert recipe.returncode == 0, recipe.stderr
    assert "docker compose down" in recipe.stdout
    assert " -v" not in recipe.stdout and "--volumes" not in recipe.stdout
