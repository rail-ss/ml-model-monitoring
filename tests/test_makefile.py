"""Makefile: переносимые рецепты, порядок этапов make all и остановка при ошибке, в том числе
при make -j и -k, проверка окружения и датасета, мониторинг без обучения, остановка без
удаления томов.

Рецепты Makefile — только вызовы Python без возможностей оболочки, поэтому одинаково
выполняются в cmd.exe (Windows) и sh (Linux); логика команд проверяется в test_tasks.py.
Тесты с make выполняются в копии проекта с подставными модулями этапов и настоящим
интерпретатором, без shell-скриптов: в Windows и Linux одинаково. Без make в PATH они
пропускаются; проверка переносимости рецептов make не требует.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import config
from tests.test_tasks import DATASET, STAGE_MODULES, SUCCESS, copy_project, write_dataset

MAKEFILE = config.PROJECT_ROOT / "Makefile"
TRAINING = ("src.prepare_data", "src.train")
requires_make = pytest.mark.skipif(shutil.which("make") is None, reason="make не найден в PATH")
# Рецепт: вызов Python окружения (PY), базового (PYTHON) или выбранного из них (TASK_PY).
PORTABLE_RECIPE = re.compile(r"\t@?\$\((PY|PYTHON|TASK_PY)\) -m src\.[a-z_]+( [^|;&<>`'\"]*)?")
CHECK_VENV = re.compile(r"\t@?\$\(if \$\(wildcard .+\),,\$\(error ОШИБКА: .+ Выполните make setup\)\)")


def recipes():
    """Строки рецептов: начинаются с табуляции и не продолжают предыдущую строку (\\)."""
    lines = MAKEFILE.read_text(encoding="utf-8").splitlines()
    return [line for previous, line in zip([""] + lines, lines)
            if line.startswith("\t") and not previous.endswith("\\")]


def test_recipes_are_portable():
    """Без Bash и команд Linux: каждый рецепт — вызов модуля src или проверка окружения."""
    lines = recipes()
    assert lines
    for line in lines:
        assert PORTABLE_RECIPE.fullmatch(line) or CHECK_VENV.fullmatch(line), line
    text = MAKEFILE.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(SHELL|\.SHELLFLAGS)\b", text, re.M)
    assert "$$" not in text


def test_python_paths_per_platform():
    text = MAKEFILE.read_text(encoding="utf-8")
    windows, linux = text.split("ifeq ($(OS),Windows_NT)")[1].split("else")[:2]
    assert "PY ?= $(VENV)/Scripts/python.exe" in windows and "py -3.12" in windows
    assert "PY ?= $(VENV)/bin/python" in linux.split("endif")[0]


@pytest.fixture
def project(tmp_path):
    root = copy_project(tmp_path / "project")
    shutil.copy(MAKEFILE, root)
    return root


def python_for_make():
    """Интерпретатор для PY=…: путь с пробелами рецепт без оболочки не передаст."""
    if " " in sys.executable:
        pytest.skip("путь интерпретатора содержит пробелы")
    return Path(sys.executable).as_posix()


def make(project, *args, env=None):
    log = project / "calls.log"
    result = subprocess.run(["make", "-C", str(project), *args], capture_output=True,
                            encoding="utf-8", errors="replace", timeout=120,
                            env={**os.environ, "CALLS_LOG": str(log),
                                 **(env or {})})
    return result, log.read_text(encoding="utf-8").split() if log.exists() else []


@requires_make
@pytest.mark.parametrize("flags", [[], ["-j4"]])
def test_all_runs_stages_in_order(project, flags):
    result, calls = make(project, *flags, "all", f"PY={python_for_make()}")
    assert result.returncode == 0, result.stderr
    assert calls == STAGE_MODULES
    assert f"{DATASET}: OK" in result.stdout
    assert SUCCESS in result.stdout


@requires_make
@pytest.mark.parametrize("flags", [[], ["-k"], ["-j4", "-k"]])
def test_all_stops_after_failed_stage(project, flags):
    result, calls = make(project, *flags, "all", f"PY={python_for_make()}",
                         env={"FAIL_MODULE": "src.generate_drift"})
    assert result.returncode != 0
    assert calls == STAGE_MODULES[:STAGE_MODULES.index("src.generate_drift") + 1]
    assert "ОШИБКА [5/8]" in result.stderr and "кодом 3" in result.stderr
    assert SUCCESS not in result.stdout


@requires_make
def test_several_goals_run_one_after_another(project):
    """make -j4 data train: цели выполняются по очереди (.NOTPARALLEL)."""
    result, calls = make(project, "-j4", "data", "train", f"PY={python_for_make()}")
    assert result.returncode == 0, result.stderr
    assert calls == ["src.prepare_data", "src.train"]


@requires_make
def test_stage_targets_require_environment(project, tmp_path):
    for target in ("all", "data", "train", "monitoring", "test", "switch"):
        result, calls = make(project, target, f"PY={tmp_path / 'missing' / 'python'}")
        assert result.returncode != 0
        assert "make setup" in result.stderr
        assert calls == []


@requires_make
def test_dataset_check_rejects_modified_file(project, tmp_path):
    raw = tmp_path / "raw"
    write_dataset(raw)
    (raw / DATASET).write_bytes(b"not the original dataset")
    result, _ = make(project, "dataset", f"PY={python_for_make()}", f"RAW_DIR={raw}")
    assert result.returncode != 0
    assert "исходный файл отсутствует или изменён" in result.stderr
    assert make(project, "dataset", f"PY={python_for_make()}")[0].returncode == 0


@requires_make
def test_monitoring_does_not_train(project):
    recipe, _ = make(project, "-n", "monitoring", f"PY={python_for_make()}", "WAIT_SECONDS=7",
                     "REQUEST_TIMEOUT=3")
    assert recipe.returncode == 0, recipe.stderr
    assert "-m src.tasks monitoring --timeout 7 --request-timeout 3" in recipe.stdout
    assert not any(module in recipe.stdout for module in TRAINING)


@requires_make
def test_stop_and_switch_recipes(project):
    python = python_for_make()
    stop, _ = make(project, "-n", "stop", f"PY={python}")
    assert stop.returncode == 0, stop.stderr
    assert "-m src.tasks stop" in stop.stdout
    switch, _ = make(project, "-n", "switch", f"PY={python}", "SCENARIO=S3", "INTENSITY=70")
    assert "-m src.metrics_exporter switch S3 --intensity 70" in switch.stdout


@requires_make
def test_help_without_environment(project, tmp_path):
    result, _ = make(project, f"PY={tmp_path / 'missing' / 'python'}",
                     f"PYTHON={python_for_make()}")
    assert result.returncode == 0, result.stderr
    assert "make monitoring" in result.stdout
