"""Makefile: порядок этапов make all, остановка при ошибке, проверка датасета, мониторинг без обучения.

Вместо Python окружения подставляется исполняемый файл, который записывает вызванный модуль
и завершается с ошибкой на модуле из FAIL_MODULE. Модули проекта при этом не запускаются.
Готовность make monitoring проверяется в копии проекта во временном каталоге с подставными
docker и curl: реальные сервисы, Docker и реквизиты Telegram не используются.
"""

import os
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


METRICS = {
    "ml_model_f1_threshold": "ml_model_f1_threshold 0.53",
    "ml_model_f1_reference": "ml_model_f1_reference 0.5588",
    "ml_model_f1_score": 'ml_model_f1_score{intensity="",scenario="S0"} 0.5524',
}
STARTED = "Мониторинг запущен"


@pytest.fixture
def monitoring_project(tmp_path):
    """Копия Makefile с входами make monitoring, подставными docker и curl и реквизитами-заглушками."""
    project = tmp_path / "project"
    for name in ("models/catboost_model.cbm", "models/model_metadata.json",
                 "reports/drift/scenarios.json", "reports/drift/degradation_experiment.json",
                 "reports/quality/quality_experiment.json", "monitoring/prometheus.yml",
                 "monitoring/alertmanager.yml", "monitoring/rules/model_alerts.yml",
                 "monitoring/templates/telegram.tmpl", "monitoring/tests/model_alerts_test.yml"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).touch()
    (project / "monitoring/active_scenario.json").write_text('{"scenario": "S0"}\n')
    shutil.copy(config.PROJECT_ROOT / "Makefile", project)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    for name in ("telegram_bot_token", "telegram_chat_id"):
        (secrets / name).write_text("placeholder\n")
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    metrics = tmp_path / "metrics.txt"
    (bin_dir / "docker").write_text("#!/bin/sh\nexit 0\n")
    # Проверка готовности (-o /dev/null) молчит, запрос /metrics выводит подготовленный ответ.
    (bin_dir / "curl").write_text('#!/bin/sh\ncase " $* " in *" -o "*) exit 0 ;; esac\n'
                                  f'cat "{metrics}"\n')
    for path in (python, bin_dir / "docker", bin_dir / "curl"):
        path.chmod(0o755)

    def run(published):
        metrics.write_text("".join(f"# TYPE {name} gauge\n{METRICS[name]}\n" for name in published))
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
        return subprocess.run(["make", "-C", str(project), "monitoring", f"PY={python}",
                               f"ALERTMANAGER_SECRETS_DIR={secrets}", "WAIT_SECONDS=1"],
                              capture_output=True, text=True, env=env, timeout=60)

    return run


def test_monitoring_ready_when_all_f1_metrics_published(monitoring_project):
    result = monitoring_project(list(METRICS))
    assert result.returncode == 0, result.stderr
    assert STARTED in result.stdout
    assert all(line in result.stdout for line in METRICS.values())


@pytest.mark.parametrize("missing", ["ml_model_f1_score", "ml_model_f1_reference"])
def test_monitoring_not_ready_without_f1_metric(monitoring_project, missing):
    """Опубликованный порог без фактического F1 не считается успешным запуском."""
    result = monitoring_project([name for name in METRICS if name != missing])
    assert result.returncode != 0
    assert STARTED not in result.stdout
    assert f"не опубликованы метрики: {missing}" in result.stderr
