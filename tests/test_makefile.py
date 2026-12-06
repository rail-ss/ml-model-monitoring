"""Makefile: порядок этапов make all, остановка при ошибке, проверка датасета, мониторинг без
обучения, ограниченное ожидание готовности, проверка конфигураций мониторинга.

Вместо Python окружения подставляется исполняемый файл, который записывает вызванный модуль
и завершается с ошибкой на модуле из FAIL_MODULE. Модули проекта при этом не запускаются.
make monitoring и make check-monitoring-config проверяются в копии проекта во временном
каталоге с подставными python, docker, promtool и amtool: реальные сервисы, Docker и
реквизиты Telegram не используются. Тесты с настоящими promtool и amtool выполняются,
если они есть в PATH или .venv/bin.
"""

import os
import re
import shutil
import signal
import subprocess
import time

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


STARTED = "Мониторинг запущен"
CONFIG_OK = ("  SUCCESS: 1 rule files found\n"
             " SUCCESS: prometheus.yml is valid prometheus config file syntax\n\n"
             "  SUCCESS: 2 rules found\n")
# Вывод promtool check config, когда шаблон rule_files не нашёл файлов: код возврата 0.
CONFIG_NO_RULES = " SUCCESS: prometheus.yml is valid prometheus config file syntax\n"
TOOL_PATH = f"{config.PROJECT_ROOT / '.venv' / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
REAL_TOOLS = [shutil.which(tool, path=TOOL_PATH) for tool in ("promtool", "amtool")]
real_tools = pytest.mark.skipif(not all(REAL_TOOLS),
                                reason="promtool и amtool не найдены в PATH и .venv/bin")


def copy_project(tmp_path):
    """Копия Makefile и monitoring/: проверки не меняют права и файлы рабочего проекта."""
    project = tmp_path / "project"
    shutil.copytree(config.PROJECT_ROOT / "monitoring", project / "monitoring",
                    ignore=shutil.ignore_patterns("active_scenario.json"))
    shutil.copy(config.PROJECT_ROOT / "Makefile", project)
    return project


def fake_tool(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def run_make(project, *args, bin_dir=None, env=None):
    path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}" if bin_dir else os.environ["PATH"]
    return subprocess.run(["make", "-C", str(project), *args], capture_output=True, text=True,
                          env={**os.environ, **(env or {}), "PATH": path}, timeout=120)


@pytest.fixture
def monitoring_project(tmp_path):
    """make monitoring с подставными Python и docker и реквизитами-заглушками."""
    project = copy_project(tmp_path)
    for name in ("models/catboost_model.cbm", "models/model_metadata.json",
                 "reports/drift/scenarios.json", "reports/drift/degradation_experiment.json",
                 "reports/quality/quality_experiment.json"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).touch()
    (project / "monitoring/active_scenario.json").write_text('{"scenario": "S0"}\n')
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    for name in ("telegram_bot_token", "telegram_chat_id"):
        (secrets / name).write_text("placeholder\n")
    log = tmp_path / "calls.log"
    python = fake_tool(tmp_path / "python", f'echo "python $*" >> "{log}"\nexit "${{READY_STATUS:-0}}"\n')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_tool(bin_dir / "docker", f'echo "docker $*" >> "{log}"\nexit 0\n')

    def run(ready_status=0):
        result = run_make(project, "monitoring", f"PY={python}", f"ALERTMANAGER_SECRETS_DIR={secrets}",
                          "WAIT_SECONDS=7", "REQUEST_TIMEOUT=3", bin_dir=bin_dir,
                          env={"READY_STATUS": str(ready_status)})
        return result, log.read_text()

    return run


def test_monitoring_waits_with_bounded_readiness_check(monitoring_project):
    result, log = monitoring_project()
    assert result.returncode == 0, result.stderr
    assert STARTED in result.stdout
    assert "docker compose up -d" in log
    assert "python -m src.monitoring_check ready --timeout 7 --request-timeout 3" in log


def test_monitoring_fails_when_not_ready(monitoring_project):
    """Неготовность (срок истёк, нет F1, правил или цели) — ненулевой код и состояние сервисов."""
    result, log = monitoring_project(ready_status=1)
    assert result.returncode != 0
    assert STARTED not in result.stdout
    assert "мониторинг не готов" in result.stderr
    assert "docker compose ps -a" in log


@pytest.fixture
def config_check(tmp_path):
    """make check-monitoring-config с подставными promtool, amtool и docker.

    docker записывает аргументы и каталог реквизитов, видимый Compose; promtool — правила,
    подключённые во временной копии prometheus.yml. Для check config оба выводят CONFIG_OUTPUT.
    promtool и amtool записывают и временный каталог (tmp=), в котором проверяют копию.
    """
    project = copy_project(tmp_path)
    log = tmp_path / "calls.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_tool(bin_dir / "docker", f'''d="$ALERTMANAGER_SECRETS_DIR"
if [ -d "$d" ]; then n=$(ls -A "$d" | wc -l); else n=missing; fi
echo "docker $* | secrets=$d files=$n" >> "{log}"
case "$*" in *"check config"*) printf '%s' "$CONFIG_OUTPUT" ;; esac
exit 0
''')
    promtool = fake_tool(tmp_path / "promtool", f'''if [ "$1 $2" = "check config" ]; then
  echo "rule_files $(grep -A1 '^rule_files:' "$3" | tail -1 | tr -d ' ') -> $(readlink "$(dirname "$3")/rules") tmp=$(dirname "$3")" >> "{log}"
  printf '%s' "$CONFIG_OUTPUT"
fi
exit 0
''')
    # amtool: для check-config записывает шаблоны, подключённые во временной копии alertmanager.yml;
    # при AMTOOL_STATUS ≠ 0 выводит диагностику, как настоящий amtool при ошибке конфигурации.
    amtool = fake_tool(tmp_path / "amtool", f'''if [ "$1" = "check-config" ]; then
  echo "templates $(grep -A1 '^templates:' "$2" | tail -1 | tr -d ' ') -> $(readlink "$(dirname "$2")/templates") tmp=$(dirname "$2")" >> "{log}"
  [ "${{AMTOOL_STATUS:-0}}" = 0 ] || echo "amtool: подставная ошибка check-config" >&2
fi
exit "${{AMTOOL_STATUS:-0}}"
''')
    missing_secrets = tmp_path / "missing-secrets"
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()

    def run(output, local=True, amtool_status=0):
        tools = ([f"PROMTOOL={promtool}", f"AMTOOL={amtool}"] if local
                 else [f"PROMTOOL={tmp_path / 'absent' / 'promtool'}"])
        result = run_make(project, "check-monitoring-config", *tools,
                          f"ALERTMANAGER_SECRETS_DIR={missing_secrets}", bin_dir=bin_dir,
                          env={"CONFIG_OUTPUT": output, "TMPDIR": str(temp_root),
                               "AMTOOL_STATUS": str(amtool_status)})
        return result, log.read_text() if log.exists() else ""

    run.temp_root = temp_root
    return project, missing_secrets, run


def test_config_check_does_not_need_telegram_secrets(config_check):
    """Чистая машина без каталога реквизитов: amtool в Compose получает пустой временный каталог."""
    _, missing_secrets, run = config_check
    result, log = run(CONFIG_OK, local=False)
    assert result.returncode == 0, result.stderr
    amtool_runs = [line for line in log.splitlines() if "/bin/amtool" in line]
    assert len(amtool_runs) == 1 and "files=0" in amtool_runs[0]
    stub = amtool_runs[0].split("secrets=")[1].split()[0]
    assert stub != str(missing_secrets)
    assert not os.path.exists(stub), "временный каталог не удалён"
    assert not missing_secrets.exists()


def test_config_check_resolves_rules_of_checked_project(config_check):
    project, _, run = config_check
    result, log = run(CONFIG_OK)
    assert result.returncode == 0, result.stderr
    assert f"rule_files -rules/*.yml -> {(project / 'monitoring/rules').resolve()}" in log
    assert f"templates -templates/*.tmpl -> {(project / 'monitoring/templates').resolve()}" in log


@pytest.mark.parametrize("local", [True, False])
def test_config_check_fails_when_rules_not_loaded(config_check, local):
    """Код 0 promtool check config без найденных правил не считается успехом."""
    _, _, run = config_check
    result, _ = run(CONFIG_NO_RULES, local=local)
    assert result.returncode != 0
    assert "prometheus.yml не подключил правила" in result.stderr


@real_tools
def test_real_config_check_loads_two_rules(tmp_path):
    project = copy_project(tmp_path)
    result = run_make(project, "check-monitoring-config", f"PROMTOOL={REAL_TOOLS[0]}",
                      f"AMTOOL={REAL_TOOLS[1]}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SUCCESS: 1 rule files found" in result.stdout
    assert "SUCCESS: 2 rules found" in result.stdout


@real_tools
def test_real_config_check_rejects_unknown_field(tmp_path):
    project = copy_project(tmp_path)
    with (project / "monitoring/prometheus.yml").open("a") as config_file:
        config_file.write("\nunknown_field: true\n")
    result = run_make(project, "check-monitoring-config", f"PROMTOOL={REAL_TOOLS[0]}",
                      f"AMTOOL={REAL_TOOLS[1]}")
    assert result.returncode != 0
    assert "unknown_field" in result.stdout + result.stderr


@pytest.mark.parametrize("output, amtool_status, local", [
    (CONFIG_OK, 0, True), (CONFIG_NO_RULES, 0, True), (CONFIG_OK, 1, True),
    (CONFIG_OK, 0, False), (CONFIG_NO_RULES, 0, False),
])
def test_config_check_removes_temporary_directory(config_check, output, amtool_status, local):
    """Временный каталог (копии конфигураций или пустой каталог реквизитов) удаляется всегда.

    Каталог создаётся в TMPDIR и используется инструментами проверки, а ошибка вызвана
    предусмотренной причиной: иначе вариант прошёл бы и при постороннем отказе, например
    mktemp до создания каталога.
    """
    _, _, run = config_check
    result, log = run(output, local=local, amtool_status=amtool_status)
    assert (result.returncode == 0) == (output == CONFIG_OK and amtool_status == 0)
    # Каталог, в котором инструменты проверяли копии (локально) или который Compose получил
    # вместо каталога реквизитов.
    used = set(re.findall(r"(?:tmp=|compose run .* secrets=)(\S+)", log))
    assert len(used) == 1, log
    temp_dir = used.pop()
    assert os.path.dirname(temp_dir) == str(run.temp_root)
    assert not os.path.exists(temp_dir)
    assert list(run.temp_root.iterdir()) == []
    # promtool check config вызван: локально — с копией prometheus.yml, иначе — в Compose.
    assert ("rule_files " if local else "/bin/promtool prometheus check config") in log
    if output == CONFIG_NO_RULES:
        assert "prometheus.yml не подключил правила" in result.stderr
    if amtool_status:
        assert re.search(r"^templates .* tmp=", log, re.M), log
        assert "amtool: подставная ошибка check-config" in result.stderr
        assert "не подключил правила" not in result.stderr


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_config_check_cleans_up_when_interrupted(tmp_path, sig):
    """Прерывание группы процессов (как Ctrl+C) во время проверки не оставляет временный каталог."""
    project = copy_project(tmp_path)
    promtool = fake_tool(tmp_path / "promtool", '[ "$1" = "--version" ] && exit 0\nexec sleep 30\n')
    amtool = fake_tool(tmp_path / "amtool", "exit 0\n")
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    process = subprocess.Popen(["make", "-C", str(project), "check-monitoring-config",
                                f"PROMTOOL={promtool}", f"AMTOOL={amtool}"],
                               env={**os.environ, "TMPDIR": str(temp_root)}, start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while not list(temp_root.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert list(temp_root.iterdir()), "проверка не создала временный каталог"
    time.sleep(0.3)
    os.killpg(process.pid, sig)
    assert process.wait(timeout=15) != 0
    assert list(temp_root.iterdir()) == []
