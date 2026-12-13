"""src.tasks — команды Makefile без оболочки: порядок этапов make all и остановка при ошибке,
строгая проверка SHA256SUMS, мониторинг без обучения с ограниченным ожиданием готовности,
остановка с сохранением томов, проверка конфигураций мониторинга с удалением временного
каталога при любом исходе.

Этапы make all проверяются в копии src/tasks.py с подставными модулями этапов, которые
записывают вызов и завершаются с ошибкой на модуле из FAIL_MODULE; модули проекта не
запускаются. Docker, promtool и amtool подменяются записью вызовов: реальные сервисы и
реквизиты Telegram не используются. Тесты с настоящими promtool и amtool выполняются, если
они есть в PATH или каталоге окружения. Тесты выполняются и в Windows, и в Linux; прерывание
сигналами проверяется только в POSIX.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import config, tasks

# Эталонный порядок этапов 2–8 make all по описанию задачи, независимо от tasks.STAGES:
# перестановка этапов в реализации обнаруживается сравнением фактических вызовов с ним.
STAGE_MODULES = ["src.prepare_data", "src.train", "src.verify_model", "src.generate_drift",
                 "src.monitor_drift", "src.evaluate_fairness", "src.quality_experiment"]
TRAINING = ("src.prepare_data", "src.train")
SUCCESS = "Полный цикл завершён"
DATASET = "default of credit card clients.xls"
STARTED = "Мониторинг запущен"
CONFIG_OK = ("  SUCCESS: 1 rule files found\n"
             " SUCCESS: prometheus.yml is valid prometheus config file syntax\n\n"
             "  SUCCESS: 2 rules found\n")
# Вывод promtool check config, когда шаблон rule_files не нашёл файлов: код возврата 0.
CONFIG_NO_RULES = " SUCCESS: prometheus.yml is valid prometheus config file syntax\n"
FAKE_STAGE = '''import json, os, sys
name = __spec__.name
with open(os.environ["CALLS_LOG"], "a", encoding="utf-8") as log:
    log.write(name + "\\n")
if os.environ.get("ARGS_LOG"):
    with open(os.environ["ARGS_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps([name, *sys.argv[1:]], ensure_ascii=False) + "\\n")
sys.exit(3 if os.environ.get("FAIL_MODULE") == name else 0)
'''


def write_dataset(raw, content=b"original dataset"):
    raw.mkdir(parents=True, exist_ok=True)
    (raw / DATASET).write_bytes(content)
    (raw / "SHA256SUMS").write_text(f"{hashlib.sha256(content).hexdigest()}  {DATASET}\n",
                                    encoding="utf-8")


def copy_project(root, monitoring=False):
    """Копия src/tasks.py с подставными модулями этапов и небольшим «датасетом»."""
    (root / "src").mkdir(parents=True)
    for name in ("__init__.py", "tasks.py"):
        shutil.copy(config.PROJECT_ROOT / "src" / name, root / "src" / name)
    for module in STAGE_MODULES:
        (root / "src" / f"{module.split('.')[1]}.py").write_text(FAKE_STAGE, encoding="utf-8")
    write_dataset(root / "data" / "raw")
    if monitoring:
        shutil.copytree(config.PROJECT_ROOT / "monitoring", root / "monitoring",
                        ignore=shutil.ignore_patterns("active_scenario.json"))
    return root


# Корень проекта с пробелами и кириллицей, как у рабочих областей в Windows.
PROJECT_DIR = Path("рабочая область БПМО", "ml-model-monitoring")


@pytest.fixture
def project(tmp_path):
    return copy_project(tmp_path / PROJECT_DIR)


def run_tasks(project, *args, env=None):
    log = project / "calls.log"
    (project / "args.log").unlink(missing_ok=True)
    result = subprocess.run([sys.executable, "-m", "src.tasks", *args], cwd=project,
                            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                            env={**os.environ, "PYTHONUTF8": "1", "CALLS_LOG": str(log),
                                 "ARGS_LOG": str(project / "args.log"), **(env or {})})
    return result, log.read_text(encoding="utf-8").split() if log.exists() else []


def stage_args(project):
    """Аргументы командной строки, с которыми запускались подставные модули этапов."""
    log = project / "args.log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return {name: args for name, *args in map(json.loads, lines)}


# --- make all и этапы -------------------------------------------------------------------------

def test_all_runs_stages_in_order(project):
    result, calls = run_tasks(project, "all")
    assert result.returncode == 0, result.stderr
    assert calls == STAGE_MODULES
    assert f"{DATASET}: OK" in result.stdout
    assert SUCCESS in result.stdout
    labels = [line.split("]")[0] for line in result.stdout.splitlines() if line.startswith("==> [")]
    assert labels == [f"==> [{number}/8" for number in range(1, 9)]


def test_all_stops_after_failed_stage(project):
    result, calls = run_tasks(project, "all", env={"FAIL_MODULE": "src.generate_drift"})
    assert result.returncode == 3
    assert calls == STAGE_MODULES[:STAGE_MODULES.index("src.generate_drift") + 1]
    assert "ОШИБКА [5/8]" in result.stderr and "кодом 3" in result.stderr
    assert "Следующие этапы не выполнялись" in result.stderr
    assert SUCCESS not in result.stdout


def test_all_does_not_start_when_dataset_changed(project):
    (project / "data/raw" / DATASET).write_bytes(b"not the original dataset")
    result, calls = run_tasks(project, "all")
    assert result.returncode == 1
    assert calls == []
    assert "исходный файл отсутствует или изменён" in result.stderr


def test_data_checks_dataset_and_prepares_only(project):
    result, calls = run_tasks(project, "data")
    assert result.returncode == 0, result.stderr
    assert calls == ["src.prepare_data"]
    assert f"{DATASET}: OK" in result.stdout


def test_stage_runs_single_module(project):
    result, calls = run_tasks(project, "stage", "fairness")
    assert result.returncode == 0, result.stderr
    assert calls == ["src.evaluate_fairness"]
    assert "[7/8] Fairness по полу" in result.stdout


def test_dataset_respects_raw_dir(project, tmp_path):
    raw = tmp_path / "другой каталог" / "raw"
    write_dataset(raw, b"changed")
    (raw / DATASET).write_bytes(b"changed again")
    result, _ = run_tasks(project, "dataset", env={"RAW_DIR": str(raw)})
    assert result.returncode == 1
    assert "контрольная сумма не совпадает" in result.stderr
    assert run_tasks(project, "dataset")[0].returncode == 0


def test_default_dataset_path_matches_config(monkeypatch):
    monkeypatch.delenv("RAW_DIR", raising=False)
    assert tasks.DATASET_FILE == config.RAW_DATA_PATH.name
    assert tasks.dataset_path() == config.RAW_DATA_PATH


@pytest.mark.parametrize("command", [["data"], ["all"], ["stage", "prepare"]])
@pytest.mark.parametrize("other_dir", [False, True])
def test_prepare_loads_checked_dataset(project, tmp_path, command, other_dir):
    """Этап 2 получает через --raw тот же файл, контрольную сумму которого проверил этап 1."""
    raw = project / "data" / "raw"
    env = None
    if other_dir:
        raw = tmp_path / "другой каталог" / "raw"
        write_dataset(raw, b"another dataset")
        env = {"RAW_DIR": str(raw)}
    result, calls = run_tasks(project, *command, env=env)
    assert result.returncode == 0, result.stderr
    assert "src.prepare_data" in calls
    args = stage_args(project)
    assert args["src.prepare_data"][0] == "--raw"
    assert Path(args["src.prepare_data"][1]).resolve() == (raw / DATASET).resolve()
    assert all(not rest for name, rest in args.items() if name != "src.prepare_data")


def test_data_rejects_sums_without_dataset(project, tmp_path):
    """SHA256SUMS в RAW_DIR без файла датасета: он не проверен, и этап 2 не запускается."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "other.xls").write_bytes(b"other")
    (raw / "SHA256SUMS").write_text(f"{hashlib.sha256(b'other').hexdigest()}  other.xls\n",
                                    encoding="utf-8")
    result, calls = run_tasks(project, "data", env={"RAW_DIR": str(raw)})
    assert result.returncode == 1
    assert calls == []
    assert f"{DATASET}: нет в" in result.stderr


@pytest.mark.parametrize("line, valid", [
    ("{digest}  {name}", True),
    ("{digest} *{name}", True),            # двоичный режим sha256sum
    ("{digest}  {name}\r", True),          # перенос строки Windows
    ("{digest_upper}  {name}", True),
    ("{digest}{name}", False),
    ("{digest}   ", False),
    ("{digest} {name}", False),
    ("{short}  {name}", False),
    ("", False),
], ids=["text", "binary", "crlf", "upper", "no-separator", "no-name", "one-space", "short", "empty"])
def test_checksum_line_format_is_strict(tmp_path, line, valid):
    """Как sha256sum --strict: строка неверного формата — ошибка, а не пропуск."""
    content = b"data"
    digest = hashlib.sha256(content).hexdigest()
    (tmp_path / "file name.bin").write_bytes(content)
    sums = tmp_path / "SHA256SUMS"
    sums.write_bytes((line.format(digest=digest, digest_upper=digest.upper(), short=digest[:63],
                                  name="file name.bin") + "\n").encode())
    if valid:
        assert tasks.verify_checksums(sums) == ["file name.bin: OK"]
    else:
        with pytest.raises(ValueError):
            tasks.verify_checksums(sums)


def _append(path, text):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text)


@pytest.mark.parametrize("change, message", [
    (lambda raw: (raw / DATASET).write_bytes(b"modified"), "не совпадает"),
    (lambda raw: (raw / DATASET).unlink(), "не читается"),
    (lambda raw: (raw / "SHA256SUMS").write_text("", encoding="utf-8"), "пуст"),
    (lambda raw: (raw / "SHA256SUMS").unlink(), "не читается"),
    (lambda raw: _append(raw / "SHA256SUMS", "garbage\n"), "неверный формат"),
], ids=["modified", "missing-file", "empty-sums", "missing-sums", "extra-bad-line"])
def test_checksum_errors(tmp_path, change, message):
    raw = tmp_path / "raw"
    write_dataset(raw)
    change(raw)
    with pytest.raises(ValueError, match=message):
        tasks.verify_checksums(raw / "SHA256SUMS")


def test_project_dataset_checksum():
    assert tasks.verify_checksums(config.RAW_DATA_PATH.parent / "SHA256SUMS") == [f"{DATASET}: OK"]


# --- Окружение Python -------------------------------------------------------------------------

@pytest.mark.parametrize("windows, expected", [(True, ("Scripts", "python.exe")),
                                               (False, ("bin", "python"))])
def test_venv_python_path(monkeypatch, windows, expected):
    monkeypatch.setattr(tasks, "WINDOWS", windows)
    assert tasks.venv_python(Path("env")).parts[-2:] == expected


def test_setup_requires_python_312(monkeypatch, capsys):
    monkeypatch.setattr(tasks, "sys", SimpleNamespace(version_info=(3, 13, 7, "final", 0),
                                                      executable="python3.13"))
    with pytest.raises(tasks.TaskError, match="нужен Python 3.12, найден 3.13.7"):
        tasks.setup(".venv-test")


# --- Мониторинг и остановка -------------------------------------------------------------------

class Recorder:
    """Подмена tasks.run: записывает команды; ответы — по подстроке команды."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or {}

    def __call__(self, command, *, env=None, capture=False, quiet=False):
        line = " ".join(str(part) for part in command)
        self.calls.append((line, env))
        for key, response in self.responses.items():
            if key in line:
                code, output = response(command) if callable(response) else response
                return subprocess.CompletedProcess(command, code, output)
        return subprocess.CompletedProcess(command, 0, "")

    def lines(self):
        return [line for line, _ in self.calls]

    def index(self, fragment):
        return next(i for i, line in enumerate(self.lines()) if fragment in line)


@pytest.fixture
def monitoring_project(tmp_path, monkeypatch):
    root = copy_project(tmp_path / PROJECT_DIR, monitoring=True)
    for name in tasks.MONITORING_INPUTS:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("{}", encoding="utf-8")
    (root / "monitoring/active_scenario.json").write_text('{"scenario": "S0"}\n', encoding="utf-8")
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    for name in tasks.SECRET_FILES:
        (secrets / name).write_text("placeholder\n", encoding="utf-8")
    monkeypatch.setattr(tasks, "ROOT", root)
    monkeypatch.setenv("ALERTMANAGER_SECRETS_DIR", str(secrets))
    monkeypatch.delenv("COMPOSE", raising=False)
    recorder = Recorder()
    monkeypatch.setattr(tasks, "run", recorder)
    return SimpleNamespace(root=root, secrets=secrets, recorder=recorder)


def test_monitoring_waits_with_bounded_readiness_check(monitoring_project, capsys):
    recorder = monitoring_project.recorder
    assert tasks.main(["monitoring", "--timeout", "7", "--request-timeout", "3"]) == 0
    assert STARTED in capsys.readouterr().out
    order = [recorder.index(step) for step in ("docker compose version", "docker info",
                                               "docker compose config -q", "docker compose up -d",
                                               "-m src.monitoring_check ready --timeout 7 "
                                               "--request-timeout 3")]
    assert order == sorted(order)
    assert not any(module in line for line in recorder.lines() for module in TRAINING)
    assert not any("metrics_exporter switch" in line for line in recorder.lines())
    up_env = recorder.calls[recorder.index("docker compose up -d")][1]
    assert up_env["ALERTMANAGER_SECRETS_DIR"] == str(monitoring_project.secrets)


def test_monitoring_fails_when_not_ready(monitoring_project, capsys):
    """Неготовность (срок истёк, нет F1, правил или цели) — ненулевой код и состояние сервисов."""
    recorder = monitoring_project.recorder
    recorder.responses["src.monitoring_check ready"] = (1, "")
    assert tasks.main(["monitoring"]) == 1
    captured = capsys.readouterr()
    assert STARTED not in captured.out
    assert "мониторинг не готов" in captured.err
    assert recorder.index("docker compose ps -a") > recorder.index("src.monitoring_check ready")


def test_monitoring_selects_s0_when_no_active_scenario(monitoring_project):
    (monitoring_project.root / "monitoring/active_scenario.json").unlink()
    recorder = monitoring_project.recorder
    assert tasks.main(["monitoring"]) == 0
    assert recorder.index("-m src.metrics_exporter switch S0") < recorder.index("compose up -d")


@pytest.mark.parametrize("breakage, message", [
    (lambda p: (p.root / "models/catboost_model.cbm").unlink(), "нет результатов make all"),
    (lambda p: shutil.rmtree(p.secrets), "каталог реквизитов Telegram"),
    (lambda p: (p.secrets / "telegram_chat_id").unlink(), "telegram_chat_id отсутствует или пуст"),
    (lambda p: (p.secrets / "telegram_bot_token").write_bytes(b""),
     "telegram_bot_token отсутствует или пуст"),
    (lambda p: p.recorder.responses.update({"compose version": (1, "")}), "Compose v2 не найден"),
    (lambda p: p.recorder.responses.update({"docker info": (1, "")}), "демон Docker недоступен"),
], ids=["no-model", "no-secrets-dir", "no-chat-id", "empty-token", "no-compose", "no-daemon"])
def test_monitoring_preconditions(monitoring_project, capsys, breakage, message):
    breakage(monitoring_project)
    assert tasks.main(["monitoring"]) == 1
    assert message in capsys.readouterr().err
    assert not any("up -d" in line for line in monitoring_project.recorder.lines())


@pytest.mark.parametrize("home, profile, expected", [
    ("/home/user", None, "/home/user/.config/ml-model-monitoring/alertmanager"),
    (None, "C:\\Users\\Пользователь БПМО",
     "C:\\Users\\Пользователь БПМО/.config/ml-model-monitoring/alertmanager"),
    ("/home/user", "C:\\Users\\other", "/home/user/.config/ml-model-monitoring/alertmanager"),
], ids=["linux-home", "windows-profile", "home-first"])
def test_default_secrets_dir_matches_compose(monkeypatch, home, profile, expected):
    """Каталог по умолчанию — та же строка, что подставляет docker-compose.yml
    (${HOME:-${USERPROFILE}}): команды docker compose без make получают то же подключение."""
    monkeypatch.delenv("ALERTMANAGER_SECRETS_DIR", raising=False)
    for name, value in (("HOME", home), ("USERPROFILE", profile)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert tasks.secrets_location() == expected
    assert tasks.compose_env()["ALERTMANAGER_SECRETS_DIR"] == expected
    monkeypatch.setenv("ALERTMANAGER_SECRETS_DIR", "D:\\секреты")
    assert tasks.compose_env()["ALERTMANAGER_SECRETS_DIR"] == "D:\\секреты"


def test_compose_default_secrets_dir_matches_tasks():
    compose = (config.PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert ("source: ${ALERTMANAGER_SECRETS_DIR:-${HOME:-${USERPROFILE}}"
            f"{tasks.SECRETS_SUFFIX}}}") in compose


def test_monitoring_and_stop_pass_same_default_secrets_dir(monitoring_project, monkeypatch):
    """Без ALERTMANAGER_SECRETS_DIR make monitoring и make stop передают Compose одну и ту же
    строку — ту, что Compose вычисляет сам для прямых команд."""
    home = monitoring_project.root.parent / "домашний каталог"
    location = str(home) + tasks.SECRETS_SUFFIX
    shutil.copytree(monitoring_project.secrets, location)
    monkeypatch.delenv("ALERTMANAGER_SECRETS_DIR")
    monkeypatch.setenv("HOME", str(home))
    assert tasks.main(["monitoring"]) == 0
    assert tasks.main(["stop"]) == 0
    passed = {env["ALERTMANAGER_SECRETS_DIR"] for line, env in monitoring_project.recorder.calls
              if env and "compose" in line}
    assert passed == {location}


@pytest.mark.skipif(os.name != "posix", reason="права POSIX применяются только в Linux")
def test_monitoring_makes_configs_readable_for_containers(monitoring_project):
    rules = monitoring_project.root / "monitoring/rules"
    for path in [rules, *rules.iterdir()]:
        path.chmod(0o700 if path.is_dir() else 0o600)
    assert tasks.main(["monitoring"]) == 0
    assert rules.stat().st_mode & 0o777 == 0o755
    assert all(path.stat().st_mode & 0o777 == 0o644 for path in rules.glob("*.yml"))


def test_stop_keeps_volumes(monitoring_project, capsys):
    recorder = monitoring_project.recorder
    assert tasks.main(["stop"]) == 0
    down = [line for line in recorder.lines() if " down" in line]
    assert down == ["docker compose down"]
    assert "docker compose ps -a" in recorder.lines()
    assert "тома prometheus-data и alertmanager-data сохранены" in capsys.readouterr().out


def test_compose_override(monkeypatch):
    monkeypatch.setenv("COMPOSE", "docker-compose --ansi never")
    assert tasks.compose_command() == ["docker-compose", "--ansi", "never"]


# --- Проверка конфигураций мониторинга --------------------------------------------------------

@pytest.fixture
def config_check(tmp_path, monkeypatch):
    """check-config с записью вызовов вместо promtool, amtool и docker.

    promtool и amtool при вызове сверяют временные копии конфигураций с файлами проекта:
    пути контейнера заменены, правила и шаблоны — копии проверяемого проекта.
    """
    root = copy_project(tmp_path / "project", monitoring=True)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(tasks, "ROOT", root)
    monkeypatch.setattr(tasks.tempfile, "tempdir", str(temp_root))
    monkeypatch.setenv("ALERTMANAGER_SECRETS_DIR", str(tmp_path / "missing-secrets"))
    monkeypatch.delenv("COMPOSE", raising=False)
    state = SimpleNamespace(root=root, temp_root=temp_root, output=CONFIG_OK, amtool_status=0,
                            used=set(), secrets_seen=[], local=True)

    def promtool_check(command):
        copy = Path(command[-1])
        state.used.add(copy.parent)
        text = copy.read_text(encoding="utf-8")
        assert "- rules/*.yml" in text and "/etc/prometheus" not in text
        assert _same_files(copy.parent / "rules", root / "monitoring/rules")
        return 0, state.output

    def amtool_check(command):
        copy = Path(command[-1])
        state.used.add(copy.parent)
        text = copy.read_text(encoding="utf-8")
        assert "- templates/*.tmpl" in text and "/etc/alertmanager/templates" not in text
        assert _same_files(copy.parent / "templates", root / "monitoring/templates")
        if state.amtool_status:
            return state.amtool_status, "amtool: подставная ошибка check-config\n"
        return 0, "SUCCESS\n"

    recorder = Recorder({"promtool check config": promtool_check,
                         "amtool check-config": amtool_check,
                         "promtool --version": (0, "promtool, version 3.13.5\n"),
                         "amtool --version": (0, "amtool, version 0.35.1\n")})
    original_call = recorder.__call__

    def compose(command, *, env=None, capture=False, quiet=False):
        line = " ".join(map(str, command))
        if "compose run" in line:
            secrets = Path(env["ALERTMANAGER_SECRETS_DIR"])
            state.secrets_seen.append((secrets, sorted(secrets.iterdir()) if secrets.is_dir()
                                       else None))
            state.used.add(secrets)
            if "check config" in line:
                return subprocess.CompletedProcess(command, 0, state.output)
        return original_call(command, env=env, capture=capture, quiet=quiet)

    monkeypatch.setattr(tasks, "run", compose)
    monkeypatch.setattr(tasks, "find_tool",
                        lambda variable, default: default if state.local else None)
    state.recorder = recorder
    return state


def _same_files(copy, original):
    names = sorted(path.name for path in original.iterdir())
    return (sorted(path.name for path in copy.iterdir()) == names
            and all((copy / n).read_bytes() == (original / n).read_bytes() for n in names))


def test_config_check_uses_copies_of_checked_project(config_check):
    assert tasks.main(["check-config"]) == 0
    lines = config_check.recorder.lines()
    assert "promtool test rules monitoring/tests/model_alerts_test.yml" in lines
    assert len(config_check.used) == 1
    assert list(config_check.temp_root.iterdir()) == []


def test_config_check_does_not_need_telegram_secrets(config_check, tmp_path):
    """Без локальных инструментов — образы Compose; вместо каталога реквизитов — пустой
    временный каталог, который затем удаляется; каталог реквизитов не создаётся."""
    config_check.local = False
    assert tasks.main(["check-config"]) == 0
    assert len(config_check.secrets_seen) == 3
    assert all(files == [] for _, files in config_check.secrets_seen)
    assert {secrets for secrets, _ in config_check.secrets_seen} == config_check.used
    stub = config_check.used.pop()
    assert stub.parent == config_check.temp_root and not stub.exists()
    assert not (tmp_path / "missing-secrets").exists()


@pytest.mark.parametrize("local", [True, False], ids=["local", "compose"])
def test_config_check_fails_when_rules_not_loaded(config_check, capsys, local):
    """Код 0 promtool check config без найденных правил не считается успехом."""
    config_check.local, config_check.output = local, CONFIG_NO_RULES
    assert tasks.main(["check-config"]) == 1
    assert "prometheus.yml не подключил правила" in capsys.readouterr().err
    assert list(config_check.temp_root.iterdir()) == []


def test_config_check_reports_amtool_error(config_check, capsys):
    config_check.amtool_status = 1
    assert tasks.main(["check-config"]) == 1
    err = capsys.readouterr().err
    assert "amtool: подставная ошибка check-config" in err
    assert "amtool check-config завершилась с кодом 1" in err
    assert "не подключил правила" not in err
    assert list(config_check.temp_root.iterdir()) == []


def test_config_check_without_tools_and_docker(config_check, capsys):
    config_check.local = False
    config_check.recorder.responses["docker info"] = (1, "")
    assert tasks.main(["check-config"]) == 1
    assert "нет promtool и amtool" in capsys.readouterr().err
    assert list(config_check.temp_root.iterdir()) == []


def test_config_check_cleans_up_when_interrupted(config_check):
    """Ctrl+C (KeyboardInterrupt) во время проверки: код 130, временный каталог удалён."""
    def interrupted(command):
        assert list(config_check.temp_root.iterdir())
        raise KeyboardInterrupt

    config_check.recorder.responses = {"promtool test rules": interrupted,
                                       **config_check.recorder.responses}
    assert tasks.main(["check-config"]) == 130
    assert list(config_check.temp_root.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="доставка SIGINT и SIGTERM группе процессов — "
                                              "POSIX; в Windows Ctrl+C проверяется тестом выше")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_config_check_cleans_up_when_signalled(tmp_path, sig):
    """Сигнал группе процессов (как Ctrl+C или остановка) во время проверки не оставляет
    временный каталог."""
    project = copy_project(tmp_path / "project", monitoring=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in (("promtool", '[ "$1" = "--version" ] && exit 0\nexec sleep 30\n'),
                       ("amtool", "exit 0\n")):
        (tools / name).write_text("#!/bin/sh\n" + body)
        (tools / name).chmod(0o755)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    process = subprocess.Popen([sys.executable, "-m", "src.tasks", "check-config"], cwd=project,
                               env={**os.environ, "TMPDIR": str(temp_root),
                                    "PROMTOOL": str(tools / "promtool"),
                                    "AMTOOL": str(tools / "amtool")},
                               start_new_session=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while not list(temp_root.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert list(temp_root.iterdir()), "проверка не создала временный каталог"
    time.sleep(0.3)
    os.killpg(process.pid, sig)
    assert process.wait(timeout=15) != 0
    assert list(temp_root.iterdir()) == []


TOOL_PATH = f"{tasks.venv_bin()}{os.pathsep}{os.environ.get('PATH', '')}"
REAL_TOOLS = [shutil.which(tool, path=TOOL_PATH) for tool in ("promtool", "amtool")]
real_tools = pytest.mark.skipif(not all(REAL_TOOLS),
                                reason="promtool и amtool не найдены в PATH и каталоге окружения")


@real_tools
def test_real_config_check_loads_two_rules(tmp_path):
    project = copy_project(tmp_path / "project", monitoring=True)
    result, _ = run_tasks(project, "check-config",
                          env={"PROMTOOL": REAL_TOOLS[0], "AMTOOL": REAL_TOOLS[1]})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SUCCESS: 1 rule files found" in result.stdout
    assert "SUCCESS: 2 rules found" in result.stdout


@real_tools
def test_real_config_check_rejects_unknown_field(tmp_path):
    project = copy_project(tmp_path / "project", monitoring=True)
    with (project / "monitoring/prometheus.yml").open("a", encoding="utf-8") as config_file:
        config_file.write("\nunknown_field: true\n")
    result, _ = run_tasks(project, "check-config",
                          env={"PROMTOOL": REAL_TOOLS[0], "AMTOOL": REAL_TOOLS[1]})
    assert result.returncode != 0
    assert "unknown_field" in result.stdout + result.stderr
