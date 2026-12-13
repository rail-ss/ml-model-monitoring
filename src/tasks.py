"""Команды Makefile в Windows и Linux: python -m src.tasks КОМАНДА.

Makefile вызывает этот модуль простыми командами без возможностей оболочки, поэтому
рецепты одинаково выполняются в cmd.exe и sh. Модуль использует только стандартную
библиотеку: setup выполняется базовым интерпретатором до установки зависимостей. ML-логика
здесь не дублируется — этапы make all запускаются существующими модулями src/.

Пути и инструменты переопределяются переменными окружения (make передаёт в окружение
переменные, заданные в командной строке): RAW_DIR, VENV, PROMTOOL, AMTOOL, COMPOSE,
ALERTMANAGER_SECRETS_DIR.
"""

import argparse
import glob
import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
PYTHON_VERSION = (3, 12)

# Этапы make all: номер, описание, модуль. Этап 1 — проверка датасета (dataset).
STAGES = {
    "prepare": ("2/8", "Подготовка данных и выборки Train/Reference/Current", "src.prepare_data"),
    "train": ("3/8", "Кросс-валидация; обучение CatBoost; порог и метрики Reference", "src.train"),
    "verify": ("4/8", "Проверка сохранённой модели на Reference", "src.verify_model"),
    "drift": ("5/8", "Сценарии S0–S3", "src.generate_drift"),
    "evidently": ("6/8", "Мониторинг дрейфа Evidently", "src.monitor_drift"),
    "fairness": ("7/8", "Fairness по полу", "src.evaluate_fairness"),
    "quality": ("8/8", "Эксперименты F1 от PSI и графики", "src.quality_experiment"),
}

# Исходный датасет (имя как в src/config.py): этап 1 проверяет, а этап 2 загружает один и тот
# же файл из каталога RAW_DIR.
DATASET_FILE = "default of credit card clients.xls"

# Артефакты make all, без которых мониторинг не запускается.
MONITORING_INPUTS = ("models/catboost_model.cbm", "models/model_metadata.json",
                     "reports/drift/scenarios.json", "reports/drift/degradation_experiment.json",
                     "reports/quality/quality_experiment.json")
# Несекретные файлы, которые Prometheus и Alertmanager читают в контейнерах от nobody.
MONITORING_FILES = ("monitoring/prometheus.yml", "monitoring/alertmanager.yml",
                    "monitoring/rules/*.yml", "monitoring/templates/*.tmpl",
                    "monitoring/tests/*.yml")
MONITORING_DIRS = ("monitoring/rules", "monitoring/templates", "monitoring/tests")
SECRET_FILES = ("telegram_bot_token", "telegram_chat_id")
# promtool check config завершается с кодом 0 и без найденных правил, поэтому проверяется
# и вывод: prometheus.yml подключает один файл правил с двумя алертами.
RULE_FILES_FOUND = "SUCCESS: 1 rule files found"
RULES_FOUND = "SUCCESS: 2 rules found"
# Строка SHA256SUMS: хеш, пробел, признак режима (пробел или *) и имя файла.
CHECKSUM_LINE = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")

HELP = """Команды:
  make setup       создать окружение .venv (Python 3.12) и установить зависимости requirements.txt
  make all         полный цикл: данные, модель, сценарии S0–S3, Evidently, fairness, F1 от PSI
  make monitoring  запустить Prometheus, Alertmanager и экспортёр (нужны результаты make all)
  make test        pytest и проверки конфигураций Prometheus и Alertmanager (без реквизитов Telegram)
  make stop        остановить сервисы проекта (тома сохраняются)
Отдельные этапы: make dataset | data | train | verify | drift | evidently | fairness | quality
Сценарий экспортёра: make switch SCENARIO=S3 [INTENSITY=70]"""


class TaskError(Exception):
    """Ошибка команды: сообщение для пользователя и код завершения."""

    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def fail(message, code=1):
    raise TaskError(message, code)


# --- Окружение и внешние команды --------------------------------------------------------------

def venv_dir():
    return ROOT / os.environ.get("VENV", ".venv")


def venv_bin(venv=None):
    """Каталог исполняемых файлов окружения: Scripts в Windows, bin в Linux."""
    return Path(venv or venv_dir()) / ("Scripts" if WINDOWS else "bin")


def venv_python(venv=None):
    return venv_bin(venv) / ("python.exe" if WINDOWS else "python")


def compose_command():
    """docker compose или переопределение COMPOSE (например, «docker-compose»)."""
    value = os.environ.get("COMPOSE", "").strip()
    return shlex.split(value, posix=not WINDOWS) if value else ["docker", "compose"]


# Каталог реквизитов по умолчанию относительно домашнего каталога, как в docker-compose.yml.
SECRETS_SUFFIX = "/.config/ml-model-monitoring/alertmanager"


def secrets_location():
    """Каталог реквизитов Telegram строкой — та же, что подставляет docker-compose.yml:
    ALERTMANAGER_SECRETS_DIR, иначе ${HOME:-${USERPROFILE}} и SECRETS_SUFFIX. Поэтому команды
    docker compose без make (stop, start, exec, up) получают тот же путь и не пересоздают
    Alertmanager с другим подключением; в Windows HOME обычно не задан."""
    value = os.environ.get("ALERTMANAGER_SECRETS_DIR")
    if value:
        return value
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE") or str(Path.home())
    return home + SECRETS_SUFFIX


def secrets_dir():
    return Path(secrets_location())


def compose_env(secrets=None):
    return {**os.environ,
            "ALERTMANAGER_SECRETS_DIR": str(secrets) if secrets else secrets_location()}


def run(command, *, env=None, capture=False, quiet=False):
    """Запускает внешнюю команду в каталоге проекта; отсутствующая программа — код 127.

    Имя программы ищется через PATH (в Windows с расширениями PATHEXT: .exe, .cmd, .bat).
    """
    executable = shutil.which(command[0], path=(env or os.environ).get("PATH")) or command[0]
    output = subprocess.PIPE if capture else (subprocess.DEVNULL if quiet else None)
    try:
        return subprocess.run([executable, *command[1:]], cwd=ROOT, env=env, stdout=output,
                              stderr=subprocess.STDOUT if capture else output,
                              encoding="utf-8", errors="replace", check=False)
    except OSError as error:
        return subprocess.CompletedProcess(command, 127, f"{command[0]}: {error}\n")


def python_module(module, *args, env=None):
    return run([sys.executable, "-m", module, *args], env=env)


def docker_available():
    if run([*compose_command(), "version"], quiet=True).returncode != 0:
        return False
    return run(["docker", "info"], quiet=True).returncode == 0


def make_readable():
    """Права 644 и 755 на файлы и каталоги, которые контейнеры читают от nobody.

    В Linux каталог проекта подключается в контейнер с правами хоста. В Windows права
    POSIX не применяются: доступ к подключённым файлам определяет Docker Desktop.
    """
    if WINDOWS:
        return
    for pattern in MONITORING_FILES:
        for path in glob.glob(str(ROOT / pattern)):
            os.chmod(path, 0o644)
    for directory in MONITORING_DIRS:
        os.chmod(ROOT / directory, 0o755)


# --- setup ------------------------------------------------------------------------------------

def setup(venv):
    """Окружение Python 3.12 и зависимости requirements.txt; выполняется базовым Python."""
    found = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] != PYTHON_VERSION:
        hint = ("make setup PYTHON=\"py -3.12\" или путь к python.exe 3.12" if WINDOWS
                else "make setup PYTHON=/путь/к/python3.12")
        fail(f"ОШИБКА: нужен Python 3.12, найден {found} ({sys.executable}). "
             f"Установите CPython 3.12 с модулями venv и pip; другой интерпретатор: {hint}")
    venv = ROOT / venv
    python = venv_python(venv)
    version_check = "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
    if python.is_file() and run([str(python), "-c", version_check], quiet=True).returncode == 0:
        print(f"==> Используется существующее окружение {venv.name} ({python})")
    else:
        print(f"==> Создание окружения {venv.name} (Python {found})")
        if run([sys.executable, "-m", "venv", str(venv)]).returncode != 0:
            fail(f"ОШИБКА: окружение {venv} не создано")
    print("==> Установка зависимостей из requirements.txt")
    pip = [str(python), "-m", "pip", "--disable-pip-version-check"]
    if run([*pip, "install", "-q", "-r", "requirements.txt"]).returncode != 0:
        fail("ОШИБКА: зависимости из requirements.txt не установлены")
    if run([*pip, "check"]).returncode != 0:
        fail("ОШИБКА: pip check обнаружил несовместимые зависимости")
    print(f"Готово: окружение {venv.name}, Python {found}, зависимости установлены и согласованы.")


# --- make all и этапы -------------------------------------------------------------------------

def verify_checksums(sums_file):
    """Строгая проверка SHA256SUMS, как sha256sum --strict -c: каждая строка корректна,
    файл существует и его SHA-256 совпадает. Возвращает строки «имя: OK»."""
    try:
        lines = sums_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"{sums_file} не читается: {error}") from error
    if not lines:
        raise ValueError(f"{sums_file} пуст")
    results = []
    for number, line in enumerate(lines, 1):
        match = CHECKSUM_LINE.fullmatch(line.rstrip("\r"))
        if not match:
            raise ValueError(f"{sums_file}, строка {number}: неверный формат")
        expected, name = match.group(1).lower(), match.group(2)
        path = sums_file.parent / name
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
        except OSError as error:
            raise ValueError(f"{name}: файл не читается ({error.strerror or error})") from error
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}: контрольная сумма не совпадает")
        results.append(f"{name}: OK")
    return results


def raw_dir():
    return os.environ.get("RAW_DIR", "data/raw")


def dataset_path():
    """Файл датасета, который проверяет этап 1 и загружает этап 2."""
    return ROOT / raw_dir() / DATASET_FILE


def dataset():
    """Этап 1: исходный датасет хранится в Git; проверяются наличие и SHA-256 файла."""
    raw = raw_dir()
    sums = Path(raw, "SHA256SUMS").as_posix()
    print(f"\n==> [1/8] Проверка исходного датасета: {sums}")
    try:
        checked = verify_checksums(ROOT / raw / "SHA256SUMS")
        for line in checked:
            print(line)
        if f"{DATASET_FILE}: OK" not in checked:
            raise ValueError(f"{DATASET_FILE}: нет в {sums}")
    except ValueError as error:
        print(error, file=sys.stderr)
        fail(f"ОШИБКА [1/8]: исходный файл отсутствует или изменён. Восстановите его из Git: "
             f"git checkout -- {raw}")


def stage(name):
    number, title, module = STAGES[name]
    print(f"\n==> [{number}] {title}: python -m {module}", flush=True)
    args = ("--raw", str(dataset_path())) if name == "prepare" else ()
    code = python_module(module, *args).returncode
    if code != 0:
        fail(f"\nОШИБКА [{number}] {title}: python -m {module} завершился с кодом {code}. "
             f"Следующие этапы не выполнялись.", code)


def run_all():
    """Восемь этапов строго по очереди; ошибка этапа останавливает следующие."""
    dataset()
    for name in STAGES:
        stage(name)
    print("\nПолный цикл завершён: все 8 этапов выполнены без ошибок. "
          "Результаты — data/processed/, models/, reports/.")


# --- Тесты и проверка конфигураций мониторинга ------------------------------------------------

def tool_path():
    """PATH с каталогом окружения впереди: локальные promtool и amtool можно положить туда."""
    return f"{venv_bin()}{os.pathsep}{os.environ.get('PATH', '')}"


def find_tool(variable, default):
    return shutil.which(os.environ.get(variable) or default, path=tool_path())


def test():
    print("==> pytest", flush=True)
    code = python_module("pytest", "-q", "-ra", env={**os.environ, "PATH": tool_path()}).returncode
    if code != 0:
        fail("ОШИБКА: pytest завершился с ошибками", code)
    check_config()
    print("Тесты и проверки конфигураций мониторинга пройдены.")


def _checked(result, what):
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, end="", file=sys.stderr)
        fail(f"ОШИБКА: {what} завершилась с кодом {result.returncode}")
    if result.stdout:
        print(result.stdout, end="")
    return result.stdout or ""


def check_config():
    """prometheus.yml с правилами, тесты правил и конфигурация Alertmanager.

    Локальные promtool и amtool (PATH или каталог окружения) проверяют временные копии
    prometheus.yml и alertmanager.yml, где пути контейнера к правилам и шаблонам заменены
    копиями monitoring/rules и monitoring/templates этого проекта: иначе шаблоны не нашлись
    бы и не проверялись. Без них проверка выполняется образами Compose; реквизиты Telegram
    не нужны: вместо их каталога подключается пустой временный каталог. Временный каталог
    удаляется при любом исходе, в том числе при прерывании.
    """
    print("==> Проверка prometheus.yml с правилами, тестов правил и конфигурации Alertmanager",
          flush=True)
    promtool, amtool = find_tool("PROMTOOL", "promtool"), find_tool("AMTOOL", "amtool")
    env = {**os.environ, "PATH": tool_path()}
    with tempfile.TemporaryDirectory(prefix="ml-monitoring-config-") as temp:
        temp = Path(temp)
        if promtool and amtool:
            versions = [run([tool, "--version"], env=env, capture=True).stdout.splitlines()
                        for tool in (promtool, amtool)]
            print("Локальные " + " и ".join(lines[0] if lines else "?" for lines in versions))
            shutil.copytree(ROOT / "monitoring/rules", temp / "rules")
            (temp / "prometheus.yml").write_text(
                (ROOT / "monitoring/prometheus.yml").read_text(encoding="utf-8")
                .replace("/etc/prometheus/rules/", "rules/"), encoding="utf-8")
            config = _checked(run([promtool, "check", "config", str(temp / "prometheus.yml")],
                                  env=env, capture=True), "promtool check config")
            _checked(run([promtool, "test", "rules", "monitoring/tests/model_alerts_test.yml"],
                         env=env, capture=True), "promtool test rules")
            shutil.copytree(ROOT / "monitoring/templates", temp / "templates")
            if not list((temp / "templates").glob("*.tmpl")):
                fail("ОШИБКА: нет шаблонов monitoring/templates/*.tmpl.")
            (temp / "alertmanager.yml").write_text(
                (ROOT / "monitoring/alertmanager.yml").read_text(encoding="utf-8")
                .replace("/etc/alertmanager/templates/", "templates/"), encoding="utf-8")
            _checked(run([amtool, "check-config", str(temp / "alertmanager.yml")], env=env,
                         capture=True), "amtool check-config")
        elif docker_available():
            make_readable()
            compose, env = compose_command(), compose_env(temp)
            config = _checked(run([*compose, "run", "--rm", "--no-deps", "--entrypoint",
                                   "/bin/promtool", "prometheus", "check", "config",
                                   "/etc/prometheus/prometheus.yml"], env=env, capture=True),
                              "promtool check config")
            tests = f"{ROOT / 'monitoring' / 'tests'}:/etc/prometheus/tests:ro"
            _checked(run([*compose, "run", "--rm", "--no-deps", "-v", tests, "--entrypoint",
                          "/bin/promtool", "prometheus", "test", "rules",
                          "/etc/prometheus/tests/model_alerts_test.yml"], env=env, capture=True),
                     "promtool test rules")
            _checked(run([*compose, "run", "--rm", "--no-deps", "--entrypoint", "/bin/amtool",
                          "alertmanager", "check-config", "/etc/alertmanager/alertmanager.yml"],
                         env=env, capture=True), "amtool check-config")
        else:
            fail("ОШИБКА: конфигурации мониторинга не проверены — нет promtool и amtool в PATH "
                 "и в каталоге окружения, и недоступен Docker. Установите их или Docker "
                 "(README, «Тесты»).")
    if RULE_FILES_FOUND not in config or RULES_FOUND not in config:
        fail(f"ОШИБКА: prometheus.yml не подключил правила monitoring/rules: в выводе promtool "
             f"check config нет строк «{RULE_FILES_FOUND}» и «{RULES_FOUND}» (вывод — выше; "
             f"проверено с promtool 3.13.5).")


# --- Мониторинг -------------------------------------------------------------------------------

def monitoring(timeout, request_timeout):
    """Prometheus, Alertmanager и экспортёр на готовых результатах make all, без обучения."""
    missing = [name for name in MONITORING_INPUTS if not (ROOT / name).is_file()]
    if missing:
        fail(f"ОШИБКА: нет результатов make all: {' '.join(missing)}. Выполните make all.")
    secrets = secrets_dir()
    if not secrets.is_dir():
        fail(f"ОШИБКА: каталог реквизитов Telegram {secrets} не найден "
             f"(ALERTMANAGER_SECRETS_DIR). Подготовьте его по README, раздел «Telegram».")
    for name in SECRET_FILES:
        path = secrets / name
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"ОШИБКА: файл реквизитов {name} отсутствует или пуст (README, «Telegram»).")
    compose, env = compose_command(), compose_env()
    if run([*compose, "version"], quiet=True).returncode != 0:
        fail("ОШИБКА: Docker Compose v2 не найден.")
    if run(["docker", "info"], quiet=True).returncode != 0:
        fail("ОШИБКА: демон Docker недоступен.")
    make_readable()
    active = ROOT / "monitoring" / "active_scenario.json"
    if active.is_file():
        print(f"==> Активный сценарий сохранён: {active.read_text(encoding='utf-8').strip()}")
    elif python_module("src.metrics_exporter", "switch", "S0").returncode != 0:
        fail("ОШИБКА: сценарий S0 не выбран")
    if run([*compose, "config", "-q"], env=env).returncode != 0:
        fail("ОШИБКА: docker-compose.yml не прошёл проверку docker compose config")
    print("==> Запуск Prometheus, Alertmanager и экспортёра", flush=True)
    if run([*compose, "up", "-d"], env=env).returncode != 0:
        fail("ОШИБКА: сервисы не запущены (docker compose up -d)")
    # Готовность: /-/ready Prometheus и Alertmanager, три метрики F1 экспортёра, цель model в
    # состоянии up, оба правила загружены и F1 принят Prometheus — в пределах общего срока.
    ready = python_module("src.monitoring_check", "ready", "--timeout", timeout,
                          "--request-timeout", request_timeout)
    if ready.returncode != 0:
        print(f"ОШИБКА: мониторинг не готов. Журнал: {' '.join(compose)} logs --tail 50",
              file=sys.stderr, flush=True)
        run([*compose, "ps", "-a"], env=env)
        fail("", ready.returncode)
    print("Мониторинг запущен: Prometheus http://127.0.0.1:9090, Alertmanager "
          "http://127.0.0.1:9093, метрики http://127.0.0.1:8000/metrics")


def stop():
    """Остановка сервисов проекта; тома prometheus-data и alertmanager-data сохраняются."""
    compose, env = compose_command(), compose_env()
    if run([*compose, "version"], quiet=True).returncode != 0:
        fail("ОШИБКА: Docker Compose v2 не найден.")
    if run([*compose, "down"], env=env).returncode != 0:
        fail("ОШИБКА: docker compose down завершился с ошибкой")
    run([*compose, "ps", "-a"], env=env)
    print("Сервисы проекта остановлены; тома prometheus-data и alertmanager-data сохранены.")


# --- Командная строка -------------------------------------------------------------------------

def _terminate(signum, _frame):
    """SIGTERM завершает команду как исключение: временные каталоги удаляются, дочерний
    процесс завершается (subprocess.run). В Windows сигнал так не доставляется."""
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Команды Makefile проекта")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("help")
    commands.add_parser("setup").add_argument("--venv", default=".venv")
    commands.add_parser("dataset")
    commands.add_parser("data")
    commands.add_parser("stage").add_argument("name", choices=STAGES)
    commands.add_parser("all")
    commands.add_parser("test")
    commands.add_parser("check-config")
    monitoring_parser = commands.add_parser("monitoring")
    monitoring_parser.add_argument("--timeout", default="120")
    monitoring_parser.add_argument("--request-timeout", default="5")
    commands.add_parser("stop")
    args = parser.parse_args(argv)
    # Сообщения модуля и дочерних процессов выводятся в порядке событий и при выводе в make.
    sys.stdout.reconfigure(line_buffering=True)
    if not WINDOWS:
        signal.signal(signal.SIGTERM, _terminate)
    actions = {
        "help": lambda: print(HELP),
        "setup": lambda: setup(args.venv),
        "dataset": dataset,
        "data": lambda: (dataset(), stage("prepare")),
        "stage": lambda: stage(args.name),
        "all": run_all,
        "test": test,
        "check-config": check_config,
        "monitoring": lambda: monitoring(args.timeout, args.request_timeout),
        "stop": stop,
    }
    try:
        actions[args.command]()
    except TaskError as error:
        if str(error):
            print(error, file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
