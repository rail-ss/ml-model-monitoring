"""Проверка запущенного мониторинга: python -m src.monitoring_check.

ready — ждёт готовности стека в пределах общего срока. Каждая попытка целиком проверяет:
Prometheus и Alertmanager отвечают на /-/ready, экспортёр публикует три корректные метрики
F1, Prometheus опрашивает цель model (health = up) и загрузил оба правила алертов
(health = ok), принял текущие значения экспортёра (сценарий, интенсивность, F1 и порог
совпадают); затем читаются его активные алерты. Любое невыполненное условие — и готовность
сервисов тоже — делает попытку незасчитанной, и она повторяется до срока целиком, поэтому
успех не опирается на условия, проверенные в прежней попытке. Выводимые сведения и решение
о норме относятся к засчитанной попытке; её запросы последовательны, поэтому согласованность
проверяется, но атомарности наблюдений нет. С --healthy дополнительно требуется норма:
F1 не ниже порога и ни одного алерта проекта в Pending или Firing.

alert NAME --state firing|inactive — ждёт состояния алерта. Каждая попытка проверяет, что
оба правила загружены и вычисляются (health = ok): при ошибке правила Prometheus не
обновляет его алерты, и их отсутствие или Firing не отражают текущих данных. firing —
экземпляр алерта в Firing в Prometheus, и в Alertmanager активен (уведомление не подавлено)
экземпляр с теми же метками: экземпляры сопоставляются по полному набору меток. С --scenario
каждая попытка также читает /metrics экспортёра: он должен публиковать этот сценарий, а
подтверждённый экземпляр — иметь его текущие scenario и intensity. Поэтому алерт прежнего
уровня S3 не подтверждает текущий, даже пока обе системы ещё показывают прежний экземпляр;
при недоступном экспортёре или некорректных метриках подтверждения нет. inactive и
ModelMetricsUnavailable экспортёр не читают. Без --scenario засчитывается любой экземпляр
алерта, совпадающий в обеих системах. inactive — экземпляров
алерта нет ни в Prometheus, ни в Alertmanager, в том числе подавленных (silence, inhibit)
или ещё не обработанных. Завершение алерта не означает восстановления (ModelF1Degradation
завершается и при исчезновении F1), поэтому восстановление подтверждает ready --healthy.

Ответы проверяются строго: недоступный API, отсутствующие поля, неизвестные состояния
алертов, нечисловые, бесконечные и выходящие за [0, 1] F1 и порог, метки не по контракту
экспортёра, лишние и повторяющиеся ряды считаются ошибкой, а не завершением алерта или
нормой: ожидание продолжается до срока и завершается ошибкой.

Каждый запрос ограничен целиком — соединение, заголовки и тело, включая медленную
передачу, — тайм-аутом --request-timeout и остатком общего срока --timeout, который
пересчитывается перед каждым запросом. По тайм-ауту сокет запроса закрывается и при
HTTP/1.0 или Connection: close, поэтому чтение прекращается, а повторно соединение не
открывается и запрос не отправляется. После срока новые запросы не начинаются, а результат,
полученный после срока, не засчитывается. Системное разрешение имени (getaddrinfo) прервать
нельзя: команда завершается в срок, но поток, ожидающий разрешения, остаётся до его конца;
пока он не завершился, новые запросы к тому же адресу не начинаются, поэтому такие потоки
не накапливаются. Для адресов-IP, как по умолчанию, разрешения имени нет. Запросы идут
напрямую, без прокси из переменных окружения. Модуль использует только стандартную
библиотеку и не читает реквизиты Telegram.
"""

import argparse
import http.client
import json
import math
import re
import socket
import sys
import threading
import time
import urllib.parse
from collections import namedtuple

from src import config

PROMETHEUS_URL = "http://127.0.0.1:9090"
ALERTMANAGER_URL = "http://127.0.0.1:9093"
EXPORTER_URL = f"http://127.0.0.1:{config.EXPORTER_PORT}"
# Имена и метки метрик экспортёра (src.metrics_exporter) и правил monitoring/rules/model_alerts.yml.
F1_METRICS = ("ml_model_f1_score", "ml_model_f1_reference", "ml_model_f1_threshold")
SCORE_METRIC, REFERENCE_METRIC, THRESHOLD_METRIC = F1_METRICS
SCORE_LABELS = ("scenario", "intensity")
# Метка intensity у S3 по контракту экспортёра: целые проценты 0–100 без ведущих нулей.
S3_INTENSITIES = frozenset(str(percent) for percent in range(101))
# Метки, которые Prometheus добавляет к рядам цели.
TARGET_LABELS = ("__name__", "job", "instance")
EXPECTED_ALERTS = ("ModelF1Degradation", "ModelMetricsUnavailable")
# Состояния активных алертов в /api/v1/alerts Prometheus и /api/v2/alerts Alertmanager.
PROMETHEUS_STATES = ("pending", "firing")
ALERTMANAGER_STATES = ("active", "suppressed", "unprocessed")
MODEL_JOB = "model"
READY_TIMEOUT = 120.0
ALERT_TIMEOUT = 180.0
REQUEST_TIMEOUT = 5.0
POLL_SECONDS = 2.0
# Ожидание завершения рабочего потока после закрытия его соединения.
ABORT_JOIN_SECONDS = 0.1
MAX_BODY_BYTES = 4 * 1024 * 1024
# Значение экспортёра и Prometheus передаётся текстом без потери точности; допуск — на округление.
VALUE_TOLERANCE = 1e-9
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
METRIC_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
SAMPLE = re.compile(r"(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^{}]*)\})?"
                    r"[ \t]+(?P<value>\S+)(?:[ \t]+-?\d+)?[ \t]*")
LABEL = re.compile(r'[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\\n]|\\.)*)"[ \t]*(,|$)')

F1State = namedtuple("F1State", "scenario intensity f1 threshold")


class CheckError(RuntimeError):
    """Проверка пока не пройдена; текст — причина для пользователя."""


class DeadlineExpired(CheckError):
    """Общий срок исчерпан до начала очередного запроса."""


class Deadline:
    """Общий срок ожидания; тайм-аут каждого запроса не выходит за его пределы."""

    def __init__(self, seconds, request_timeout=REQUEST_TIMEOUT):
        self.seconds = seconds
        self.started = time.monotonic()
        self.end = self.started + seconds
        self.request_timeout = request_timeout

    def remaining(self):
        return max(0.0, self.end - time.monotonic())

    def elapsed(self):
        return time.monotonic() - self.started

    def expired(self):
        return self.remaining() <= 0

    def request(self):
        """Тайм-аут очередного запроса по остатку срока; после срока запрос не начинается."""
        remaining = self.remaining()
        if remaining <= 0:
            raise DeadlineExpired("общий срок исчерпан, новый запрос не начат")
        return min(self.request_timeout, remaining)


class _OneShotConnection(http.client.HTTPConnection):
    """Соединение одного запроса: после закрытия повторно не открывается.

    http.client открывает соединение заново, если request() вызван после close(), — так
    отменённый рабочий поток отправил бы новый запрос. Отмена (aborted) запрещает и первое
    открытие, если поток до него ещё не дошёл.
    """

    def __init__(self, *args, aborted, **kwargs):
        super().__init__(*args, **kwargs)
        self._aborted = aborted
        self._opened = False

    def connect(self):
        if self._opened or self._aborted.is_set():
            raise http.client.NotConnected("соединение запроса закрыто или запрос отменён")
        self._opened = True
        super().connect()


# Рабочие потоки, не завершившиеся после отмены до установки соединения (зависшее разрешение
# имени): по адресу (хост, порт). Пока поток жив, новый запрос к этому адресу не начинается.
_stalled = {}
_stalled_lock = threading.Lock()


def _abort(sock, connection):
    """Прерывает чтение в рабочем потоке: завершает соединение на сокете запроса.

    Сокет передаётся отдельно: при HTTP/1.0 или Connection: close http.client отдаёт его
    объекту ответа и обнуляет connection.sock, а закрытие соединения тогда не прерывает
    чтение тела. shutdown действует на сам сокет, пока его использует объект ответа.
    """
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    connection.close()


def http_get(url, timeout):
    """GET с ограничением времени всего запроса: соединение, заголовки и тело.

    Тайм-аут сокета действует на каждую операцию чтения отдельно, и ответ, передаваемый
    по байту, продлевал бы запрос без ограничения. Поэтому запрос выполняется в рабочем
    потоке, а по истечении timeout сокет запроса завершается (shutdown), в том числе когда
    он уже передан объекту ответа, и чтение прекращается. Отменённый поток не открывает
    соединение повторно и не отправляет запрос (_OneShotConnection). Установка TCP-соединения
    ограничена тайм-аутом сокета; поток, зависший в разрешении имени, прервать нельзя —
    до его завершения запросы к тому же адресу не начинаются (_stalled). Ответ и
    соединение закрываются в рабочем потоке при любом исходе.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise CheckError(f"{url}: поддерживаются только адреса http://хост:порт")
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    address = (parts.hostname, parts.port or 80)
    with _stalled_lock:
        stalled = _stalled.get(address)
        if stalled is not None and stalled.is_alive():
            raise CheckError(f"{url}: предыдущий запрос к {address[0]}:{address[1]} ещё "
                             f"устанавливает соединение (разрешение имени не завершено); "
                             f"новый запрос не начат")
        _stalled.pop(address, None)
    aborted = threading.Event()
    connection = _OneShotConnection(*address, timeout=timeout, aborted=aborted)
    outcome = {}
    lock = threading.Lock()
    opened = {}  # сокет запроса: connection.sock может обнулиться при передаче ответу

    def run():
        response = None
        try:
            connection.connect()
            with lock:
                if aborted.is_set():
                    return
                opened["sock"] = connection.sock
            connection.request("GET", target)
            response = connection.getresponse()
            outcome["response"] = response.status, response.read(MAX_BODY_BYTES + 1)
        except Exception as error:  # передаётся вызывающему потоку
            outcome["error"] = error
        finally:
            if response is not None:
                response.close()
            connection.close()

    worker = threading.Thread(target=run, name="monitoring-check-http", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        with lock:
            aborted.set()
            connected = "sock" in opened
            _abort(opened.get("sock"), connection)
        worker.join(ABORT_JOIN_SECONDS)
        if worker.is_alive() and not connected:
            with _stalled_lock:
                _stalled[address] = worker
        raise CheckError(f"{url}: ответ не получен за {timeout:.1f} с")
    connection.close()
    error = outcome.get("error")
    if isinstance(error, TimeoutError):
        raise CheckError(f"{url}: ответ не получен за {timeout:.1f} с")
    if isinstance(error, (OSError, http.client.HTTPException)):
        raise CheckError(f"{url}: недоступен ({error or type(error).__name__})")
    if error is not None:
        raise error
    status, body = outcome["response"]
    if len(body) > MAX_BODY_BYTES:
        raise CheckError(f"{url}: ответ больше {MAX_BODY_BYTES} байт")
    if not 200 <= status < 300:
        raise CheckError(f"{url}: HTTP {status}")
    return body.decode("utf-8", errors="replace")


def get(url, deadline):
    """Запрос с тайм-аутом, пересчитанным по остатку общего срока непосредственно перед ним."""
    return http_get(url, deadline.request())


def _json(url, deadline):
    try:
        return json.loads(get(url, deadline))
    except json.JSONDecodeError:
        raise CheckError(f"{url}: ответ не JSON") from None


def _dicts(value, url, what):
    """Список объектов из ответа API; иной формат — ошибка, а не пустой результат."""
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise CheckError(f"{url}: неожиданный формат ответа ({what})")
    return value


def api_data(url, deadline):
    """Объект data ответа API Prometheus со status = success."""
    payload = _json(url, deadline)
    if not isinstance(payload, dict) or payload.get("status") != "success":
        status = payload.get("status") if isinstance(payload, dict) else "?"
        raise CheckError(f"{url}: status = {status}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise CheckError(f"{url}: неожиданный формат ответа (data)")
    return data


def _field(data, key, url):
    """Обязательный список объектов data[key]; отсутствие поля — ошибка ответа."""
    if key not in data:
        raise CheckError(f"{url}: в ответе нет поля {key}")
    return _dicts(data[key], url, key)


def _labels(item, url, field="labels"):
    """Метки объекта ответа: словарь строк; иной формат — ошибка ответа."""
    labels = item.get(field)
    if not isinstance(labels, dict) or not all(isinstance(key, str) and isinstance(value, str)
                                               for key, value in labels.items()):
        raise CheckError(f"{url}: неожиданный формат ответа ({field})")
    return labels


def _url(base, path, **query):
    url = base.rstrip("/") + path
    return f"{url}?{urllib.parse.urlencode(query)}" if query else url


def _unit(text, what):
    """F1 или порог: конечное число из [0, 1] в текстовой записи Prometheus."""
    if not isinstance(text, str) or not NUMBER.fullmatch(text):
        raise CheckError(f"{what}: значение {text!r} не является конечным числом")
    value = float(text)
    if not 0 <= value <= 1:
        raise CheckError(f"{what}: значение {text} вне диапазона [0, 1]")
    return value


def scenario_labels(labels, what, extra=()):
    """Метки scenario и intensity по контракту экспортёра: (сценарий, интенсивность).

    Интенсивность задана только у S3 — целое число процентов от 0 до 100 в записи str(int):
    уровни config.QUALITY_S3_INTENSITIES или доля основного S3 из src.generate_drift
    (--corruption-rate 0.25 даёт "25"); у S0–S2 она пустая. extra — служебные метки,
    которые добавляет Prometheus.
    """
    unexpected = sorted(set(labels) - set(SCORE_LABELS) - set(extra))
    if unexpected or any(name not in labels for name in SCORE_LABELS):
        raise CheckError(f"{what}: метки {sorted(labels)}, ожидаются {', '.join(SCORE_LABELS)}")
    scenario, intensity = labels["scenario"], labels["intensity"]
    if scenario not in config.EXPORTER_SCENARIOS:
        raise CheckError(f"{what}: неизвестный сценарий {scenario!r}")
    allowed = S3_INTENSITIES if scenario == "S3" else {""}
    if intensity not in allowed:
        raise CheckError(f"{what}: интенсивность {intensity!r} недопустима для сценария {scenario}")
    return scenario, intensity


# --- Экспортёр --------------------------------------------------------------------------------

def _sample_labels(text, what):
    labels, position = {}, 0
    while position < len(text):
        match = LABEL.match(text, position)
        if not match or match.end() == position:
            raise CheckError(f"{what}: некорректные метки {{{text}}}")
        if match[1] in labels:
            raise CheckError(f"{what}: метка {match[1]} повторяется")
        labels[match[1]] = match[2]
        position = match.end()
        if not match[3] and position < len(text):
            raise CheckError(f"{what}: некорректные метки {{{text}}}")
    return labels


def parse_exposition(text, url):
    """Образцы трёх метрик F1 из текстового формата Prometheus: {имя: [(метки, число, строка)]}.

    Строка метрики F1, которую не удаётся разобрать, — ошибка, а не пропуск.
    """
    samples = {name: [] for name in F1_METRICS}
    for line in text.splitlines():
        name = METRIC_NAME.match(line)
        if line.startswith("#") or not name or name.group() not in samples:
            continue
        match = SAMPLE.fullmatch(line)
        what = f"экспортёр {url}: {name.group()}"
        if not match or match["name"] != name.group():
            raise CheckError(f"{what}: некорректная строка {line[:120]!r}")
        labels = _sample_labels(match["labels"] or "", what)
        samples[name.group()].append((labels, _unit(match["value"], what), line))
    return samples


def exporter_metrics(base, deadline):
    """Значения экспортёра: F1State и строки трёх метрик для вывода.

    Порог публикуется всегда, F1 — только при успешном расчёте. Каждая метрика — ровно один
    ряд; у F1 метки scenario и intensity по контракту, у эталонного F1 и порога меток нет.
    """
    url = _url(base, "/metrics")
    samples = parse_exposition(get(url, deadline), url)
    missing = [name for name, found in samples.items() if not found]
    if missing:
        raise CheckError(f"экспортёр {url} отвечает, но не опубликованы метрики: "
                         f"{', '.join(missing)}; причина — в журнале model-exporter")
    repeated = [name for name, found in samples.items() if len(found) > 1]
    if repeated:
        raise CheckError(f"экспортёр {url}: несколько рядов {', '.join(repeated)}, ожидается один")
    for name in (REFERENCE_METRIC, THRESHOLD_METRIC):
        if samples[name][0][0]:
            raise CheckError(f"экспортёр {url}: у {name} не ожидаются метки "
                             f"{sorted(samples[name][0][0])}")
    labels, f1, _ = samples[SCORE_METRIC][0]
    scenario, intensity = scenario_labels(labels, f"экспортёр {url}: {SCORE_METRIC}")
    state = F1State(scenario, intensity, f1, samples[THRESHOLD_METRIC][0][1])
    return state, [found[0][2] for found in samples.values()]


# --- Prometheus и Alertmanager ----------------------------------------------------------------

def check_ready_endpoint(base, name, deadline):
    get(_url(base, "/-/ready"), deadline)
    return f"{name} {base}/-/ready — готов"


def check_targets(base, deadline):
    url = _url(base, "/api/v1/targets", state="active")
    targets = [t for t in _field(api_data(url, deadline), "activeTargets", url)
               if _labels(t, url).get("job") == MODEL_JOB]
    if not targets:
        raise CheckError(f"в Prometheus нет цели job=\"{MODEL_JOB}\"")
    down = [t for t in targets if t.get("health") != "up"]
    if down:
        details = "; ".join(f"{t.get('scrapeUrl')}: {t.get('health')} {t.get('lastError') or ''}".strip()
                            for t in down)
        raise CheckError(f"цель job=\"{MODEL_JOB}\" не опрашивается: {details}")
    return f"Prometheus: цель job=\"{MODEL_JOB}\" — up"


def check_rules(base, deadline):
    url = _url(base, "/api/v1/rules", type="alert")
    rules = {rule.get("name"): rule for group in _field(api_data(url, deadline), "groups", url)
             for rule in _field(group, "rules", url)}
    missing = [name for name in EXPECTED_ALERTS if name not in rules]
    if missing:
        raise CheckError(f"Prometheus не загрузил правила: {', '.join(missing)}")
    unhealthy = [f"{name}: {rules[name].get('health')} {rules[name].get('lastError') or ''}".strip()
                 for name in EXPECTED_ALERTS if rules[name].get("health") != "ok"]
    if unhealthy:
        raise CheckError(f"правила ещё не вычислены или с ошибкой: {'; '.join(unhealthy)}")
    return f"Prometheus: правила {', '.join(EXPECTED_ALERTS)} загружены, health = ok"


def query(base, metric, deadline):
    """Мгновенные значения ряда metric цели model: [(метки, число из [0, 1])]."""
    url = _url(base, "/api/v1/query", query=f'{metric}{{job="{MODEL_JOB}"}}')
    data = api_data(url, deadline)
    if data.get("resultType") != "vector":
        raise CheckError(f"{url}: resultType = {data.get('resultType')}, ожидается vector")
    samples = []
    for item in _field(data, "result", url):
        labels, value = _labels(item, url, "metric"), item.get("value")
        if not isinstance(value, list) or len(value) != 2:
            raise CheckError(f"{url}: неожиданный формат значения")
        if labels.get("job") != MODEL_JOB or labels.get("__name__", metric) != metric:
            raise CheckError(f"{url}: ряд {labels} не относится к {metric} цели {MODEL_JOB}")
        samples.append((labels, _unit(value[1], f"Prometheus: {metric}")))
    return samples


def prometheus_f1(base, deadline):
    """Ряд F1 и порог, принятые самим Prometheus: ровно по одному ряду, метки по контракту."""
    score = query(base, SCORE_METRIC, deadline)
    threshold = query(base, THRESHOLD_METRIC, deadline)
    absent = [name for name, result in ((SCORE_METRIC, score), (THRESHOLD_METRIC, threshold))
              if not result]
    if absent:
        raise CheckError(f"Prometheus ещё не принял ряды: {', '.join(absent)}")
    for name, result in ((SCORE_METRIC, score), (THRESHOLD_METRIC, threshold)):
        if len(result) != 1:
            raise CheckError(f"в Prometheus {len(result)} рядов {name}, ожидается один")
    (labels, f1), (threshold_labels, threshold_value) = score[0], threshold[0]
    # Prometheus не хранит метки с пустым значением: intensity="" у S0–S2 в ответе отсутствует.
    labels = {"intensity": "", **labels}
    scenario, intensity = scenario_labels(labels, f"Prometheus: {SCORE_METRIC}", TARGET_LABELS)
    extra = sorted(set(threshold_labels) - set(TARGET_LABELS))
    if extra:
        raise CheckError(f"Prometheus: у {THRESHOLD_METRIC} лишние метки {extra}")
    return F1State(scenario, intensity, f1, threshold_value)


def _scenario_matches(labels, scenario, url):
    """Фильтр по сценарию: у алерта ModelF1Degradation метка scenario обязательна."""
    if scenario is None:
        return True
    if labels.get("alertname") == EXPECTED_ALERTS[0] \
            and labels.get("scenario") not in config.EXPORTER_SCENARIOS:
        raise CheckError(f"{url}: у алерта {labels.get('alertname')} нет корректной метки scenario")
    return labels.get("scenario") == scenario


def prometheus_alerts(base, deadline):
    """Активные алерты Prometheus: [(метки, pending|firing)]; иное состояние — ошибка."""
    url = _url(base, "/api/v1/alerts")
    alerts = []
    for item in _field(api_data(url, deadline), "alerts", url):
        labels, state = _labels(item, url), item.get("state")
        if not isinstance(labels.get("alertname"), str):
            raise CheckError(f"{url}: у алерта нет метки alertname")
        if state not in PROMETHEUS_STATES:
            raise CheckError(f"{url}: неизвестное состояние алерта {labels['alertname']}: {state!r}")
        alerts.append((labels, state))
    return alerts


def project_alerts(alerts):
    """Алерты проекта в Pending или Firing: «имя (состояние)»."""
    return [f"{labels['alertname']} ({state})" for labels, state in alerts
            if labels["alertname"] in EXPECTED_ALERTS]


def alertmanager_alerts(base, name, deadline, scenario=None):
    """Незавершённые экземпляры алерта name в Alertmanager: [(метки, состояние)].

    Запрашиваются все незавершённые алерты: active — уведомление отправляется, suppressed —
    подавлено silence или inhibit, unprocessed — ещё не обработан. Иное состояние или
    алерт без status — ошибка ответа, а не отсутствие алерта.
    """
    url = _url(base, "/api/v2/alerts", active="true", silenced="true", inhibited="true",
               unprocessed="true")
    alerts = []
    for item in _dicts(_json(url, deadline), url, "alerts"):
        labels, status = _labels(item, url), item.get("status")
        state = status.get("state") if isinstance(status, dict) else None
        if not isinstance(labels.get("alertname"), str) or state not in ALERTMANAGER_STATES:
            raise CheckError(f"{url}: неожиданный формат алерта {labels.get('alertname')} "
                             f"(status.state = {state!r})")
        if labels["alertname"] == name and _scenario_matches(labels, scenario, url):
            alerts.append((labels, state))
    return alerts


# --- Ожидание ---------------------------------------------------------------------------------

def wait(deadline, step, describe):
    """Повторяет step до успеха или истечения срока; при истечении — последняя причина.

    Результат, полученный уже после срока, не засчитывается. Ошибка попытки, прерванной
    истечением срока (например, тайм-аут запроса, начатого с остатком в доли секунды), не
    заменяет причину, уже установленную полной попыткой.
    """
    reason = None
    while True:
        try:
            result = step(deadline)
        except DeadlineExpired as error:
            reason = reason or str(error)
        except CheckError as error:
            if not (reason and deadline.expired()):
                reason = str(error)
        else:
            if not deadline.expired():
                return result
            reason = "результат получен после истечения общего срока"
        if deadline.expired():
            raise CheckError(f"проверка «{describe}» не пройдена за {deadline.seconds:g} с: {reason}")
        time.sleep(min(POLL_SECONDS, deadline.remaining()))


def describe_f1(state):
    intensity = f", интенсивность {state.intensity}%" if state.intensity else ""
    return (f"Prometheus: F1 = {state.f1:.4f} (сценарий {state.scenario}{intensity}), "
            f"порог = {state.threshold:.4f}")


def observe(args, deadline):
    """Одна попытка ready: все условия готовности, затем F1, порог и алерты Prometheus.

    Готовность Prometheus и Alertmanager, цель и правила проверяются в каждой попытке, а не
    один раз до ожидания F1: иначе отказ сервиса или ошибка правила, возникшие во время
    ожидания, не мешали бы подтверждению. Попытка засчитывается, только если все условия
    выполнены и Prometheus принял текущие значения экспортёра; вывод и решение о норме
    строятся по ней, без последующих запросов.
    """
    status = [check_ready_endpoint(args.prometheus_url, "Prometheus", deadline),
              check_ready_endpoint(args.alertmanager_url, "Alertmanager", deadline)]
    exported, lines = exporter_metrics(args.exporter_url, deadline)
    status.append(f"Экспортёр {args.exporter_url}/metrics: опубликованы {', '.join(F1_METRICS)}")
    if args.scenario and exported.scenario != args.scenario:
        raise CheckError(f"экспортёр публикует F1 сценария {exported.scenario}, "
                         f"ожидается {args.scenario}")
    status += [check_targets(args.prometheus_url, deadline),
               check_rules(args.prometheus_url, deadline)]
    scraped = prometheus_f1(args.prometheus_url, deadline)
    differences = [f"{what} {mine} в Prometheus, {theirs} у экспортёра"
                   for what, mine, theirs in (("сценарий", scraped.scenario, exported.scenario),
                                              ("интенсивность", scraped.intensity or "—",
                                               exported.intensity or "—"))
                   if mine != theirs]
    differences += [f"{what} = {mine:.6g} в Prometheus, {theirs:.6g} у экспортёра"
                    for what, mine, theirs in (("F1", scraped.f1, exported.f1),
                                               ("порог", scraped.threshold, exported.threshold))
                    if not math.isclose(mine, theirs, rel_tol=0, abs_tol=VALUE_TOLERANCE)]
    if differences:
        raise CheckError(f"Prometheus ещё не принял текущие значения экспортёра: "
                         f"{'; '.join(differences)}")
    active = project_alerts(prometheus_alerts(args.prometheus_url, deadline))
    lines = status + [f"Экспортёр: {line}" for line in lines] + [
        describe_f1(scraped), f"Активные алерты Prometheus: {', '.join(active) or 'нет'}"]
    if args.healthy:
        if scraped.f1 < scraped.threshold:
            raise CheckError(f"F1 = {scraped.f1:.4f} ниже порога {scraped.threshold:.4f}")
        if active:
            raise CheckError(f"активны алерты: {', '.join(active)}")
        lines.append(f"Норма подтверждена: F1 = {scraped.f1:.4f} не ниже порога "
                     f"{scraped.threshold:.4f}, алертов нет")
    return lines


def ready(args):
    deadline = Deadline(args.timeout, args.request_timeout)
    describe = ("сервисы готовы, F1 не ниже порога, алертов нет, Prometheus согласован "
                "с экспортёром" if args.healthy
                else "сервисы готовы, Prometheus принял текущие значения экспортёра")
    print(f"==> Ожидание готовности мониторинга (до {args.timeout:g} с, "
          f"запрос — до {args.request_timeout:g} с)")
    for line in wait(deadline, lambda d: observe(args, d), describe):
        print(f"  {line}")


def alert_instances(args, deadline):
    """Экземпляры алерта args.name с учётом --scenario: ([(метки, состояние)] Prometheus,
    [(метки, состояние)] Alertmanager). Сначала проверяется, что правила вычисляются."""
    check_rules(args.prometheus_url, deadline)
    url = _url(args.prometheus_url, "/api/v1/alerts")
    prometheus = [(labels, state) for labels, state in prometheus_alerts(args.prometheus_url,
                                                                         deadline)
                  if labels["alertname"] == args.name
                  and _scenario_matches(labels, args.scenario, url)]
    return prometheus, alertmanager_alerts(args.alertmanager_url, args.name, deadline,
                                           args.scenario)


def instance_level(labels):
    """(сценарий, интенсивность) экземпляра ModelF1Degradation: у S0–S2 метки intensity нет."""
    return labels.get("scenario"), labels.get("intensity", "")


def exporter_level(args, deadline):
    """Текущие (сценарий, интенсивность) экспортёра; он должен публиковать args.scenario."""
    exported, _ = exporter_metrics(args.exporter_url, deadline)
    if exported.scenario != args.scenario:
        raise CheckError(f"экспортёр публикует F1 сценария {exported.scenario}, "
                         f"ожидается {args.scenario}")
    return exported.scenario, exported.intensity


def describe_instance(labels):
    """Сценарий и интенсивность экземпляра для вывода: « (S3, 70%)»; без сценария — пусто."""
    scenario, intensity = labels.get("scenario"), labels.get("intensity")
    if not scenario:
        return ""
    return f" ({scenario}, {intensity}%)" if intensity else f" ({scenario})"


ALERTMANAGER_STATE_NAMES = {
    "active": "активен",
    "suppressed": "подавлен (silence или inhibit), уведомление не отправляется",
    "unprocessed": "получен, ещё не обработан",
}


def describe_alert(prometheus, alertmanager, level=None):
    """Состояние экземпляров в обоих сервисах и признак подтверждённого Firing.

    Экземпляры сопоставляются по полному набору меток: Prometheus передаёт в Alertmanager
    метки алерта без изменений (external_labels в prometheus.yml не заданы). level —
    текущие (сценарий, интенсивность) экспортёра: подтверждается только экземпляр этого уровня.
    """
    firing = [labels for labels, state in prometheus if state == "firing"]
    same = [labels for labels, state in alertmanager if state == "active" and labels in firing]
    confirmed = any(level is None or instance_level(labels) == level for labels in same)
    in_prometheus = ", ".join(f"{state}{describe_instance(labels)}"
                              for labels, state in prometheus) or "inactive"
    in_alertmanager = ", ".join(f"{ALERTMANAGER_STATE_NAMES[state]}{describe_instance(labels)}"
                                for labels, state in alertmanager) or "нет алерта"
    current = f"Prometheus — {in_prometheus}, Alertmanager — {in_alertmanager}"
    if level is not None:
        current += f"; у экспортёра{describe_instance(dict(zip(('scenario', 'intensity'), level)))}"
    if firing and any(state == "active" for _, state in alertmanager) and not same:
        current += "; активен другой экземпляр, чем в Firing в Prometheus"
    elif same and not confirmed:
        current += "; в обеих системах экземпляр другого уровня, чем у экспортёра"
    return current, confirmed


def alert(args):
    deadline = Deadline(args.timeout, args.request_timeout)
    scenario = f", сценарий {args.scenario}" if args.scenario else ""
    print(f"==> Ожидание {args.name}{scenario}: {args.state} (до {args.timeout:g} с)")
    seen = None

    def step(d):
        nonlocal seen
        # Текущий уровень нужен только для подтверждения Firing ModelF1Degradation (--scenario
        # допустим только с ним); inactive и ModelMetricsUnavailable от экспортёра не зависят.
        level = exporter_level(args, d) if args.state == "firing" and args.scenario else None
        prometheus, alertmanager = alert_instances(args, d)
        current, confirmed = describe_alert(prometheus, alertmanager, level)
        if current != seen:
            print(f"  {d.elapsed():4.0f} с: {current}")
            seen = current
        if args.state == "firing" and not confirmed:
            raise CheckError(current)
        if args.state == "inactive" and (prometheus or alertmanager):
            raise CheckError(current)

    wait(deadline, step, f"{args.name}: {args.state}")
    print(f"Готово: {args.name} — {args.state} через {deadline.elapsed():.0f} с.")


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть конечным числом больше 0")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка запущенного мониторинга модели")
    commands = parser.add_subparsers(dest="command", required=True)
    ready_parser = commands.add_parser("ready", help="дождаться готовности Prometheus, "
                                                     "Alertmanager и экспортёра")
    ready_parser.add_argument("--timeout", type=_positive, default=READY_TIMEOUT,
                              help="общий срок ожидания, с")
    ready_parser.add_argument("--scenario", choices=config.EXPORTER_SCENARIOS,
                              help="дождаться F1 этого сценария у экспортёра и в Prometheus")
    ready_parser.add_argument("--healthy", action="store_true",
                              help="дождаться F1 не ниже порога и отсутствия алертов проекта")
    alert_parser = commands.add_parser("alert", help="дождаться состояния алерта")
    alert_parser.add_argument("name", choices=EXPECTED_ALERTS)
    alert_parser.add_argument("--state", choices=("firing", "inactive"), required=True)
    alert_parser.add_argument("--scenario", choices=config.EXPORTER_SCENARIOS,
                              help="учитывать только алерт ModelF1Degradation этого сценария")
    alert_parser.add_argument("--timeout", type=_positive, default=ALERT_TIMEOUT,
                              help="общий срок ожидания, с")
    for sub in (ready_parser, alert_parser):
        sub.add_argument("--request-timeout", type=_positive, default=REQUEST_TIMEOUT,
                         help="тайм-аут одного HTTP-запроса, с")
        sub.add_argument("--prometheus-url", default=PROMETHEUS_URL)
        sub.add_argument("--alertmanager-url", default=ALERTMANAGER_URL)
        sub.add_argument("--exporter-url", default=EXPORTER_URL)
    args = parser.parse_args(argv)
    if args.command == "alert" and args.scenario and args.name != "ModelF1Degradation":
        alert_parser.error("--scenario применим только к ModelF1Degradation: "
                           "у ModelMetricsUnavailable нет метки scenario")
    # Ход ожидания выводится сразу и в порядке событий, в том числе при выводе в make.
    sys.stdout.reconfigure(line_buffering=True)
    try:
        (ready if args.command == "ready" else alert)(args)
    except CheckError as error:
        print(f"ОШИБКА: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nПрервано: ожидание остановлено (Ctrl+C).", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
