"""Проверка запущенного мониторинга: python -m src.monitoring_check.

ready — ждёт готовности стека в пределах общего срока: Prometheus и Alertmanager
отвечают на /-/ready, экспортёр публикует три метрики F1, Prometheus опрашивает цель
model (health = up), загрузил оба правила алертов (health = ok) и сам принял ряды F1
и порога. Выводит F1 активного сценария, порог и активные алерты. С --healthy
дополнительно ждёт подтверждённой нормы: F1 не ниже порога и ни одного алерта
проекта в Pending или Firing.

alert NAME --state firing|inactive — ждёт состояния алерта: firing — алерт в Firing
в Prometheus и активен в Alertmanager (уведомление поставлено в очередь); inactive —
алерта нет ни в Prometheus, ни среди активных алертов Alertmanager. Завершение алерта
не означает восстановления (ModelF1Degradation завершается и при исчезновении F1),
поэтому восстановление подтверждает ready --healthy. Недоступность API не считается
ни Firing, ни завершением: ожидание продолжается до срока и завершается ошибкой.

Каждый запрос ограничен тайм-аутом (--request-timeout) целиком — соединение, заголовки
и тело, включая медленную передачу, — и не выходит за общий срок (--timeout).
Запросы идут напрямую, без прокси из переменных окружения. Модуль использует только
стандартную библиотеку и не читает реквизиты Telegram.
"""

import argparse
import http.client
import json
import re
import socket
import sys
import threading
import time
import urllib.parse

from src import config

PROMETHEUS_URL = "http://127.0.0.1:9090"
ALERTMANAGER_URL = "http://127.0.0.1:9093"
EXPORTER_URL = f"http://127.0.0.1:{config.EXPORTER_PORT}"
# Имена метрик экспортёра (src.metrics_exporter) и правил monitoring/rules/model_alerts.yml.
F1_METRICS = ("ml_model_f1_score", "ml_model_f1_reference", "ml_model_f1_threshold")
EXPECTED_ALERTS = ("ModelF1Degradation", "ModelMetricsUnavailable")
MODEL_JOB = "model"
READY_TIMEOUT = 120.0
ALERT_TIMEOUT = 180.0
REQUEST_TIMEOUT = 5.0
POLL_SECONDS = 2.0
MAX_BODY_BYTES = 4 * 1024 * 1024


class CheckError(RuntimeError):
    """Проверка пока не пройдена; текст — причина для пользователя."""


class Deadline:
    """Общий срок ожидания; тайм-аут запроса не выходит за его пределы."""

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
        return max(0.05, min(self.request_timeout, self.remaining()))


def _abort(connection):
    """Прерывает чтение в рабочем потоке: закрывает сокет соединения."""
    sock = connection.sock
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
    потоке, а по истечении timeout соединение закрывается.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise CheckError(f"{url}: поддерживаются только адреса http://хост:порт")
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
    outcome = {}

    def run():
        try:
            connection.request("GET", target)
            response = connection.getresponse()
            outcome["response"] = response.status, response.read(MAX_BODY_BYTES + 1)
        except Exception as error:  # передаётся вызывающему потоку
            outcome["error"] = error

    worker = threading.Thread(target=run, name="monitoring-check-http", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        _abort(connection)
        worker.join(1.0)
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


def _json(url, timeout):
    try:
        return json.loads(http_get(url, timeout))
    except json.JSONDecodeError:
        raise CheckError(f"{url}: ответ не JSON") from None


def _dicts(value, url, what):
    """Список объектов из ответа API; иной формат — ошибка, а не пустой результат."""
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise CheckError(f"{url}: неожиданный формат ответа ({what})")
    return value


def api_data(url, timeout, key):
    """Список data[key] ответа API Prometheus со status = success."""
    payload = _json(url, timeout)
    if not isinstance(payload, dict) or payload.get("status") != "success":
        status = payload.get("status") if isinstance(payload, dict) else "?"
        raise CheckError(f"{url}: status = {status}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise CheckError(f"{url}: неожиданный формат ответа (data)")
    return _dicts(data.get(key, []), url, key)


def _labels(item):
    labels = item.get("labels")
    return labels if isinstance(labels, dict) else {}


def _url(base, path, **query):
    url = base.rstrip("/") + path
    return f"{url}?{urllib.parse.urlencode(query)}" if query else url


# --- Проверки готовности ----------------------------------------------------------------------

def check_ready_endpoint(base, name, timeout):
    http_get(_url(base, "/-/ready"), timeout)
    return f"{name} {base}/-/ready — готов"


def check_exporter(base, timeout):
    """Строки трёх метрик F1 из /metrics экспортёра; порог публикуется всегда, F1 — нет."""
    text = http_get(_url(base, "/metrics"), timeout)
    lines = [line for line in text.splitlines() if line.startswith("ml_model_f1_")]
    missing = [name for name in F1_METRICS
               if not any(re.match(rf"{name}[{{ ]", line) for line in lines)]
    if missing:
        raise CheckError(f"экспортёр {base}/metrics отвечает, но не опубликованы метрики: "
                         f"{', '.join(missing)}; причина — в журнале model-exporter")
    return lines


def check_targets(base, timeout):
    targets = [t for t in api_data(_url(base, "/api/v1/targets", state="active"), timeout,
                                   "activeTargets")
               if _labels(t).get("job") == MODEL_JOB]
    if not targets:
        raise CheckError(f"в Prometheus нет цели job=\"{MODEL_JOB}\"")
    down = [t for t in targets if t.get("health") != "up"]
    if down:
        details = "; ".join(f"{t.get('scrapeUrl')}: {t.get('health')} {t.get('lastError') or ''}".strip()
                            for t in down)
        raise CheckError(f"цель job=\"{MODEL_JOB}\" не опрашивается: {details}")
    return f"Prometheus: цель job=\"{MODEL_JOB}\" — up"


def check_rules(base, timeout):
    url = _url(base, "/api/v1/rules", type="alert")
    rules = {rule.get("name"): rule for group in api_data(url, timeout, "groups")
             for rule in _dicts(group.get("rules", []), url, "rules")}
    missing = [name for name in EXPECTED_ALERTS if name not in rules]
    if missing:
        raise CheckError(f"Prometheus не загрузил правила: {', '.join(missing)}")
    unhealthy = [f"{name}: {rules[name].get('health')} {rules[name].get('lastError') or ''}".strip()
                 for name in EXPECTED_ALERTS if rules[name].get("health") != "ok"]
    if unhealthy:
        raise CheckError(f"правила ещё не вычислены или с ошибкой: {'; '.join(unhealthy)}")
    return f"Prometheus: правила {', '.join(EXPECTED_ALERTS)} загружены, health = ok"


def query(base, expr, timeout):
    """Мгновенные значения запроса: [(метки, число)]."""
    url = _url(base, "/api/v1/query", query=expr)
    samples = []
    for item in api_data(url, timeout, "result"):
        try:
            samples.append((item.get("metric") or {}, float(item["value"][1])))
        except (KeyError, IndexError, TypeError, ValueError):
            raise CheckError(f"{url}: неожиданный формат значения") from None
    return samples


def f1_samples(base, timeout, scenario=None):
    """Ряд F1 (с нужным сценарием) и порог, принятые самим Prometheus."""
    score = query(base, f'{F1_METRICS[0]}{{job="{MODEL_JOB}"}}', timeout)
    threshold = query(base, f'{F1_METRICS[2]}{{job="{MODEL_JOB}"}}', timeout)
    if not score or not threshold:
        absent = [name for name, result in ((F1_METRICS[0], score), (F1_METRICS[2], threshold))
                  if not result]
        raise CheckError(f"Prometheus ещё не принял ряды: {', '.join(absent)}")
    if scenario:
        matching = [sample for sample in score if sample[0].get("scenario") == scenario]
        if not matching:
            seen = ", ".join(sorted({str(labels.get("scenario")) for labels, _ in score}))
            raise CheckError(f"в Prometheus F1 сценария {seen}, ожидается {scenario}")
        score = matching
    if len(score) != 1:
        raise CheckError(f"в Prometheus {len(score)} рядов {F1_METRICS[0]}, ожидается один")
    return score[0], threshold[0][1]


def describe_f1(sample, threshold):
    labels, value = sample
    intensity = f", интенсивность {labels['intensity']}%" if labels.get("intensity") else ""
    return (f"Prometheus: F1 = {value:.4f} (сценарий {labels.get('scenario')}{intensity}), "
            f"порог = {threshold:.4f}")


def check_series(base, timeout, scenario=None):
    return describe_f1(*f1_samples(base, timeout, scenario))


def prometheus_alerts(base, timeout):
    return api_data(_url(base, "/api/v1/alerts"), timeout, "alerts")


def project_alerts(alerts):
    """Алерты проекта в Pending или Firing: «имя (состояние)»."""
    return [f"{_labels(a).get('alertname')} ({a.get('state')})" for a in alerts
            if _labels(a).get("alertname") in EXPECTED_ALERTS]


def check_healthy(base, timeout, scenario=None):
    """Подтверждённая норма: F1 не ниже порога и ни одного алерта проекта."""
    sample, threshold = f1_samples(base, timeout, scenario)
    if sample[1] < threshold:
        raise CheckError(f"F1 = {sample[1]:.4f} ниже порога {threshold:.4f}")
    active = project_alerts(prometheus_alerts(base, timeout))
    if active:
        raise CheckError(f"активны алерты: {', '.join(active)}")
    return f"Норма подтверждена: F1 = {sample[1]:.4f} не ниже порога {threshold:.4f}, алертов нет"


def alertmanager_active(base, name, timeout, scenario=None):
    """Активные (не завершённые и не подавленные) алерты Alertmanager с данным именем."""
    url = _url(base, "/api/v2/alerts", active="true", silenced="false", inhibited="false")
    alerts = _dicts(_json(url, timeout), url, "alerts")
    return [a for a in alerts if _labels(a).get("alertname") == name
            and (scenario is None or _labels(a).get("scenario") == scenario)
            and isinstance(a.get("status"), dict) and a["status"].get("state") == "active"]


def wait(deadline, step, describe):
    """Повторяет step до успеха или истечения срока; при истечении — последняя причина."""
    while True:
        try:
            return step(deadline)
        except CheckError as error:
            reason = str(error)
        if deadline.expired():
            raise CheckError(f"проверка «{describe}» не пройдена за {deadline.seconds:g} с: {reason}")
        time.sleep(min(POLL_SECONDS, deadline.remaining()))


def ready(args):
    deadline = Deadline(args.timeout, args.request_timeout)
    steps = [
        ("Prometheus готов", lambda d: check_ready_endpoint(args.prometheus_url, "Prometheus", d.request())),
        ("Alertmanager готов",
         lambda d: check_ready_endpoint(args.alertmanager_url, "Alertmanager", d.request())),
        ("экспортёр публикует F1", lambda d: check_exporter(args.exporter_url, d.request())),
        ("цель model опрашивается", lambda d: check_targets(args.prometheus_url, d.request())),
        ("правила алертов загружены", lambda d: check_rules(args.prometheus_url, d.request())),
        ("Prometheus принял F1",
         lambda d: check_series(args.prometheus_url, d.request(), args.scenario)),
    ]
    if args.healthy:
        steps.append(("F1 не ниже порога, алертов нет",
                      lambda d: check_healthy(args.prometheus_url, d.request(), args.scenario)))
    print(f"==> Ожидание готовности мониторинга (до {args.timeout:.0f} с, "
          f"запрос — до {args.request_timeout:.0f} с)")
    for describe, step in steps:
        result = wait(deadline, step, describe)
        for line in result if isinstance(result, list) else [result]:
            print(f"  {line}")
    # Сведения для пользователя: активный алерт не мешает готовности (например, при S3).
    try:
        alerts = prometheus_alerts(args.prometheus_url, args.request_timeout)
    except CheckError as error:
        print(f"  Активные алерты Prometheus не получены: {error}")
        return
    print(f"  Активные алерты Prometheus: {', '.join(project_alerts(alerts)) or 'нет'}")


def alert_state(args, deadline):
    alerts = [a for a in prometheus_alerts(args.prometheus_url, deadline.request())
              if _labels(a).get("alertname") == args.name
              and (args.scenario is None or _labels(a).get("scenario") == args.scenario)]
    state = "firing" if any(a.get("state") == "firing" for a in alerts) else (
        "pending" if alerts else "inactive")
    in_alertmanager = bool(alertmanager_active(args.alertmanager_url, args.name,
                                               deadline.request(), args.scenario))
    return state, in_alertmanager


def alert(args):
    deadline = Deadline(args.timeout, args.request_timeout)
    scenario = f", сценарий {args.scenario}" if args.scenario else ""
    print(f"==> Ожидание {args.name}{scenario}: {args.state} (до {args.timeout:.0f} с)")
    seen = None

    def step(d):
        nonlocal seen
        state, in_alertmanager = alert_state(args, d)
        current = (state, in_alertmanager)
        if current != seen:
            where = "активен в Alertmanager" if in_alertmanager else "нет в Alertmanager"
            print(f"  {d.elapsed():4.0f} с: Prometheus — {state}, {where}")
            seen = current
        if args.state == "firing" and not (state == "firing" and in_alertmanager):
            raise CheckError(f"Prometheus — {state}, Alertmanager — "
                             f"{'активен' if in_alertmanager else 'нет алерта'}")
        if args.state == "inactive" and (state != "inactive" or in_alertmanager):
            raise CheckError(f"Prometheus — {state}, Alertmanager — "
                             f"{'активен' if in_alertmanager else 'нет алерта'}")

    wait(deadline, step, f"{args.name}: {args.state}")
    print(f"Готово: {args.name} — {args.state} через {deadline.elapsed():.0f} с.")


def _positive(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть больше 0")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка запущенного мониторинга модели")
    commands = parser.add_subparsers(dest="command", required=True)
    ready_parser = commands.add_parser("ready", help="дождаться готовности Prometheus, "
                                                     "Alertmanager и экспортёра")
    ready_parser.add_argument("--timeout", type=_positive, default=READY_TIMEOUT,
                              help="общий срок ожидания, с")
    ready_parser.add_argument("--scenario", choices=config.EXPORTER_SCENARIOS,
                              help="дождаться F1 этого сценария в Prometheus")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
