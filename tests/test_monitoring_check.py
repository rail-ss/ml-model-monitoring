"""Проверка готовности мониторинга (src.monitoring_check) на локальном HTTP-сервере.

Сервер имитирует ответы Prometheus, Alertmanager и экспортёра; Docker и реальные сервисы
не используются. Проверяются общий срок ожидания, тайм-аут зависшего запроса,
недоступность сервиса, штатное завершение ожидания, строгая проверка ответов API и метрик
экспортёра, согласованность экспортёра и Prometheus и готовность сервисов в каждой попытке,
сопоставление экземпляров алерта Prometheus и Alertmanager, прерывание медленного ответа
при HTTP/1.0 и Connection: close, отсутствие запроса после отмены и ограничение потоков,
зависших в разрешении имени.
"""

import http.client
import json
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest

from src import monitoring_check

METRICS = {
    "ml_model_f1_score": 'ml_model_f1_score{intensity="",scenario="S0"} 0.5524',
    "ml_model_f1_reference": "ml_model_f1_reference 0.5462",
    "ml_model_f1_threshold": "ml_model_f1_threshold 0.53",
}
HANG = object()
# Медленный ответ: байт каждые 0,2 с — меньше тайм-аута сокета, поэтому каждая операция
# чтения успевает, а весь ответ растягивается на десятки секунд.
TRICKLE_HEADERS = object()
TRICKLE_BODY = object()
# Медленное тело, после которого сокет передаётся объекту ответа http.client.
TRICKLE_HTTP10 = object()
TRICKLE_CLOSE = object()
TRICKLE = (TRICKLE_HEADERS, TRICKLE_BODY, TRICKLE_HTTP10, TRICKLE_CLOSE)


class Delayed:
    """Ответ, отправляемый через seconds: каждый запрос укладывается в свой тайм-аут."""

    def __init__(self, seconds, response):
        self.seconds, self.response = seconds, response


def _success(data):
    return {"status": "success", "data": data}


def exposition(scenario="S0", f1="0.5524", threshold="0.53", intensity="50"):
    """/metrics экспортёра в формате prometheus_client: HELP, TYPE и по одному ряду."""
    intensity = intensity if scenario == "S3" else ""
    lines = {**METRICS,
             "ml_model_f1_score": f'ml_model_f1_score{{intensity="{intensity}",scenario="{scenario}"}} {f1}',
             "ml_model_f1_threshold": f"ml_model_f1_threshold {threshold}"}
    return "".join(f"# HELP {name} F1\n# TYPE {name} gauge\n{line}\n" for name, line in lines.items())


def vector(*samples):
    return _success({"resultType": "vector", "result": list(samples)})


def score_sample(scenario="S0", f1="0.5524", **labels):
    """Ряд F1 в ответе Prometheus: метки с пустым значением (intensity у S0–S2) не хранятся."""
    intensity = {"intensity": "50"} if scenario == "S3" else {}
    return {"metric": {"__name__": "ml_model_f1_score", "instance": "model-exporter:8000",
                       "job": "model", "scenario": scenario, **intensity, **labels},
            "value": [0, f1]}


def threshold_sample(value="0.53"):
    return {"metric": {"__name__": "ml_model_f1_threshold", "instance": "model-exporter:8000",
                       "job": "model"}, "value": [0, value]}


def stack_responses(scenario="S0", alerts=(), alertmanager=(), f1="0.5524", threshold="0.53",
                    exporter=None, intensity="50"):
    """Ответы работающего стека: цель up, оба правила ok, F1 и порог приняты Prometheus.

    exporter — (сценарий, F1) экспортёра, если он уже отличается от принятого Prometheus;
    intensity — уровень S3 у экспортёра и в Prometheus.
    """
    exporter_scenario, exporter_f1 = exporter or (scenario, f1)
    level = {"intensity": intensity} if scenario == "S3" else {}
    score, limit = score_sample(scenario, f1, **level), threshold_sample(threshold)
    return {
        "/-/ready": (200, "Ready."),
        "/metrics": (200, exposition(exporter_scenario, exporter_f1, threshold, intensity)),
        "/api/v1/targets": (200, _success({"activeTargets": [
            {"labels": {"job": "prometheus"}, "health": "up"},
            {"labels": {"job": "model"}, "health": "up", "scrapeUrl": "http://model-exporter:8000/metrics"},
        ]})),
        "/api/v1/rules": (200, _success({"groups": [{"rules": [
            {"name": name, "health": "ok", "state": "inactive"}
            for name in monitoring_check.EXPECTED_ALERTS]}]})),
        "/api/v1/query": lambda query: (200, vector(score if "ml_model_f1_score" in query
                                                    else limit)),
        "/api/v1/alerts": (200, _success({"alerts": list(alerts)})),
        "/api/v2/alerts": (200, list(alertmanager)),
    }


class FakeStack:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []
        self.release = threading.Event()
        stack = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                stack.calls.append(parsed.path)
                response = stack.responses.get(parsed.path, (404, "not found"))
                if callable(response):
                    response = response(parsed.query)
                if isinstance(response, Delayed):
                    if stack.release.wait(response.seconds):
                        return
                    response = response.response
                if response is HANG:
                    stack.release.wait(30)
                    return
                if any(response is mode for mode in TRICKLE):
                    self._trickle(response)
                    return
                status, body = response
                payload = body if isinstance(body, str) else json.dumps(body)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload.encode())

            def _trickle(self, mode):
                if mode is TRICKLE_HEADERS:
                    fast = b"HTTP/1.1 200 OK\r\n"
                    slow = b"X-Slow: " + b"x" * 200 + b"\r\nContent-Length: 0\r\n\r\n"
                else:
                    fast = {TRICKLE_BODY: b"HTTP/1.1 200 OK\r\n",
                            TRICKLE_HTTP10: b"HTTP/1.0 200 OK\r\n",
                            TRICKLE_CLOSE: b"HTTP/1.1 200 OK\r\nConnection: close\r\n"}[mode]
                    fast += b"Content-Length: 200\r\n\r\n"
                    slow = b"y" * 200
                try:
                    self.wfile.write(fast)
                    for byte in slow:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        if stack.release.wait(0.2):
                            return
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stack():
    stacks = []

    def start(responses=None):
        fake = FakeStack(responses or stack_responses())
        stacks.append(fake)
        return fake

    yield start
    for fake in stacks:
        fake.close()


def run(command, url, *extra, timeout="5", request_timeout="1"):
    args = [command, *extra, "--timeout", timeout, "--request-timeout", request_timeout,
            "--prometheus-url", url, "--alertmanager-url", url, "--exporter-url", url]
    started = time.monotonic()
    code = monitoring_check.main(args)
    return code, time.monotonic() - started


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(monitoring_check, "POLL_SECONDS", 0.1)


def test_ready_when_stack_ready(stack, capsys):
    fake = stack()
    code, _ = run("ready", fake.url, "--scenario", "S0")
    out = capsys.readouterr().out
    assert code == 0
    assert all(line in out for line in METRICS.values())
    assert 'цель job="model" — up' in out
    assert "ModelF1Degradation, ModelMetricsUnavailable загружены" in out
    assert "F1 = 0.5524 (сценарий S0), порог = 0.5300" in out
    assert "Активные алерты Prometheus: нет" in out


def test_ready_waits_until_service_becomes_ready(stack, capsys):
    """Штатное завершение ожидания: Prometheus отвечает 503, затем готов."""
    responses = stack_responses()
    attempts = []

    def prometheus_ready(query):
        attempts.append(query)
        return (503, "Service Unavailable") if len(attempts) < 3 else (200, "Ready.")

    responses["/-/ready"] = prometheus_ready
    code, elapsed = run("ready", stack(responses).url)
    assert code == 0
    assert len(attempts) >= 3
    assert elapsed < 5
    assert "Мониторинг" not in capsys.readouterr().err


@pytest.mark.parametrize("path", ["/-/ready", "/metrics", "/api/v1/query"])
def test_hanging_request_is_bounded(stack, capsys, path):
    """Зависший запрос, в том числе получение /metrics, не продлевает ожидание сверх срока."""
    responses = stack_responses()
    responses[path] = HANG
    code, elapsed = run("ready", stack(responses).url, timeout="1.5", request_timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert elapsed < 4
    # Последний запрос ограничен остатком общего срока, поэтому его тайм-аут не больше 0,5 с.
    assert "не пройдена за 1.5 с" in err
    assert re.search(r"ответ не получен за 0\.[0-5] с", err)


def test_unavailable_service_fails_after_deadline(capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    code, elapsed = run("ready", url, timeout="1", request_timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert 0.9 <= elapsed < 4
    assert "проверка «сервисы готовы, Prometheus принял текущие значения экспортёра» не пройдена" \
        in err and "/-/ready: недоступен" in err


@pytest.mark.parametrize("missing", ["ml_model_f1_score", "ml_model_f1_reference"])
def test_not_ready_without_f1_metric(stack, capsys, missing):
    """Опубликованный порог без фактического F1 не считается готовностью."""
    responses = stack_responses()
    responses["/metrics"] = (200, "".join(f"{line}\n" for name, line in METRICS.items()
                                          if name != missing))
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert f"не опубликованы метрики: {missing}" in capsys.readouterr().err


def _target_down(responses):
    responses["/api/v1/targets"] = (200, _success({"activeTargets": [
        {"labels": {"job": "model"}, "health": "down", "lastError": "connection refused"}]}))


def _one_rule(responses):
    responses["/api/v1/rules"] = (200, _success({"groups": [{"rules": [
        {"name": "ModelF1Degradation", "health": "ok"}]}]}))


def _rules_not_evaluated(responses):
    responses["/api/v1/rules"] = (200, _success({"groups": [{"rules": [
        {"name": name, "health": "unknown"} for name in monitoring_check.EXPECTED_ALERTS]}]}))


def _no_series(responses):
    responses["/api/v1/query"] = (200, vector())


@pytest.mark.parametrize("break_stack, message", [
    (_target_down, "не опрашивается"),
    (_one_rule, "не загрузил правила: ModelMetricsUnavailable"),
    (_rules_not_evaluated, "ещё не вычислены"),
    (_no_series, "ещё не принял ряды: ml_model_f1_score, ml_model_f1_threshold"),
])
def test_not_ready_until_prometheus_scrapes_and_loads_rules(stack, capsys, break_stack, message):
    responses = stack_responses()
    break_stack(responses)
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert message in capsys.readouterr().err


def test_ready_waits_for_expected_scenario(stack, capsys):
    code, _ = run("ready", stack(stack_responses(scenario="S3")).url, "--scenario", "S0",
                  timeout="0.5")
    assert code == 1
    assert "F1 сценария S3, ожидается S0" in capsys.readouterr().err


FIRING = {"labels": {"alertname": "ModelF1Degradation"}, "state": "firing"}
PENDING = {"labels": {"alertname": "ModelF1Degradation"}, "state": "pending"}
ACTIVE = {"labels": {"alertname": "ModelF1Degradation"}, "status": {"state": "active"}}


@pytest.mark.parametrize("alerts, alertmanager, state, expected", [
    ([FIRING], [ACTIVE], "firing", 0),
    ([PENDING], [], "firing", 1),
    ([FIRING], [], "firing", 1),
    ([], [], "inactive", 0),
    ([], [ACTIVE], "inactive", 1),
    ([PENDING], [], "inactive", 1),
])
def test_alert_state(stack, capsys, alerts, alertmanager, state, expected):
    fake = stack(stack_responses(alerts=alerts, alertmanager=alertmanager))
    code, elapsed = run("alert", fake.url, "ModelF1Degradation", "--state", state, timeout="0.5")
    assert code == expected
    assert elapsed < 3
    if expected:
        assert f"проверка «ModelF1Degradation: {state}» не пройдена" in capsys.readouterr().err


def test_alert_waits_until_firing(stack, capsys):
    """Ожидание завершается, когда алерт переходит из Pending в Firing."""
    responses = stack_responses()
    polls = []

    def prometheus_alerts(query):
        polls.append(query)
        return 200, _success({"alerts": [PENDING if len(polls) < 3 else FIRING]})

    responses["/api/v1/alerts"] = prometheus_alerts
    responses["/api/v2/alerts"] = (200, [ACTIVE])
    code, _ = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "firing")
    out = capsys.readouterr().out
    assert code == 0
    assert "Prometheus — pending" in out and "Prometheus — firing" in out


@pytest.mark.parametrize("mode", [TRICKLE_HEADERS, TRICKLE_BODY], ids=["headers", "body"])
def test_slow_response_is_bounded(stack, capsys, mode):
    """Медленная передача заголовков или тела прерывается по общему сроку запроса."""
    responses = stack_responses()
    responses["/metrics"] = mode
    code, elapsed = run("ready", stack(responses).url, timeout="1.5", request_timeout="0.5")
    assert code == 1
    assert elapsed < 4
    assert "ответ не получен за" in capsys.readouterr().err


def test_proxy_environment_is_ignored(stack, monkeypatch):
    """Проверка обращается к сервисам напрямую, а не через HTTP_PROXY окружения."""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    code, _ = run("ready", stack().url)
    assert code == 0


def test_healthy_confirms_recovery(stack, capsys):
    code, _ = run("ready", stack().url, "--scenario", "S0", "--healthy")
    assert code == 0
    assert "Норма подтверждена: F1 = 0.5524 не ниже порога 0.5300, алертов нет" in capsys.readouterr().out


@pytest.mark.parametrize("responses, message", [
    (stack_responses(scenario="S3", f1="0.5083"), "F1 = 0.5083 ниже порога 0.5300"),
    (stack_responses(alerts=[{"labels": {"alertname": "ModelMetricsUnavailable"}, "state": "pending"}]),
     "активны алерты: ModelMetricsUnavailable (pending)"),
])
def test_healthy_rejects_degradation_or_active_alert(stack, capsys, responses, message):
    """Исчезновение алерта или наличие F1 ещё не восстановление: нужна норма F1 без алертов."""
    code, _ = run("ready", stack(responses).url, "--healthy", timeout="0.5")
    assert code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("path", ["/api/v1/alerts", "/api/v2/alerts"])
def test_unavailable_api_is_not_resolved(stack, capsys, path):
    """Недоступный API Prometheus или Alertmanager не принимается за завершение алерта."""
    responses = stack_responses()
    responses[path] = (503, "Service Unavailable")
    code, _ = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "inactive",
                  timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "HTTP 503" in err


@pytest.mark.parametrize("path, body", [
    ("/api/v2/alerts", {"error": "unexpected"}),
    ("/api/v1/alerts", {"status": "success", "data": {"alerts": {"bad": 1}}}),
    ("/api/v1/alerts", {"status": "error", "error": "query timed out"}),
    ("/api/v1/alerts", "not json"),
])
def test_malformed_api_response_is_an_error(stack, capsys, path, body):
    responses = stack_responses()
    responses[path] = (200, body)
    code, _ = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "inactive",
                  timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "Traceback" not in err and path in err


def test_malformed_query_value_is_an_error(stack, capsys):
    responses = stack_responses()
    responses["/api/v1/query"] = (200, vector({"metric": {"job": "model"}, "value": [0]}))
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert "неожиданный формат значения" in capsys.readouterr().err


def test_alert_scenario_filter(stack, capsys):
    """Firing другого сценария не засчитывается как ожидаемая деградация."""
    other = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S1"}, "state": "firing"}
    other_am = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S1"},
                "status": {"state": "active"}}
    # Экспортёр уже публикует S3, а в Firing — только алерт S1.
    fake = stack(stack_responses("S3", alerts=[other], alertmanager=[other_am]))
    code, _ = run("alert", fake.url, "ModelF1Degradation", "--state", "firing", "--scenario", "S3",
                  timeout="0.5")
    assert code == 1
    fake.responses = stack_responses("S1", alerts=[other], alertmanager=[other_am])
    code, _ = run("alert", fake.url, "ModelF1Degradation", "--state", "firing", "--scenario", "S1",
                  timeout="0.5")
    assert code == 0


def test_alert_scenario_requires_degradation_alert(capsys):
    with pytest.raises(SystemExit) as exit_info:
        monitoring_check.main(["alert", "ModelMetricsUnavailable", "--state", "firing",
                               "--scenario", "S0"])
    assert exit_info.value.code == 2
    assert "только к ModelF1Degradation" in capsys.readouterr().err


def test_only_http_urls(capsys):
    code, _ = run("ready", "https://127.0.0.1:1", timeout="0.3")
    assert code == 1
    assert "только адреса http://" in capsys.readouterr().err


# --- Неполные ответы API ------------------------------------------------------------------------

def _workers():
    return [t for t in threading.enumerate() if t.name == "monitoring-check-http" and t.is_alive()]


AM_ACTIVE_S3 = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S3"},
                "status": {"state": "active"}}


@pytest.mark.parametrize("command, path, body", [
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v1/alerts", _success({})),
    (["ready", "--scenario", "S0", "--healthy"], "/api/v1/alerts", _success({})),
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v2/alerts",
     [{"labels": {"alertname": "ModelF1Degradation"}}]),
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v2/alerts",
     [{"labels": {"alertname": "ModelF1Degradation"}, "status": {"state": "resolved?"}}]),
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v2/alerts",
     [{"status": {"state": "active"}}]),
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v1/alerts",
     _success({"alerts": [{"labels": {"alertname": "ModelF1Degradation"}, "state": "unknown"}]})),
    (["alert", "ModelF1Degradation", "--state", "inactive"], "/api/v1/alerts",
     _success({"alerts": [{"state": "firing"}]})),
    (["alert", "ModelF1Degradation", "--state", "firing", "--scenario", "S3"], "/api/v1/alerts",
     _success({"alerts": [{"labels": {"alertname": "ModelF1Degradation"}, "state": "firing"}]})),
    (["ready"], "/api/v1/query", _success({"result": []})),
    (["ready"], "/api/v1/query", _success({"resultType": "vector"})),
    (["ready"], "/api/v1/targets", _success({})),
    (["ready"], "/api/v1/rules", _success({"groups": [{"name": "ml-model-quality"}]})),
])
def test_incomplete_api_response_is_an_error(stack, capsys, command, path, body):
    """Отсутствующее поле или неизвестное состояние — ошибка, а не пустой список или норма."""
    responses = stack_responses(command[command.index("--scenario") + 1]
                                if "--scenario" in command else "S0")
    responses[path] = (200, body)
    code, _ = run(command[0], stack(responses).url, *command[1:], timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "Traceback" not in err and path in err


@pytest.mark.parametrize("state, firing, inactive, message", [
    ("suppressed", 1, 1, "подавлен (silence или inhibit)"),
    ("unprocessed", 1, 1, "ещё не обработан"),
])
def test_suppressed_alert_is_neither_notified_nor_resolved(stack, capsys, state, firing, inactive,
                                                           message):
    """Подавленное уведомление не засчитывается ни как Firing, ни как завершение алерта."""
    am = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S3"}, "status": {"state": state}}
    fake = stack(stack_responses(alerts=[FIRING], alertmanager=[am]))
    assert run("alert", fake.url, "ModelF1Degradation", "--state", "firing", timeout="0.5")[0] == firing
    fake.responses = stack_responses(alertmanager=[am])
    assert run("alert", fake.url, "ModelF1Degradation", "--state", "inactive",
               timeout="0.5")[0] == inactive
    assert message in capsys.readouterr().err


def test_resolved_alert_with_two_valid_empty_lists(stack, capsys):
    """Завершение: оба API отвечают корректными пустыми списками."""
    code, _ = run("alert", stack().url, "ModelF1Degradation", "--state", "inactive")
    assert code == 0
    assert "Prometheus — inactive, Alertmanager — нет алерта" in capsys.readouterr().out


def test_alertmanager_request_includes_suppressed_alerts(stack):
    fake = stack()
    run("alert", fake.url, "ModelF1Degradation", "--state", "inactive")
    assert "/api/v2/alerts" in fake.calls


# --- Некорректные значения и метрики --------------------------------------------------------------

@pytest.mark.parametrize("line", [
    'ml_model_f1_score{intensity="",scenario="S0" 0.5524',
    'ml_model_f1_score{intensity="",scenario=S0} 0.5524',
    'ml_model_f1_score{intensity="",scenario="S0"} INVALID',
    'ml_model_f1_score{intensity="",scenario="S0"}',
    'ml_model_f1_score{intensity="",scenario="S0"} NaN',
    'ml_model_f1_score{intensity="",scenario="S0"} +Inf',
    'ml_model_f1_score{intensity="",scenario="S0"} 1.5',
    'ml_model_f1_score{intensity="",scenario="S0"} 0x1p-1',
    'ml_model_f1_score{intensity="",scenario="S9"} 0.5524',
    'ml_model_f1_score{intensity="",scenario="S3"} 0.5083',
    'ml_model_f1_score{intensity="101",scenario="S3"} 0.5083',
    'ml_model_f1_score{intensity="050",scenario="S3"} 0.5083',
    'ml_model_f1_score{intensity="5.5",scenario="S3"} 0.5083',
    'ml_model_f1_score{intensity="-5",scenario="S3"} 0.5083',
    'ml_model_f1_score{intensity="50",scenario="S0"} 0.5524',
    'ml_model_f1_score{scenario="S0"} 0.5524',
    'ml_model_f1_score{intensity="",scenario="S0",extra="1"} 0.5524',
    'ml_model_f1_score{intensity="",intensity="",scenario="S0"} 0.5524',
    'ml_model_f1_score 0.5524',
])
def test_ready_rejects_malformed_exporter_score(stack, capsys, line):
    """Строки экспортёра с повреждёнными метками, нечисловым или отсутствующим значением."""
    responses = stack_responses()
    text = responses["/metrics"][1]
    responses["/metrics"] = (200, re.sub(r"^ml_model_f1_score\{.*$", line.replace("\\", "\\\\"),
                                         text, flags=re.M))
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", "--healthy", timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "экспортёр" in err and "ml_model_f1_score" in err and "Норма" not in err


@pytest.mark.parametrize("extra", [
    "ml_model_f1_threshold 0.53",
    'ml_model_f1_score{intensity="",scenario="S1"} 0.5549',
    'ml_model_f1_reference{scenario="S0"} 0.5462',
])
def test_ready_rejects_repeated_or_labelled_exporter_series(stack, capsys, extra):
    responses = stack_responses()
    responses["/metrics"] = (200, responses["/metrics"][1] + extra + "\n")
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert "экспортёр" in capsys.readouterr().err


@pytest.mark.parametrize("threshold", ["NaN", "+Inf", "1.01", "-0.1", "abc"])
def test_ready_rejects_invalid_threshold(stack, capsys, threshold):
    code, _ = run("ready", stack(stack_responses(threshold=threshold)).url, timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "ml_model_f1_threshold" in err


def test_healthy_rejects_nan_f1(stack, capsys):
    """F1 = NaN не сравнивается с порогом и не подтверждает норму."""
    code, _ = run("ready", stack(stack_responses(f1="NaN")).url, "--scenario", "S0", "--healthy",
                  timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "не является конечным числом" in err


@pytest.mark.parametrize("query_response, message", [
    (vector(score_sample(), score_sample("S1", "0.5549")), "2 рядов ml_model_f1_score"),
    (vector(score_sample(f1="NaN")), "не является конечным числом"),
    (vector(score_sample(f1="+Inf")), "не является конечным числом"),
    (vector(score_sample(scenario="S9")), "неизвестный сценарий"),
    (vector(score_sample(extra="1")), "метки"),
    (vector(score_sample(scenario="S0", intensity="50")), "интенсивность '50' недопустима для сценария S0"),
])
def test_ready_rejects_invalid_prometheus_score(stack, capsys, query_response, message):
    responses = stack_responses()
    responses["/api/v1/query"] = lambda query: (
        (200, query_response) if "ml_model_f1_score" in query else (200, vector(threshold_sample())))
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", "--healthy", timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert message in err and "Норма" not in err


@pytest.mark.parametrize("thresholds, message", [
    ([threshold_sample("0.53"), threshold_sample("0.9")], "2 рядов ml_model_f1_threshold"),
    ([{"metric": {"__name__": "ml_model_f1_threshold", "job": "model", "scenario": "S0"},
       "value": [0, "0.53"]}], "лишние метки"),
])
def test_ready_rejects_ambiguous_prometheus_threshold(stack, capsys, thresholds, message):
    """Порог не берётся из первого попавшегося ряда."""
    responses = stack_responses()
    responses["/api/v1/query"] = lambda query: (
        (200, vector(score_sample())) if "ml_model_f1_score" in query else (200, vector(*thresholds)))
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("f1, exporter_f1, healthy", [
    ("0", "0.0", False), ("1", "1.0", True), ("0.00005", "5e-05", False)])
def test_boundary_values_are_accepted(stack, capsys, f1, exporter_f1, healthy):
    """0 и 1 и запись с порядком — корректные значения F1 из [0, 1]."""
    responses = stack_responses(f1=f1)
    responses["/metrics"] = (200, exposition(f1=exporter_f1))
    flags = ["--healthy"] if healthy else []
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", *flags)
    assert code == 0, capsys.readouterr().err


def test_real_exporter_exposition_is_accepted(stack, capsys):
    """Фактический формат /metrics: prometheus_client с именами и метками экспортёра."""
    from prometheus_client import CollectorRegistry, generate_latest
    from prometheus_client.core import GaugeMetricFamily

    from src import metrics_exporter

    class Collector:
        def collect(self):
            for name, value in ((metrics_exporter.THRESHOLD_METRIC, 0.53),
                                (metrics_exporter.REFERENCE_METRIC, 0.5461818181818182)):
                family = GaugeMetricFamily(name, "Порог или эталонный F1")
                family.add_metric([], value)
                yield family
            score = GaugeMetricFamily(metrics_exporter.SCORE_METRIC, "F1 активного сценария",
                                      labels=metrics_exporter.SCORE_LABELS)
            score.add_metric(["S3", "50"], 0.5083231831100284)
            yield score

    registry = CollectorRegistry()
    registry.register(Collector())
    responses = stack_responses(scenario="S3", f1="0.5083231831100284")
    responses["/metrics"] = (200, generate_latest(registry).decode())
    code, _ = run("ready", stack(responses).url, "--scenario", "S3")
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "F1 = 0.5083 (сценарий S3, интенсивность 50%), порог = 0.5300" in out


# --- Согласованность экспортёра и Prometheus --------------------------------------------------------

@pytest.mark.parametrize("scenario, f1", [("S0", "0.5524"), ("S1", "0.5549"), ("S2", "0.6411")])
@pytest.mark.parametrize("explicit", [False, True], ids=["absent", "empty"])
def test_ready_accepts_prometheus_series_without_empty_intensity(stack, capsys, scenario, f1, explicit):
    """S0–S2: Prometheus не хранит intensity="" — допустимы отсутствие метки и пустое значение."""
    responses = stack_responses(scenario=scenario, f1=f1)
    sample = score_sample(scenario, f1, **({"intensity": ""} if explicit else {}))
    assert ("intensity" in sample["metric"]) == explicit
    responses["/api/v1/query"] = lambda query: (200, vector(
        sample if "ml_model_f1_score" in query else threshold_sample()))
    code, _ = run("ready", stack(responses).url, "--scenario", scenario)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert f"F1 = {float(f1):.4f} (сценарий {scenario}), порог = 0.5300" in out


def test_healthy_s0_without_intensity_in_prometheus(stack, capsys):
    fake = stack()
    code, _ = run("ready", fake.url, "--scenario", "S0", "--healthy")
    assert code == 0, capsys.readouterr().err
    assert "Норма подтверждена" in capsys.readouterr().out


@pytest.mark.parametrize("labels", [{}, {"intensity": ""}], ids=["absent", "empty"])
def test_ready_rejects_s3_without_intensity_in_prometheus(stack, capsys, labels):
    sample = score_sample("S3", "0.5083")
    del sample["metric"]["intensity"]
    sample["metric"].update(labels)
    responses = stack_responses(scenario="S3", f1="0.5083")
    responses["/api/v1/query"] = lambda query: (200, vector(
        sample if "ml_model_f1_score" in query else threshold_sample()))
    code, _ = run("ready", stack(responses).url, "--scenario", "S3", timeout="0.5")
    assert code == 1
    assert "интенсивность '' недопустима для сценария S3" in capsys.readouterr().err


def test_healthy_rejects_stale_prometheus_scenario(stack, capsys):
    """Экспортёр уже публикует S3, а Prometheus ещё хранит S0: норма S0 не подтверждается."""
    responses = stack_responses(scenario="S0", f1="0.5524", exporter=("S3", "0.5083"))
    url = stack(responses).url
    code, _ = run("ready", url, "--scenario", "S0", "--healthy", timeout="0.5")
    assert code == 1
    assert "экспортёр публикует F1 сценария S3, ожидается S0" in capsys.readouterr().err
    code, _ = run("ready", url, "--healthy", timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert "ещё не принял текущие значения экспортёра: сценарий S0 в Prometheus, S3 у экспортёра" in err


def test_ready_rejects_value_mismatch(stack, capsys):
    responses = stack_responses(f1="0.5524", exporter=("S0", "0.5600"))
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", timeout="0.5")
    assert code == 1
    assert "F1 = 0.5524 в Prometheus, 0.56 у экспортёра" in capsys.readouterr().err


def test_ready_waits_for_prometheus_to_scrape_new_scenario(stack, capsys):
    """Переход S0 → S3: успех только после того, как Prometheus принял S3 экспортёра."""
    responses = stack_responses(scenario="S3", f1="0.5083")
    polls = []

    def prometheus_query(query):
        if "ml_model_f1_score" in query:
            polls.append(query)
            return 200, vector(score_sample("S0", "0.5524") if len(polls) < 3
                               else score_sample("S3", "0.5083"))
        return 200, vector(threshold_sample())

    responses["/api/v1/query"] = prometheus_query
    code, _ = run("ready", stack(responses).url, "--scenario", "S3")
    out = capsys.readouterr().out
    assert code == 0
    assert len(polls) >= 3
    assert "F1 = 0.5083 (сценарий S3, интенсивность 50%)" in out and "0.5524" not in out


def test_ready_at_s3_without_healthy_reports_firing_alert(stack, capsys):
    """При S3 готовность подтверждается и без нормы; активный алерт выводится."""
    fake = stack(stack_responses(scenario="S3", f1="0.5083", alerts=[FIRING]))
    code, _ = run("ready", fake.url, "--scenario", "S3")
    assert code == 0
    assert "Активные алерты Prometheus: ModelF1Degradation (firing)" in capsys.readouterr().out


def test_healthy_waits_until_alert_resolved(stack, capsys):
    """Появившийся алерт откладывает подтверждение нормы до его завершения."""
    responses = stack_responses()
    polls = []
    unavailable = {"labels": {"alertname": "ModelMetricsUnavailable"}, "state": "firing"}

    def prometheus_alerts(query):
        polls.append(query)
        return 200, _success({"alerts": [unavailable] if len(polls) < 3 else []})

    responses["/api/v1/alerts"] = prometheus_alerts
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", "--healthy")
    out = capsys.readouterr().out
    assert code == 0
    assert len(polls) == 3
    assert "Норма подтверждена" in out and "ModelMetricsUnavailable (" not in out


def test_ready_output_and_decision_from_one_observation(stack, capsys):
    """После решения о норме нет запроса, который мог бы ему противоречить."""
    responses = stack_responses()
    polls = []
    unavailable = {"labels": {"alertname": "ModelMetricsUnavailable"}, "state": "firing"}

    def prometheus_alerts(query):
        polls.append(query)
        return 200, _success({"alerts": [] if len(polls) == 1 else [unavailable]})

    responses["/api/v1/alerts"] = prometheus_alerts
    fake = stack(responses)
    code, _ = run("ready", fake.url, "--scenario", "S0", "--healthy")
    out = capsys.readouterr().out
    assert code == 0
    assert len(polls) == 1 and fake.calls[-1] == "/api/v1/alerts"
    assert "Активные алерты Prometheus: нет" in out and "ModelMetricsUnavailable (" not in out


# --- Общий срок ------------------------------------------------------------------------------------

def test_hanging_final_request_fails_within_deadline(stack, capsys):
    """Зависший последний запрос: ошибка в пределах общего срока, а не код 0 после него."""
    responses = stack_responses()
    responses["/api/v1/alerts"] = HANG
    code, elapsed = run("ready", stack(responses).url, timeout="0.5", request_timeout="3")
    assert code == 1
    # Срок 0,5 с, ожидание потока 0,1 с; запас на планирование процессов, но меньше
    # тайм-аута запроса 3 с, который продлил бы ожидание при ошибке.
    assert elapsed < 1.5
    assert "не пройдена за 0.5 с" in capsys.readouterr().err


def test_slow_requests_do_not_extend_deadline(stack, capsys):
    """Несколько медленных ответов, каждый короче тайм-аута, не продлевают общий срок."""
    responses = stack_responses()
    for path in ("/api/v1/query", "/api/v1/alerts"):
        responses[path] = Delayed(0.25, responses[path]) if not callable(responses[path]) else (
            lambda query, inner=responses[path]: Delayed(0.25, inner(query)))
    code, elapsed = run("ready", stack(responses).url, "--healthy", timeout="0.6", request_timeout="5")
    assert code == 1
    assert elapsed < 1.5
    assert "не пройдена за 0.6 с" in capsys.readouterr().err


def test_no_success_after_deadline(stack, capsys):
    """Бюджет не переиспользуется на несколько запросов: успех возможен только до срока.

    Шесть медленных запросов прежней проверки укладывались каждый в свой тайм-аут, но вместе
    выходили за срок 1 с, и команда завершалась успешно примерно через 1,5 с.
    """
    responses = stack_responses()
    for path in ("/api/v1/query", "/api/v1/alerts"):
        inner = responses[path]
        responses[path] = (lambda query, inner=inner: Delayed(0.25, inner(query))) if callable(inner) \
            else Delayed(0.25, inner)
    code, elapsed = run("ready", stack(responses).url, "--healthy", timeout="1", request_timeout="5")
    # Допуск 0,2 с на планирование процессов; при успехе три медленных запроса занимают ~0,75 с.
    assert code == 1 or elapsed < 1.2, (code, elapsed, capsys.readouterr())


def test_no_request_after_deadline():
    deadline = monitoring_check.Deadline(0.05, request_timeout=5)
    assert 0 < deadline.request() <= 0.05
    time.sleep(0.06)
    with pytest.raises(monitoring_check.DeadlineExpired):
        deadline.request()


def test_result_after_deadline_is_not_accepted():
    deadline = monitoring_check.Deadline(0.1)

    def late(_):
        time.sleep(0.15)
        return "готово"

    with pytest.raises(monitoring_check.CheckError, match="после истечения общего срока"):
        monitoring_check.wait(deadline, late, "проверка")


def test_attempt_cut_by_deadline_keeps_previous_reason():
    """Тайм-аут запроса, начатого с остатком срока в доли секунды, не скрывает причину."""
    deadline = monitoring_check.Deadline(0.3)
    attempts = []

    def step(d):
        attempts.append(d.remaining())
        if len(attempts) == 1:
            raise monitoring_check.CheckError('цель job="model" не опрашивается')
        time.sleep(d.remaining() + 0.01)
        raise monitoring_check.CheckError("http://exporter/metrics: ответ не получен за 0.0 с")

    with pytest.raises(monitoring_check.CheckError) as error:
        monitoring_check.wait(deadline, step, "проверка")
    assert len(attempts) >= 2
    assert "не опрашивается" in str(error.value) and "ответ не получен" not in str(error.value)


@pytest.mark.parametrize("option", ["--timeout", "--request-timeout"])
@pytest.mark.parametrize("value", ["inf", "nan", "0", "-1"])
def test_only_finite_positive_timeouts(capsys, option, value):
    with pytest.raises(SystemExit) as exit_info:
        monitoring_check.main(["ready", option, value])
    assert exit_info.value.code == 2
    assert "конечным числом больше 0" in capsys.readouterr().err


def test_aborted_workers_do_not_accumulate(stack, capsys):
    responses = stack_responses()
    responses["/metrics"] = HANG
    run("ready", stack(responses).url, timeout="1", request_timeout="0.3")
    finished = time.monotonic() + 2
    while _workers() and time.monotonic() < finished:
        time.sleep(0.05)
    assert _workers() == []


# --- Готовность сервисов в каждой попытке ready ---------------------------------------------------

def _stale_s3_then(change):
    """Ответы S0, в которых первая попытка видит в Prometheus прежний ряд S3.

    Сразу после этой незасчитанной попытки change(responses) меняет состояние стека, поэтому
    следующая попытка видит уже согласованный F1 S0 и изменённое состояние.
    """
    responses = stack_responses()
    polls = []

    def prometheus_query(query):
        if "ml_model_f1_score" not in query:
            return 200, vector(threshold_sample())
        polls.append(query)
        if len(polls) == 1:
            change(responses)
            return 200, vector(score_sample("S3", "0.5083"))
        return 200, vector(score_sample())

    responses["/api/v1/query"] = prometheus_query
    return responses, polls


def _rules_error(responses):
    responses["/api/v1/rules"] = (200, _success({"groups": [{"rules": [
        {"name": name, "health": "err", "lastError": "evaluation failed"}
        for name in monitoring_check.EXPECTED_ALERTS]}]}))


def _ready_unavailable(responses):
    responses["/-/ready"] = (503, "Service Unavailable")


def _exporter_lost_metrics(responses):
    responses["/metrics"] = (200, "".join(f"{line}\n" for name, line in METRICS.items()
                                          if name != "ml_model_f1_score"))


@pytest.mark.parametrize("change, message", [
    (_ready_unavailable, "/-/ready: HTTP 503"),
    (_rules_error, "правила ещё не вычислены или с ошибкой: ModelF1Degradation: err"),
    (_target_down, "не опрашивается"),
    (_exporter_lost_metrics, "не опубликованы метрики: ml_model_f1_score"),
], ids=["ready-503", "rule-error", "target-down", "exporter-metrics"])
def test_healthy_rechecks_readiness_after_stale_attempt(stack, capsys, change, message):
    """Отказ, возникший во время ожидания актуального F1, не даёт ложной нормы.

    Прежняя версия проверяла готовность только до ожидания F1: после попытки с прежним
    рядом S3 Alertmanager отвечал 503, правило переходило в health = err, а команда
    выводила «Норма подтверждена» и завершалась с кодом 0.
    """
    responses, polls = _stale_s3_then(change)
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", "--healthy", timeout="1")
    out, err = capsys.readouterr()
    assert code == 1
    assert len(polls) == 1
    assert message in err
    assert "Норма подтверждена" not in out


def test_alertmanager_failure_during_wait_is_detected(stack, capsys):
    """Отказ именно Alertmanager: его /-/ready проверяется в каждой попытке."""
    alertmanager = stack(stack_responses())
    responses, polls = _stale_s3_then(
        lambda _: alertmanager.responses.update({"/-/ready": (503, "Service Unavailable")}))
    prometheus = stack(responses)
    args = ["ready", "--scenario", "S0", "--healthy", "--timeout", "1", "--request-timeout", "0.5",
            "--prometheus-url", prometheus.url, "--alertmanager-url", alertmanager.url,
            "--exporter-url", prometheus.url]
    assert monitoring_check.main(args) == 1
    out, err = capsys.readouterr()
    assert f"{alertmanager.url}/-/ready: HTTP 503" in err and "Норма подтверждена" not in out
    # После восстановления Alertmanager норма подтверждается новой полной попыткой.
    alertmanager.responses["/-/ready"] = (200, "Ready.")
    assert monitoring_check.main(args) == 0
    assert "Норма подтверждена" in capsys.readouterr().out


def test_transient_failure_does_not_block_later_success(stack, capsys):
    """Временный отказ правила не мешает подтверждению после восстановления."""
    responses = stack_responses()
    healthy_rules = responses["/api/v1/rules"]
    polls = []

    def rules(query):
        polls.append(query)
        if len(polls) < 3:
            return 200, _success({"groups": [{"rules": [
                {"name": name, "health": "err"} for name in monitoring_check.EXPECTED_ALERTS]}]})
        return healthy_rules

    responses["/api/v1/rules"] = rules
    code, _ = run("ready", stack(responses).url, "--scenario", "S0", "--healthy")
    assert code == 0, capsys.readouterr().err
    assert len(polls) == 3
    out = capsys.readouterr().out
    assert out.count("Норма подтверждена") == 1 and "health = ok" in out


def test_ready_output_reports_one_complete_attempt(stack, capsys):
    """Вывод содержит все проверенные условия одной засчитанной попытки."""
    fake = stack()
    code, _ = run("ready", fake.url, "--scenario", "S0")
    out = capsys.readouterr().out
    assert code == 0
    for line in ("Prometheus", "Alertmanager"):
        assert out.count(f"{line} {fake.url}/-/ready — готов") == 1
    assert out.count('цель job="model" — up') == 1 and out.count("health = ok") == 1
    assert fake.calls[-1] == "/api/v1/alerts"


# --- Сопоставление экземпляров алерта ---------------------------------------------------------------

def degradation(intensity="50", scenario="S3", state="firing", **labels):
    """Экземпляр ModelF1Degradation с метками, которые формирует правило Prometheus."""
    alert_labels = {"alertname": "ModelF1Degradation", "instance": "model-exporter:8000",
                    "job": "model", "severity": "critical", "scenario": scenario,
                    **({"intensity": intensity} if intensity else {}), **labels}
    return {"labels": alert_labels, "state": state}


def in_alertmanager(alert, state="active"):
    """Тот же экземпляр в /api/v2/alerts Alertmanager."""
    return {"labels": dict(alert["labels"]), "status": {"state": state}}


def run_alert(fake, state, *extra, timeout="0.5"):
    return run("alert", fake.url, "ModelF1Degradation", "--state", state, *extra,
               timeout=timeout)[0]


def test_firing_requires_same_instance_in_alertmanager(stack, capsys):
    """Firing S3 70% в Prometheus не подтверждается активным в Alertmanager S3 50%.

    Прежняя версия сравнивала только имя и сценарий и завершалась с кодом 0.
    """
    firing70 = degradation("70")
    fake = stack(stack_responses("S3", alerts=[firing70], intensity="70",
                                 alertmanager=[in_alertmanager(degradation("50"))]))
    assert run_alert(fake, "firing", "--scenario", "S3") == 1
    err = capsys.readouterr().err
    assert "Prometheus — firing (S3, 70%), Alertmanager — активен (S3, 50%)" in err
    assert "активен другой экземпляр" in err
    fake.responses = stack_responses("S3", alerts=[firing70], intensity="70",
                                     alertmanager=[in_alertmanager(firing70)])
    assert run_alert(fake, "firing", "--scenario", "S3") == 0
    assert "Prometheus — firing (S3, 70%), Alertmanager — активен (S3, 70%)" in capsys.readouterr().out


def test_firing_waits_for_new_s3_level_in_alertmanager(stack, capsys):
    """Переход S3 50% → 70%: успех только после того, как Alertmanager получил экземпляр 70%."""
    firing50, firing70 = degradation("50"), degradation("70")
    responses = stack_responses("S3", alerts=[firing70], intensity="70")
    polls = []

    def alertmanager(query):
        polls.append(query)
        current = [in_alertmanager(firing50)]
        if len(polls) >= 3:
            current.append(in_alertmanager(firing70))
        return 200, current

    responses["/api/v2/alerts"] = alertmanager
    code, _ = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "firing",
                  "--scenario", "S3")
    out = capsys.readouterr().out
    assert code == 0
    assert len(polls) == 3
    assert "активен другой экземпляр" in out and "активен (S3, 50%), активен (S3, 70%)" in out


@pytest.mark.parametrize("prometheus, alertmanager", [
    # Отличие в метке, не выводимой в сообщении, тоже означает другой экземпляр.
    (degradation("70"), in_alertmanager(degradation("70", instance="other:8000"))),
    # Сценарий S0–S2: у экземпляра Prometheus нет intensity, в Alertmanager — S3.
    (degradation("", "S1"), in_alertmanager(degradation("50"))),
    # Тот же экземпляр подавлен, активен только другой.
    (degradation("70"), [in_alertmanager(degradation("70"), "suppressed"),
                         in_alertmanager(degradation("50"))]),
    # Тот же экземпляр в Pending в Prometheus — уведомления ещё нет.
    (degradation("70", state="pending"), in_alertmanager(degradation("70"))),
], ids=["other-instance", "other-scenario", "same-suppressed", "pending"])
def test_firing_not_confirmed_for_different_instance(stack, capsys, prometheus, alertmanager):
    alertmanager = alertmanager if isinstance(alertmanager, list) else [alertmanager]
    fake = stack(stack_responses(alerts=[prometheus], alertmanager=alertmanager))
    assert run_alert(fake, "firing") == 1
    assert "не пройдена" in capsys.readouterr().err


def test_firing_not_confirmed_for_previous_s3_level(stack, capsys):
    """Обе системы ещё показывают совпадающий экземпляр 50%, а экспортёр уже публикует 70%.

    Версия 16b7d7f не знала текущего уровня и завершалась с кодом 0 по прежнему экземпляру.
    """
    firing50 = degradation("50")
    fake = stack(stack_responses("S3", alerts=[firing50], alertmanager=[in_alertmanager(firing50)],
                                 intensity="70"))
    assert run_alert(fake, "firing", "--scenario", "S3") == 1
    err = capsys.readouterr().err
    assert ("Prometheus — firing (S3, 50%), Alertmanager — активен (S3, 50%); "
            "у экспортёра (S3, 70%); в обеих системах экземпляр другого уровня") in err


def test_firing_waits_for_current_s3_level(stack, capsys):
    """Смена S3 50% → 70% целиком: прежний экземпляр в обеих системах, затем 70% в Pending,
    затем 70% в Firing в Prometheus при 50% в Alertmanager; успех — только при 70% в обеих."""
    firing50, firing70 = degradation("50"), degradation("70")
    phases = [([firing50], [firing50]), ([degradation("70", state="pending")], [firing50]),
              ([firing70], [firing50]), ([firing70], [firing50, firing70])]
    polls = []
    responses = stack_responses("S3", intensity="70")

    def prometheus(query):
        polls.append(query)
        return 200, _success({"alerts": phases[min(len(polls), len(phases)) - 1][0]})

    def alertmanager(query):
        return 200, [in_alertmanager(a) for a in phases[min(len(polls), len(phases)) - 1][1]]

    responses["/api/v1/alerts"], responses["/api/v2/alerts"] = prometheus, alertmanager
    code, _ = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "firing",
                  "--scenario", "S3")
    out = capsys.readouterr().out
    assert code == 0
    assert len(polls) == len(phases)
    assert "в обеих системах экземпляр другого уровня" in out
    assert "активен другой экземпляр" in out
    assert out.rstrip().splitlines()[-2].endswith(
        "Alertmanager — активен (S3, 50%), активен (S3, 70%); у экспортёра (S3, 70%)")


@pytest.mark.parametrize("scenario, intensity", [("S3", "70"), ("S1", "")], ids=["S3-70", "S1"])
def test_firing_confirmed_for_current_level(stack, capsys, scenario, intensity):
    """Экземпляр текущего уровня экспортёра в обеих системах; у S0–S2 метки intensity нет."""
    current = degradation(intensity, scenario)
    fake = stack(stack_responses(scenario, alerts=[current], alertmanager=[in_alertmanager(current)],
                                 intensity=intensity or "50"))
    assert run_alert(fake, "firing", "--scenario", scenario) == 0
    level = f"({scenario}, {intensity}%)" if intensity else f"({scenario})"
    assert f"у экспортёра {level}" in capsys.readouterr().out


@pytest.mark.parametrize("metrics", [
    (503, "unavailable"),
    HANG,
    (200, exposition("S3", "0.4858", intensity="")),
    (200, exposition("S3", "NaN", intensity="70")),
    (200, exposition("S3", "0.4858", intensity="70").replace("ml_model_f1_reference", "other")),
    (200, exposition("S2", "0.6411")),
], ids=["503", "hang", "no-intensity", "nan", "no-reference", "other-scenario"])
def test_firing_with_scenario_requires_valid_exporter(stack, capsys, metrics):
    """Без корректного ответа экспортёра текущий уровень неизвестен — подтверждения нет,
    хотя экземпляр 70% в Firing в обеих системах; срок соблюдается и при зависшем /metrics."""
    firing70 = degradation("70")
    responses = stack_responses("S3", alerts=[firing70], alertmanager=[in_alertmanager(firing70)],
                                intensity="70")
    responses["/metrics"] = metrics
    code, elapsed = run("alert", stack(responses).url, "ModelF1Degradation", "--state", "firing",
                        "--scenario", "S3", timeout="1", request_timeout="0.5")
    err = capsys.readouterr().err
    assert code == 1
    assert elapsed < 2.5
    assert "/metrics" in err or "экспортёр" in err


@pytest.mark.parametrize("command", [
    ["ModelMetricsUnavailable", "--state", "firing"],
    ["ModelMetricsUnavailable", "--state", "inactive"],
    ["ModelF1Degradation", "--state", "inactive", "--scenario", "S3"],
    ["ModelF1Degradation", "--state", "firing"],
], ids=["unavailable-firing", "unavailable-inactive", "inactive-scenario", "firing-no-scenario"])
def test_alert_without_exporter_level_does_not_read_exporter(stack, command):
    """ModelMetricsUnavailable, inactive и firing без --scenario не зависят от экспортёра:
    при недоступном экспортёре /metrics не запрашивается и не мешает результату."""
    name = command[0]
    instance = ({"labels": {"alertname": name, "job": "model", "severity": "warning"},
                 "state": "firing"} if name == "ModelMetricsUnavailable" else degradation("50"))
    alerts = [instance] if command[2] == "firing" else []
    responses = stack_responses(alerts=alerts, alertmanager=[in_alertmanager(a) for a in alerts])
    responses["/metrics"] = HANG
    fake = stack(responses)
    code, _ = run("alert", fake.url, *command, timeout="2")
    assert code == 0
    assert "/metrics" not in fake.calls


def test_firing_confirmed_for_metrics_unavailable(stack, capsys):
    """Экземпляр без scenario (ModelMetricsUnavailable) сопоставляется по своим меткам."""
    unavailable = {"labels": {"alertname": "ModelMetricsUnavailable", "job": "model",
                              "severity": "warning"}, "state": "firing"}
    fake = stack(stack_responses(alerts=[unavailable], alertmanager=[in_alertmanager(unavailable)]))
    code, _ = run("alert", fake.url, "ModelMetricsUnavailable", "--state", "firing", timeout="0.5")
    assert code == 0
    assert "Prometheus — firing, Alertmanager — активен" in capsys.readouterr().out


@pytest.mark.parametrize("prometheus, alertmanager, expected", [
    # Алерт другого сценария не мешает завершению S3.
    ([degradation("", "S0")], [in_alertmanager(degradation("", "S0"))], 0),
    # Любой экземпляр S3 — и другого уровня — означает, что S3 не завершён.
    ([degradation("70", state="pending")], [], 1),
    ([], [in_alertmanager(degradation("50"))], 1),
    ([], [in_alertmanager(degradation("50"), "suppressed")], 1),
    ([], [in_alertmanager(degradation("50"), "unprocessed")], 1),
], ids=["other-scenario", "pending-other-level", "am-other-level", "suppressed", "unprocessed"])
def test_inactive_with_scenario(stack, capsys, prometheus, alertmanager, expected):
    fake = stack(stack_responses(alerts=prometheus, alertmanager=alertmanager))
    assert run_alert(fake, "inactive", "--scenario", "S3") == expected


@pytest.mark.parametrize("state, alerts, alertmanager", [
    ("inactive", [], []),
    ("firing", [degradation("50")], [in_alertmanager(degradation("50"))]),
])
def test_alert_requires_evaluated_rules(stack, capsys, state, alerts, alertmanager):
    """При ошибке правила Prometheus не обновляет его алерты: ни завершение, ни Firing."""
    responses = stack_responses(alerts=alerts, alertmanager=alertmanager)
    _rules_error(responses)
    assert run_alert(stack(responses), state) == 1
    assert "правила ещё не вычислены или с ошибкой" in capsys.readouterr().err


# --- Прерывание медленного ответа при HTTP/1.0 и Connection: close ----------------------------------

class TrickleServer:
    """Сервер, который отдаёт заголовки head и затем тело по байту каждые 0,05 с.

    Фиксирует число отправленных байтов и момент, когда клиент закрыл соединение.
    """

    def __init__(self, head):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}/metrics"
        self.head, self.sent, self.closed = head, 0, threading.Event()
        self.stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        connection, _ = self.listener.accept()
        with connection:
            connection.recv(4096)
            try:
                connection.sendall(self.head)
                while not self.stop.wait(0.05) and self.sent < 400:
                    connection.sendall(b"y")
                    self.sent += 1
            except OSError:
                self.closed.set()

    def close(self):
        self.stop.set()
        self.listener.close()


@pytest.mark.parametrize("head", [
    b"HTTP/1.0 200 OK\r\nContent-Length: 400\r\n\r\n",
    b"HTTP/1.0 200 OK\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 400\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nContent-Length: 400\r\n\r\n",
], ids=["http10", "http10-until-eof", "connection-close", "keep-alive"])
def test_timeout_stops_reading_slow_body(head):
    """По тайм-ауту чтение тела прекращается и сокет закрывается.

    При HTTP/1.0 и Connection: close http.client передаёт сокет объекту ответа, и прежняя
    версия, закрывая только соединение, оставляла рабочий поток читать тело дальше.
    """
    server = TrickleServer(head)
    try:
        started = time.monotonic()
        with pytest.raises(monitoring_check.CheckError, match="ответ не получен за 0.5 с"):
            monitoring_check.http_get(server.url, 0.5)
        # Срок 0,5 с и ожидание потока 0,1 с; запас на планирование процессов.
        assert time.monotonic() - started < 1.5
        assert server.closed.wait(2), "клиент не закрыл соединение после тайм-аута"
        finished = time.monotonic() + 1
        while _workers() and time.monotonic() < finished:
            time.sleep(0.02)
        assert _workers() == []
        assert server.sent < 100
    finally:
        server.close()


@pytest.mark.parametrize("version", ["HTTP/1.0", "HTTP/1.1 close"])
def test_ready_with_slow_http10_body_is_bounded(stack, capsys, version):
    """Медленное тело ответа HTTP/1.0 или с Connection: close в составе ready."""
    responses = stack_responses()
    responses["/metrics"] = (TRICKLE_HTTP10 if version == "HTTP/1.0" else TRICKLE_CLOSE)
    code, elapsed = run("ready", stack(responses).url, timeout="1.5", request_timeout="0.5")
    assert code == 1
    assert elapsed < 3
    assert "ответ не получен за" in capsys.readouterr().err
    finished = time.monotonic() + 1
    while _workers() and time.monotonic() < finished:
        time.sleep(0.02)
    assert _workers() == []


# --- Интенсивность S3 по контракту экспортёра ----------------------------------------------------------

@pytest.mark.parametrize("intensity", ["0", "25", "55", "100"])
def test_ready_accepts_integer_s3_intensity(stack, capsys, intensity):
    """Основной S3 с --corruption-rate 0.25 публикуется с intensity="25" — это не ошибка."""
    responses = stack_responses(scenario="S3", f1="0.5083")
    responses["/metrics"] = (200, exposition("S3", "0.5083", intensity=intensity))
    responses["/api/v1/query"] = lambda query: (200, vector(
        score_sample("S3", "0.5083", intensity=intensity) if "ml_model_f1_score" in query
        else threshold_sample()))
    code, _ = run("ready", stack(responses).url, "--scenario", "S3")
    out, err = capsys.readouterr()
    assert code == 0, err
    assert f"(сценарий S3, интенсивность {intensity}%)" in out


@pytest.mark.parametrize("intensity", ["101", "025", "25.0", "-1", " 25", "1e1"])
def test_ready_rejects_non_canonical_s3_intensity_in_prometheus(stack, capsys, intensity):
    responses = stack_responses(scenario="S3", f1="0.5083")
    responses["/api/v1/query"] = lambda query: (200, vector(
        score_sample("S3", "0.5083", intensity=intensity) if "ml_model_f1_score" in query
        else threshold_sample()))
    code, _ = run("ready", stack(responses).url, "--scenario", "S3", timeout="0.5")
    assert code == 1
    assert f"интенсивность {intensity!r} недопустима для сценария S3" in capsys.readouterr().err


# --- Отмена запроса: повторное соединение и зависшее разрешение имени ---------------------------

class CountingServer:
    """Сервер, записывающий фактически полученные GET."""

    def __init__(self):
        received = self.received = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def counting_server():
    server = CountingServer()
    yield server
    server.close()


def _wait_workers_finished(before, seconds=5):
    deadline = time.monotonic() + seconds
    while set(_workers()) - before and time.monotonic() < deadline:
        time.sleep(0.02)
    return set(_workers()) - before


def test_cancelled_request_is_not_sent(counting_server, monkeypatch):
    """Поток, приостановленный непосредственно перед отправкой запроса, после отмены не
    открывает соединение заново: сервер не получает GET.

    Прежде close() при отмене обнулял сокет, и http.client в request() открывал новое
    соединение и отправлял запрос уже после ошибки тайм-аута.
    """
    url = f"http://127.0.0.1:{counting_server.port}/after-abort"
    before = set(_workers())
    paused, release = threading.Event(), threading.Event()
    original = http.client.HTTPConnection.request

    def request(self, *args, **kwargs):
        paused.set()
        release.wait(5)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(http.client.HTTPConnection, "request", request)
    with pytest.raises(monitoring_check.CheckError, match="не получен за 0.3 с"):
        monitoring_check.http_get(url, 0.3)
    assert paused.is_set()
    release.set()
    assert not _wait_workers_finished(before)
    time.sleep(0.3)  # запрос, если бы был отправлен, успел бы дойти до сервера
    assert counting_server.received == []
    # Контроль: без приостановки тот же сервер получает и учитывает запрос.
    monkeypatch.undo()
    assert monitoring_check.http_get(url, 2) == "ok"
    assert counting_server.received == ["/after-abort"]


def test_stalled_name_resolution_does_not_accumulate_threads(counting_server, monkeypatch):
    """getaddrinfo нельзя прервать: команда завершается в срок, а пока поток разрешения имени
    жив, новые запросы к тому же адресу сразу завершаются ошибкой без нового потока.

    Прежде каждая попытка оставляла ещё один зависший поток.
    """
    unblock = threading.Event()
    real = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        if host == "stalled.test":
            unblock.wait(10)
            host = "127.0.0.1"
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    url = f"http://stalled.test:{counting_server.port}/resolved"
    before = set(_workers())
    started = time.monotonic()
    with pytest.raises(monitoring_check.CheckError, match="не получен за 0.2 с"):
        monitoring_check.http_get(url, 0.2)
    for _ in range(3):
        with pytest.raises(monitoring_check.CheckError, match="разрешение имени не завершено"):
            monitoring_check.http_get(url, 0.2)
    assert time.monotonic() - started < 1
    assert len(set(_workers()) - before) == 1
    # Другой адрес не блокируется.
    assert monitoring_check.http_get(f"http://127.0.0.1:{counting_server.port}/other", 2) == "ok"
    unblock.set()
    assert not _wait_workers_finished(before)
    assert monitoring_check.http_get(url, 2) == "ok"
    assert counting_server.received == ["/other", "/resolved"]


def test_interrupted_wait_exits_cleanly(stack, capsys, monkeypatch):
    """Ctrl+C во время ожидания (условие ещё не выполнено) — код 130 и сообщение без
    трассировки стека; успех не выводится."""
    fake = stack()  # экспортёр публикует S0, ожидается S3: ожидание не может завершиться
    attempts = []
    observe = monitoring_check.observe

    def interrupted(args, deadline):
        attempts.append(1)
        if len(attempts) == 3:
            raise KeyboardInterrupt
        return observe(args, deadline)

    monkeypatch.setattr(monitoring_check, "observe", interrupted)
    code, _ = run("ready", fake.url, "--scenario", "S3", timeout="10")
    captured = capsys.readouterr()
    assert code == 130
    assert len(attempts) == 3
    assert "Прервано" in captured.err and "Traceback" not in captured.err
    assert "Норма подтверждена" not in captured.out


def test_ready_with_stalled_name_resolution_is_bounded(stack, capsys, monkeypatch):
    """Ожидание готовности с зависшим разрешением имени завершается в срок с понятной причиной."""
    fake = stack()
    unblock = threading.Event()
    real = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        if host == "stalled.test":
            unblock.wait(10)
            host = "127.0.0.1"
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    before = set(_workers())
    port = urlparse(fake.url).port
    started = time.monotonic()
    code = monitoring_check.main(["ready", "--timeout", "1", "--request-timeout", "0.3",
                                  "--prometheus-url", f"http://stalled.test:{port}",
                                  "--alertmanager-url", fake.url, "--exporter-url", fake.url])
    elapsed = time.monotonic() - started
    unblock.set()
    err = capsys.readouterr().err
    assert code == 1
    assert elapsed < 2
    assert "stalled.test" in err
    assert len(_wait_workers_finished(before)) == 0
