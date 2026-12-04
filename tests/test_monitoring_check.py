"""Проверка готовности мониторинга (src.monitoring_check) на локальном HTTP-сервере.

Сервер имитирует ответы Prometheus, Alertmanager и экспортёра; Docker и реальные сервисы
не используются. Проверяются общий срок ожидания, тайм-аут зависшего запроса,
недоступность сервиса и штатное завершение ожидания.
"""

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


def _success(data):
    return {"status": "success", "data": data}


def stack_responses(scenario="S0", alerts=(), alertmanager=(), f1="0.5524"):
    """Ответы работающего стека: цель up, оба правила ok, F1 и порог приняты Prometheus."""
    exposition = "".join(f"# TYPE {name} gauge\n{line}\n" for name, line in METRICS.items())
    score = {"metric": {"__name__": "ml_model_f1_score", "job": "model", "scenario": scenario,
                        "intensity": "50" if scenario == "S3" else ""}, "value": [0, f1]}
    threshold = {"metric": {"__name__": "ml_model_f1_threshold", "job": "model"},
                 "value": [0, "0.53"]}
    return {
        "/-/ready": (200, "Ready."),
        "/metrics": (200, exposition),
        "/api/v1/targets": (200, _success({"activeTargets": [
            {"labels": {"job": "prometheus"}, "health": "up"},
            {"labels": {"job": "model"}, "health": "up", "scrapeUrl": "http://model-exporter:8000/metrics"},
        ]})),
        "/api/v1/rules": (200, _success({"groups": [{"rules": [
            {"name": name, "health": "ok", "state": "inactive"}
            for name in monitoring_check.EXPECTED_ALERTS]}]})),
        "/api/v1/query": lambda query: (200, _success({"result": [
            score if "ml_model_f1_score" in query else threshold]})),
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
                if response is HANG:
                    stack.release.wait(30)
                    return
                if response in (TRICKLE_HEADERS, TRICKLE_BODY):
                    self._trickle(response is TRICKLE_HEADERS)
                    return
                status, body = response
                payload = body if isinstance(body, str) else json.dumps(body)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload.encode())

            def _trickle(self, headers):
                if headers:
                    fast = b"HTTP/1.1 200 OK\r\n"
                    slow = b"X-Slow: " + b"x" * 200 + b"\r\nContent-Length: 0\r\n\r\n"
                else:
                    fast = b"HTTP/1.1 200 OK\r\nContent-Length: 200\r\n\r\n"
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
    assert "проверка «Prometheus готов» не пройдена" in err and "недоступен" in err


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
    responses["/api/v1/query"] = (200, _success({"result": []}))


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
    responses["/api/v1/query"] = (200, _success({"result": [{"metric": {}, "value": [0]}]}))
    code, _ = run("ready", stack(responses).url, timeout="0.5")
    assert code == 1
    assert "неожиданный формат значения" in capsys.readouterr().err


def test_alert_scenario_filter(stack, capsys):
    """Firing другого сценария не засчитывается как ожидаемая деградация."""
    other = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S1"}, "state": "firing"}
    other_am = {"labels": {"alertname": "ModelF1Degradation", "scenario": "S1"},
                "status": {"state": "active"}}
    fake = stack(stack_responses(alerts=[other], alertmanager=[other_am]))
    code, _ = run("alert", fake.url, "ModelF1Degradation", "--state", "firing", "--scenario", "S3",
                  timeout="0.5")
    assert code == 1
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
