# Единый механизм запуска проекта. Команды вызывают существующие модули src/ через Python
# виртуального окружения; логика этапов в Makefile не дублируется. Подробности — README.md.
#
#   make setup       виртуальное окружение и зависимости
#   make all         полный цикл: данные → модель → сценарии → Evidently → fairness → F1 от PSI
#   make monitoring  Prometheus, Alertmanager и экспортёр метрик (без обучения модели)
#   make test        pytest и проверки правил Prometheus и конфигурации Alertmanager
#   make stop        остановка сервисов проекта, тома с данными сохраняются

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
# Этапы зависят от результатов предыдущих, поэтому параллельный запуск (make -j) отключён.
.NOTPARALLEL:
MAKEFLAGS += --no-print-directory

PYTHON ?= python3.12
VENV ?= .venv
PY := $(VENV)/bin/python
COMPOSE ?= docker compose
ALERTMANAGER_SECRETS_DIR ?= $(HOME)/.config/ml-model-monitoring/alertmanager
export ALERTMANAGER_SECRETS_DIR
# Ожидание готовности сервисов в make monitoring, секунды.
WAIT_SECONDS ?= 90
SCENARIO ?= S0
INTENSITY ?=

RAW_DIR := data/raw
# Артефакты make all, без которых мониторинг не запускается.
MONITORING_INPUTS := models/catboost_model.cbm models/model_metadata.json \
	reports/drift/scenarios.json reports/drift/degradation_experiment.json \
	reports/quality/quality_experiment.json

# Несекретные файлы, которые Prometheus и Alertmanager читают в контейнерах от nobody.
MONITORING_FILES := monitoring/prometheus.yml monitoring/alertmanager.yml \
	monitoring/rules/*.yml monitoring/templates/*.tmpl monitoring/tests/*.yml
MONITORING_DIRS := monitoring/rules monitoring/templates monitoring/tests

# $(call stage,номер,описание,модуль): этап make all или отдельная команда.
define stage
	@printf '\n==> [%s] %s: python -m %s\n' '$(1)' '$(2)' '$(3)'
	@$(PY) -m $(3) || { status=$$?; printf '\nОШИБКА [%s] %s: python -m %s завершился с кодом %s. Следующие этапы не выполнялись.\n' '$(1)' '$(2)' '$(3)' "$$status" >&2; exit "$$status"; }
endef

.PHONY: help setup all check-venv dataset data train verify drift evidently fairness quality \
	test check-monitoring-config monitoring switch stop

help:
	@echo 'Команды:'
	@echo '  make setup       создать $(VENV) ($(PYTHON)) и установить зависимости requirements.txt'
	@echo '  make all         полный цикл: данные, модель, сценарии S0–S3, Evidently, fairness, F1 от PSI'
	@echo '  make monitoring  запустить Prometheus, Alertmanager и экспортёр (нужны результаты make all)'
	@echo '  make test        pytest и проверки правил Prometheus и конфигурации Alertmanager'
	@echo '  make stop        остановить сервисы проекта (тома сохраняются)'
	@echo 'Отдельные этапы: make dataset | data | train | verify | drift | evidently | fairness | quality'
	@echo 'Сценарий экспортёра: make switch SCENARIO=S3 [INTENSITY=70]'

setup:
	@command -v $(PYTHON) >/dev/null || { echo "ОШИБКА: $(PYTHON) не найден. Нужен CPython 3.12 (проверено на 3.12.3) с модулями venv и pip; другой интерпретатор: make setup PYTHON=/путь/к/python3.12" >&2; exit 1; }
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' || { echo "ОШИБКА: нужен Python 3.12, найден $$($(PYTHON) -V 2>&1)" >&2; exit 1; }
	@if [ -x "$(PY)" ] && "$(PY)" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)'; then \
		echo "==> Используется существующее окружение $(VENV) ($$($(PY) -V))"; \
	else \
		echo "==> Создание окружения $(VENV) ($$($(PYTHON) -V))"; \
		$(PYTHON) -m venv $(VENV); \
	fi
	@echo '==> Установка зависимостей из requirements.txt'
	@$(PY) -m pip install --disable-pip-version-check -q -r requirements.txt
	@$(PY) -m pip check
	@echo "Готово: окружение $(VENV), $$($(PY) -V), зависимости установлены и согласованы."

check-venv:
	@[ -x "$(PY)" ] || { echo "ОШИБКА: окружение $(VENV) не найдено. Выполните make setup." >&2; exit 1; }

# Этап 1. Исходный датасет хранится в Git; проверяются наличие и SHA-256 файла.
dataset:
	@printf '\n==> [1/8] Проверка исходного датасета: %s/SHA256SUMS\n' '$(RAW_DIR)'
	@cd $(RAW_DIR) && sha256sum --strict -c SHA256SUMS || { echo "ОШИБКА [1/8]: исходный файл отсутствует или изменён. Восстановите его из Git: git checkout -- '$(RAW_DIR)'" >&2; exit 1; }

all: check-venv
	@$(MAKE) dataset
	$(call stage,1–2/8,Подготовка данных и выборки Train/Reference/Current,src.prepare_data)
	$(call stage,3–4/8,Кросс-валидация; обучение CatBoost; порог и метрики Reference,src.train)
	$(call stage,4/8,Проверка сохранённой модели на Reference,src.verify_model)
	$(call stage,5/8,Сценарии S0–S3,src.generate_drift)
	$(call stage,6/8,Мониторинг дрейфа Evidently,src.monitor_drift)
	$(call stage,7/8,Fairness по полу,src.evaluate_fairness)
	$(call stage,8/8,Эксперименты F1 от PSI и графики,src.quality_experiment)
	@printf '\nПолный цикл завершён: все 8 этапов выполнены без ошибок. Результаты — data/processed/, models/, reports/.\n'

data: check-venv dataset
	$(call stage,1–2/8,Подготовка данных и выборки Train/Reference/Current,src.prepare_data)

train: check-venv
	$(call stage,3–4/8,Кросс-валидация; обучение CatBoost; порог и метрики Reference,src.train)

verify: check-venv
	$(call stage,4/8,Проверка сохранённой модели на Reference,src.verify_model)

drift: check-venv
	$(call stage,5/8,Сценарии S0–S3,src.generate_drift)

evidently: check-venv
	$(call stage,6/8,Мониторинг дрейфа Evidently,src.monitor_drift)

fairness: check-venv
	$(call stage,7/8,Fairness по полу,src.evaluate_fairness)

quality: check-venv
	$(call stage,8/8,Эксперименты F1 от PSI и графики,src.quality_experiment)

# Правила проверяются локальным promtool (в PATH или $(VENV)/bin), иначе — образами Compose.
test: check-venv
	@echo '==> pytest'
	@PATH="$(abspath $(VENV))/bin:$$PATH" $(PY) -m pytest -q -ra
	@$(MAKE) check-monitoring-config
	@echo 'Тесты и проверки конфигураций мониторинга пройдены.'

check-monitoring-config:
	@echo '==> Проверка правил Prometheus и конфигурации Alertmanager'
	@export PATH="$(abspath $(VENV))/bin:$$PATH"; \
	if command -v promtool >/dev/null && command -v amtool >/dev/null; then \
		echo "Локальные $$(promtool --version 2>&1 | head -1) и $$(amtool --version 2>&1 | head -1)"; \
		promtool check rules monitoring/rules/model_alerts.yml; \
		promtool test rules monitoring/tests/model_alerts_test.yml; \
		amtool check-config monitoring/alertmanager.yml; \
		echo 'prometheus.yml ссылается на пути контейнера и проверяется promtool в Docker Compose.'; \
	elif $(COMPOSE) version >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		chmod 644 $(MONITORING_FILES); chmod 755 $(MONITORING_DIRS); \
		$(COMPOSE) run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml; \
		$(COMPOSE) run --rm --no-deps --entrypoint /bin/promtool prometheus check rules /etc/prometheus/rules/model_alerts.yml; \
		$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/monitoring/tests:/etc/prometheus/tests:ro" \
			--entrypoint /bin/promtool prometheus test rules /etc/prometheus/tests/model_alerts_test.yml; \
		$(COMPOSE) run --rm --no-deps --entrypoint /bin/amtool alertmanager check-config /etc/alertmanager/alertmanager.yml; \
	else \
		echo 'ОШИБКА: правила мониторинга не проверены — нет promtool и amtool в PATH и недоступен Docker. Установите их или Docker (README, «Тесты»).' >&2; \
		exit 1; \
	fi

# Мониторинг использует готовые модель и отчёты make all и не обучает модель.
monitoring: check-venv
	@missing=""; for f in $(MONITORING_INPUTS); do [ -f "$$f" ] || missing="$$missing $$f"; done; \
	if [ -n "$$missing" ]; then echo "ОШИБКА: нет результатов make all:$$missing. Выполните make all." >&2; exit 1; fi
	@[ -d "$$ALERTMANAGER_SECRETS_DIR" ] || { echo "ОШИБКА: каталог реквизитов Telegram ALERTMANAGER_SECRETS_DIR не найден. Подготовьте его по README, раздел «Telegram»." >&2; exit 1; }
	@for f in telegram_bot_token telegram_chat_id; do \
		[ -f "$$ALERTMANAGER_SECRETS_DIR/$$f" ] && [ -s "$$ALERTMANAGER_SECRETS_DIR/$$f" ] || { echo "ОШИБКА: файл реквизитов $$f отсутствует или пуст (README, «Telegram»)." >&2; exit 1; }; \
	done
	@$(COMPOSE) version >/dev/null 2>&1 || { echo "ОШИБКА: Docker Compose v2 не найден." >&2; exit 1; }
	@docker info >/dev/null 2>&1 || { echo "ОШИБКА: демон Docker недоступен." >&2; exit 1; }
	@chmod 644 $(MONITORING_FILES)
	@chmod 755 $(MONITORING_DIRS)
	@if [ -f monitoring/active_scenario.json ]; then \
		echo "==> Активный сценарий сохранён: $$(cat monitoring/active_scenario.json)"; \
	else \
		$(PY) -m src.metrics_exporter switch S0; \
	fi
	@$(COMPOSE) config -q
	@echo '==> Запуск Prometheus, Alertmanager и экспортёра'
	@$(COMPOSE) up -d
	@echo "==> Ожидание готовности сервисов (до $(WAIT_SECONDS) с)"
	@for url in http://127.0.0.1:9090/-/ready http://127.0.0.1:9093/-/ready http://127.0.0.1:8000/metrics; do \
		ok=""; for i in $$(seq 1 $(WAIT_SECONDS)); do \
			if curl -fsS -o /dev/null "$$url" 2>/dev/null; then ok=1; break; fi; sleep 1; \
		done; \
		[ -n "$$ok" ] || { echo "ОШИБКА: $$url не отвечает. Журнал: $(COMPOSE) logs --tail 50" >&2; $(COMPOSE) ps -a >&2; exit 1; }; \
		echo "  $$url — готов"; \
	done
# Порог публикуется всегда, поэтому готовность требует и фактических F1: score и reference.
	@metrics=$$(curl -fsS http://127.0.0.1:8000/metrics) || { echo 'ОШИБКА: http://127.0.0.1:8000/metrics не отвечает.' >&2; exit 1; }; \
	missing=""; for m in ml_model_f1_score ml_model_f1_reference ml_model_f1_threshold; do \
		grep -qE "^$$m[{ ]" <<<"$$metrics" || missing="$$missing $$m"; \
	done; \
	if [ -n "$$missing" ]; then echo "ОШИБКА: экспортёр отвечает, но не опубликованы метрики:$$missing; причина — в журнале: $(COMPOSE) logs model-exporter" >&2; exit 1; fi; \
	grep '^ml_model_f1_' <<<"$$metrics"
	@echo 'Мониторинг запущен: Prometheus http://127.0.0.1:9090, Alertmanager http://127.0.0.1:9093, метрики http://127.0.0.1:8000/metrics'

switch: check-venv
	@$(PY) -m src.metrics_exporter switch $(SCENARIO) $(if $(INTENSITY),--intensity $(INTENSITY))

stop:
	@$(COMPOSE) version >/dev/null 2>&1 || { echo "ОШИБКА: Docker Compose v2 не найден." >&2; exit 1; }
	@$(COMPOSE) down
	@$(COMPOSE) ps -a
	@echo 'Сервисы проекта остановлены; тома prometheus-data и alertmanager-data сохранены.'
