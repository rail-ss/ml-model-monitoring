# Единый механизм запуска проекта. Команды вызывают существующие модули src/ через Python
# виртуального окружения; логика этапов в Makefile не дублируется. Подробности — README.md.
#
#   make setup       виртуальное окружение и зависимости
#   make all         полный цикл: данные → модель → сценарии → Evidently → fairness → F1 от PSI
#   make monitoring  Prometheus, Alertmanager и экспортёр метрик (без обучения модели)
#   make test        pytest и проверки конфигураций Prometheus и Alertmanager, правил и их тестов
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
PROMTOOL ?= promtool
AMTOOL ?= amtool
ALERTMANAGER_SECRETS_DIR ?= $(HOME)/.config/ml-model-monitoring/alertmanager
export ALERTMANAGER_SECRETS_DIR
# Общий срок ожидания готовности в make monitoring и тайм-аут одного HTTP-запроса, секунды.
WAIT_SECONDS ?= 120
REQUEST_TIMEOUT ?= 5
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
# promtool check config завершается с кодом 0 и без найденных правил, поэтому проверяется
# и вывод: prometheus.yml подключает один файл правил с двумя алертами.
RULE_FILES_FOUND := SUCCESS: 1 rule files found
RULES_FOUND := SUCCESS: 2 rules found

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
	@echo '  make test        pytest и проверки конфигураций Prometheus и Alertmanager (без реквизитов Telegram)'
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

# Конфигурации проверяются локальными promtool и amtool (в PATH или $(VENV)/bin), иначе — образами
# Compose. Реквизиты Telegram не нужны: amtool не читает файлы токена и chat ID, а в Compose вместо
# каталога реквизитов подключается пустой временный каталог.
test: check-venv
	@echo '==> pytest'
	@PATH="$(abspath $(VENV))/bin:$$PATH" $(PY) -m pytest -q -ra
	@$(MAKE) check-monitoring-config
	@echo 'Тесты и проверки конфигураций мониторинга пройдены.'

# Локально prometheus.yml и alertmanager.yml проверяются во временных копиях, где пути
# контейнера к правилам и шаблонам заменены ссылками на monitoring/rules и
# monitoring/templates этого проекта; иначе шаблоны не нашлись бы и не проверялись.
# Временный каталог удаляется и при ошибке, и при прерывании.
check-monitoring-config:
	@echo '==> Проверка prometheus.yml с правилами, тестов правил и конфигурации Alertmanager'
	@export PATH="$(abspath $(VENV))/bin:$$PATH"; \
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; \
	if command -v $(PROMTOOL) >/dev/null && command -v $(AMTOOL) >/dev/null; then \
		echo "Локальные $$($(PROMTOOL) --version 2>&1 | head -1) и $$($(AMTOOL) --version 2>&1 | head -1)"; \
		ln -s "$(CURDIR)/monitoring/rules" "$$tmp/rules"; \
		sed 's#/etc/prometheus/rules/#rules/#' monitoring/prometheus.yml > "$$tmp/prometheus.yml"; \
		config=$$($(PROMTOOL) check config "$$tmp/prometheus.yml" 2>&1) || { echo "$$config" >&2; exit 1; }; \
		echo "$$config"; \
		$(PROMTOOL) test rules monitoring/tests/model_alerts_test.yml; \
		ln -s "$(CURDIR)/monitoring/templates" "$$tmp/templates"; \
		ls "$$tmp"/templates/*.tmpl >/dev/null 2>&1 || { echo 'ОШИБКА: нет шаблонов monitoring/templates/*.tmpl.' >&2; exit 1; }; \
		sed 's#/etc/alertmanager/templates/#templates/#' monitoring/alertmanager.yml > "$$tmp/alertmanager.yml"; \
		$(AMTOOL) check-config "$$tmp/alertmanager.yml"; \
	elif $(COMPOSE) version >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		chmod 644 $(MONITORING_FILES); chmod 755 $(MONITORING_DIRS); \
		export ALERTMANAGER_SECRETS_DIR="$$tmp"; \
		config=$$($(COMPOSE) run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml 2>&1) || { echo "$$config" >&2; exit 1; }; \
		echo "$$config"; \
		$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/monitoring/tests:/etc/prometheus/tests:ro" \
			--entrypoint /bin/promtool prometheus test rules /etc/prometheus/tests/model_alerts_test.yml; \
		$(COMPOSE) run --rm --no-deps --entrypoint /bin/amtool alertmanager check-config /etc/alertmanager/alertmanager.yml; \
	else \
		echo 'ОШИБКА: конфигурации мониторинга не проверены — нет promtool и amtool в PATH и недоступен Docker. Установите их или Docker (README, «Тесты»).' >&2; \
		exit 1; \
	fi; \
	{ grep -qF '$(RULE_FILES_FOUND)' <<<"$$config" && grep -qF '$(RULES_FOUND)' <<<"$$config"; } || { \
		echo 'ОШИБКА: prometheus.yml не подключил правила monitoring/rules: в выводе promtool check config нет строк «$(RULE_FILES_FOUND)» и «$(RULES_FOUND)» (вывод — выше; проверено с promtool 3.13.5).' >&2; exit 1; }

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
# Готовность: /-/ready Prometheus и Alertmanager, три метрики F1 экспортёра, цель model в
# состоянии up, оба правила загружены и F1 принят Prometheus — в пределах общего срока.
	@$(PY) -m src.monitoring_check ready --timeout $(WAIT_SECONDS) --request-timeout $(REQUEST_TIMEOUT) || { \
		echo "ОШИБКА: мониторинг не готов. Журнал: $(COMPOSE) logs --tail 50" >&2; $(COMPOSE) ps -a >&2; exit 1; }
	@echo 'Мониторинг запущен: Prometheus http://127.0.0.1:9090, Alertmanager http://127.0.0.1:9093, метрики http://127.0.0.1:8000/metrics'

switch: check-venv
	@$(PY) -m src.metrics_exporter switch $(SCENARIO) $(if $(INTENSITY),--intensity $(INTENSITY))

stop:
	@$(COMPOSE) version >/dev/null 2>&1 || { echo "ОШИБКА: Docker Compose v2 не найден." >&2; exit 1; }
	@$(COMPOSE) down
	@$(COMPOSE) ps -a
	@echo 'Сервисы проекта остановлены; тома prometheus-data и alertmanager-data сохранены.'
