# Единый механизм запуска проекта в Windows и Linux. Рецепты — простые вызовы Python без
# возможностей оболочки, поэтому одинаково выполняются в cmd.exe и sh; логика команд — в
# src/tasks.py (стандартная библиотека), этапы — существующие модули src/. Подробности — README.md.
#
#   make setup       виртуальное окружение и зависимости
#   make all         полный цикл: данные → модель → сценарии → Evidently → fairness → F1 от PSI
#   make monitoring  Prometheus, Alertmanager и экспортёр метрик (без обучения модели)
#   make test        pytest и проверки конфигураций Prometheus и Alertmanager, правил и их тестов
#   make stop        остановка сервисов проекта, тома с данными сохраняются
#
# Переопределения в командной строке make (передаются в окружение команд): PYTHON, VENV, PY,
# RAW_DIR, PROMTOOL, AMTOOL, COMPOSE, ALERTMANAGER_SECRETS_DIR, WAIT_SECONDS, REQUEST_TIMEOUT.
# Корень проекта может содержать пробелы и кириллицу: рецепты выполняются в нём и используют
# относительные пути. Явно заданные PY и VENV — без пробелов; в Windows — с прямой косой
# чертой: рецепт без метасимволов make запускает напрямую, а обратную косую черту sh.exe из
# PATH принял бы за экранирование.

.DEFAULT_GOAL := help
# Этапы зависят от результатов предыдущих: при нескольких целях и make -j цели выполняются
# по очереди; make all — одна команда, этапы внутри неё идут строго последовательно.
.NOTPARALLEL:
MAKEFLAGS += --no-print-directory
# Режим UTF-8 Python: одинаковая кодировка вывода и файлов в Windows и Linux.
export PYTHONUTF8 := 1

VENV ?= .venv
ifeq ($(OS),Windows_NT)
PYTHON ?= py -3.12
PY ?= $(VENV)/Scripts/python.exe
else
PYTHON ?= python3.12
PY ?= $(VENV)/bin/python
endif
# Python окружения, а до make setup — базовый: команды без зависимостей проекта.
TASK_PY = $(if $(wildcard $(subst \,/,$(PY))),$(PY),$(PYTHON))
# Общий срок ожидания готовности в make monitoring и тайм-аут одного HTTP-запроса, секунды.
WAIT_SECONDS ?= 120
REQUEST_TIMEOUT ?= 5
SCENARIO ?= S0
INTENSITY ?=

.PHONY: help setup all check-venv dataset data train verify drift evidently fairness quality \
	test check-monitoring-config monitoring switch stop

help:
	@$(TASK_PY) -m src.tasks help

setup:
	@$(PYTHON) -m src.tasks setup --venv $(VENV)

check-venv:
	@$(if $(wildcard $(subst \,/,$(PY))),,$(error ОШИБКА: окружение $(VENV) не найдено ($(PY)). Выполните make setup))

# Этап 1. Исходный датасет хранится в Git; проверяются наличие и SHA-256 файла.
dataset:
	@$(TASK_PY) -m src.tasks dataset

all: check-venv
	@$(PY) -m src.tasks all

data: check-venv
	@$(PY) -m src.tasks data

train verify drift evidently fairness quality: check-venv
	@$(PY) -m src.tasks stage $@

test: check-venv
	@$(PY) -m src.tasks test

check-monitoring-config:
	@$(TASK_PY) -m src.tasks check-config

# Мониторинг использует готовые модель и отчёты make all и не обучает модель.
monitoring: check-venv
	@$(PY) -m src.tasks monitoring --timeout $(WAIT_SECONDS) --request-timeout $(REQUEST_TIMEOUT)

switch: check-venv
	@$(PY) -m src.metrics_exporter switch $(SCENARIO) $(if $(INTENSITY),--intensity $(INTENSITY))

stop:
	@$(TASK_PY) -m src.tasks stop
