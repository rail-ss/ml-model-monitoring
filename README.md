# Мониторинг модели кредитного дефолта

Учебный проект системы мониторинга модели машинного обучения. Модель CatBoost по кредитному лимиту, истории платежей и другим признакам клиента предсказывает дефолт по кредитной карте в следующем месяце (1 — дефолт, 0 — платёж выполнен). Система моделирует дрейф данных и деградацию качества, обнаруживает дрейф с помощью Evidently, оценивает справедливость прогнозов по полу, экспортирует F1 в Prometheus и отправляет уведомления Alertmanager в Telegram.

**[Итоговая таблица соответствия требованиям задания](docs/experiment_results.md#соответствие-требованиям-задания)** · [Результаты экспериментов](docs/experiment_results.md) · [Реагирование на события](docs/incident_response.md) · [Сценарий демонстрации](docs/demo_script.md)

Модель учебная и не проверена для принятия реальных кредитных решений. Мониторинг качества — симуляция на заранее размеченных выборках, а не production-мониторинг потока клиентов.

## Назначение и цели

- Подготовить воспроизводимое обучение модели на открытом датасете без утечки данных.
- Смоделировать сценарии мониторинга: контрольный (S0), Data Drift (S1 — возраст +5 лет), Target Drift (S2 — доля дефолтов 40%), деградацию качества (S3 — искажение истории платежей).
- Обнаружить дрейф встроенным PSI Evidently и сопоставить его с фактическим F1.
- Оценить fairness прогнозов по полу: DPD, DI, TPR и FPR групп.
- Обосновать порог алерта по F1, экспортировать F1 в Prometheus и получать уведомления в Telegram о снижении качества, недоступности метрик и восстановлении.

## Датасет

| Параметр | Значение |
|---|---|
| Название | Default of Credit Card Clients |
| Содержание | 30 000 клиентов банка на Тайване, 23 признака и признак дефолта |
| Автор | I-Cheng Yeh |
| Источник | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H) |
| Файл | Архив UCI `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip` (получен 29.11.2026, SHA-256 архива `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602`); XLS извлечён без изменений |
| Лицензия | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| В репозитории | `data/raw/default of credit card clients.xls`, SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` (`data/raw/SHA256SUMS`) |

Цитирование: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

Оригинальный файл хранится в Git и не изменяется; автоматическое скачивание не предусмотрено. `make all` проверяет его контрольную сумму, все преобразования записываются в `data/processed/`. Анализ датасета и правила предобработки — в [experiment_results.md](docs/experiment_results.md#датасет).

## Технологический стек

| Назначение | Инструменты |
|---|---|
| Язык и окружение | Python 3.12, venv, pip, зафиксированные версии в `requirements.txt` |
| Данные и модель | pandas, NumPy, xlrd, scikit-learn, CatBoost 1.2.10 |
| Дрейф данных | Evidently 0.7.23 (`DataDriftPreset`, `ValueDrift`, PSI) |
| Графики | Matplotlib |
| Метрики и алерты | prometheus-client, Prometheus v3.13.5, Alertmanager v0.35.1, Telegram (`telegram_configs`) |
| Запуск | GNU Make, Docker Compose v2 |
| Тесты | pytest, `promtool`, `amtool` |

## Архитектура

```mermaid
flowchart LR
    raw[("data/raw<br/>XLS UCI")]

    subgraph batch["make all: пакетная часть"]
        prep["src.prepare_data<br/>проверка, нормализация,<br/>дубликаты, разбиение"]
        tr[("Train")]
        ref[("Reference")]
        cur[("Current")]
        train["src.train<br/>CV 5 фолдов, CatBoost,<br/>порог по OOF, метрики Reference"]
        model[("models/<br/>модель и метаданные")]
        gen["src.generate_drift<br/>сценарии S0–S3, уровни E0–E4"]
        scen[("data/processed/drift")]
        evid["src.monitor_drift<br/>Evidently: PSI, Data и Target Drift"]
        fair["src.evaluate_fairness<br/>DPD, DI, TPR, FPR по SEX"]
        qexp["src.quality_experiment<br/>F1 от PSI, порог алерта"]
        qdata[("data/processed/quality")]
        reports[("reports/<br/>HTML, JSON, CSV, PNG")]
    end

    subgraph online["make monitoring: Docker Compose"]
        active[/"monitoring/active_scenario.json"/]
        exporter["model-exporter<br/>/metrics: F1 активного сценария"]
        prom["Prometheus<br/>сбор и правила каждые 10 с"]
        am["Alertmanager<br/>группировка, FIRING и RESOLVED"]
    end

    tg(["Telegram"])
    secrets[/"реквизиты вне репозитория"/]

    raw --> prep --> tr & ref & cur
    tr --> train
    ref --> train
    train --> model
    cur --> gen
    model --> gen --> scen
    ref & scen --> evid --> reports
    ref & scen & model --> fair --> reports
    ref & cur & model & scen --> qexp
    qexp --> qdata
    qexp --> reports
    active & model & scen & qdata & reports --> exporter
    exporter -- "scrape" --> prom -- "алерты" --> am -- "уведомления" --> tg
    secrets -. "только чтение" .-> am
```

Пакетная часть выполняется один раз командой `make all` и сохраняет выборки, модель и отчёты. Онлайн-часть — три сервиса Docker Compose: экспортёр рассчитывает F1 активного сценария сохранённой моделью по меткам выборки, Prometheus собирает метрики и вычисляет правила, Alertmanager отправляет уведомления. Сценарий переключается файлом `monitoring/active_scenario.json` без перезапуска сервисов. Результаты Evidently и fairness формируются пакетно и в Prometheus не экспортируются. Модель при мониторинге не обучается, автоматического переобучения нет.

## Структура репозитория

```text
├── Makefile                   единый запуск в Windows и Linux: setup, all, monitoring, test, stop
├── .gitattributes             переносы строк LF при любом core.autocrlf
├── requirements.txt           зафиксированные версии зависимостей
├── docker-compose.yml         Prometheus, Alertmanager, экспортёр
├── data/raw/                  оригинальный XLS и SHA256SUMS
├── src/                       модули пакетной части, экспортёр метрик, проверка мониторинга,
│                              команды Makefile (tasks.py)
├── tests/                     pytest
├── monitoring/                prometheus.yml, alertmanager.yml, правила и их тесты,
│                              шаблон Telegram, Dockerfile экспортёра
└── docs/
    ├── experiment_results.md  таблица соответствия, результаты, пороги, выводы
    ├── incident_response.md   реагирование на события мониторинга
    ├── demo_script.md         сценарий демонстрации, вопросы и ответы
    ├── images/                графики, скриншоты Evidently, Prometheus и Alertmanager
    ├── presentation/          презентация для защиты (PPTX, PDF) и текст выступления
    ├── evidence/issue-6/      скриншоты испытаний 02.12.2026, в том числе Telegram
    └── evidence/issue-7/      указатель доказательств и выписки из отчётов испытаний
```

| Каталог или файл | Содержимое | Хранение |
|---|---|---|
| `data/processed/` | Train, Reference, Current; сценарии в `drift/`; выборки экспериментов в `quality/` | Генерируется, исключён из Git |
| `models/` | `catboost_model.cbm`, `model_metadata.json` (порог, признаки, версии, контрольные суммы) | Генерируется, исключён из Git |
| `reports/` | Отчёты подготовки, CV, порога, Reference; `drift/`, `evidently/`, `fairness/`, `quality/` | Генерируется, исключён из Git |
| `monitoring/active_scenario.json` | Активный сценарий экспортёра | Локальный, исключён из Git |
| `.venv/` | Виртуальное окружение | Локальное, исключено из Git |

## Требования к окружению

- Windows 10/11 x64 или Linux x86-64; Git; GNU Make 4.x в PATH (в Windows — сборка GNU Make для Windows). Bash, coreutils и WSL не нужны: рецепты Makefile вызывают только Python.
- CPython 3.12 с модулями venv и pip (проверено на 3.12.3 в Linux); доступ к PyPI при `make setup`. В Windows `make setup` использует `py -3.12` — Python 3.12 устанавливается рядом с другими версиями, другие версии не мешают. Зависимости зафиксированы в `requirements.txt` для обеих ОС: `uvloop` ставится только в Linux, `colorama` — только в Windows (как их объявляют `uvicorn[standard]` и `typer`, `rich-click`, `tqdm`, `pytest`).
- Для мониторинга: в Linux — Docker Engine 28 или новее, в Windows — Docker Desktop с Linux-контейнерами (механизм WSL 2); Compose v2, доступ к демону Docker, свободные порты 9090, 9093 и 8000 на 127.0.0.1, доступ контейнеров к `api.telegram.org:443`, бот Telegram.
- Работа непосредственно в Windows реализована, но не испытывалась; результаты испытаний получены в Linux.
- На 4-ядерном CPU `make setup` занимает около 2 минут при пустом кэше pip, `make all` — около 3 минут.

## Быстрый старт из чистого клона

Этапы выполняются по порядку; следующий начинается только после ожидаемого результата предыдущего. В Windows команды выполняются в PowerShell из корня клона так же, как в Linux, с отличиями: интерпретатор окружения — `.venv\Scripts\python` вместо `.venv/bin/python`, `curl` — `curl.exe`, `grep` — `Select-String`.

**1. Подготовка и проверки.** Реквизиты Telegram для них не нужны.

```bash
git clone https://github.com/rail-ss/ml-model-monitoring.git
cd ml-model-monitoring
make setup        # .venv и зависимости
make all          # данные → модель → сценарии → Evidently → fairness → F1 от PSI
make test         # pytest и проверки конфигураций мониторинга
```

**2. Реквизиты Telegram** — по разделу [«Подключение Telegram»](#подключение-telegram).

**3. Запуск мониторинга и подтверждение S0.**

```bash
make switch SCENARIO=S0
make monitoring   # Prometheus, Alertmanager, экспортёр; ожидание готовности до 120 с
.venv/bin/python -m src.monitoring_check ready --scenario S0 --healthy
```

`make monitoring` завершается строкой «Мониторинг запущен»: цель `model` в состоянии up, правила `ModelF1Degradation` и `ModelMetricsUnavailable` загружены, Prometheus принял F1 = 0.5524 (сценарий S0) и порог 0.5300 — те же значения, что публикует экспортёр. `ready --healthy` дожидается нормы — F1 не ниже порога и ни одного алерта проекта в Pending или Firing — и печатает «Норма подтверждена». Каждая попытка заново проверяет все условия — готовность Prometheus и Alertmanager, метрики экспортёра, цель, правила и совпадение значений экспортёра и Prometheus; F1, порог, алерты и решение о норме берутся из попытки, в которой выполнены все условия. При невыполнении любого, например сразу после переключения сценария или при отказе Alertmanager во время ожидания, попытка повторяется целиком.

**4. Деградация S3 и FIRING.**

```bash
make switch SCENARIO=S3
.venv/bin/python -m src.monitoring_check alert ModelF1Degradation --state firing --scenario S3   # до 3 мин
```

Команда завершается, когда экспортёр публикует S3, а экземпляр алерта текущего уровня экспортёра (те же `scenario` и `intensity`) находится в Firing в Prometheus и тот же экземпляр — с теми же метками — активен в Alertmanager, обычно через 50–70 с. Экспортёр читается в каждой попытке: пока он недоступен или публикует некорректные метрики, Firing не подтверждается; затем в Telegram приходит `[FIRING] Сработал алерт: ModelF1Degradation`. Переходите к этапу 5 только после этого сообщения. Если срок истёк, команда завершается с ненулевым кодом, сценарий остаётся S3 — причину ищите по [incident_response.md](docs/incident_response.md#недоступность-метрик-modelmetricsunavailable).

**5. Возврат к S0 и RESOLVED.**

```bash
make switch SCENARIO=S0
.venv/bin/python -m src.monitoring_check alert ModelF1Degradation --state inactive
.venv/bin/python -m src.monitoring_check ready --scenario S0 --healthy
```

Алерт уходит из Prometheus и Alertmanager обычно через 10–30 с, `[RESOLVED] Алерт завершён: ModelF1Degradation` приходит в течение 1–1,5 мин после переключения. Завершение алерта само по себе не означает восстановления — `ModelF1Degradation` завершается и при исчезновении ряда F1; восстановление подтверждает `ready --scenario S0 --healthy`: F1 S0 не ниже порога и ни одного алерта проекта. Недоступный API, правило с ошибкой вычисления, некорректный ответ, а также алерт, подавленный в Alertmanager (silence, inhibit) или ещё не обработанный, не принимаются ни за Firing, ни за завершение: команда ждёт до срока и завершается ошибкой. Полный перечень проверок — в описании модуля `src/monitoring_check.py`.

**6. Остановка.**

```bash
make stop
```

Результаты проверки воспроизводимости из чистого клона — в [experiment_results.md, «Воспроизводимость»](docs/experiment_results.md#воспроизводимость).

## Команды Makefile

| Команда | Назначение |
|---|---|
| `make setup` | Создаёт `.venv` интерпретатором `python3.12` в Linux и `py -3.12` в Windows (другой: `make setup PYTHON=/путь/python3.12`), устанавливает `requirements.txt`, выполняет `pip check`. Существующее окружение Python 3.12 используется повторно |
| `make all` | Полный цикл из 8 этапов, таблица ниже |
| `make monitoring` | Проверяет наличие результатов `make all`, файлов реквизитов Telegram и демона Docker, задаёт права чтения конфигураций мониторинга, при отсутствии файла сценария выбирает S0, запускает `docker compose up -d` и ждёт готовности командой `python -m src.monitoring_check ready`: `/-/ready` Prometheus и Alertmanager, все три метрики экспортёра (`ml_model_f1_score`, `ml_model_f1_reference`, `ml_model_f1_threshold`), цель `model` в состоянии up, оба правила алертов загружены (health ok), F1 и порог приняты Prometheus. Общий срок ожидания — `WAIT_SECONDS` (120 с), каждый HTTP-запрос — не дольше `REQUEST_TIMEOUT` (5 с); по истечении срока выводятся причина и состояние контейнеров, код ненулевой. Модель не обучается |
| `make test` | `pytest -q -ra`, затем `promtool check config` для `prometheus.yml` с правилами, `promtool test rules` и `amtool check-config` — локальными инструментами из PATH или каталога окружения (`.venv/bin`, в Windows `.venv\Scripts`; другие: `PROMTOOL=…`, `AMTOOL=…`), при их отсутствии — образами Docker Compose. Успех — только если подключены 1 файл правил и 2 правила. Реквизиты Telegram не нужны. Без инструментов и Docker завершается ошибкой |
| `make stop` | `docker compose down`: удаляет контейнеры и сеть только этого проекта; тома `prometheus-data` и `alertmanager-data`, данные и модель сохраняются |
| `make switch SCENARIO=S3 [INTENSITY=70]` | Переключение сценария экспортёра |
| `make help` | Список команд |

Этапы `make all` и отдельные команды:

| Этап | Команда | Модуль | Результат |
|---|---|---|---|
| 1. Исходный датасет | `make dataset` | `src.tasks dataset`: SHA-256 по `data/raw/SHA256SUMS`, строго как `sha256sum --strict -c` | Наличие и целостность XLS |
| 2. Подготовка данных, выборки | `make data` | `src.prepare_data` | `data/processed/{train,reference,current}.csv`, `reports/data_preparation.json` |
| 3. CV, обучение, порог, метрики Reference | `make train` | `src.train` | `models/`, `reports/cross_validation.json`, `threshold_selection.json`, `reference_metrics.json` |
| 4. Проверка сохранённой модели | `make verify` | `src.verify_model` | `reports/model_verification.json` |
| 5. Сценарии S0–S3 | `make drift` | `src.generate_drift` | `data/processed/drift/`, `reports/drift/` |
| 6. Evidently | `make evidently` | `src.monitor_drift` | `reports/evidently/*.html`, `drift_monitoring.json` |
| 7. Fairness | `make fairness` | `src.evaluate_fairness` | `reports/fairness/` |
| 8. F1 от PSI и графики | `make quality` | `src.quality_experiment` | `data/processed/quality/`, `reports/quality/` |

Рецепты Makefile — простые вызовы Python без возможностей оболочки, поэтому одинаково выполняются в `cmd.exe` и `sh`; общая логика команд — в `src/tasks.py` (только стандартная библиотека), этапы — существующие модули `src/`. Переопределения задаются в командной строке `make` (`PYTHON`, `VENV`, `PY`, `RAW_DIR`, `PROMTOOL`, `AMTOOL`, `COMPOSE`, `ALERTMANAGER_SECRETS_DIR`, `WAIT_SECONDS`, `REQUEST_TIMEOUT`); корень проекта может содержать пробелы и кириллицу (рецепты используют относительные пути), явно задаваемые `PY` и `VENV` — без пробелов. Python в командах `make` работает в режиме UTF-8 (`PYTHONUTF8=1`), а выборки, сценарии и JSON-отчёты записываются с переносом строки LF на любой ОС. Детерминированные выборки воспроизводятся побайтно (SHA-256 — в [experiment_results.md, «Воспроизводимость»](docs/experiment_results.md#воспроизводимость)); метрики в отчётах воспроизводятся численно, а служебные поля различаются: время создания модели (`created_at`) и длительность обучения и кросс-валидации — между запусками, версии библиотек — между окружениями; файл модели `.cbm` содержит время обучения и идентификатор. `RAW_DIR` задаёт каталог исходного датасета: этап 1 проверяет SHA-256 файла по `SHA256SUMS` этого каталога, этап 2 загружает тот же файл.

Этапы выполняются строго последовательно, в том числе при `make -j`. При ошибке любого этапа выводится `ОШИБКА [этап] … завершился с кодом N. Следующие этапы не выполнялись.`, `make` возвращает ненулевой код, итоговое сообщение об успехе не печатается; это верно и для `make -k`. Повторный запуск безопасен: подготовка данных и обучение перезаписывают свои файлы теми же значениями (выборки совпадают побайтно, отчёты обучения — без учёта времени выполнения, модель — по деревьям и прогнозам), а модули сценариев, Evidently, fairness и экспериментов формируют комплект во временном каталоге и заменяют прежние файлы только после проверки. Исходный датасет не изменяется. Отдельные команды не запускают предыдущие этапы и требуют их результатов; при их отсутствии модуль сообщает причину и завершается с кодом 1.

На этапах 6 и 8 numpy выводит `RuntimeWarning: invalid value encountered in divide`: на уровне искажения 100% все значения `PAY_0` равны 0, и корреляция с постоянным столбцом при построении визуализаций Evidently не определена. На PSI и F1 это не влияет — в отчёты не записываются NaN и Infinity.

## Модель и сценарии мониторинга

Выборки Train (60%), Reference (20%) и Current (20%) разделены по группам строк с одинаковыми признаками, без пересечений. CatBoost (22 признака без `SEX` и `ID`, `auto_class_weights="Balanced"`, `random_seed=42`) проходит 5-кратную кросс-валидацию, порог 0,5504 подбирается по OOF-прогнозам Train. Эталон: F1 0,5462 и ROC-AUC 0,7811 на Reference.

| Сценарий | Изменение Current | F1 | Обнаружение |
|---|---|---:|---|
| S0 | Нет | 0,5524 | Дрейфа нет |
| S1 | `AGE + 5` | 0,5549 | Дрейф `AGE`, PSI 1,11 |
| S2 | Доля дефолтов 40% | 0,6411 | Target Drift, PSI 0,15 |
| S3 | `PAY_0 = 0` у 50% строк | 0,5083 | Дрейф `PAY_0`, F1 ниже порога 0,53 |

Во всех сценариях используются одна модель и неизменный порог классификации. Подробно — в [experiment_results.md](docs/experiment_results.md).

## Экспортируемые метрики и правила алертов

| Метрика | Метки | Значение |
|---|---|---|
| `ml_model_f1_score` | `scenario`, `intensity` | F1 класса 1 активного сценария по прогнозам сохранённой модели |
| `ml_model_f1_reference` | — | F1 на Reference той же моделью |
| `ml_model_f1_threshold` | — | Порог алерта `F1_ALERT_THRESHOLD` = 0,53 из `src/config.py` |

Экспортёр (`src/metrics_exporter.py`) загружает модель и порог из метаданных, проверяет выборку сценария по SHA-256 из отчётов и рассчитывает F1 заново при изменении сценария или входных файлов; готовые F1 из отчётов не публикуются. Публикуется один ряд — активного сценария. При любой ошибке (неизвестный сценарий, изменённая выборка, повреждённый отчёт) ряд `ml_model_f1_score` не публикуется, а не заменяется нулём или прежним значением; причина пишется в журнал, после исправления F1 публикуется снова без перезапуска.

Правила — `monitoring/rules/model_alerts.yml`; сбор метрик и вычисление правил — каждые 10 с.

| Алерт | Условие | `for` | Важность |
|---|---|---|---|
| `ModelF1Degradation` | `ml_model_f1_score{job="model"} < ignoring (scenario, intensity) group_left ml_model_f1_threshold{job="model"}` | 30 с | `critical` |
| `ModelMetricsUnavailable` | `up{job="model"} == 0`, цель отсутствует, либо нет ряда F1 или порога | 30 с | `warning` |

Описание `ModelF1Degradation` содержит фактическое F1, порог, сценарий и интенсивность. Отсутствие F1 не считается ни нормальным, ни нулевым качеством: его обнаруживает `ModelMetricsUnavailable`. Alertmanager (`monitoring/alertmanager.yml`) группирует по `alertname` и `job`: `group_wait` 10 с, `group_interval` 1 мин, `repeat_interval` 1 ч, `send_resolved: true`. Сообщения формирует шаблон `monitoring/templates/telegram.tmpl`: `[FIRING] Сработал алерт: …` и `[RESOLVED] Алерт завершён: …`. Заголовок RESOLVED не означает восстановления: `ModelF1Degradation` завершается и при исчезновении ряда F1. Восстановление подтверждает F1 не ниже порога при неактивном `ModelMetricsUnavailable`.

Сервисы работают в одной сети Compose, Prometheus опрашивает `model-exporter:8000`. Порты 9090, 9093 и 8000 опубликованы только на 127.0.0.1. Экспортёр получает код, данные, модель и отчёты только для чтения, корневая файловая система контейнера — только для чтения.

## Подключение Telegram

Токен бота и chat ID в репозитории не хранятся. Alertmanager v0.35.1 читает их из файлов (`bot_token_file`, `chat_id_file`) при каждой отправке; переменные окружения в YAML не подставляются. Каталог с файлами подключается в контейнер только для чтения из `ALERTMANAGER_SECRETS_DIR`, по умолчанию `~/.config/ml-model-monitoring/alertmanager` (в Windows — `%USERPROFILE%\.config\ml-model-monitoring\alertmanager`). Без каталога и обоих непустых файлов `make monitoring` завершается ошибкой, а Compose не создаёт каталог. Каталог по умолчанию `make` и `docker-compose.yml` вычисляют одинаково — от `HOME`, а если он не задан (обычно в Windows), от `USERPROFILE`, — поэтому команды `docker compose` без `make` (`stop`, `start`, `exec`, `up`) получают то же подключение. Если каталог задан через `ALERTMANAGER_SECRETS_DIR`, задайте переменную и для прямых команд `docker compose`.

1. Создайте бота у `@BotFather` и отправьте ему сообщение из нужного чата. Числовой chat ID можно получить методом `getUpdates` Bot API; ответ содержит идентификаторы, не публикуйте его.
2. Создайте каталоги и два файла **в текстовом редакторе**, а не аргументами команд, чтобы значения не попали в историю оболочки. Linux:

   ```bash
   install -d -m 700 ~/.config/ml-model-monitoring
   install -d -m 711 ~/.config/ml-model-monitoring/alertmanager
   chmod 700 ~/.config/ml-model-monitoring
   chmod 711 ~/.config/ml-model-monitoring/alertmanager
   # ~/.config/ml-model-monitoring/alertmanager/telegram_bot_token — токен, одна строка
   # ~/.config/ml-model-monitoring/alertmanager/telegram_chat_id   — числовой chat ID, одна строка
   chmod 644 ~/.config/ml-model-monitoring/alertmanager/telegram_bot_token \
             ~/.config/ml-model-monitoring/alertmanager/telegram_chat_id
   stat -c '%a %U %F %n' ~/.config/ml-model-monitoring \
     ~/.config/ml-model-monitoring/alertmanager ~/.config/ml-model-monitoring/alertmanager/telegram_*
   ```

   Ожидаются права `700` и `711` у каталогов, `644` и `regular file` у файлов. Символьные ссылки не используйте: цель ссылки вне каталога в контейнере недоступна. Каталог с правами 700 закрывает доступ остальным пользователям хоста; Alertmanager в контейнере работает от `nobody`, и ему достаточно прохода по каталогу (`x`) и чтения файлов (`r`). Если секреты лежат в другом месте, закрытым (700) должен быть его родительский каталог. Схема рассчитана на rootful Docker в Linux без переназначения пользователей; в rootless Docker, при `userns-remap`, в Docker Desktop и при SELinux (метка `:z`) фактический доступ может отличаться — тогда выдайте чтение пользователю, соответствующему `nobody` контейнера, через ACL.

   Windows (PowerShell):

   ```powershell
   $dir = "$env:USERPROFILE\.config\ml-model-monitoring\alertmanager"
   New-Item -ItemType Directory -Force $dir | Out-Null
   New-Item -ItemType File "$dir\telegram_bot_token", "$dir\telegram_chat_id" | Out-Null
   notepad "$dir\telegram_bot_token"     # токен, одна строка; сохранить в UTF-8 без BOM
   notepad "$dir\telegram_chat_id"       # числовой chat ID, одна строка
   Get-ChildItem -Force $dir | Select-Object Name, Length, LinkType
   (Get-Acl $dir).Access | Select-Object IdentityReference, FileSystemRights, IsInherited
   ```

   Файлы создаются заранее, иначе Блокнот добавит к имени `.txt`. Ожидаются два обычных файла (`LinkType` пуст) ненулевой длины; доступ к каталогу — только у вашей учётной записи, `SYSTEM` и `Administrators` (права профиля пользователя наследуются). Не размещайте реквизиты в общих, сетевых и синхронизируемых каталогах. Права POSIX в Windows не применяются: Docker Desktop предоставляет подключённые файлы контейнеру для чтения, доступ к ним на хосте ограничивает ACL профиля.
3. Не показывайте токен и chat ID на скриншотах, в журналах и отчётах; не запускайте Alertmanager с `--log.level=debug` — на этом уровне в журнал попадает chat ID. Пользователь `root` и участники группы `docker` хоста (в Windows — администраторы и пользователи Docker Desktop) могут прочитать файлы реквизитов.

Проверка доступности реквизитов пользователю контейнера без вывода содержимого:

```bash
docker compose exec -T alertmanager sh -c 'id -un; for f in /etc/alertmanager/secrets/telegram_bot_token \
  /etc/alertmanager/secrets/telegram_chat_id; do if test -r "$f" && test -s "$f"; then \
  echo "$f: readable"; else echo "$f: NOT readable"; fi; done'
curl -fsS http://127.0.0.1:9093/metrics | grep -E 'alertmanager_notifications_(failed_)?total\{integration="telegram"'
```

В Windows используйте PowerShell и однострочный вариант без переносов `\` и двойных кавычек: `docker compose exec -T alertmanager sh -c 'id -un; for f in /etc/alertmanager/secrets/telegram_bot_token /etc/alertmanager/secrets/telegram_chat_id; do if test -r $f && test -s $f; then echo $f: readable; else echo $f: NOT readable; fi; done'` и `curl.exe -fsS http://127.0.0.1:9093/metrics | Select-String 'alertmanager_notifications_(failed_)?total\{integration="telegram"'`.

Ожидается `nobody` и `readable` для обоих файлов; после уведомлений счётчик `alertmanager_notifications_total{integration="telegram"}` растёт, а `failed_total` остаётся 0. Счётчик подтверждает успешный ответ Telegram API; получение подтверждается сообщением в чате. Если файл недоступен, исправьте права и выполните `docker compose restart alertmanager`.

## Переключение сценариев

Активный сценарий задаётся локальным файлом `monitoring/active_scenario.json`; экспортёр перечитывает его при каждом опросе, перезапуск не нужен.

```bash
make switch SCENARIO=S0                  # S0, S1, S2 или основной S3 (интенсивность 50%)
make switch SCENARIO=S3 INTENSITY=70     # уровень S3: 0, 10, …, 100
# то же без make: .venv/bin/python -m src.metrics_exporter switch S3 --intensity 70  (Windows: .venv\Scripts\python)
```

Команда проверяет значение и атомарно заменяет файл; некорректный сценарий отклоняется с кодом ошибки. Ожидаемые F1: S0 0,5524, S1 0,5549, S2 0,6411, S3 0,5083, S3 70% 0,4858. Алерт `ModelF1Degradation` появляется в Firing через 40–60 с после переключения на уровень ниже порога, сообщение — примерно через 10 с после этого. Метки `scenario` и `intensity` входят в ряд F1, поэтому смена уровня S3 при активном алерте завершает прежний алерт и начинает новый; `alert … --state firing --scenario S3` ждёт экземпляр уровня, который публикует экспортёр, и в Prometheus, и в Alertmanager: прежний уровень не засчитывается, даже пока обе системы ещё показывают его экземпляр (после `make switch` — до 20 с: опрос экспортёра и вычисление правил раз в 10 с). Ожидание `--state inactive` и алерта `ModelMetricsUnavailable` экспортёр не читает.

Проверка работающего мониторинга одной командой — те же проверки, что в `make monitoring`, и ожидание состояния алерта:

```bash
.venv/bin/python -m src.monitoring_check ready [--scenario S0] [--healthy]   # цели, правила, F1 в Prometheus, активные алерты
.venv/bin/python -m src.monitoring_check alert ModelF1Degradation --state firing [--scenario S3]   # или --state inactive
.venv/bin/python -m src.monitoring_check alert ModelMetricsUnavailable --state firing             # или --state inactive
```

Срок ожидания — `--timeout` (120 с для `ready`, 180 с для `alert`), HTTP-запрос целиком, включая медленную передачу ответа, — не дольше `--request-timeout` (5 с) и не дольше остатка срока, пересчитанного перед запросом; после срока новые запросы не начинаются, а результат, полученный после срока, не засчитывается; при истечении срока выводится причина и код 1. Оба параметра — конечные числа больше 0. Запросы идут напрямую, без прокси из переменных окружения; поддерживаются адреса `http://` (`--prometheus-url`, `--alertmanager-url`, `--exporter-url`). Те же сведения вручную:

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^ml_model_f1_'
curl -fsSG http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=up{job="model"}'          # "1"
curl -fsSG http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=ml_model_f1_score'
curl -fsS http://127.0.0.1:9090/api/v1/rules | python3 -c '
import json, sys
rules = [r for g in json.load(sys.stdin)["data"]["groups"] for r in g["rules"]]
print([(r["name"], r["health"], r.get("state")) for r in rules])'
curl -fsS http://127.0.0.1:9090/api/v1/alerts
curl -fsS http://127.0.0.1:9093/api/v2/alerts
docker compose logs --since 15m model-exporter
```

Недоступность экспортёра: `docker compose stop model-exporter` — через 40–60 с `ModelMetricsUnavailable` в Firing; `docker compose start model-exporter` — алерт завершается. Веб-интерфейсы: Prometheus `http://127.0.0.1:9090` (`/query`, `/alerts`, `/targets`), Alertmanager `http://127.0.0.1:9093`.

## Тесты и проверки конфигураций

```bash
make test
# или отдельно:
.venv/bin/python -m pytest -q -ra
# Windows: .venv\Scripts\python -X utf8 -m pytest -q -ra
```

| Файл | Что проверяется |
|---|---|
| `tests/test_data_preparation.py`, `test_split_leakage.py`, `test_reproducibility.py`, `test_model_persistence.py` | Загрузка и неизменность исходного файла, ошибки структуры, нормализация, дубликаты, отсутствие пересечений `ID` и групп между выборками и фолдами, OOF-прогнозы, воспроизводимость разбиения и порога, сохранение и загрузка модели, метаданные |
| `tests/test_drift.py`, `test_drift_outputs.py` | Правила S0–S3, вложенность уровней, независимость отбора от меток, проверка Current по SHA-256, сбои записи и сохранение прежнего комплекта |
| `tests/test_evidently.py`, `test_monitor_drift.py` | PSI Evidently, обнаружение дрейфа `AGE` и Target Drift, согласованность входных отчётов |
| `tests/test_fairness.py` | DPD, DI, TPR, FPR на вручную рассчитанных примерах, границы правила четырёх пятых, неопределённые показатели, согласованность CSV и JSON |
| `tests/test_quality_monitoring.py` | Эксперименты F1 от PSI, экспортёр: F1 по порогу из метаданных, переключение сценариев, отсутствие F1 при ошибках и восстановление; правила Prometheus и `promtool` |
| `tests/test_makefile.py` | Переносимость рецептов: только вызовы Python, без Bash, оболочки и команд Linux; пути Python для Windows и Linux. С `make` — в копии проекта с собственным окружением в пути с пробелами и кириллицей: порядок этапов `make all`, в том числе при `-j4`; остановка после сбоя этапа при `-k`; последовательное выполнение нескольких целей; отказ без окружения; проверка контрольной суммы датасета; `make monitoring` без обучения; `make stop` и `make switch`; `make help` до `make setup` |
| `tests/test_tasks.py` | Команды Makefile (`src/tasks.py`) в Windows и Linux: порядок этапов и остановка при ошибке с кодом этапа; строгий разбор `SHA256SUMS`; пути окружения Python; требование Python 3.12; мониторинг без обучения, ограниченное ожидание готовности и отказ при неготовности, предварительные условия, каталог реквизитов — та же строка, что подставляет `docker-compose.yml` (`HOME`, иначе `USERPROFILE`), одна и та же для `make monitoring` и `make stop`; корень проекта с пробелами и кириллицей; права конфигураций в Linux; остановка без удаления томов; проверка конфигураций без каталога реквизитов Telegram, на копиях правил и шаблонов проверяемого проекта, отказ при коде 0 без найденных правил и при ошибке `amtool`, удаление временного каталога при ошибке, Ctrl+C и (POSIX) сигналах; с настоящими `promtool` и `amtool` — загрузка двух правил и отказ при неизвестном поле `prometheus.yml` |
| `tests/test_line_endings.py` | Перенос строки LF в выборках, сценариях и JSON-отчётах независимо от ОС |
| `tests/test_monitoring_check.py` | Ожидание готовности на локальном HTTP-сервере: штатное завершение, зависший запрос к `/-/ready`, `/metrics` и API Prometheus, медленная передача заголовков и тела, прокси из окружения, некорректные ответы API, недоступный сервис, отсутствие `ml_model_f1_score` или `ml_model_f1_reference`, цель down, не загруженные или не вычисленные правила, отсутствие рядов в Prometheus, другой сценарий; подтверждение нормы (`--healthy`), недоступный API не считается завершением алерта; ожидание Firing с фильтром сценария и завершения алерта; неполные ответы API, неизвестные, подавленные и необработанные алерты; метрики экспортёра с повреждёнными метками, NaN, Inf и значениями вне [0, 1], повторяющиеся ряды и неоднозначный порог; расхождение экспортёра и Prometheus при смене сценария; повторная проверка готовности сервисов, цели и правил в каждой попытке; сопоставление экземпляров алерта Prometheus и Alertmanager по меткам и с текущим уровнем экспортёра, в том числе при смене уровня S3, когда обе системы ещё показывают прежний экземпляр; недоступный экспортёр и некорректные метрики при ожидании Firing; независимость `inactive` и `ModelMetricsUnavailable` от экспортёра; ошибка правила при ожидании алерта; общий срок при зависшем последнем запросе и нескольких медленных ответах; прерывание медленного ответа HTTP/1.0 и `Connection: close`; отсутствие запроса после отмены (сервер не получает GET); зависшее разрешение имени не накапливает потоки; Ctrl+C во время ожидания — код 130 без трассировки стека; интенсивность основного S3 вне уровней эксперимента (`--corruption-rate 0.25`) |

Часть тестов использует результаты `make all` (`data/processed/`, `models/`, `reports/`), `promtool` в PATH или `make` и без них пропускается с указанием причины; в Windows без режима разработчика пропускаются 4 теста защиты от символьных ссылок (создать ссылку там не может ни тест, ни пользователь), а 2 теста прерывания сигналами POSIX заменяет проверка Ctrl+C; полный набор выполняется после `make all` при установленных инструментах. Результаты `make all` используются целиком. Например, `test_fairness_on_project_data` пропускается, только если нет хотя бы одного из файлов `data/processed/reference.csv`, модели, `reports/drift/scenarios.json` и `degradation_experiment.json`; если они есть, а другие результаты (выборки сценариев, отчёты) отсутствуют или повреждены, тест завершается ошибкой, а не пропускается: неполный комплект результатов считается ошибкой. Фактические результаты — в [experiment_results.md](docs/experiment_results.md#воспроизводимость).

Правила проверяются `promtool test rules` по `monitoring/tests/model_alerts_test.yml`: нормальный F1, нарушение короче `for`, устойчивое снижение и восстановление, недоступность экспортёра, отсутствие F1 при `up = 1`. `prometheus.yml` подключает правила по пути контейнера `/etc/prometheus/rules/*.yml`, поэтому локальный `promtool check config` проверяет временную копию `prometheus.yml`, в которой этот путь указывает на `monitoring/rules` проверяемого проекта; в Compose проверяется исходный файл в контейнере. В обоих случаях `make test` требует в выводе строки `SUCCESS: 1 rule files found` и `SUCCESS: 2 rules found`: код 0 без них означает, что шаблон `rule_files` не нашёл файлов. `alertmanager.yml` подключает шаблон по пути контейнера `/etc/alertmanager/templates/*.tmpl`; шаблон, не найденный по этому пути, `amtool` пропускает без ошибки, поэтому локально проверяется временная копия, где путь указывает на `monitoring/templates`. Временные копии удаляются и при ошибке, и при прерывании. `amtool check-config` не читает файлы токена и chat ID (требуется только, чтобы `bot_token_file` и `chat_id_file` были заданы); при проверке образом Compose вместо каталога реквизитов подключается пустой временный каталог, поэтому `make test` выполняется до подготовки реквизитов Telegram. Prometheus и Alertmanager в контейнерах читают конфигурации от `nobody`; при клонировании с `umask 077` файлы недоступны, поэтому в Linux `make monitoring` и `make test` выставляют права 644 на файлы конфигураций, правил, тестов и шаблона и 755 на их каталоги; в Windows права POSIX не применяются, доступ к подключённым файлам предоставляет Docker Desktop. Локальные `promtool` и `amtool` в Windows — `promtool.exe` и `amtool.exe` из официальных архивов `prometheus-3.13.5.windows-amd64.zip` и `alertmanager-0.35.1.windows-amd64.zip` (GitHub Releases, сверка по `sha256sums.txt`) в PATH или `.venv\Scripts`; без них `make test` проверяет конфигурации образами Compose. Экспортёр работает от `root` контейнера; при `userns-remap` и `umask 077` он не прочитает данные проекта — используйте rootful или rootless Docker.

## Запуск модулей без Makefile

Пакетная часть — этапы `make all` по порядку. В Windows задайте `$env:PYTHONUTF8 = 1` (как делает `make`): иначе при выводе в файл или канал кодировка консоли по умолчанию может не вместить кириллицу сообщений.

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1; $env:PYTHONUTF8 = 1
python -m pip install -r requirements.txt
python -m src.tasks dataset                             # SHA-256 исходного датасета
python -m src.prepare_data && python -m src.train && python -m src.verify_model
python -m src.generate_drift      # --age-shift 5 --target-rate 0.40 --corruption-rate 0.50 --random-state 42
python -m src.monitor_drift
python -m src.evaluate_fairness
python -m src.quality_experiment
```

Мониторинг — те же шаги, что `make monitoring`. Нужны результаты пакетной части, реквизиты Telegram (раздел [«Подключение Telegram»](#подключение-telegram)), Docker Compose v2 и свободные порты 9090, 9093 и 8000. Сценарий выбирается **до** запуска экспортёра: без файла `monitoring/active_scenario.json` экспортёр не публикует `ml_model_f1_score`.

```bash
python -m src.metrics_exporter switch S0
# Только Linux: Prometheus и Alertmanager читают конфигурации от nobody.
chmod 644 monitoring/prometheus.yml monitoring/alertmanager.yml monitoring/rules/*.yml \
  monitoring/templates/*.tmpl monitoring/tests/*.yml
chmod 755 monitoring/rules monitoring/templates monitoring/tests
docker compose up -d                                        # Prometheus, Alertmanager, model-exporter
python -m src.monitoring_check ready --scenario S0 --healthy
```

Prometheus опрашивает контейнер `model-exporter` из Compose, поэтому `src.monitoring_check` проверяет все три сервиса Compose. Экспортёр без Docker (`python -m src.metrics_exporter serve`, 127.0.0.1:8000) подходит только для просмотра `/metrics`: он занимает терминал до Ctrl+C, команды проверки (`curl -fsS http://127.0.0.1:8000/metrics`) выполняются во втором терминале с активированным `.venv`; Prometheus его не опрашивает, а одновременно с Compose он не запустится — порт 8000 занят.

Каждый модуль принимает пути каталогов параметрами (`--help`), проверяет входные файлы по контрольным суммам предыдущих этапов и при ошибке выводит причину и завершается с кодом 1. Модули сценариев, Evidently, fairness и экспериментов при ошибке сохраняют прежний комплект результатов. Модель загружается так:

```python
from src.data import load_split
from src.modeling import load_model

model = load_model()                                  # модель и метаданные из models/
data = load_split("data/processed/reference.csv")
proba = model.predict_proba(data)                     # вероятность класса 1
labels = model.predict(data)                          # proba >= порога из метаданных
```

## Основные результаты

| Показатель | Результат |
|---|---|
| Качество модели на Reference | F1 0,5462, ROC-AUC 0,7811 при пороге классификации 0,5504; кросс-валидация — F1 0,5354 ± 0,0162 |
| Обнаружение дрейфа Evidently | S1 — дрейф `AGE` (PSI 1,11), S2 — Target Drift (PSI 0,15), S3 — дрейф `PAY_0` (PSI 0,29), S0 — дрейфа нет |
| Fairness по полу | DI 1,014–1,074 во всех выборках — в пределах ориентира 0,8–1,25 |
| Мониторинг F1 | S0 — 0,5524; S3 — 0,5083 ниже порога 0,53: `ModelF1Degradation` в Firing; после возврата к S0 алерт снят; остановка экспортёра обнаружена `ModelMetricsUnavailable` |
| Уведомления | Работоспособность механизма уведомлений Telegram подтверждена практическими испытаниями: FIRING и RESOLVED обоих алертов |
| Воспроизводимость и тесты | `make all` из чистого клона воспроизводит 97 показателей и выборки побайтно; 575 автоматических тестов без пропусков |

![F1 модели в Prometheus: норма S0, деградация S3 и восстановление](docs/images/prometheus_f1_degradation_recovery.png)

Подробно, с привязкой к испытаниям, — [experiment_results.md, «Сквозная проверка мониторинга»](docs/experiment_results.md#сквозная-проверка-мониторинга).

## Материалы для защиты

Презентация результатов проекта (15 основных и 3 резервных слайда) и текст выступления — в каталоге [`docs/presentation/`](docs/presentation/).

| Материал | Файл |
|---|---|
| Презентация PowerPoint с заметками докладчика | [ML_Model_Monitoring_Presentation.pptx](docs/presentation/ML_Model_Monitoring_Presentation.pptx) |
| PDF-версия презентации | [ML_Model_Monitoring_Presentation.pdf](docs/presentation/ML_Model_Monitoring_Presentation.pdf) |
| Текст выступления (основная часть около 10 минут), хронометраж и ответы на вопросы | [ML_Model_Monitoring_Defense_Script.docx](docs/presentation/ML_Model_Monitoring_Defense_Script.docx) · [ML_Model_Monitoring_Defense_Script.md](docs/presentation/ML_Model_Monitoring_Defense_Script.md) |

Числа и снимки экрана на слайдах взяты из [experiment_results.md](docs/experiment_results.md), `docs/images/` и `docs/evidence/issue-6/`. PDF-версия отрисована без PowerPoint, поэтому шрифты в ней могут незначительно отличаться от исходной презентации.

## Документы

| Документ | Содержание |
|---|---|
| [docs/experiment_results.md](docs/experiment_results.md) | Таблица соответствия требованиям задания, воспроизводимость, датасет, выборки, CV, порог, метрики, сценарии, Evidently, fairness, F1 от PSI, обоснование порогов, сквозная проверка, выводы и ограничения |
| [docs/incident_response.md](docs/incident_response.md) | Действия при Data Drift, Target Drift, снижении F1, недоступности метрик и изменении fairness |
| [docs/demo_script.md](docs/demo_script.md) | Подготовка и ход демонстрации, время срабатывания алертов, вопросы и ответы |
| [docs/images/](docs/images/) | Графики F1 от PSI, fairness, скриншоты отчётов Evidently; скриншоты итогового испытания мониторинга: график F1, цели Prometheus, Firing `ModelF1Degradation`, алерт в Alertmanager, восстановление, недоступность и восстановление экспортёра |
| [docs/evidence/issue-6/](docs/evidence/issue-6/) | Скриншоты испытаний мониторинга 02.12.2026, в том числе сообщения Telegram по шаблону проекта (`07-telegram-channel.png`, синтетические алерты) |
| [docs/evidence/issue-7/](docs/evidence/issue-7/README.md) | Указатель доказательств: испытания по ревизиям и обезличенные выписки из их отчётов |

## Ограничения

- F1 требует истинных меток; в реальном кредитном процессе дефолт известен через месяц. Мониторинг работает на заранее размеченных выборках и демонстрирует механизм.
- Сценарии искусственные и сформированы из одной выборки Current с одним `random_state`; результаты не являются интервальными оценками.
- Порог F1 0,53 обоснован на этих данных; на выборках около 3 600 строк возможны срабатывания без искажений (F1 одного фолда кросс-валидации — 0,5172).
- PSI одномерный, зависит от биннинга, не учитывает важность признака; критический PSI экспериментально не определён. Пороги Evidently 0,1 и 0,5 — технические.
- Fairness оценивается только по полу, групповыми метриками без статистических тестов; исключение `SEX` из признаков не гарантирует справедливости.
- `ModelMetricsUnavailable` обнаруживает отсутствие метрики, а не устаревшее значение; от устаревших значений защищает экспортёр, который при ошибке не публикует F1. Подмена файла выборки с сохранением inode, размера и времени изменения без пересчёта не обнаруживается.
- PSI и fairness не экспортируются в Prometheus; нет Grafana, других каналов уведомлений и автоматического переобучения.
- Секреты Telegram защищены правами файловой системы хоста; `root` и группа `docker` имеют к ним доступ.
- Мониторинг испытан в Linux в изолированной среде без внешней сети (защитный файл Compose, образ экспортёра из локальных wheel-файлов); доставка в Telegram подтверждена испытаниями `abe9d04` и `8a71e8d`, цепочка уведомлений с тех пор функционально не менялась. Работа непосредственно в Windows не испытывалась. Подробно — [experiment_results.md, «Ограничения»](docs/experiment_results.md#ограничения).
