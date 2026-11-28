# Мониторинг модели кредитного дефолта

Задача модели — по кредитному лимиту, истории платежей и другим признакам клиента предсказать дефолт в следующем месяце (1 — дефолт, 0 — платеж выполнен). На первом этапе подготовлены Python-окружение, тест Evidently на синтетических данных и конфигурации Prometheus и Alertmanager. Обучение классификатора, мониторинг дрейфа рабочих данных, сравнение качества по полу, расчёт F1 и оповещения о снижении качества запланированы на следующие этапы.

## Данные и каталоги

Default of Credit Card Clients содержит сведения о 30 000 клиентах на Тайване и включает 23 признака. Автор — I-Cheng Yeh. Исходный файл в формате XLS будет добавлен в задаче №2 с указанием авторства. [Карточка датасета в UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Каталог | Назначение | Состояние |
|---|---|---|
| `monitoring/` | Конфигурации Prometheus и Alertmanager | Сейчас |
| `tests/` | Автоматизированные проверки | Сейчас |
| `data/raw/` | Исходный файл UCI | При добавлении датасета |
| `src/` | Код обработки данных, модели и мониторинга | При реализации |
| `data/processed/` | Подготовленные выборки | Локально при обработке, исключён из Git |
| `models/` | Обученные модели | Локально при обучении, исключён из Git |
| `reports/` | Отчёты мониторинга | Локально при генерации, исключён из Git |

## Окружение Python

Для Linux x86-64 используйте CPython 3.12.3 с модулями venv и pip. Из корня проекта выполните команды в Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

В requirements.txt зафиксированы версии библиотек и их зависимостей. Для работы с XLS и таблицами предусмотрены xlrd, pandas и NumPy, для обучения и оценки — CatBoost и scikit-learn, для графиков — Matplotlib, для экспорта метрик — prometheus-client.

Для отчётов выбран Evidently 0.7.23. В этой версии доступны Report и DataDriftPreset из API 0.7.x. Тест сравнивает два числовых столбца с заведомо разными распределениями и проверяет результат отчёта. [Документация Evidently по DataDriftPreset](https://docs.evidentlyai.com/metrics/preset_data_drift)

## Prometheus и Alertmanager

На Linux нужны Docker Engine 28 или новее, доступ к демону Docker и Compose v2. Нижняя граница Engine учитывает изоляцию портов, опубликованных на localhost. Порты 9090 и 9093 на loopback должны быть свободны. Команды выполняются из одного каталога проекта. [Публикация портов Docker](https://docs.docker.com/engine/network/port-publishing/)

Для Prometheus выбран образ `prom/prometheus:v3.13.5`, для Alertmanager — `prom/alertmanager:v0.35.1`. Конфигурации прошли проверки Compose, promtool и amtool. Запуск и взаимодействие контейнеров ещё требуют проверки. На хосте с Docker выполните следующие команды.

```bash
docker compose config -q
docker compose run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml
docker compose run --rm --no-deps --entrypoint /bin/amtool alertmanager check-config /etc/alertmanager/alertmanager.yml
docker compose up -d
```

Проверьте готовность обоих сервисов и фактические привязки портов. Ожидаются успешные ответы HTTP и адреса 127.0.0.1:9090 и 127.0.0.1:9093.

```bash
curl -fsS --retry 10 --retry-connrefused --retry-delay 1 http://127.0.0.1:9090/-/ready
curl -fsS --retry 10 --retry-connrefused --retry-delay 1 http://127.0.0.1:9093/-/ready
docker compose port prometheus 9090
docker compose port alertmanager 9093
```

Prometheus опрашивает себя каждые 15 секунд. После первого сбора запрос должен вернуть ряд со значением 1. В списке activeAlertmanagers ожидается URL сервиса alertmanager на порту 9093. Последняя команда отдельно проверяет HTTP-доступность этого адреса из контейнера Prometheus.

```bash
curl -fsSG http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=up{job="prometheus"}'
curl -fsS http://127.0.0.1:9090/api/v1/alertmanagers
docker compose exec -T prometheus wget -qO- http://alertmanager:9093/-/ready
```

Корневой маршрут Alertmanager использует receiver `local` без внешних получателей. Для штатной остановки используйте команды ниже. Список контейнеров проекта должен стать пустым. Именованные тома с данными сохраняются между запусками.

```bash
docker compose down
docker compose ps -a
```

## Подключение будущего экспортёра на Linux

В сервисе prometheus параметр extra_hosts сопоставляет host.docker.internal с host-gateway. Чтобы определить адрес со стороны контейнера, после запуска выполните `docker compose exec -T prometheus cat /etc/hosts` и найдите запись host.docker.internal. Она должна указывать на внутренний IPv4-адрес Docker-моста хоста.

При реализации экспортёра привяжите его HTTP-сервер только к этому внутреннему адресу, например на порту 8000. Процесс, слушающий 127.0.0.1 хоста, через адрес моста недоступен. Публикация порта 8000 в Compose не требуется. Используйте хост, на котором доступ к этому адресу ограничен доверенной сетью контейнеров и отсутствует входящий маршрут к порту из внешних сетей. [Описание host-gateway в Docker](https://docs.docker.com/reference/cli/docker/container/run/#add-host)

После запуска экспортёра проверьте `docker compose exec -T prometheus wget -qO- http://host.docker.internal:8000/metrics`. Когда запрос начнёт возвращать метрики, добавьте в scrape_configs отдельную задачу с целью host.docker.internal:8000, примените конфигурацию и проверьте значение up для новой задачи.
