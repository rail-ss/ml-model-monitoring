# Окружение экспортёра метрик: зависимости из requirements.txt. Код, выборки, модель
# и отчёты подключаются из каталога проекта только для чтения (docker-compose.yml).
FROM python:3.12.3-slim
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
