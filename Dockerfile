
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY .env.example ./.env.example

RUN useradd --create-home --shell /bin/bash datapilot \
    && mkdir -p /app/data/raw /app/data/upload_jobs /app/data/upload_previews \
    && chown -R datapilot:datapilot /app

USER datapilot
