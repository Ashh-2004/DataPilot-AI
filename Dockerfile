# Stage 1: Build React/Vite frontend
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Nginx frontend runtime
FROM nginx:1.27-alpine AS frontend

COPY infra/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=frontend-builder /frontend/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --retries=3 CMD wget -qO- http://127.0.0.1:80/ >/dev/null || exit 1

# Stage 3: Python FastAPI backend runtime
FROM python:3.11-slim AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY .env.example ./.env.example
COPY --from=frontend-builder /frontend/dist ./frontend/dist

RUN useradd --create-home --shell /bin/bash datapilot \
    && mkdir -p /app/data/raw /app/data/upload_jobs /app/data/upload_previews \
    && chown -R datapilot:datapilot /app

USER datapilot
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
