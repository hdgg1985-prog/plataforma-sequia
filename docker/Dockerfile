# Imagen única para la API (FastAPI) y el frontend (Streamlit)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 PIP_NO_CACHE_DIR=1
# Cliente PostgreSQL (pg_dump/pg_restore para respaldos) y librerías de Chromium para Kaleido (exportación PNG/SVG)
RUN apt-get update && apt-get install -y --no-install-recommends \
        postgresql-client libgomp1 libnss3 libatk-bridge2.0-0 libcups2 libxcomposite1 libxdamage1 libxrandr2 \
        libgbm1 libxkbcommon0 libpango-1.0-0 libasound2 fonts-dejavu-core curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt && python -c "import kaleido; kaleido.get_chrome_sync()"
COPY . .
RUN useradd -m -u 1000 app && mkdir -p artifacts datasets reports/generados backups secrets && chown -R app:app /app
USER app
EXPOSE 8000 8501
