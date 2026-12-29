# Ready for Hugging Face Spaces (port 7860, non-root UID 1000), Render ($PORT), and local Docker
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    ALPHAFORGE_APP_MODE=family \
    ALPHAFORGE_DATA_DIR=/tmp/alphaforge_runs

RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data/demo ./data/demo
COPY playbook ./playbook
COPY scripts ./scripts

RUN pip install --upgrade pip && \
    pip install --no-cache-dir ".[ui]" && \
    mkdir -p /tmp/alphaforge_runs && \
    chown -R appuser:appuser /app /tmp/alphaforge_runs

USER appuser
EXPOSE 7860

CMD ["sh", "-c", "python -m alphaforge.web --host 0.0.0.0 --port ${PORT:-7860} --mode ${ALPHAFORGE_APP_MODE:-family}"]
