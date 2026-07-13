ARG PYTHON_VERSION=3.11
ARG DEBIAN_RELEASE=bookworm
ARG FIREWORKS_BASE_URL="https://goodomens.studio/fireworks-a8f4d21c-proxy/inference/v1"

# ---------------------------------------------------------------------------
# Stage 1 — build virtual environment
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VIRTUALENVS_CREATE=false

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --no-compile -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — runtime image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE}

ARG FIREWORKS_BASE_URL

LABEL org.opencontainers.image.title="Dragon Commentary" \
      org.opencontainers.image.description="AI-powered video commentary generation" \
      org.opencontainers.image.source="https://github.com/oak42000/dragon-commentary" \
      org.opencontainers.image.vendor="Oak42000" \
      org.opencontainers.image.ref.name="" \
      org.opencontainers.image.version="" \
      org.opencontainers.image.created=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    PATH="/opt/venv/bin:$PATH" \
    INPUT_PATH=/input/tasks.json \
    OUTPUT_PATH=/output/results.json \
    CACHE_DIR=/cache \
    WORK_DIR=/work \
    PORT=5173 \
    FIREWORKS_BASE_URL=${FIREWORKS_BASE_URL}

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser \
    && mkdir -p /input /output /cache /work /app \
    && chown -R appuser:appuser /input /output /cache /work /app

WORKDIR /app

COPY docker-entrypoint.sh /docker-entrypoint.sh
COPY --chown=appuser:appuser app/ /app/app/
COPY --chown=appuser:appuser assets/ /app/assets/
COPY --chown=appuser:appuser htdocs/ /app/htdocs/

RUN chmod +x /docker-entrypoint.sh

EXPOSE 5173

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" 2>/dev/null || exit 1

ENTRYPOINT ["/docker-entrypoint.sh"]
