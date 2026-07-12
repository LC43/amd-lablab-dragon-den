FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

COPY app/ /app/app/
COPY assets/ /app/assets/
COPY htdocs/ /app/htdocs/

RUN mkdir -p /input /output /cache /work

ENV INPUT_PATH=/input/tasks.json
ENV OUTPUT_PATH=/output/results.json
ENV CACHE_DIR=/cache
ENV WORK_DIR=/work

EXPOSE 5173

ENTRYPOINT ["/docker-entrypoint.sh"]
CMD ["--help"]
