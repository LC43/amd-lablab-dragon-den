#!/bin/bash
set -e

if [ "${MODE}" = "web" ]; then
    exec python -m uvicorn app.web:app \
        --host 0.0.0.0 \
        --port "${PORT:-5173}" \
        --root-path "${ROOT_PATH:-}" \
        --forwarded-allow-ips '127.0.0.1,::1'
else
    exec python -m app.main "$@"
fi
