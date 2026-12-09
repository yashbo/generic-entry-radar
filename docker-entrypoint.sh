#!/bin/sh
set -e
case "$1" in
  api) exec uvicorn entry_radar.api.main:app --host 0.0.0.0 --port "${PORT:-8000}" ;;
  ui)  exec streamlit run app.py --server.port=8501 --server.address=0.0.0.0 \
         --server.headless=true --browser.gatherUsageStats=false ;;
  *)   exec "$@" ;;
esac
