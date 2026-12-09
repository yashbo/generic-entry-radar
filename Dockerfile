# Generic Entry Radar. One image, two entrypoints: `ui` (Streamlit, default, for Hugging Face Spaces) and `api` (FastAPI).
FROM python:3.12-slim

# Hugging Face runs containers as user 1000.
RUN useradd -m -u 1000 user && apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/user/app/src
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
RUN chmod +x docker-entrypoint.sh

EXPOSE 8501 8000
ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["ui"]
