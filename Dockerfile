# AWAAZ backend + website in one container (Cloudflare Containers, or any Docker host).
FROM python:3.11-slim

# ffmpeg: lets the app read MP4 / M4A uploads (WAV, MP3, FLAC, OGG work without it)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# numba (used by librosa) caches compiled code here. Compile once at build time so the
# first visitor doesn't wait (api.py runs a warm-up analysis on import).
ENV NUMBA_CACHE_DIR=/app/.numba_cache \
    PYTHONUNBUFFERED=1 \
    PORT=8080
RUN python -c "import api" && chmod -R a+rwX /app/.numba_cache

EXPOSE 8080
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080}"]
