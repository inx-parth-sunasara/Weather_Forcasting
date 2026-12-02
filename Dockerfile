FROM python:3.11-slim

ENV TZ=UTC \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    WEATHER_REQUIRE_REQUESTS=1 \
    PYTHONPATH=/app/src:/app \
    MPLCONFIGDIR=/app/.mplconfig \
    CARTOPY_DATA_DIR=/app/.local-share/cartopy

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libeccodes-dev \
    libgeos-dev \
    libproj-dev \
    proj-data \
    proj-bin \
    ffmpeg \
    fonts-dejavu-core \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake Cartopy Natural Earth shapefiles at build time
RUN mkdir -p /app/.local-share/cartopy /app/.mplconfig \
    && python -c "import cartopy.io.shapereader as s; [s.natural_earth(resolution=r, category=c, name=n) for r in ('110m','50m') for c,n in (('physical','coastline'),('physical','lakes'),('cultural','admin_0_countries'),('cultural','admin_1_states_provinces_lines'))]"

COPY config/ ./config/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tools/ ./tools/

RUN useradd -m -u 10001 appuser \
    && mkdir -p /app/data/raw /app/data/output /app/data/state /app/logs \
    && chown -R appuser:appuser /app

USER appuser

HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "scripts/healthcheck.py"]

ENTRYPOINT ["python", "scripts/run_scheduler.py"]
CMD ["--loop", "--profile", "full", "--mode", "full"]
