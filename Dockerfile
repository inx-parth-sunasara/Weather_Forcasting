FROM python:3.11-slim

ENV TZ=UTC \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    WEATHER_REQUIRE_REQUESTS=1 \
    PYTHONPATH=/app/src:/app \
    MPLCONFIGDIR=/app/.mplconfig \
    CARTOPY_DATA_DIR=/app/.local-share/cartopy

RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && apt-get install -y --no-install-recommends \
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

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

# Bake Cartopy Natural Earth shapefiles into world-readable CARTOPY_DATA_DIR
RUN mkdir -p /app/.local-share/cartopy /app/.mplconfig \
    && python -c "import cartopy, cartopy.io.shapereader as s; cartopy.config['data_dir']='/app/.local-share/cartopy'; [s.natural_earth(resolution=r, category=c, name=n) for r,c,n in (('10m','physical','lakes'),('110m','physical','coastline'),('110m','physical','lakes'),('110m','cultural','admin_0_countries'),('110m','cultural','admin_1_states_provinces_lines'),('50m','physical','coastline'),('50m','physical','lakes'),('50m','cultural','admin_0_countries'),('50m','cultural','admin_1_states_provinces_lines'))]" \
    && chmod -R a+rX /app/.local-share/cartopy

COPY data/shapefiles/ ./data/shapefiles/
RUN chmod -R a+rX /app/data/shapefiles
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
