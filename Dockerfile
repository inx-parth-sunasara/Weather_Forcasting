FROM python:3.11-slim

# Install system dependencies required for Cartopy, GEOS, and ecCodes
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libeccodes-dev \
    libgeos-dev \
    libproj-dev \
    proj-data \
    proj-bin \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app/src
ENV MPLCONFIGDIR=/app/.mplconfig
ENV CARTOPY_DATA_DIR=/app/.local-share/cartopy

CMD ["python", "scripts/run_pipeline.py", "--help"]
