# syntax=docker/dockerfile:1
# --------------------------------------------------------------------------
# RTO Sahayak — app image (API + UI + MCP server share one image)
#
# One image, three entrypoints. API, UI and MCP server all import the same
# `app` package, so three images would triple build time and risk version skew
# between them for no benefit.
# --------------------------------------------------------------------------
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Keep the sarvam-1 download inside the image's own cache dir so a mounted
    # volume can persist it across container restarts.
    HF_HOME=/app/.cache/huggingface \
    # torch defaults to spawning one thread per core, which thrashes in a
    # container. The corpus is ~250 chunks; 2 threads is plenty.
    OMP_NUM_THREADS=2

# libpq5: psycopg2 runtime. curl: healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requirements first so the (large) dependency layer caches independently of
# source changes — editing app code must not reinstall torch.
COPY requirements.txt .
# CPU-only torch from PyTorch's own index: the default PyPI wheel pulls ~2.5GB
# of CUDA libraries that are useless without a GPU passthrough.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

COPY app/ ./app/
COPY db/ ./db/
COPY mcp_server/ ./mcp_server/
COPY ui/ ./ui/
COPY eval/ ./eval/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY data/raw/ ./data/raw/

# Non-root. The container writes only to data/ and the HF cache, both of which
# are chowned below.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/vision_cache /app/data/prepared /app/.cache/huggingface \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
