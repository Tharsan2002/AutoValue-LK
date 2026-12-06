FROM python:3.11.15-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    AUTOVALUE_ARTIFACTS=/app/artifacts \
    AUTOVALUE_CLEANED=/app/artifacts/sri_lanka_vehicle_prices_cleaned.csv

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
# The CPU wheel exposes the same xgboost module without CUDA dependencies.
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements.txt > /tmp/runtime-requirements.txt \
    && python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/runtime-requirements.txt \
    && rm /tmp/runtime-requirements.txt
COPY backend/__init__.py backend/main.py backend/schemas.py ./backend/
COPY ml/__init__.py ml/explain.py ml/features.py ml/market_analysis.py ml/predict.py ml/preprocessing.py ./ml/
RUN mkdir /app/artifacts \
    && chmod -R a+rX /app/backend /app/ml \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home app

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

FROM runtime AS local

FROM python:3.11.15-slim-bookworm AS bundle
WORKDIR /build
COPY backend/__init__.py backend/artifact_bundle.py ./backend/
COPY artifacts/autovalue-render.zip ./
ARG BUNDLE_SHA256
RUN python -m backend.artifact_bundle autovalue-render.zip "${BUNDLE_SHA256}" /verified

FROM runtime AS release
COPY --from=bundle /verified/ /app/artifacts/
