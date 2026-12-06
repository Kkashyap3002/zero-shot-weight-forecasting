# syntax=docker/dockerfile:1
# Phase 11c (D-067): one image for the pipeline, built from uv.lock (exact versions).
#   make docker-build      build the runtime image (forecast-lab:latest)
#   make docker-forecast   run the production forecast inside it
#   make docker-test       build the test image and run the test suite inside it
# Data, reports and the MLflow store are mounted at run time, never copied into the image.

ARG PYTHON_VERSION=3.11
# Match your local `uv --version`; override with --build-arg UV_VERSION=...
ARG UV_VERSION=0.11.32

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------- builder: the virtualenv
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# Dependencies first (cached until uv.lock or pyproject.toml change), then the project.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-editable --no-dev
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable --no-dev

# ---------------------------------------------------------------- test: dev tools + the suite
FROM builder AS test
# git: the tracking tests create throwaway repos; libgomp1: LightGBM's OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable
COPY . .
ENV PATH="/app/.venv/bin:$PATH" MPLCONFIGDIR=/tmp/matplotlib
CMD ["pytest", "-q"]

# ---------------------------------------------------------------- runtime: the default image
FROM python:${PYTHON_VERSION}-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY docs ./docs
# The image has no .git folder: the build records the commit and whether the tree was clean.
# GIT_PYTHON_REFRESH=quiet stops MLflow warning that it cannot find git (there is none, on purpose).
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=1
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/home/app \
    MPLCONFIGDIR=/tmp/matplotlib \
    GIT_PYTHON_REFRESH=quiet \
    FORECAST_LAB_GIT_COMMIT=${GIT_COMMIT} \
    FORECAST_LAB_GIT_DIRTY=${GIT_DIRTY}
USER app
ENTRYPOINT ["python", "-m"]
CMD ["forecast_lab.pipeline.forecast"]
