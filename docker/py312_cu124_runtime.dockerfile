FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt update \
    && apt install build-essential -y \
    && rm -rf /var/lib/apt/lists/*

ADD pyproject.toml uv.lock /tmp/

RUN mkdir -p /env \
    && cd /env \
    && cp /tmp/pyproject.toml . \
    && cp /tmp/uv.lock . \
    && uv venv --python 3.12 \
    && uv sync --extra cu124 \
    && rm -rf /env