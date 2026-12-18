# CUDA and cuDNN serve CTranslate2. Torch brings its locked CUDA runtime.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04@sha256:5f0d2d827f6436b3cb7468fd8acbdc8c1d41261614e579ae49afe6141da51133 AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
ARG DENO_VERSION=2.9.9
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl unzip ca-certificates \
    && curl -fsSL -o /tmp/deno.zip \
       "https://github.com/denoland/deno/releases/download/v${DENO_VERSION}/deno-x86_64-unknown-linux-gnu.zip" \
    && unzip -q /tmp/deno.zip -d /usr/local/bin \
    && chmod +x /usr/local/bin/deno \
    && rm -f /tmp/deno.zip \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 /uv /usr/local/bin/uv
WORKDIR /app
RUN uv python install 3.12 && uv venv /opt/venv --python 3.12
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY docker/install_deps.sh /tmp/install_deps.sh
RUN TORCH_BACKEND=default sh /tmp/install_deps.sh
COPY src ./src
RUN uv pip install --no-deps .

FROM base
WORKDIR /app
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
COPY --from=build /usr/local/bin/deno /usr/local/bin/deno
COPY configs ./configs
RUN groupadd --gid 1000 ctrlf \
    && useradd --create-home --uid 1000 --gid ctrlf ctrlf \
    && mkdir -p /data /models /home/ctrlf/.cache/huggingface \
    && chown ctrlf:ctrlf /data /models /home/ctrlf/.cache/huggingface
USER 1000:1000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from socket import gethostname; from redis import Redis; from rq import Worker; from ctrlf.config import get_settings; r = Redis.from_url(get_settings().redis_url, socket_timeout=3); raise SystemExit(not any(w.hostname == gethostname() for w in Worker.all(connection=r)))"]
CMD ["python", "-m", "ctrlf.queue.worker_main"]
