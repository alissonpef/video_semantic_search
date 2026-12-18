FROM node:24.24.0-bookworm-slim@sha256:115c0283a4266dd3efe6c0cd3841738842d8fd66fb8b4fd2eebbaee2ff7d27b8 AS web
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 /uv /usr/local/bin/uv
WORKDIR /app
RUN uv venv /opt/venv --python 3.12
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY docker/install_deps.sh /tmp/install_deps.sh
RUN TORCH_BACKEND=cpu sh /tmp/install_deps.sh
COPY src ./src
COPY --from=web /app/frontend/dist ./src/ctrlf/ui/dist
RUN uv pip install --no-deps .

FROM base
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY configs ./configs
RUN groupadd --gid 1000 ctrlf \
    && useradd --create-home --uid 1000 --gid ctrlf ctrlf \
    && mkdir -p /data /models /home/ctrlf/.cache/huggingface \
    && chown ctrlf:ctrlf /data /models /home/ctrlf/.cache/huggingface
USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; response = urllib.request.urlopen('http://localhost:8000/health', timeout=4); raise SystemExit(json.load(response)['status'] != 'ok')"]
CMD ["uvicorn", "ctrlf.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
