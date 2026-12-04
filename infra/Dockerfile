# Agent Arena web UI. Default mode is replay: no network to model providers, no keys, $0.
# Build from the repo root:  docker build -f infra/Dockerfile -t agent-arena .
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
# Dependencies first (cached layer), locked with hashes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY datasets ./datasets
COPY cassettes ./cassettes
COPY demo/export ./demo/export
RUN uv sync --locked --no-dev

# Unprivileged user; traces and the spend ledger live in /data.
RUN useradd --create-home --uid 10001 arena && mkdir -p /data && chown arena /data
USER arena

ENV ARENA_MODE=replay \
    PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "arena web --host 0.0.0.0 --port ${PORT} --store /data --cassette cassettes/demo.json --leaderboard demo/export/leaderboard.json --ace demo/export/ace.json"]
