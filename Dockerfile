# syntax=docker/dockerfile:1
# Two images from one file:  --target api  (FastAPI + graph + the React client at /)
#                             --target ui   (Streamlit)
# Dependencies come from uv.lock (--locked), so images match CI and local dev. uv runs in
# build stages only; the final images get the finished virtualenv and the source, not the
# uv binary or its caches.

FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd --create-home --uid 10001 app

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./

# --- React client: built here, served by the API at "/" (src/inquiry/api/web.py) --------
FROM node:22-bookworm-slim AS web-build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# --- API: no Streamlit --------------------------------------------------------------
FROM build AS api-build
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

FROM base AS api
COPY --from=api-build /app/.venv /app/.venv
COPY src ./src
COPY migrations ./migrations
COPY --from=web-build /web/dist ./web/dist
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=2)"
# One worker per container: the run lease, rate limits, and store are in Postgres, so
# scale by adding containers. (The MedlinePlus 80/min cap and the model circuit breaker
# are per process; see CLAUDE.md.)
CMD ["uvicorn", "inquiry.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

# --- UI: Streamlit; talks to the API over HTTP only ------------------------------------
FROM build AS ui-build
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group frontend --no-install-project

FROM base AS ui
COPY --from=ui-build /app/.venv /app/.venv
COPY frontend ./frontend
COPY .streamlit ./.streamlit
USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=2)"
CMD ["streamlit", "run", "frontend/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
