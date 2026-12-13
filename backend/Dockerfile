# Small official Python image ("slim" = no compilers/docs → smaller, fewer CVEs)
FROM python:3.13-slim

# Copy the uv binary from its official image (pinned version = reproducible builds)
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv

WORKDIR /app

# 1) Copy ONLY the dependency files first, then install.
#    Docker caches each step: if only our code changes, this slow step is reused.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) Then copy the application code.
COPY app ./app

# Don't run as root: if the app is compromised, the attacker has fewer rights.
RUN useradd --create-home appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000
# --no-access-log: our middleware already logs every request (as JSON, with request ID)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
