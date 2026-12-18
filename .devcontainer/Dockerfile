FROM python:3.13-slim AS linux-base

# Utilities (git is needed for the commit hash that W&B records for each run)
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends build-essential \
    sudo curl git htop less rsync screen vim nano wget ca-certificates zsh procps psmisc \
    jq gfortran pkg-config

# Non-root user
RUN useradd -m -s /bin/bash devuser

FROM linux-base AS python-base

WORKDIR /srv/repo

# Environment variables
ENV UV_PROJECT_ENVIRONMENT="/venv"
ENV UV_PYTHON_INSTALL_DIR="/python"
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV UV_PYTHON=python3.13
ENV PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
# The image only holds the dependencies, not our code. The code comes from the
# checkout the job is started in: a relative "src" resolves against the working
# directory, which Apptainer sets to that checkout. From the repo root,
# "python -m scripts.train" also finds configs/ and scripts/ through the cwd.
ENV PYTHONPATH="src:$PYTHONPATH"

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
RUN mkdir -p /venv && chown devuser:devuser /venv

USER devuser

# Default groups only: runtime dependencies plus dev (pytest, ruff, ty), so the
# tests can also run in the container. The notebook group is left out.
RUN --mount=type=cache,target=/home/devuser/.cache/uv,uid=1000 \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project
