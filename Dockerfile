FROM python:3.13-slim

# Copy the uv package manager from its official image
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# 1- Compile Python bytecode during installation
# 2- Use copy mode instead of hard links for better compatibility
# 3- Disable buffering for errors. Buffering can slow down logs prints
# 4- Append executables from env to path
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Set the working directory inside the container
WORKDIR /app

# Copy dependency definition and lock files
# Copying these separately improves Docker layer caching
COPY pyproject.toml uv.lock ./

ARG EXTRAS=""

# Install production dependencies from the lockfile
# --frozen: do not modify uv.lock
# --no-install-project: install dependencies but not the project itself
# --no-dev: exclude development dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev $EXTRAS

# Copy the application source code into the container
COPY . .

# Install the current project into the virtual environment
# Keep the lockfile unchanged and exclude development dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev $EXTRAS

# Code owned by root, only the run folder is writable.
RUN useradd --create-home appuser \
    && mkdir -p /app/runs && chown appuser:appuser /app/runs
USER appuser

# Print how to train when running docker run saturn
CMD ["train", "--help"]