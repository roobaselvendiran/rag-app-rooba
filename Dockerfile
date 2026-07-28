# --- Build stage: install dependencies ---
FROM python:3.12-slim AS builder

WORKDIR /app

# Build tools needed to compile any packages without pre-built wheels for
# this platform (mirrors the issue you hit locally on Windows, but this
# resolves cleanly on Linux without extra steps).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install into a virtual environment under /opt rather than with `pip --user`
# (which installs to /root/.local). /root is only readable by root, so a
# non-root runtime user can't access anything installed there — a venv under
# /opt avoids that problem entirely and is copyable between build stages.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .

# Install CPU-only PyTorch FIRST, from PyTorch's own CPU index. Without this,
# sentence-transformers pulls in the full GPU build of torch by default,
# dragging in ~2GB of NVIDIA CUDA libraries this container will never use
# (there's no GPU in a typical deployment). Installing the CPU build here
# satisfies torch's version requirement before pip ever considers the GPU one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# --- Runtime stage: slim image, no build tools ---
FROM python:3.12-slim

WORKDIR /app

# Copy the whole virtual environment from the build stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY . .

RUN mkdir -p /app/data/uploads /app/data/generated /app/chroma_db

# Runs as a non-root user — standard hardening for containers. Ownership of
# both /app and the venv must be handed to this user, or it can't read
# either (this is exactly the bug that caused the "Permission denied" error).
RUN useradd --create-home appuser && chown -R appuser:appuser /app /opt/venv
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/status')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
