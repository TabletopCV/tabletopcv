# SPDX-License-Identifier: Apache-2.0
# Self-hosted TabletopCV HTTP + OpenAPI 3.1 inference container.
#
# Build:
#   docker build -t tabletopcv-serve .
#
# Run (mount your weights and Game Pack v1 folder read-only):
#   docker run --rm -p 8787:8787 \
#     -v "$WEIGHTS:/weights:ro" \
#     -v "$PACKS/my-game:/packs/my-game:ro" \
#     tabletopcv-serve --weights /weights --pack my-game=/packs/my-game

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Runtime libs needed by Pillow and opencv-python-headless on slim Debian.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE LICENSE-DATA NOTICE PROVENANCE.md TRADEMARK.md MANIFEST.in ./
COPY cardvision ./cardvision

RUN pip install --no-cache-dir ".[video]" \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin tabletopcv

USER tabletopcv

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/v1/health', timeout=3)"]

ENTRYPOINT ["tabletopcv", "serve", "--host", "0.0.0.0", "--port", "8787"]
CMD ["--help"]
