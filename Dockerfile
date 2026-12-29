# SPDX-License-Identifier: Apache-2.0
# Self-hosted TabletopCV container for `tabletopcv serve` and `tabletopcv bridge`.
#
# Build:
#   docker build -t tabletopcv-serve .
#
# Run `tabletopcv serve` (mount weights and a Game Pack v1 folder read-only):
#   docker run --rm -p 127.0.0.1:8787:8787 \
#     -v "$WEIGHTS:/data/weights:ro" \
#     -v "$PACK:/data/pack:ro" \
#     tabletopcv-serve
#
# Run `tabletopcv bridge` with the same image:
#   docker run --rm -p 127.0.0.1:8788:8788 \
#     -v "$WEIGHTS:/data/weights:ro" \
#     -v "$PACK:/data/pack:ro" \
#     tabletopcv-serve bridge --host 0.0.0.0 --port 8788 --enforce-loopback-host --weights /data/weights --pack /data/pack

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Runtime libs needed by Pillow, onnxruntime, and opencv-python-headless on slim Debian.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE LICENSE-DATA NOTICE PROVENANCE.md TRADEMARK.md MANIFEST.in ./
COPY cardvision ./cardvision

RUN pip install --no-cache-dir ".[video]" \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin tabletopcv

USER tabletopcv

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/v1/health', timeout=3)"]

ENTRYPOINT ["tabletopcv"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787", "--weights", "/data/weights", "--pack", "/data/pack"]
