# Python 3.13 to match requirements.txt, which is pinned from a 3.13 environment
# (numpy 2.5.x / scipy 1.18.x do not install on 3.11).
FROM python:3.13-slim

# Prevent .pyc files, unbuffer stdout/stderr, and keep pip from caching or
# nagging. HOME is the app user's home. HF_HOME is where the embedding model is
# baked in at build time (below), outside HOME so it's part of the image.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app \
    HF_HOME=/opt/huggingface \
    PORT=8000

# Unprivileged runtime user. Fixed uid/gid so volume ownership is predictable.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid 10001 --create-home --home-dir /home/app \
            --shell /usr/sbin/nologin app

WORKDIR /app

# Dependencies first, so code edits don't invalidate this layer. All pinned
# packages ship manylinux wheels for cp313, so no compiler toolchain is needed.
#
# torch is installed on its own from the PyTorch CPU index: PyPI's default Linux
# wheel pulls several GB of CUDA libraries a CPU-only host can never use.
# --no-deps because every torch dependency is pinned in requirements.txt; the
# pinned `torch==X` there is satisfied by the `X+cpu` build installed here.
COPY requirements.txt .
RUN pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
        "$(grep -E '^torch==' requirements.txt)" \
 && pip install -r requirements.txt

# Bake the embedding model into the image, then forbid Hub access at runtime:
# embeddings must never depend on (or reach) the network, and a cold start must not
# wait on a download. Its own layer, so code edits don't re-download it. The files
# are world-readable, so the unprivileged app user can load them.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
 && chmod -R a+rX "$HF_HOME"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Application code (.dockerignore keeps .env, .venv, databases, user data, logs
# and tests out of the context).
COPY --chown=app:app . .

# Build-time guards, so a bad context fails the build instead of the running app:
#  - the bundled sample contract must have survived .dockerignore
#  - no secrets or local databases may have leaked into the image
#  - setpriv (used by the entrypoint to drop root) must exist in the base image
RUN test -f data/service_agreement.txt \
 && test ! -e .env \
 && test ! -e auth.db \
 && test ! -e chroma_db/chroma.sqlite3 \
 && setpriv --version >/dev/null \
 && chmod 0755 /app/docker-entrypoint.sh \
 && mkdir -p /app/storage /app/data /app/chroma_db /app/logs \
 && chown app:app /app /app/storage /app/data /app/chroma_db /app/logs

EXPOSE 8000

# Reports unhealthy when /api/health is unreachable or returns non-2xx.
# start-period is generous: boot loads the embedding model (10-20s warm, longer
# on a cold Hugging Face download). Render ignores this and uses healthCheckPath.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '8000'), timeout=4)"]

# Starts as root only to fix volume ownership, then execs the command as `app`.
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "server.py"]
