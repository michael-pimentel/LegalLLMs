#!/bin/sh
# Container entrypoint: make the writable state directories owned by the
# unprivileged "app" user, then drop root before starting the app.
#
# Why not just `USER app` in the Dockerfile? A persistent volume (Render disk,
# Docker named volume, bind mount) is typically mounted root-owned, so a process
# that starts as `app` can't write to it. Starting as root only long enough to
# chown the mount, then exec'ing as `app`, works whether or not the platform
# hands over an app-owned directory. The application process never runs as root.
set -eu

APP_UID=10001
APP_GID=10001

if [ "$(id -u)" = "0" ]; then
  # Every path the app writes to (same env vars and defaults the app reads).
  for target in \
    "${DATA_FOLDER:-/app/data}" \
    "${CHROMA_PERSIST_DIR:-/app/chroma_db}" \
    "$(dirname "${AUTH_DB_PATH:-/app/auth.db}")" \
    "$(dirname "${AGENT_LOG_PATH:-/app/logs/agent_trace.jsonl}")"
  do
    dir="$(realpath -m "$target")"
    # /app itself is already app-owned; never recurse over the whole code tree.
    [ "$dir" = "/app" ] && continue
    mkdir -p "$dir"
    # Only pay for a recursive chown when the top of the tree is wrong, so
    # restarts on an already-fixed volume are instant.
    if [ "$(stat -c %u "$dir")" != "$APP_UID" ]; then
      echo "entrypoint: taking ownership of $dir for uid $APP_UID"
      chown -R "$APP_UID:$APP_GID" "$dir"
    fi
  done
  exec setpriv --reuid="$APP_UID" --regid="$APP_GID" --clear-groups "$@"
fi

# Already running unprivileged (e.g. `docker run --user 10001`): nothing to fix.
exec "$@"
