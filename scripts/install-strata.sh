#!/usr/bin/env bash
# Install a built Strata checkout to /opt/strata/<commit> and point
# /opt/strata/current at it (the slot unit's STRATA_HOME).
#
#   sudo scripts/install-strata.sh <strata checkout> <strata-vision binary>
#
# What goes in, and where it comes from:
#   - terminal/ at the checkout's HEAD, via `git archive`: the committed tree
#     only, never the working tree's logs, run configs or local edits.
#   - engine-cuda12/strata and its BUILD.json: the engine built in that
#     checkout (untracked build output; recorded by sha256 in PROVENANCE).
#   - engine-cuda12/strata-vision: the picture reader, built separately
#     (tools/vision, CUDA, sm_70). Strata's setup puts it beside the engine,
#     and the run configs name it there.
#   - .venv: made here, from the checkout's pinned requirements.txt.
#
# An install directory is never changed after it is made: a second install
# of the same commit is refused, so `current` always names a tree whose
# PROVENANCE is true. Root-owned and not writable by the slot, which runs
# whatever is in it.
#
# Exit codes: 0 installed, 2 bad arguments, 3 checkout not clean or already
# installed, 4 build output missing, 5 the venv could not be made.
set -euo pipefail

ROOT="${STRATA_ROOT:-/opt/strata}"
# Tests run unprivileged and set this to their own uid:gid.
OWNER="${STRATA_OWNER:-root:root}"
PY="${STRATA_PYTHON:-/usr/bin/python3}"

die() { code="$1"; shift; echo "install-strata: $*" >&2; exit "$code"; }

[ "$#" -eq 2 ] || die 2 "usage: $0 <strata checkout> <strata-vision binary>"
SRC="$1"
READER="$2"

# Run under sudo, the checkout belongs to another user, and git refuses such
# a repository ("dubious ownership") unless it is named safe. Named here, on
# the command line, for this one checkout only: root's git config is left
# alone and no other repository is trusted.
[ -d "$SRC" ] || die 2 "$SRC is not a directory"
SRC="$(cd "$SRC" && pwd -P)"
git() { command git -c safe.directory="$SRC" "$@"; }

git -C "$SRC" rev-parse --git-dir >/dev/null 2>&1 || die 2 "$SRC is not a git checkout"
if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no -- terminal)" ]; then
  die 3 "uncommitted changes under $SRC/terminal: install a committed tree only"
fi
COMMIT="$(git -C "$SRC" rev-parse HEAD)"
DEST="$ROOT/$COMMIT"
[ ! -e "$DEST" ] || die 3 "$DEST exists: an install is never changed in place"

ENGINE="$SRC/terminal/engine-cuda12/strata"
BUILD_JSON="$SRC/terminal/engine-cuda12/BUILD.json"
for f in "$ENGINE" "$BUILD_JSON" "$READER"; do
  [ -f "$f" ] || die 4 "missing build output: $f"
done
[ -x "$ENGINE" ] && [ -x "$READER" ] || die 4 "the engine and the reader must be executable"

# From here a failure leaves a partial tree: remove it, so a retry is not
# refused as "exists" and `current` can never be pointed at it.
cleanup() { rm -rf -- "$DEST"; }
trap cleanup ERR

install -d -m 755 "$ROOT" "$DEST"
git -C "$SRC" archive --format=tar HEAD terminal | tar -x -C "$DEST" --strip-components=1
install -d -m 755 "$DEST/engine-cuda12"
install -m 755 "$ENGINE" "$DEST/engine-cuda12/strata"
install -m 644 "$BUILD_JSON" "$DEST/engine-cuda12/BUILD.json"
install -m 755 "$READER" "$DEST/engine-cuda12/strata-vision"

# Made at its final path: a venv records its own location, so one made
# elsewhere and moved would carry the wrong one.
if ! "$PY" -m venv "$DEST/.venv" || \
   ! "$DEST/.venv/bin/python" -m pip install -q --no-cache-dir --disable-pip-version-check \
       -r "$DEST/requirements.txt"; then
  trap - ERR
  cleanup
  die 5 "the venv could not be made in $DEST/.venv"
fi

{
  echo "commit $COMMIT"
  echo "installed $(date -u '+%Y-%m-%dT%H:%M:%SZ') from $SRC"
  (cd "$DEST/engine-cuda12" && sha256sum strata strata-vision BUILD.json)
  echo "python $("$DEST/.venv/bin/python" -c 'import sys; print(sys.version.split()[0])')"
  "$DEST/.venv/bin/python" -m pip freeze --disable-pip-version-check
} > "$DEST/PROVENANCE"

chown -R "$OWNER" "$DEST"
chmod -R go-w,a+rX "$DEST"
trap - ERR

# Swap `current` in one rename, so the slot never sees it missing.
ln -sfn "$COMMIT" "$ROOT/current.new"
mv -Tf "$ROOT/current.new" "$ROOT/current"
echo "installed $DEST; $ROOT/current -> $COMMIT"
echo "Restart the slot to run it: sudo systemctl restart llama-server"
