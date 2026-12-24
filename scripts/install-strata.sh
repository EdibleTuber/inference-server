#!/usr/bin/env bash
# Install a built Strata checkout to /opt/strata/<commit>-<build id> and point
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
#   - engine-inkling2/strata-inkling and its BUILD.json: the Inkling engine
#     built in the same checkout, put beside the other engines.
#   - engine-q4-lite/strata and its BUILD.json: the engine compiled for the
#     Qwen4-35B-A3B shape (-DSTRATA_GEOMETRY=q4_lite), from the same checkout.
#   - .venv: made here, from the checkout's pinned requirements.txt.
#
# The directory is named <commit>-<build id>: the commit it was installed from,
# and the first 12 hex digits of a sha256 taken over the seven build outputs (the
# engine, its BUILD.json, the reader, and the Inkling and Qwen4 engines with
# theirs). So a
# rebuild of the same commit installs beside the old tree rather than being
# refused, and each tree's name says which build is in it: `current` can move to
# the new build while the old tree stays exactly as PROVENANCE describes it.
#
# An install directory is never changed after it is made: an install of the same
# commit and the same build is refused, so `current` always names a tree whose
# PROVENANCE is true. Root-owned and not writable by the slot, which runs
# whatever is in it.
#
# Exit codes: 0 installed, 2 bad arguments, 3 checkout not clean or that build
# already installed, 4 build output missing or not executable, 5 the venv could
# not be made.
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

ENGINE="$SRC/terminal/engine-cuda12/strata"
BUILD_JSON="$SRC/terminal/engine-cuda12/BUILD.json"
INKLING="$SRC/terminal/engine-inkling2/strata-inkling"
INKLING_BUILD_JSON="$SRC/terminal/engine-inkling2/BUILD.json"
QWEN4="$SRC/terminal/engine-q4-lite/strata"
QWEN4_BUILD_JSON="$SRC/terminal/engine-q4-lite/BUILD.json"
for f in "$ENGINE" "$BUILD_JSON" "$READER" "$INKLING" "$INKLING_BUILD_JSON" "$QWEN4" "$QWEN4_BUILD_JSON"; do
  [ -f "$f" ] || die 4 "missing build output: $f"
done
[ -x "$ENGINE" ] && [ -x "$READER" ] && [ -x "$INKLING" ] && [ -x "$QWEN4" ] ||
  die 4 "the engines and the reader must be executable"

# The build id, named only after every build output has been checked: a missing
# one is refused before any tree exists. It is a digest over the seven outputs'
# own digests, one per line in a fixed order -- so it commits to each output
# separately, and only to their contents: the same build from another checkout
# path, or a reader passed by another path, is the same install.
BUILD_ID="$(sha256sum "$ENGINE" "$BUILD_JSON" "$READER" "$INKLING" "$INKLING_BUILD_JSON" "$QWEN4" "$QWEN4_BUILD_JSON" |
  cut -d' ' -f1 | sha256sum)"
BUILD_ID="${BUILD_ID:0:12}"
NAME="$COMMIT-$BUILD_ID"
DEST="$ROOT/$NAME"
[ ! -e "$DEST" ] || die 3 "$DEST exists: an install is never changed in place"

# From here a failure leaves a partial tree: remove it, so a retry is not
# refused as "exists" and `current` can never be pointed at it.
cleanup() { rm -rf -- "$DEST"; }
trap cleanup ERR

install -d -m 755 "$ROOT" "$DEST"
git -C "$SRC" archive --format=tar HEAD terminal | tar -x -C "$DEST" --strip-components=1
install -d -m 755 "$DEST/engine-cuda12" "$DEST/engine-inkling2" "$DEST/engine-q4-lite"
install -m 755 "$ENGINE" "$DEST/engine-cuda12/strata"
install -m 644 "$BUILD_JSON" "$DEST/engine-cuda12/BUILD.json"
install -m 755 "$READER" "$DEST/engine-cuda12/strata-vision"
install -m 755 "$INKLING" "$DEST/engine-inkling2/strata-inkling"
install -m 644 "$INKLING_BUILD_JSON" "$DEST/engine-inkling2/BUILD.json"
install -m 755 "$QWEN4" "$DEST/engine-q4-lite/strata"
install -m 644 "$QWEN4_BUILD_JSON" "$DEST/engine-q4-lite/BUILD.json"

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
  echo "build $BUILD_ID"
  echo "installed $(date -u '+%Y-%m-%dT%H:%M:%SZ') from $SRC"
  (cd "$DEST/engine-cuda12" && sha256sum strata strata-vision BUILD.json)
  (cd "$DEST/engine-inkling2" && sha256sum strata-inkling BUILD.json)
  (cd "$DEST" && sha256sum engine-q4-lite/strata engine-q4-lite/BUILD.json)
  echo "python $("$DEST/.venv/bin/python" -c 'import sys; print(sys.version.split()[0])')"
  "$DEST/.venv/bin/python" -m pip freeze --disable-pip-version-check
} > "$DEST/PROVENANCE"

chown -R "$OWNER" "$DEST"
chmod -R go-w,a+rX "$DEST"
trap - ERR

# Swap `current` in one rename, so the slot never sees it missing.
ln -sfn "$NAME" "$ROOT/current.new"
mv -Tf "$ROOT/current.new" "$ROOT/current"
echo "installed $DEST; $ROOT/current -> $NAME"
echo "Restart the slot to run it: sudo systemctl restart llama-server"
