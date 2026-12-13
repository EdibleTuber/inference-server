#!/usr/bin/env bash
# Deploy the model manager from this checkout to /opt/llama/manager, and its
# profiles to /etc/llama/models.d, with provenance. For UPDATES --
# scripts/setup.sh is the first-time installer.
#
#   ./scripts/deploy-manager.sh --check    # read-only, no sudo, exits 1 on drift
#   ./scripts/deploy-manager.sh --verify   # just the post-restart health check
#                                          # (no git, drift or root checks)
#   sudo ./scripts/deploy-manager.sh       # test, install, stamp, restart, verify
#
# Exit codes: 0 clean or healthy, 1 drift or other failure, 2 not a git
# checkout, 3 dirty tree or untracked profile (refused; --check only reports),
# 4 test suite failed, 5 profile validation failed.
#
# Why this exists: there was no update path. setup.sh is an 8-step installer
# that creates users, a venv, sudoers entries and systemd units -- running it to
# ship a code change does far more than deploy. And README.md said
# `cp -r manager/ /opt/llama/manager/`, which was right exactly once: with the
# target already present it creates /opt/llama/manager/manager/, leaving the new
# code one level down and the manager still running the old. A silent no-op.
#
# The result was drift nobody could see: app.py in /opt was behind this repo by
# a merged commit, so the deployed 409 message lacked the "here is what IS
# loaded" text and the GPU query was still the blocking one.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DEPLOY_DEST:-/opt/llama/manager}"
PROFILES_DEST="${DEPLOY_PROFILES_DEST:-/etc/llama/models.d}"
# Strata run configs (config/strata/*.json): a strata profile names one, and
# the manager refuses the profile unless the deployed config exists and names
# the same model. They ship, drift and validate together with the profiles.
STRATA_DEST="${DEPLOY_STRATA_DEST:-/etc/llama/strata}"
# Validator python: the deployed venv, overridable for tests (which point the
# four DEPLOY_* paths at tmp and have no venv of their own).
PY="${DEPLOY_PYTHON:-$DEST/venv/bin/python}"
OWNER=_llama-mgr
UNIT=llama-manager
HEALTH_WAIT="${HEALTH_WAIT:-60}"
STAMP="$DEST/DEPLOYED_FROM"
# Where to verify the manager after restarting it. Derived from the DEPLOYED
# manager.env, not hardcoded: this host binds the manager to its LAN IP, so a
# hardcoded 127.0.0.1 got connection-refused every time and the script reported
# "did not report healthy within 15s" and exit 1 for deploys that had in fact
# succeeded. A verification that can never pass also can never fail
# meaningfully -- it reports the same thing whether the deploy worked or not,
# which is the opposite of what this script exists for.
# 0.0.0.0 is a bind address, not a destination, so fall back to loopback there.
MGR_ENV="${DEPLOY_MGR_ENV:-/etc/llama/manager.env}"
MGR_HOST="$(sed -n 's/^HOST=//p' "$MGR_ENV" 2>/dev/null | tail -1 || true)"
MGR_PORT="$(sed -n 's/^PORT=//p' "$MGR_ENV" 2>/dev/null | tail -1 || true)"
# LISTEN_HOSTS (phase 6, Q14) replaces HOST when set: the manager answers on
# every address in it, so verify through the first loopback among them.
MGR_LISTEN_HOSTS="$(sed -n 's/^LISTEN_HOSTS=//p' "$MGR_ENV" 2>/dev/null | tail -1 || true)"
if [ -n "$MGR_LISTEN_HOSTS" ]; then
  MGR_HOST=""
  # Loopback first: 127.0.0.0/8 or ::1. Word splitting strips the spaces
  # around the comma-separated items.
  for h in $(printf '%s' "$MGR_LISTEN_HOSTS" | tr ',' ' '); do
    case "$h" in
      127.*|::1) MGR_HOST="$h"; break ;;
    esac
  done
  # No loopback: a lone wildcard means loopback, otherwise the first host.
  if [ -z "$MGR_HOST" ]; then
    MGR_HOST="$(printf '%s' "$MGR_LISTEN_HOSTS" | tr ',' '\n' |
      sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | grep -v '^$' | head -1 || true)"
    case "$MGR_HOST" in
      0.0.0.0) MGR_HOST=127.0.0.1 ;;
      ::) MGR_HOST=::1 ;;
    esac
  fi
fi
if [ -z "$MGR_HOST" ] || [ "$MGR_HOST" = "0.0.0.0" ]; then
  MGR_HOST=127.0.0.1
fi
# A lone v6 wildcard is the same bind-address-not-destination case.
if [ "$MGR_HOST" = "::" ]; then
  MGR_HOST=::1
fi
if [ -z "$MGR_PORT" ]; then
  MGR_PORT=11434
fi
# Profile validation reads the deployed manager env the same way: the slot
# list the profiles are checked against, and the models dir each profile's
# gguf must be in. DEPLOY_MODELS_DIR wins over the env file, which wins over
# the default.
SLOTS="$(sed -n 's/^SLOTS=//p' "$MGR_ENV" 2>/dev/null | tail -1 || true)"
if [ -z "$SLOTS" ]; then
  SLOTS=main
fi
MODELS_DIR="${DEPLOY_MODELS_DIR:-$(sed -n 's/^MODELS_DIR=//p' "$MGR_ENV" 2>/dev/null | tail -1 || true)}"
if [ -z "$MODELS_DIR" ]; then
  MODELS_DIR=/opt/llama/models
fi
# An IPv6 address needs brackets in a URL.
case "$MGR_HOST" in
  *:*) BASE="http://[${MGR_HOST}]:${MGR_PORT}" ;;
  *) BASE="http://${MGR_HOST}:${MGR_PORT}" ;;
esac
HEALTH="$BASE/health"
# The bearer token (phase 6, Q15), read from its own root-only file like the
# other settings: /etc/llama/manager.env is 0644, so the token lives in
# /etc/llama/manager-token.env (0640), sed'd, never sourced. No file means
# no token and no check.
TOKEN_ENV="${DEPLOY_MGR_TOKEN_ENV:-/etc/llama/manager-token.env}"
MGR_TOKEN="$(sed -n 's/^MANAGER_TOKEN=//p' "$TOKEN_ENV" 2>/dev/null | tail -1 || true)"

# Poll /health until the manager answers, then dump the slot lines from
# /status. Runs after the restart and, alone, as `--verify`: exits 0
# healthy, 1 not, with no git, drift or root checks -- that is what makes
# the token path testable without root. /health is token-exempt and stays
# as it was; /status needs the token, passed on stdin (-H @-) so it never
# appears on a command line: root's argv is readable by every user in ps.
verify_manager() {
  for i in $(seq 1 "$HEALTH_WAIT"); do
    sleep 1
    # || true: connection refused right after the restart is normal; keep
    # polling instead of aborting.
    code=$(curl -s -m3 -o /dev/null -w '%{http_code}' "$HEALTH" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
      echo "  $UNIT healthy after ${i}s"
      # --verify needs no root, but the token file is 0640 root:_llama-mgr,
      # so run unprivileged it reads no token, /status answers 401 and no
      # slot lines print: say so, instead of the silence that hid the
      # f-string bug.
      if [ -e "$TOKEN_ENV" ] && [ ! -r "$TOKEN_ENV" ]; then
        echo "  note: $TOKEN_ENV is not readable; run with sudo for the slot dump"
      fi
      if [ -n "$MGR_TOKEN" ]; then
        status_json="$(printf 'Authorization: Bearer %s\n' "$MGR_TOKEN" |
          curl -s -m5 -H @- "$BASE/status" 2>/dev/null || true)"
      else
        status_json="$(curl -s -m5 "$BASE/status" 2>/dev/null || true)"
      fi
      # || true: a status dump is cosmetic; a failure here must not turn a
      # healthy deploy into a non-zero exit.
      slot_lines="$(printf '%s' "$status_json" |
        python3 -c 'import json,sys
d=json.load(sys.stdin)
for n,s in d["slots"].items():
    print("    slot %-6s loaded=%r healthy=%s" % (n, s["loaded_model"], s["healthy"]))' 2>/dev/null || true)"
      # A /status that answers without slots (a 401, nothing, garbage) still
      # leaves the manager healthy -- but one line says the dump is missing.
      if [ -n "$slot_lines" ]; then
        printf '%s\n' "$slot_lines"
      else
        echo "  no slot dump: /status did not answer with slots"
      fi
      return 0
    fi
  done
  echo "  WARNING: $UNIT did not report healthy within ${HEALTH_WAIT}s"
  echo "  journalctl -u $UNIT -n 40 --no-pager"
  return 1
}

CHECK_ONLY=0
VERIFY_ONLY=0
if [ "${1:-}" = "--check" ]; then
  CHECK_ONLY=1
elif [ "${1:-}" = "--verify" ]; then
  VERIFY_ONLY=1
fi
if [ "$VERIFY_ONLY" -eq 1 ]; then
  if verify_manager; then
    exit 0
  fi
  exit 1
fi

# -d "$REPO/.git" is NOT the right test: in a git worktree, .git is a file
# (a pointer into the main repo's .git/worktrees/), so a perfectly valid
# worktree checkout was rejected. Ask git itself instead -- this passes for
# both regular checkouts and worktrees, and still fails for plain copies.
if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  echo "ERROR: $REPO is not a git checkout. Deploying from a copy is how the"
  echo "drift this script exists to end got started."
  exit 2
fi

# A deploy ships whatever is in the checkout, so uncommitted changes would go
# out unreviewed: refuse them. --check stays read-only and only reports (the
# DIRTY line below), so it can run on a dirty tree.
if [ "$CHECK_ONLY" -ne 1 ] && \
   [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "refusing: uncommitted changes in the checkout"
  exit 3
fi

# The check above uses --untracked-files=no, so a profile dropped into
# config/models/ (or a run config into config/strata/) but never committed
# would sail through it and ship unreviewed. Only committed files ship;
# refuse the rest by name.
if [ "$CHECK_ONLY" -ne 1 ] && \
   [ -n "$(git -C "$REPO" ls-files --others --exclude-standard -- 'config/models/*.toml' 'config/strata/*.json')" ]; then
  echo "refusing: untracked profiles or run configs (never committed):"
  git -C "$REPO" ls-files --others --exclude-standard -- 'config/models/*.toml' 'config/strata/*.json' |
    sed 's/^/  /'
  exit 3
fi

HEAD_SHA="$(git -C "$REPO" rev-parse --short HEAD)"
DIRTY="$(git -C "$REPO" status --porcelain -- manager | wc -l)"
# ${DIRTY:+...} would always print: the count is "0" on a clean tree, and "0"
# is a non-empty string.
if [ "$DIRTY" -gt 0 ]; then
  echo "checkout $REPO @ $HEAD_SHA ($DIRTY modified under manager/)"
else
  echo "checkout $REPO @ $HEAD_SHA"
fi
if [ -r "$STAMP" ]; then
  echo "deployed: $(head -1 "$STAMP")"
else
  echo "deployed: no provenance stamp yet"
fi
echo

drift=0
changed_reqs=0
for src in "$REPO"/manager/*.py "$REPO"/manager/requirements.txt "$REPO"/manager/requirements.lock; do
  [ -e "$src" ] || continue
  base="$(basename "$src")"
  a=$(sha256sum "$src" | cut -c1-12)
  # || true: the deployed file can legitimately be absent (first deploy or a
  # file this checkout adds) -- report it as absent, don't abort.
  b=$(sha256sum "$DEST/$base" 2>/dev/null | cut -c1-12 || true)
  if [ "$a" = "$b" ]; then
    printf '  %-22s current\n' "$base"
  else
    printf '  %-22s STALE (repo %s, deployed %s)\n' "$base" "$a" "${b:-absent}"
    drift=1
    # Either pin file stale: requirements.txt declares the bounds, the lock
    # pins them; the reinstall below goes from the lock.
    if [ "$base" = "requirements.txt" ] || [ "$base" = "requirements.lock" ]; then
      changed_reqs=1
    fi
  fi
done
# Profiles drift the same way the manager files do: the deployed copy in
# PROFILES_DEST must match the committed profile byte for byte. A missing
# PROFILES_DEST means every profile is absent, as on a first deploy.
for src in "$REPO"/config/models/*.toml; do
  [ -e "$src" ] || continue
  base="$(basename "$src")"
  a=$(sha256sum "$src" | cut -c1-12)
  # || true: see the manager loop above -- a first deploy has no deployed
  # profiles yet, and that is reported, not fatal.
  b=$(sha256sum "$PROFILES_DEST/$base" 2>/dev/null | cut -c1-12 || true)
  if [ "$a" = "$b" ]; then
    printf '  %-22s current\n' "$base"
  else
    printf '  %-22s STALE (repo %s, deployed %s)\n' "$base" "$a" "${b:-absent}"
    drift=1
  fi
done
# A profile deleted from the repo but left in PROFILES_DEST would keep
# serving: report it as drift, and the deploy below removes it.
for dst in "$PROFILES_DEST"/*.toml; do
  [ -e "$dst" ] || continue
  base="$(basename "$dst")"
  if [ ! -e "$REPO/config/models/$base" ]; then
    printf '  %-22s EXTRA (removed on deploy)\n' "$base"
    drift=1
  fi
done
# Run configs drift exactly as profiles do, against STRATA_DEST.
for src in "$REPO"/config/strata/*.json; do
  [ -e "$src" ] || continue
  base="$(basename "$src")"
  a=$(sha256sum "$src" | cut -c1-12)
  b=$(sha256sum "$STRATA_DEST/$base" 2>/dev/null | cut -c1-12 || true)
  if [ "$a" = "$b" ]; then
    printf '  %-22s current\n' "$base"
  else
    printf '  %-22s STALE (repo %s, deployed %s)\n' "$base" "$a" "${b:-absent}"
    drift=1
  fi
done
for dst in "$STRATA_DEST"/*.json; do
  [ -e "$dst" ] || continue
  base="$(basename "$dst")"
  if [ ! -e "$REPO/config/strata/$base" ]; then
    printf '  %-22s EXTRA (removed on deploy)\n' "$base"
    drift=1
  fi
done

echo
# Validate the committed profiles right after the drift report, before ANY
# exit decision, in --check and deploy alike: a broken profile is not drift,
# and neither mode may call the checkout clean or install it. The validator's
# own per-profile error lines are shown, not swallowed.
if ! PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO" "$PY" \
     -P -m manager.profiles check "$REPO/config/models" \
     --slots "$SLOTS" --models-dir "$MODELS_DIR" \
     --strata-config-dir "$REPO/config/strata"; then
  echo "profile validation failed; not deploying"
  exit 5
fi
if [ "$drift" -eq 0 ]; then
  echo "Everything deployed matches $HEAD_SHA."
  # A host can match with no stamp at all: the manager was copied over (a
  # move to a new machine) rather than deployed. Exiting here unconditionally
  # meant no run could ever write one. The drift report above has just proved
  # every deployed file equals this checkout, and a deploy run has already
  # refused uncommitted changes, so the checkout is HEAD: stamp it as
  # adopted. No restart: nothing on disk changed. The stamp records what is
  # installed, not what the running process loaded -- the same as a normal
  # deploy whose restart fails. An existing stamp is left alone.
  if [ ! -e "$STAMP" ]; then
    if [ "$CHECK_ONLY" -eq 1 ]; then
      echo "No provenance stamp: run sudo $0 to stamp it (no restart)."
      exit 0
    fi
    if [ "$(id -u)" -ne 0 ]; then
      echo "Writing the provenance stamp needs root. Re-run: sudo $0"
      exit 1
    fi
    printf '%s  adopted %s from %s (deployed files already matched; not restarted)\n' \
      "$HEAD_SHA" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$REPO" > "$STAMP"
    chmod 644 "$STAMP"; chown "$OWNER:$OWNER" "$STAMP"
    echo "  stamped $STAMP"
  fi
  exit 0
fi
if [ "$CHECK_ONLY" -eq 1 ]; then
  echo "Drift above. Re-run with sudo (no --check) to deploy."
  exit 1
fi
if [ "$(id -u)" -ne 0 ]; then
  echo "Deploying needs root. Re-run: sudo $0"
  exit 1
fi

# Gate the deploy on the suite, run as the invoking user, not root: a root
# run would leave root-owned __pycache__/.pytest_cache in the checkout.
# PYTHONDONTWRITEBYTECODE and -p no:cacheprovider keep it clean regardless.
# sudo leaves USER/LOGNAME=root and HOME=/root, and runuser -u keeps them:
# pytest names its temp root from USER (/tmp/pytest-of-root, which fails its
# ownership check if root ever created it), so reset all three.
TEST_USER="${SUDO_USER:-root}"
TEST_HOME="$(getent passwd "$TEST_USER" | cut -d: -f6)"
if ! runuser -u "$TEST_USER" -- \
     env HOME="$TEST_HOME" USER="$TEST_USER" LOGNAME="$TEST_USER" \
     PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO" \
     "$DEST/venv/bin/python" -P -m pytest "$REPO/tests" -q -p no:cacheprovider; then
  echo "test suite failed; not deploying"
  exit 4
fi

# Only *.py and the two pin files, explicitly. NOT `cp -r manager/`, which
# nests, and not a wildcard that could sweep in a stray file from the checkout.
install -m 644 -o "$OWNER" -g "$OWNER" "$REPO"/manager/*.py "$DEST"/
install -m 644 -o "$OWNER" -g "$OWNER" "$REPO"/manager/requirements.txt "$REPO"/manager/requirements.lock "$DEST"/
echo "  installed manager/*.py + requirements.txt + requirements.lock"

# Run configs before profiles: a strata profile is only valid with its
# config in place (the manager reloads both on the restart below).
install -d -m 755 "$STRATA_DEST"
for src in "$REPO"/config/strata/*.json; do
  [ -e "$src" ] || continue
  install -m 644 -o root -g root "$src" "$STRATA_DEST"/
done
echo "  installed config/strata/*.json -> $STRATA_DEST"
for dst in "$STRATA_DEST"/*.json; do
  [ -e "$dst" ] || continue
  base="$(basename "$dst")"
  if [ ! -e "$REPO/config/strata/$base" ]; then
    rm -f -- "$dst"
    echo "  removed $base (no longer in the repo)"
  fi
done

install -d -m 755 "$PROFILES_DEST"
for src in "$REPO"/config/models/*.toml; do
  [ -e "$src" ] || continue
  install -m 644 -o root -g root "$src" "$PROFILES_DEST"/
done
echo "  installed config/models/*.toml -> $PROFILES_DEST"
# A profile no longer in the repo would keep serving: remove it.
for dst in "$PROFILES_DEST"/*.toml; do
  [ -e "$dst" ] || continue
  base="$(basename "$dst")"
  if [ ! -e "$REPO/config/models/$base" ]; then
    rm -f -- "$dst"
    echo "  removed $base (no longer in the repo)"
  fi
done

if [ "$changed_reqs" -eq 1 ]; then
  echo "  requirements changed — reinstalling from the lock"
  "$DEST/venv/bin/pip" install -r "$DEST/requirements.lock" --quiet
  chown -R "$OWNER:$OWNER" "$DEST/venv"
fi

# Stamp BEFORE the restart, so a manager that fails to come back still leaves a
# truthful record of what was put there.
printf '%s  deployed %s from %s\n' "$HEAD_SHA" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$REPO" > "$STAMP"
chmod 644 "$STAMP"; chown "$OWNER:$OWNER" "$STAMP"
echo "  stamped $STAMP"

echo "  restarting $UNIT (this briefly interrupts inference)"
systemctl restart "$UNIT"

# Verify it came back. A deploy that leaves the manager dead is worse than the
# drift it fixed, and the slots reload their own state on startup.
if verify_manager; then
  exit 0
fi
exit 1
