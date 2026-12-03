#!/usr/bin/env python3
"""Verify an opencode agent setup was ported to another host.

Two modes:

  manifest   Run on the SOURCE host (the inference server). Emits a JSON
             manifest of every file the agents need, with a sha256 for each,
             plus the agent -> model mapping and the MCP command paths.

  check      Run on the TARGET host (the laptop) against that manifest.
             Verifies each file landed, hashes match where they should,
             every agent's model resolves in the local opencode.json, every
             absolute path an agent references exists here, the manager token
             is present and private, and the endpoint actually serves the
             models the config declares.

The manifest records no secret material. The token is verified by using it
against /v1/models, which is a stronger check than comparing a hash.

Exit status: 0 if no FAILs, 1 otherwise. WARNs do not fail the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import stat
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Files whose contents must be byte-identical across hosts. opencode.json is
# deliberately absent: its baseURL has to differ on the target, so it is
# checked structurally instead.
# scripts/tests/*.py is here because those tests ARE the evidence that
# package.py's refusals work. Without this glob the port checklist would
# carry the security boundary but not the proof it holds, and a host could
# run the script with no way to tell whether it still refuses anything.
STRICT_GLOBS = ("agents/*.md", "AGENTS.md", "scripts/*.py", "scripts/tests/*.py")

# Backup suffixes opencode does not load. Listed so the check can tell you
# when the target has stale copies that will confuse a later diff.
BACKUP_RE = re.compile(r"\.(bak|fixbak|orig)\b|\.bak-")

TOKEN_REF_RE = re.compile(r"\{file:([^}]+)\}|\{env:([^}]+)\}")
ABS_PATH_RE = re.compile(r"(?<![\w/])(/(?:home|mnt|opt|srv|usr/local)/[^\s\"'`),;:*]+)")


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_jsonc(text: str) -> str:
    """Remove // line comments outside strings, so a JSONC config parses."""
    out, in_str, esc = [], False, False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def load_config(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(strip_jsonc(raw))


def _frontmatter_key(path: Path, key: str) -> str | None:
    """First `<key>:` inside the leading --- frontmatter block, if any."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            return None
        m = re.match(rf"\s*{re.escape(key)}:\s*(\S+)", line)
        if m:
            return m.group(1)
    return None


def frontmatter_mode(path: Path) -> str | None:
    """An agent's declared mode: subagent, primary, or all."""
    return _frontmatter_key(path, "mode")


def frontmatter_model(path: Path) -> str | None:
    """First `model:` inside the leading --- frontmatter block, if any."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            return None
        m = re.match(r"\s*model:\s*(\S+)", line)
        if m:
            return m.group(1)
    return None


def agent_files(cfg_dir: Path) -> list[Path]:
    return sorted(
        p for p in (cfg_dir / "agents").glob("*.md")
        if p.is_file() and not BACKUP_RE.search(p.name)
    )


def resolve_secret_ref(ref: str, home: Path) -> tuple[Path | None, str | None]:
    """Resolve an apiKey value. Returns (path, env_var); either may be None."""
    m = TOKEN_REF_RE.search(ref or "")
    if not m:
        return None, None
    if m.group(1):
        return Path(os.path.expanduser(m.group(1).replace("~", str(home), 1))), None
    return None, m.group(2)


# --------------------------------------------------------------------------
# manifest mode
# --------------------------------------------------------------------------

def build_manifest(cfg_dir: Path, home: Path) -> dict:
    files = []
    seen: set[Path] = set()

    for pattern in STRICT_GLOBS:
        for p in sorted(cfg_dir.glob(pattern)):
            if not p.is_file() or BACKUP_RE.search(p.name) or p in seen:
                continue
            seen.add(p)
            files.append({
                "rel": p.relative_to(cfg_dir).as_posix(),
                "sha256": sha256(p),
                "bytes": p.stat().st_size,
                "strict": True,
            })

    oc = cfg_dir / "opencode.json"
    if oc.is_file():
        files.append({
            "rel": "opencode.json",
            "sha256": sha256(oc),
            "bytes": oc.stat().st_size,
            "strict": False,
            "note": "baseURL must differ on the target; hash drift is expected",
        })

    cfg = load_config(oc) if oc.is_file() else {}

    # agent -> declared model, and the absolute paths each agent hardcodes
    agents = {}
    for p in agent_files(cfg_dir):
        refs = sorted({
            r.rstrip(".-")
            for r in ABS_PATH_RE.findall(p.read_text(encoding="utf-8", errors="replace"))
            if r.rstrip(".-")
        })
        agents[p.stem] = {"model": frontmatter_model(p), "abs_paths": refs}

    providers = {}
    for name, pv in (cfg.get("provider") or {}).items():
        opts = pv.get("options") or {}
        providers[name] = {
            "baseURL": opts.get("baseURL"),
            "apiKey_ref": opts.get("apiKey"),
            "models": sorted((pv.get("models") or {}).keys()),
            # Context windows describe the SERVER, which both hosts share, so
            # unlike baseURL these must match. A laptop left at a stale value
            # compacts early and silently -- the symptom the window was
            # raised to remove.
            "contexts": {
                mid: ((m.get("limit") or {}).get("context"))
                for mid, m in (pv.get("models") or {}).items()
            },
        }

    mcp_paths = []
    for name, srv in _iter_mcp(cfg):
        for tok in (srv.get("command") or []):
            if isinstance(tok, str) and tok.startswith("/"):
                mcp_paths.append({"server": name, "path": tok})
        for key, val in (srv.get("environment") or {}).items():
            if isinstance(val, str) and val.startswith("/"):
                mcp_paths.append({"server": name, "path": val, "env": key})

    secrets = []
    for name, pv in providers.items():
        path, env = resolve_secret_ref(pv.get("apiKey_ref") or "", home)
        if path is not None:
            st = path.stat() if path.exists() else None
            secrets.append({
                "provider": name,
                "rel_to_home": str(path.relative_to(home)) if _under(path, home) else str(path),
                "exists_on_source": st is not None,
                "bytes": st.st_size if st else None,
                "mode": oct(stat.S_IMODE(st.st_mode)) if st else None,
            })
        elif env:
            secrets.append({"provider": name, "env": env})

    return {
        "manifest_version": 1,
        "source_config_dir": str(cfg_dir),
        "source_home": str(home),
        "source_hostname": socket.gethostname(),
        "files": files,
        "agents": agents,
        "providers": providers,
        "mcp_paths": mcp_paths,
        "secrets": secrets,
        # Routing keys. default_agent decides which seat you land in; without
        # it opencode falls back to `build`, which is the unconfined stock
        # agent. A port that drops this key looks healthy and puts every
        # session back in the seat it was moved out of.
        "config": {
            "default_agent": cfg.get("default_agent"),
            "small_model": cfg.get("small_model"),
            "model": cfg.get("model"),
        },
    }


def _iter_mcp(cfg: dict):
    """Yield (name, server) for both mcp.<name> and mcp.servers.<name>."""
    mcp = cfg.get("mcp") or {}
    for name, srv in mcp.items():
        if name == "servers" and isinstance(srv, dict):
            for inner, isrv in srv.items():
                if isinstance(isrv, dict):
                    yield inner, isrv
        elif isinstance(srv, dict):
            yield name, srv


def _under(path: Path, home: Path) -> bool:
    try:
        path.relative_to(home)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------
# check mode
# --------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, level: str, subject: str, detail: str) -> None:
        self.rows.append((level, subject, detail))

    def emit(self) -> int:
        width = max((len(s) for _, s, _ in self.rows), default=0)
        order = {"FAIL": 0, "WARN": 1, "OK": 2}
        for level, subject, detail in sorted(self.rows, key=lambda r: (order[r[0]], r[1])):
            print(f"{level:<5} {subject:<{width}}  {detail}")
        fails = sum(1 for lvl, _, _ in self.rows if lvl == "FAIL")
        warns = sum(1 for lvl, _, _ in self.rows if lvl == "WARN")
        print(f"\n{len(self.rows)} checks: {fails} FAIL, {warns} WARN")
        return 1 if fails else 0


def check(manifest: dict, cfg_dir: Path, home: Path, timeout: float) -> int:
    r = Report()

    # Running on the source host is a legitimate self-test of this script, but
    # a loopback baseURL is correct there and wrong anywhere else.
    on_source = (socket.gethostname() == manifest.get("source_hostname")
                 and str(home) == manifest.get("source_home"))
    if on_source:
        r.add("WARN", "host",
              f"this IS the source host ({manifest.get('source_hostname')}); "
              "loopback-baseURL check skipped. Run this on the target to port-check.")

    # ---- files landed, and match where they must
    for entry in manifest["files"]:
        p = cfg_dir / entry["rel"]
        subject = f"file:{entry['rel']}"
        if not p.is_file():
            r.add("FAIL", subject, f"missing (expected {entry['bytes']} bytes)")
            continue
        got = sha256(p)
        if got == entry["sha256"]:
            r.add("OK", subject, "present, sha256 matches source")
        elif entry.get("strict"):
            r.add("FAIL", subject,
                  f"content differs from source (source {entry['sha256'][:12]}, "
                  f"here {got[:12]}) -- re-copy or reconcile deliberately")
        else:
            r.add("WARN", subject, f"differs from source ({entry.get('note', 'expected to differ')})")

    # ---- stale backups that will muddy a later diff
    stale = sorted(p.name for p in (cfg_dir / "agents").glob("*")
                   if p.is_file() and BACKUP_RE.search(p.name))
    if stale:
        r.add("WARN", "agents:backups",
              f"{len(stale)} non-loaded backup file(s) present: {', '.join(stale[:4])}"
              + (" ..." if len(stale) > 4 else ""))

    # ---- local config parses, and every agent's model resolves
    oc = cfg_dir / "opencode.json"
    cfg: dict = {}
    if not oc.is_file():
        r.add("FAIL", "opencode.json", "missing -- every agent's `model:` is unresolvable without it")
    else:
        try:
            cfg = load_config(oc)
            r.add("OK", "opencode.json", "parses")
        except (json.JSONDecodeError, OSError) as exc:
            r.add("FAIL", "opencode.json", f"does not parse: {exc}")

    declared: dict[str, set[str]] = {}
    for name, pv in (cfg.get("provider") or {}).items():
        declared[name] = set((pv.get("models") or {}).keys())

    def _resolves(ref: str | None) -> bool:
        if not ref or "/" not in ref:
            return False
        prov, _, mid = ref.partition("/")
        return mid in declared.get(prov, set())

    # ---- routing keys: which seat a session lands in, and context windows
    want_cfg = manifest.get("config")
    if want_cfg is None:
        r.add("WARN", "config-keys",
              "manifest predates the routing-key checks; re-run `manifest` on the source")
    else:
        want_agent = want_cfg.get("default_agent")
        have_agent = cfg.get("default_agent")
        if want_agent and not have_agent:
            r.add("FAIL", "default_agent",
                  f"source declares {want_agent!r}; absent here, so opencode falls back "
                  f"to the stock `build` agent and every session lands unconfined")
        elif want_agent and have_agent != want_agent:
            r.add("FAIL", "default_agent", f"source {want_agent!r} != here {have_agent!r}")
        elif have_agent:
            # Must name a local agent that can actually be a primary seat.
            modes = {q.stem: frontmatter_mode(q) for q in agent_files(cfg_dir)}
            mode = modes.get(have_agent)
            if mode is None:
                r.add("FAIL", "default_agent",
                      f"{have_agent!r} has no agent file here; opencode silently "
                      f"falls back to `build`")
            elif mode not in ("primary", "all"):
                r.add("FAIL", "default_agent",
                      f"{have_agent!r} is mode {mode!r}; must be primary or all, "
                      f"or opencode falls back to `build`")
            else:
                r.add("OK", "default_agent", f"{have_agent} (mode {mode})")

        want_small = want_cfg.get("small_model")
        have_small = cfg.get("small_model")
        if want_small and have_small != want_small:
            r.add("WARN", "small_model", f"source {want_small!r} != here {have_small!r}")
        elif have_small and not _resolves(have_small):
            r.add("FAIL", "small_model", f"{have_small!r} is not a model declared here")
        elif have_small:
            r.add("OK", "small_model", have_small)

    for name, pv in (manifest.get("providers") or {}).items():
        want_ctx = pv.get("contexts") or {}
        here = ((cfg.get("provider") or {}).get(name) or {}).get("models") or {}
        for mid, want in want_ctx.items():
            got = ((here.get(mid) or {}).get("limit") or {}).get("context")
            if want is None or mid not in here:
                continue
            if got != want:
                r.add("FAIL", f"context:{name}/{mid}",
                      f"source declares {want}; here {got} -- opencode compacts at "
                      f"~75% of this value, so a stale number compacts early")
            else:
                r.add("OK", f"context:{name}/{mid}", str(want))

    local_agents = agent_files(cfg_dir)
    expected_agents = set(manifest["agents"])
    found_agents = {p.stem for p in local_agents}

    for missing in sorted(expected_agents - found_agents):
        r.add("FAIL", f"agent:{missing}", "agent file did not land on this host")
    for extra in sorted(found_agents - expected_agents):
        r.add("WARN", f"agent:{extra}", "present here but not in the source manifest")

    for p in local_agents:
        model = frontmatter_model(p)
        subject = f"agent:{p.stem}"
        if model is None:
            r.add("WARN", subject, "no `model:` in frontmatter -- inherits the session model")
            continue
        provider, _, model_id = model.partition("/")
        if not model_id:
            r.add("WARN", subject, f"model `{model}` has no provider prefix")
        elif provider not in declared:
            r.add("FAIL", subject, f"model `{model}`: provider `{provider}` is not defined in opencode.json")
        elif model_id not in declared[provider]:
            r.add("FAIL", subject,
                  f"model `{model}`: provider `{provider}` defines "
                  f"{sorted(declared[provider]) or 'no models'}")
        else:
            r.add("OK", subject, f"model `{model}` resolves")

        # absolute paths this agent hardcodes -- the permission-allowlist trap
        src_home = manifest["source_home"]
        for ref in manifest["agents"].get(p.stem, {}).get("abs_paths", []):
            in_home = ref.startswith(src_home)
            here = ref.replace(src_home, str(home), 1) if in_home else ref
            if Path(here).exists():
                r.add("OK", f"{subject}:path", f"{here} exists")
            elif in_home:
                r.add("FAIL", f"{subject}:path",
                      f"{ref} maps to {here}, which does not exist. This is config that "
                      "should have been ported. If it appears in a bash-permission "
                      "allowlist, the non-match FAILS CLOSED and the agent will look like "
                      "it is refusing the command for no reason.")
            else:
                r.add("WARN", f"{subject}:path",
                      f"{ref} does not exist here -- server-side path. Fine if this agent "
                      "never runs that command locally; otherwise the allowlist will "
                      "fail closed.")

    # ---- MCP command paths
    for item in manifest["mcp_paths"]:
        ref = item["path"]
        here = ref.replace(manifest["source_home"], str(home), 1) if ref.startswith(
            manifest["source_home"]) else ref
        label = f"mcp:{item['server']}" + (f":{item['env']}" if "env" in item else "")
        if Path(here).exists():
            r.add("OK", label, f"{here} exists")
        else:
            r.add("WARN", label, f"{here} does not exist -- this MCP server will not start here")

    # ---- which providers are actually used by an agent
    used = set()
    for p in local_agents:
        m = frontmatter_model(p)
        if m and "/" in m:
            used.add(m.split("/", 1)[0])

    # ---- endpoint: token, reachability, and the models really served
    for name, pv in (cfg.get("provider") or {}).items():
        opts = pv.get("options") or {}
        base = (opts.get("baseURL") or "").rstrip("/")
        subject = f"provider:{name}"
        severity = "FAIL" if name in used else "WARN"

        # The token is verified BEFORE baseURL is required, so a provider
        # with no endpoint still gets its credential checked. The order is
        # load-bearing: this module's docstring promises the token check for
        # every provider, and a `continue` above it silently made that false.
        token = None
        tok_path, tok_env = resolve_secret_ref(opts.get("apiKey") or "", home)
        if tok_path is not None:
            if not tok_path.exists():
                r.add(severity, f"{subject}:token", f"{tok_path} missing -- copy it by hand, it is a secret")
            else:
                mode = stat.S_IMODE(tok_path.stat().st_mode)
                token = tok_path.read_text(encoding="utf-8").strip()
                if not token:
                    r.add(severity, f"{subject}:token", f"{tok_path} is empty")
                elif mode & 0o077:
                    r.add("WARN", f"{subject}:token",
                          f"{tok_path} is mode {oct(mode)}; tighten to 0600")
                else:
                    r.add("OK", f"{subject}:token", f"{tok_path} present, mode {oct(mode)}")
        elif tok_env:
            token = os.environ.get(tok_env)
            if not token:
                r.add(severity, f"{subject}:token", f"${tok_env} is not set in this environment")

        if not base:
            r.add(severity, subject, "no baseURL")
            continue

        if ("127.0.0.1" in base or "localhost" in base) and not on_source:
            r.add(severity, subject,
                  f"baseURL is {base} -- on this host that points at this machine, "
                  "not at the inference server")

        req = urllib.request.Request(f"{base}/models", method="GET")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            r.add(severity, f"{subject}:endpoint", f"{base}/models -> HTTP {exc.code} {exc.reason}")
            continue
        except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError) as exc:
            r.add(severity, f"{subject}:endpoint", f"{base}/models unreachable: {exc}")
            continue

        served = {m.get("id") for m in (body.get("data") or []) if isinstance(m, dict)}
        r.add("OK", f"{subject}:endpoint", f"{base}/models -> {len(served)} model(s)")
        for mid in sorted((pv.get("models") or {}).keys()):
            sev = "FAIL" if (name in used and mid in {
                frontmatter_model(p).split("/", 1)[1]
                for p in local_agents
                if frontmatter_model(p) and "/" in frontmatter_model(p)
                and frontmatter_model(p).split("/", 1)[0] == name
            }) else "WARN"
            if mid in served:
                r.add("OK", f"{subject}:{mid}", "declared and served")
            else:
                r.add(sev, f"{subject}:{mid}",
                      f"declared in opencode.json but not served at {base}")

        # declared context limits vs what the server will accept
        for mid, mdef in (pv.get("models") or {}).items():
            lim = ((mdef or {}).get("limit") or {}).get("context")
            if lim:
                r.add("OK", f"{subject}:{mid}:limit",
                      f"opencode will truncate at {lim} tokens "
                      "(raise this too if you raise the slot's ctx_size)")

    return r.emit()


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("manifest", "check"))
    ap.add_argument("-m", "--manifest", type=Path,
                    help="manifest path: output in manifest mode (default stdout), input in check mode")
    ap.add_argument("-c", "--config-dir", type=Path, default=None,
                    help="opencode config dir (default: ~/.config/opencode)")
    ap.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout, seconds")
    args = ap.parse_args()

    home = Path.home()
    cfg_dir = args.config_dir or (home / ".config" / "opencode")

    if not cfg_dir.is_dir():
        print(f"FAIL  config-dir  {cfg_dir} does not exist", file=sys.stderr)
        return 1

    if args.mode == "manifest":
        man = build_manifest(cfg_dir, home)
        text = json.dumps(man, indent=2, sort_keys=True) + "\n"
        if args.manifest:
            args.manifest.write_text(text, encoding="utf-8")
            print(f"wrote {args.manifest} "
                  f"({len(man['files'])} files, {len(man['agents'])} agents)", file=sys.stderr)
        else:
            sys.stdout.write(text)
        return 0

    if not args.manifest:
        print("check mode needs -m/--manifest", file=sys.stderr)
        return 2
    try:
        man = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL  manifest  cannot read {args.manifest}: {exc}", file=sys.stderr)
        return 1
    return check(man, cfg_dir, home, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
