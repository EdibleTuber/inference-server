"""The main slot's unit: the dispatcher, and the sandbox it must not lose.

Spec: docs/superpowers/specs/2026-12-13-strata-engine-slot-design.md,
section 3 and Sandboxing. A later edit that quietly drops a sandbox
directive, or adds one that undoes it, fails here rather than in production.
"""
import re
from pathlib import Path

import pytest

from tests.systemd_expand import service_directives

REPO = Path(__file__).resolve().parents[1]
UNIT = REPO / "systemd" / "llama-server.service"
DROPIN = REPO / "systemd" / "llama-server.service.d" / "host.conf.example"


def directives() -> list[tuple[str, str]]:
    return service_directives(UNIT.read_text())


def values(key: str) -> list[str]:
    return [v for k, v in directives() if k == key]


#: Every sandbox directive and its exact value (Sandboxing, the slot unit table).
SANDBOX = {
    "IPAddressDeny": "any",
    "IPAddressAllow": "localhost",
    "RestrictAddressFamilies": "AF_UNIX AF_INET AF_INET6",
    "ProtectSystem": "strict",
    "ProtectHome": "yes",
    "PrivateTmp": "yes",
    "TemporaryFileSystem": "/mnt:ro /media:ro /srv:ro",
    "StateDirectory": "llama-main",
    "UMask": "0077",
    "DevicePolicy": "closed",
    "NoNewPrivileges": "yes",
    "CapabilityBoundingSet": "",
    "AmbientCapabilities": "",
    "RestrictSUIDSGID": "yes",
    "LockPersonality": "yes",
    "ProtectKernelTunables": "yes",
    "ProtectKernelModules": "yes",
    "ProtectKernelLogs": "yes",
    "ProtectControlGroups": "yes",
    "ProtectClock": "yes",
    "ProtectHostname": "yes",
    "RestrictNamespaces": "yes",
    "RestrictRealtime": "yes",
    "SystemCallArchitectures": "native",
    "ProtectProc": "invisible",
}


@pytest.mark.parametrize("key, value", sorted(SANDBOX.items()))
def test_each_sandbox_directive_is_set_once_to_its_value(key, value):
    assert values(key) == [value]


#: Directives that would undo the sandbox or the one-process invariant.
#: KillMode=process would leave Strata's engine child running after a stop;
#: PrivateDevices hides the GPU; PrivateNetwork cuts the manager off;
#: ProcSubset=pid hides /proc/driver/nvidia, which CUDA reads.
FORBIDDEN = {
    "KillMode": "process",
    "PrivateDevices": None,
    "PrivateNetwork": None,
    "ProcSubset": None,
    "IPAddressAllow": "any",
    "DevicePolicy": "auto",
}


@pytest.mark.parametrize("key, value", sorted(FORBIDDEN.items(), key=str))
def test_no_directive_undoes_the_sandbox(key, value):
    got = values(key)
    if value is None:
        assert got == [], f"{key}= must not appear"
    else:
        assert value not in got


def test_the_unit_allows_only_the_nvidia_control_nodes_not_a_card():
    """The card is host-specific: it is named in the host drop-in only."""
    assert values("DeviceAllow") == [
        "/dev/nvidiactl rw", "/dev/nvidia-uvm rw", "/dev/nvidia-uvm-tools rw"]


def test_the_host_dropin_template_names_one_card_and_the_numa_node():
    d = service_directives(DROPIN.read_text())
    allows = [v for k, v in d if k == "DeviceAllow"]
    assert len(allows) == 1 and re.fullmatch(r"/dev/nvidia\d+ rw", allows[0])
    assert ("NUMAMask", "0") in d and ("NUMAPolicy", "preferred") in d


HIDDEN = ("/mnt/", "/media/", "/srv/")


def dropin_binds() -> list[str]:
    return [p for k, v in service_directives(DROPIN.read_text()) if k == "BindReadOnlyPaths"
            for p in v.split()]


def test_the_dropin_binds_back_only_read_only_paths_under_the_hidden_mounts():
    """BindPaths= would hand the slot a writable path; a bind outside the
    hidden mounts adds nothing the slot could not already read."""
    d = service_directives(DROPIN.read_text())
    assert not [v for k, v in d if k == "BindPaths"]
    binds = dropin_binds()
    assert binds and all(p.startswith(HIDDEN) for p in binds), binds


def test_every_hidden_path_a_run_config_reads_is_bound_back():
    """A run config naming a file under /mnt that the drop-in does not bind
    would fail inside the sandbox, after a swap; this catches it here."""
    import json
    binds = dropin_binds()
    paths = []
    for cfg in (REPO / "config" / "strata").glob("*.json"):
        def walk(x):
            if isinstance(x, str) and x.startswith(HIDDEN):
                paths.append(x)
            elif isinstance(x, list):
                for y in x: walk(y)
            elif isinstance(x, dict):
                for y in x.values(): walk(y)
        walk(json.loads(cfg.read_text()))
    assert paths, "expected the run configs to read model data under /mnt"
    unbound = [p for p in paths if not any(p == b or p.startswith(b + "/") for b in binds)]
    assert unbound == []


def test_execstart_is_the_dispatcher_alone():
    assert values("ExecStart") == ["/opt/llama/bin/slot-exec"]


def test_memory_max_fits_strata():
    """48G killed nothing under llama.cpp but would kill Strata at load
    (~51 GiB anonymous plus shared, measured 2026-12-13); 64G loaded but
    starved Strata's conversation cache, which it sizes from this limit."""
    assert values("MemoryMax") == ["80G"]


def test_the_dispatcher_inputs_are_set_before_the_env_files():
    """Unit defaults first, then the generated model env, then the static
    env: later wins, so a host can override and the profile cannot (it may
    not set these keys at all: RESERVED_ENV)."""
    order = [(k, v) for k, v in directives() if k in ("Environment", "EnvironmentFile")]
    files = [i for i, (k, _) in enumerate(order) if k == "EnvironmentFile"]
    assert [order[i][1] for i in files] == [
        "/var/lib/llama-manager/main.env", "/etc/llama/llama-server.env"]
    defaults = dict(v.split("=", 1) for k, v in order[:files[0]] if k == "Environment")
    assert defaults["LLAMA_SERVER"] == "/opt/llama/llamacpp-b13735/bin/llama-server"
    assert defaults["STRATA_HOME"] == "/opt/strata/current"
    assert defaults["STRATA_CONFIG_DIR"] == "/etc/llama/strata"
    assert defaults["HOME"] == "/var/lib/llama-main", "Strata's state goes to the StateDirectory"
    assert defaults["DEVICE"] == "CUDA0"


def test_the_home_dir_is_the_state_dir():
    home = next(v.split("=", 1)[1] for k, v in directives()
                if k == "Environment" and v.startswith("HOME="))
    assert home == f"/var/lib/{values('StateDirectory')[0]}"
