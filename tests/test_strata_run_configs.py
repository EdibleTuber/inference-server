"""The Strata run configs shipped in config/strata/ (deployed to /etc/llama/strata).

Under the slot's sandbox (systemd/llama-server.service) the only writable
path is the unit's StateDirectory, and the engine comes from STRATA_HOME. A
run config that sends a write anywhere else fails at runtime, inside the
sandbox, after a swap; this catches it at review instead.
"""
import json
from pathlib import Path

import pytest

from tests.systemd_expand import service_directives

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO / "config" / "strata").glob("*.json"))
UNIT = service_directives((REPO / "systemd" / "llama-server.service").read_text())
STATE = "/var/lib/" + next(v for k, v in UNIT if k == "StateDirectory")
STRATA_HOME = next(v.split("=", 1)[1] for k, v in UNIT
                   if k == "Environment" and v.startswith("STRATA_HOME="))

#: Engine flags whose value is a path the engine WRITES.
WRITE_FLAGS = ("--conversation-spill-dir", "--expert-profile-save", "--conversation-cache-dir")

#: Where each engine writes conversations to disk, by its own flag name. Without
#: it the main engine spills next to its pack, and Strata's launcher points the
#: Inkling engine at $HOME (serve/inkling_kind.py) -- both outside the state
#: directory, so a config must set its engine's flag explicitly.
DISK_CACHE_FLAGS = ("--conversation-spill-dir", "--conversation-cache-dir")

#: Families whose engine has no disk conversation cache: engine/src/qwen35
#: parses neither flag.
NO_DISK_CACHE_ARCHS = ("qwen35moe",)


def flag_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args else None


def test_there_is_at_least_one_config():
    assert CONFIGS, "config/strata/ is empty"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_write_lands_in_the_state_directory(path):
    cfg = json.loads(path.read_text())
    writes = {"log": cfg["log"], "cwd": cfg["cwd"]}
    for flag in WRITE_FLAGS:
        if (v := flag_value(cfg["args"], flag)) is not None:
            writes[flag] = v
    if cfg.get("arch") in NO_DISK_CACHE_ARCHS:
        assert not any(f in writes for f in DISK_CACHE_FLAGS)
    else:
        assert any(f in writes for f in DISK_CACHE_FLAGS), (
            "without its disk-cache flag the engine writes conversations outside the state directory")
    for what, p in writes.items():
        assert p == STATE or p.startswith(STATE + "/"), (what, p)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_the_engine_and_its_bundled_data_come_from_strata_home(path):
    cfg = json.loads(path.read_text())
    assert cfg["exe"].startswith(STRATA_HOME + "/")
    if (profile := flag_value(cfg["args"], "--expert-profile")) is not None:
        assert profile.startswith(STRATA_HOME + "/")
    # The picture reader is a second program the server starts: it must come
    # from the same root-owned install as the engine, never from a build tree.
    for key in ("exe", "cpu_exe"):
        if key in cfg.get("vision", {}):
            assert cfg["vision"][key].startswith(STRATA_HOME + "/"), key


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_no_path_points_into_a_home_tmp_or_a_dev_checkout(path):
    text = path.read_text()
    for bad in ("/home/", "/root/", "/tmp/", "strata-inspect"):
        assert bad not in text, bad


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_args_written_matches_args(path):
    """Strata's setup keeps the args it wrote beside the live ones; a copy
    edited in one place only would disagree with itself."""
    cfg = json.loads(path.read_text())
    assert cfg["args_written"] == cfg["args"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_is_named_by_a_profile(path):
    """A run config no profile names would be deployed and never used."""
    profiles = (REPO / "config" / "models").glob("*.toml")
    assert any(f'config = "{path.name}"' in p.read_text() for p in profiles), path.name


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_a_vision_config_is_the_trialled_shape(path):
    """The shape run on the V100 on 2026-12-13: the GPU reader, started with
    the first picture (Strata adds --vision, elastic and vram_elastic itself:
    serve/server.py 4116, 9660-9691), and a 1,024-token picture cap. --vision
    stays out of "args": with it there, Strata skips the branch that also sets
    the 700 MiB reserve, which is not the configuration that was measured."""
    vision = json.loads(path.read_text()).get("vision")
    if vision is None:
        pytest.skip("no vision section")
    assert vision["gpu"] is True
    assert vision["max_tokens"] == 1024
    assert vision["model"] == flag_value(json.loads(path.read_text())["args"], "--native")
    assert "--vision" not in json.loads(path.read_text())["args"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_a_qwen36_config_sets_its_own_sampling(path):
    """Without a sampling block Strata runs this family greedy when MTP is on,
    and with a 1.5 presence penalty when it is off (serve/server_parts/
    http_api.py: mtp_greedy_default, MODEL_CARD_SAMPLING)."""
    cfg = json.loads(path.read_text())
    if cfg.get("arch") != "qwen35moe":
        pytest.skip("not a qwen35moe config")
    assert cfg["sampling"]["temperature"] > 0
    assert cfg["sampling"]["presence_penalty"] == 0.0
