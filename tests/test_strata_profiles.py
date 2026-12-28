"""A profile names its engine: llama (the default) or strata.

Spec: docs/superpowers/specs/2026-12-13-strata-engine-slot-design.md,
section 1. A Strata section names a run-config file instead of llama.cpp's
context, layers, sampling and flags; the slot's unit execs the engine the
rendered env file names (section 2). Validation stays strict for the same
reason as before: a value in a profile ends up in a file systemd reads.
"""
import copy
import json

import pytest

from manager.profiles import (
    Profile, ProfileError, SlotSection, StrataSection, load_profile, load_profiles,
    parse_profile, render_model_env,
)
from tests.test_profiles import SAMPLING, valid

SLOTS = ("main", "egpu")
NAME = "Flash-Next-IQ3_XXS"


def strata(**section) -> dict:
    body = {"config": "flash.json"}
    body.update(section)
    return {"engine": "strata", "home": "main", "slots": {"main": body}}


def parse(data, name=NAME):
    return parse_profile(name, data, SLOTS)


def rejected(data, *needles, name=NAME):
    with pytest.raises(ProfileError) as exc:
        parse(data, name=name)
    for needle in needles:
        assert needle in str(exc.value), (needle, str(exc.value))


# ---------------------------------------------------------------------------
# The engine key
# ---------------------------------------------------------------------------

def test_no_engine_key_is_llama_and_parses_as_before():
    p = parse(valid())
    assert p.engine == "llama"
    section = p.section("main")
    assert isinstance(section, SlotSection)
    assert section.ctx_size == 131072
    assert section.flags == ("--jinja", "--ctx-checkpoints", "4")


def test_engine_llama_spelled_out_is_the_same_as_absent():
    data = valid()
    data["engine"] = "llama"
    assert parse(data) == parse(valid())


def test_a_strata_profile_parses():
    p = parse(strata(env={"STRATA_ROUTE_TAIL_SKIP": "0"}))
    assert p.engine == "strata"
    section = p.section("main")
    assert isinstance(section, StrataSection)
    assert section.config == "flash.json"
    assert section.env == (("STRATA_ROUTE_TAIL_SKIP", "0"),)
    assert section.verified is None


@pytest.mark.parametrize("engine", ["vllm", "Strata", "", 1, True, None])
def test_an_unknown_engine_is_rejected(engine):
    data = strata()
    data["engine"] = engine
    rejected(data, "engine")


# ---------------------------------------------------------------------------
# A Strata section's keys
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key, value", [
    ("ctx_size", 131072), ("n_gpu_layers", -1), ("sampling", SAMPLING), ("flags", ["--jinja"]),
])
def test_a_strata_section_refuses_llama_keys(key, value):
    rejected(strata(**{key: value}), key)


def test_a_strata_section_needs_a_config():
    data = strata()
    del data["slots"]["main"]["config"]
    rejected(data, "config")


@pytest.mark.parametrize("config", [
    "a/flash.json", "../flash.json", "/etc/llama/strata/flash.json", ".flash.json",
    "flash.toml", "flash", "", "fl ash.json", "flash$.json", "flash.json\n", 5, None,
])
def test_a_strata_config_must_be_a_bare_json_name(config):
    rejected(strata(config=config), "config")


def test_a_llama_section_refuses_a_config_key():
    data = valid()
    data["slots"]["main"]["config"] = "flash.json"
    rejected(data, "config")


@pytest.mark.parametrize("key", ["ENGINE", "STRATA_RUN_CONFIG", "STRATA_HOME",
                                 "STRATA_CONFIG_DIR", "LLAMA_SERVER"])
@pytest.mark.parametrize("make", ["llama", "strata"])
def test_the_dispatcher_keys_are_reserved_in_env(key, make):
    data = valid() if make == "llama" else strata()
    data["slots"]["main"]["env"] = {key: "x"}
    rejected(data, key)


def test_a_strata_env_value_is_validated_like_llamas():
    rejected(strata(env={"STRATA_X": "a b"}), "STRATA_X")


# ---------------------------------------------------------------------------
# verified tables
# ---------------------------------------------------------------------------

def test_a_strata_verified_table_parses():
    v = {"date": "2026-12-13", "strata_version": "0.2.29", "strata_commit": "3f72fa2"}
    section = parse(strata(verified=v)).section("main")
    assert (section.verified.date, section.verified.strata_version,
            section.verified.strata_commit) == ("2026-12-13", "0.2.29", "3f72fa2")


@pytest.mark.parametrize("v", [
    {"date": "2026-12-13", "llama_cpp_build": 13151, "llama_cpp_commit": "f7c9e791e"},
    {"date": "2026-12-13", "strata_version": "0.2.29"},
    {"date": "12/13/2026", "strata_version": "0.2.29", "strata_commit": "3f72fa2"},
    {"date": "2026-12-13", "strata_version": "", "strata_commit": "3f72fa2"},
    {"date": "2026-12-13", "strata_version": "0.2.29", "strata_commit": 3},
])
def test_a_bad_strata_verified_table_is_rejected(v):
    rejected(strata(verified=v), "verified")


def test_a_llama_verified_table_refuses_strata_keys():
    data = valid()
    data["slots"]["main"]["verified"] = {
        "date": "2026-12-13", "strata_version": "0.2.29", "strata_commit": "3f72fa2"}
    rejected(data, "verified")


# ---------------------------------------------------------------------------
# Loading: the run config must exist and name this model
# ---------------------------------------------------------------------------

@pytest.fixture
def dirs(tmp_path):
    profiles, models, configs = (tmp_path / d for d in ("profiles", "models", "strata"))
    for d in (profiles, models, configs):
        d.mkdir()
    return profiles, models, configs


def write_profile(profiles, name=NAME, config="flash.json"):
    (profiles / f"{name}.toml").write_text(
        f'engine = "strata"\nhome = "main"\n\n[slots.main]\nconfig = "{config}"\n')
    return str(profiles / f"{name}.toml")


def write_config(configs, model_name, aliases=None, name="flash.json"):
    body = {"model_name": model_name, "args": ["--pack", "/x"]}
    if aliases is not None:
        body["aliases"] = aliases
    (configs / name).write_text(json.dumps(body))


def test_a_strata_profile_loads_without_a_gguf(dirs):
    profiles, models, configs = dirs
    write_config(configs, NAME)
    p = load_profile(write_profile(profiles), SLOTS, str(models), strata_config_dir=str(configs))
    assert p.engine == "strata"


@pytest.mark.parametrize("model_name, aliases", [
    ("flash-next-iq3_xxs", None),            # case-insensitive, as Strata's own check
    ("something-else", ["Flash-Next-IQ3_XXS"]),
])
def test_the_config_may_name_the_model_by_case_or_alias(dirs, model_name, aliases):
    profiles, models, configs = dirs
    write_config(configs, model_name, aliases)
    load_profile(write_profile(profiles), SLOTS, str(models), strata_config_dir=str(configs))


def test_a_config_naming_another_model_is_refused_naming_both(dirs):
    profiles, models, configs = dirs
    write_config(configs, "Qwen3.6-35B-A3B")
    with pytest.raises(ProfileError) as exc:
        load_profile(write_profile(profiles), SLOTS, str(models), strata_config_dir=str(configs))
    assert NAME in str(exc.value) and "Qwen3.6-35B-A3B" in str(exc.value)


@pytest.mark.parametrize("content", [None, "{not json", "[]", '{"args": []}',
                                     '{"model_name": 5}', '{"model_name": "x", "aliases": "y"}'])
def test_a_missing_or_malformed_config_is_refused(dirs, content):
    profiles, models, configs = dirs
    if content is not None:
        (configs / "flash.json").write_text(content)
    with pytest.raises(ProfileError) as exc:
        load_profile(write_profile(profiles), SLOTS, str(models), strata_config_dir=str(configs))
    assert "flash.json" in str(exc.value)


def test_aliases_that_are_not_a_list_are_refused_even_when_the_name_matches(dirs):
    """The malformed case above names another model too, so it is refused
    whether or not aliases are checked (the mutation run showed it). Here the
    name matches: only the aliases check stands in the way. A string would
    otherwise be iterated one character at a time."""
    profiles, models, configs = dirs
    (configs / "flash.json").write_text('{"model_name": "%s", "aliases": "%s"}' % (NAME, NAME))
    with pytest.raises(ProfileError) as exc:
        load_profile(write_profile(profiles), SLOTS, str(models), strata_config_dir=str(configs))
    assert "aliases" in str(exc.value)


def test_a_strata_profile_without_a_config_dir_is_refused(dirs):
    profiles, models, configs = dirs
    write_config(configs, NAME)
    with pytest.raises(ProfileError) as exc:
        load_profile(write_profile(profiles), SLOTS, str(models))
    assert "STRATA_CONFIG_DIR" in str(exc.value)


def test_load_profiles_passes_the_config_dir_through(dirs):
    profiles, models, configs = dirs
    write_config(configs, NAME)
    write_profile(profiles)
    ps = load_profiles(str(profiles), SLOTS, str(models), strata_config_dir=str(configs))
    assert ps.errors == {}
    assert ps.get(NAME).engine == "strata"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def test_a_llama_render_gains_only_the_engine_line():
    p = parse(valid(), name="Test-Model-Q4")
    lines = render_model_env(p, p.section("main"), "/m").splitlines()
    assert lines[1] == "ENGINE=llama"
    assert lines[2].startswith("MODEL_ARGS=--model /m/Test-Model-Q4.gguf --ctx-size 131072 ")
    assert lines[3:] == ["ALPHA=x", "ZETA=1"]
    assert len(lines) == 5


def test_a_strata_render_names_the_engine_and_config_and_nothing_of_llamas():
    p = parse(strata(env={"ZETA": "1", "ALPHA": "x"}))
    text = render_model_env(p, p.section("main"), "/m")
    assert text == (
        f"# Generated by llama-manager from profile {NAME} [slots.main]. "
        "Every swap rewrites this file; do not edit.\n"
        "ENGINE=strata\n"
        "STRATA_RUN_CONFIG=flash.json\n"
        "ALPHA=x\n"
        "ZETA=1\n")


# ---------------------------------------------------------------------------
# Wiring: the manager's config, a swap, onboard.py
# ---------------------------------------------------------------------------

def test_the_config_dir_defaults_to_etc_and_reads_its_env(monkeypatch):
    from manager.config import ManagerConfig
    monkeypatch.delenv("STRATA_CONFIG_DIR", raising=False)
    assert ManagerConfig.from_env().strata_config_dir == "/etc/llama/strata"
    monkeypatch.setenv("STRATA_CONFIG_DIR", "/srv/strata")
    assert ManagerConfig.from_env().strata_config_dir == "/srv/strata"


@pytest.mark.asyncio
async def test_the_manager_loads_and_swaps_to_a_strata_profile(test_config, tmp_path):
    """No gguf in models_dir: the run config is what makes it loadable, and
    the swap writes the strata env file."""
    import dataclasses
    from unittest.mock import AsyncMock
    from manager.app import ServerState
    pdir, cdir = tmp_path / "own-profiles", tmp_path / "strata"
    pdir.mkdir(), cdir.mkdir()
    write_profile(pdir)
    write_config(cdir, NAME)
    config = dataclasses.replace(test_config, profiles_dir=str(pdir), strata_config_dir=str(cdir))
    server = ServerState(config)
    assert server.profiles.errors == {}
    swap = server.slots["main"].swapper.swap_to = AsyncMock(return_value=True)

    assert await server.ensure_model_on_slot("main", NAME.lower()) is True
    name, env_text = swap.await_args.args
    assert name == NAME
    assert env_text.splitlines()[1:] == ["ENGINE=strata", "STRATA_RUN_CONFIG=flash.json"]
    assert server.slots["main"].loaded_model == NAME


def test_onboard_refuses_a_strata_profile_before_any_swap(tmp_path, monkeypatch, capsys):
    import httpx
    import scripts.onboard as onboard_mod
    repo, deployed, models, cdir = (tmp_path / d for d in ("repo", "deployed", "models", "strata"))
    for d in (repo, deployed, models, cdir):
        d.mkdir()
    write_profile(repo)
    write_profile(deployed)
    write_config(cdir, NAME)
    monkeypatch.setenv("STRATA_CONFIG_DIR", str(cdir))
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"slots": {"main": {"loaded_model": "x"}}})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://manager")
    rc = onboard_mod.onboard(NAME, "main", client=client, repo_profiles=str(repo),
                             deployed_profiles=str(deployed), models_dir=str(models),
                             llama_version=lambda slot: (1, "x"), today=lambda: "2026-12-13",
                             timeout=1.0, poll=0)
    assert rc == 2
    out = capsys.readouterr().out
    # The refusal, not a load failure: unwired, the profile fails to load
    # ("a strata profile needs STRATA_CONFIG_DIR"), which also exits 2.
    assert "verifies llama profiles only" in out
    assert "invalid" not in out
    assert not any(p.endswith("/swap") for p in calls)


@pytest.mark.parametrize("key", ["LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONSTARTUP",
                                 "PYTHONHOME"])
@pytest.mark.parametrize("make", ["llama", "strata"])
def test_env_keys_that_load_code_are_refused(key, make):
    data = valid() if make == "llama" else strata()
    data["slots"]["main"]["env"] = {key: "/tmp/x"}
    rejected(data, key, "load code")


@pytest.mark.parametrize("key", ["LDX", "XLD_PRELOAD", "PYTHO", "STRATA_ROUTE_TAIL_SKIP"])
def test_similar_but_harmless_keys_are_allowed(key):
    assert parse(strata(env={key: "0"})).section("main").env == ((key, "0"),)
