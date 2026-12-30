# tests/test_bootstrap_profiles.py
"""The profiles shipped in config/models/ (Task 6): each one validates and
renders exactly what the host runs today, read from the live sidecars, slot
env files and unit ExecStart on 2026-10-30 and re-read 2026-11-01. Where a
sidecar was silent the value is llama.cpp b11136's default.

EXPECTED pins the whole rendered command line on purpose. It is a tripwire,
not an incidental literal: a profile edit that changes what a slot runs is
meant to fail here, so that changing the host's behaviour takes a deliberate
edit to this file rather than passing unnoticed. Update it WITH the profile,
and only once the new command line is the one actually intended.

Changed since the 2026-11-01 reading: main gained image input on
2026-11-22 (--mmproj plus --mmproj-device none); see that profile's
comments for why the encoder stays off the V100.

Changed on 2026-12-02, deliberately, after measuring each slot's ceiling:
main went to --ctx-size 237568 with q8_0 KV (262144 does not fit -- it
needs 806 MiB more than the V100 has, and llama.cpp delivers it anyway by
offloading dense weights to host RAM at +82% per token), and egpu went to
--ctx-size 163840 in f16. Because the three profiles no longer share one
context size, ctx is now pinned per profile in EXPECTED rather than as a
single literal in the assertion. Each value is still a literal that a
profile edit must deliberately update -- that is the point of this file.

Changed on 2026-12-12, deliberately: main and egpu gained -ub 1024 (about
6-7% off the 8-agent replay, prefill only), which costs context because fit
keeps a 1024 MiB margin. Each ctx is the largest that real fit-on loads
passed at -ub 1024: main 229376, egpu 155648. See those profiles' ctx_size
comments for the load verdicts.

Changed on 2026-12-13, deliberately: main's two changes above were reverted.
Qwen3.8-27B is being retired (the V100 moves to Strata with Qwen3.8-Flash-
Next), so its profile is back to 131072 with f16 KV and no -ub, as on main,
until the cutover removes it. egpu keeps both changes.

The gguf files are stubbed in tmp: these tests check the profiles, not the
host's models dir.
"""
from pathlib import Path

import pytest

from manager.profiles import load_profiles, render_model_env

REPO = Path(__file__).resolve().parent.parent
PROFILES = REPO / "config" / "models"
STRATA_CONFIGS = REPO / "config" / "strata"
SLOTS = ["main", "egpu"]
MODELS = "/opt/llama/models"

# Every profile carries these: --jinja for tool calling, and
# --ctx-checkpoints 4 (the old units passed both in ExecStart).
COMMON = "--jinja --ctx-checkpoints 4 --n-predict 32768"

EXPECTED = {
    "Qwen3.8-27B-UD-Q6_K": {
        "home": "main",
        "ctx": 131072,
        "sampling": "--temp 1.0 --top-k 20 --top-p 0.95 --min-p 0.0 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON + " --spec-type draft-mtp --spec-draft-n-max 1"
                 f" --mmproj {MODELS}/Qwen3.8-27B-mmproj-F16.gguf"
                 " --mmproj-device none",
    },
    "Qwen3.6-35B-A3B-UD-IQ4_NL_XL": {
        "home": "egpu",
        "ctx": 155648,
        "sampling": "--temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.05 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON + " -ub 1024",
    },
    "Qwen3.6-35B-A3B-uncensored-heretic-Q4_K_S": {
        "home": "egpu",
        "ctx": 118784,
        "sampling": "--temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.05 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON + " -ub 1024",
    },
    "gemma-4-26b-a4b-it-q4_k_m": {
        "home": "egpu",
        "ctx": 131072,
        # The GGUF's general.sampling.* sets only temp, top_k and top_p, so
        # min_p is b11136's default, as for Qwen3.6.
        "sampling": "--temp 1.0 --top-k 64 --top-p 0.95 --min-p 0.05 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON,
    },
    "nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS": {
        "home": "egpu",
        "ctx": 139264,
        # temp / top_p from the model card; top_k and min_p are b13151's defaults.
        "sampling": "--temp 1.0 --top-k 40 --top-p 0.95 --min-p 0.05 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON + " -ub 1024 -fa on",
    },
    "Muse-Glimmer-1.5-30B-UD-Q4_K_XL": {
        "home": "main",
        "ctx": 262144,
        # temp / top_p / top_k from the model card; min_p is llama.cpp's default.
        "sampling": "--temp 1.0 --top-k 64 --top-p 0.95 --min-p 0.05 "
                    "--presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0",
        "flags": COMMON + " -ub 1024 -fa on --reasoning-effort high"
                 f" --mmproj {MODELS}/Muse-Glimmer-1.5-30B/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
                 f" -md {MODELS}/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
                 " --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0.10",
    },
}


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    models = tmp_path_factory.mktemp("models")
    for toml in PROFILES.glob("*.toml"):
        (models / f"{toml.stem}.gguf").write_bytes(b"GGUF")
    return load_profiles(str(PROFILES), SLOTS, str(models), str(STRATA_CONFIGS))


def test_every_shipped_profile_validates(shipped):
    assert shipped.errors == {}


@pytest.mark.parametrize("name", EXPECTED)
def test_the_profile_is_shipped_under_its_exact_gguf_stem(shipped, name):
    profile = shipped.get(name)
    assert profile is not None, sorted(p.name for p in shipped.profiles.values())
    assert profile.name == name


@pytest.mark.parametrize("name", EXPECTED)
def test_the_profile_has_one_section_its_home(shipped, name):
    profile = shipped.get(name)
    assert profile.home == EXPECTED[name]["home"]
    assert list(profile.sections) == [EXPECTED[name]["home"]]


@pytest.mark.parametrize("name", EXPECTED)
def test_the_profile_renders_todays_command_line(shipped, name):
    profile = shipped.get(name)
    section = profile.section(profile.home)
    want = EXPECTED[name]
    assert render_model_env(profile, section, MODELS) == (
        f"# Generated by llama-manager from profile {name} [slots.{profile.home}]. "
        f"Every swap rewrites this file; do not edit.\n"
        f"ENGINE=llama\n"
        f"MODEL_ARGS=--model {MODELS}/{name}.gguf --ctx-size {want['ctx']} --n-gpu-layers -1 "
        f"{want['sampling']} {want['flags']}\n")


def _comments(name: str) -> str:
    text = (PROFILES / f"{name}.toml").read_text(encoding="utf-8")
    return "\n".join(line for line in text.splitlines() if line.lstrip().startswith("#"))


@pytest.mark.parametrize("name", EXPECTED)
def test_every_profile_explains_its_common_flags(name):
    comments = _comments(name)
    assert "23181" in comments          # the --ctx-checkpoints issue
    assert "tool" in comments           # --jinja is required for tool calling


def test_the_qwen38_profile_keeps_its_mtp_and_kv_cache_notes():
    comments = _comments("Qwen3.8-27B-UD-Q6_K")
    assert "MTP" in comments
    assert "KV" in comments


def test_the_qwen38_profile_explains_its_vision_setup():
    """The two facts that make --mmproj safe to carry here, and that a
    future edit must re-check rather than assume."""
    comments = _comments("Qwen3.8-27B-UD-Q6_K")
    # The projector type the build's libmtmd has to recognise: the pairing
    # that makes this mmproj loadable at all, not a free choice.
    assert "qwen3vl_merger" in comments
    # Why the encoder is on the CPU: dropping this flag puts 885 MiB back
    # on a card that did not have room for it beside the MTP draft head.
    assert "--mmproj-device none" in comments


def test_the_qwen36_profile_explains_min_p_and_the_auto_fit_warning():
    comments = _comments("Qwen3.6-35B-A3B-UD-IQ4_NL_XL")
    assert "min_p" in comments
    assert "common_params_fit_impl" in comments
    assert "nvidia-smi" in comments


def test_the_nemotron_profile_explains_its_kv_choice_and_its_role():
    """The two facts a later edit must re-measure rather than assume: why the
    K/V cache is f16 on a card this small, and why this is not a coding model."""
    comments = _comments("nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS")
    assert "head_count_kv" in comments  # only 6 of 52 blocks hold K/V
    assert "q8_0" in comments           # the measured alternative it rejects
    assert "OpenCode" in comments       # the card's own support statement
    assert "enable_thinking" in comments  # agent_core cannot turn thinking off


def test_the_gemma_profile_names_where_its_sampling_comes_from():
    comments = _comments("gemma-4-26b-a4b-it-q4_k_m")
    assert "general.sampling" in comments
    assert "Q42" in comments


#: Strata profiles: the run config each renders. Everything else about the
#: model lives in that config (tests/test_strata_run_configs.py).
STRATA_EXPECTED = {
    "Qwen3.8-Flash-Next-IQ3_XXS": {"home": "main", "config": "qwen3.8-flash-next-iq3_xxs.json"},
    "Inkling-2-Mini-UD-Q4_K_M": {"home": "main", "config": "inkling-2-mini-ud-q4_k_m.json"},
    "Qwen3.6-35B-A3B-UD-Q4_K_XL": {"home": "main", "config": "qwen3.6-35b-a3b-ud-q4_k_xl.json"},
}


def test_every_shipped_profile_is_pinned_here(shipped):
    """A profile added or removed without updating this file fails: the
    point of this file is that every shipped command line is deliberate."""
    assert sorted(p.name for p in shipped.profiles.values()) == sorted(
        [*EXPECTED, *STRATA_EXPECTED])


@pytest.mark.parametrize("name", STRATA_EXPECTED)
def test_the_strata_profile_renders_its_run_config(shipped, name):
    profile = shipped.get(name)
    assert profile is not None and profile.name == name and profile.engine == "strata"
    want = STRATA_EXPECTED[name]
    assert list(profile.sections) == [want["home"]] and profile.home == want["home"]
    assert render_model_env(profile, profile.section(want["home"]), MODELS) == (
        f"# Generated by llama-manager from profile {name} [slots.{want['home']}]. "
        f"Every swap rewrites this file; do not edit.\n"
        f"ENGINE=strata\n"
        f"STRATA_RUN_CONFIG={want['config']}\n")
