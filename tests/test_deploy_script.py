# tests/test_deploy_script.py
"""Behavioural tests for scripts/deploy-manager.sh.

Each test runs the script from a throwaway clone of this repo, with
DEPLOY_DEST/DEPLOY_MGR_ENV/DEPLOY_PROFILES_DEST/DEPLOY_MODELS_DIR pointed at
tmp paths: the real checkout, the deploy destination and the host are never
touched, and nothing here needs root (the paths exercised exit before the
root check). The clone gets one committed, valid profile, so profile
validation passes unless a test breaks it.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t"]

SAMPLING = ("temp = 1.0\ntop_k = 20\ntop_p = 0.95\nmin_p = 0.0\n"
            "presence_penalty = 0.0\nfrequency_penalty = 0.0\nrepeat_penalty = 1.0\n")


def _profile(*slots: str) -> str:
    text = f'home = "{slots[0]}"\n'
    for slot in slots:
        text += (f"\n[slots.{slot}]\nctx_size = 4096\nn_gpu_layers = -1\n"
                 f"\n[slots.{slot}.sampling]\n{SAMPLING}")
    return text


GOOD = "Good-Model-Q4"


def _commit(clone, files: dict[str, str]):
    for rel, text in files.items():
        path = clone / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(clone), "add", *files], check=True)
    subprocess.run(["git", *GIT_ID, "-C", str(clone), "commit", "-q", "-m", "test"], check=True)


def _clone(tmp_path):
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(REPO), str(clone)], check=True)
    # The clone carries the committed tree (clean, known HEAD); the script
    # under test is the working tree's, so the tests track uncommitted edits.
    # Its roster is GOOD alone: the shipped profiles have no gguf in tmp and
    # name slots these tests do not configure.
    subprocess.run(["git", "-C", str(clone), "rm", "-q", "-r", "--ignore-unmatch",
                    "config/models", "config/strata"], check=True)
    _commit(clone, {
        "scripts/deploy-manager.sh": (REPO / "scripts" / "deploy-manager.sh").read_text(encoding="utf-8"),
        f"config/models/{GOOD}.toml": _profile("main"),
    })
    models = tmp_path / "models"
    models.mkdir()
    (models / f"{GOOD}.gguf").write_bytes(b"GGUF")
    return clone


def _run_script(clone, *args, tmp_path, mgr_env="SLOTS=main\n", **overrides):
    (tmp_path / "manager.env").write_text(mgr_env, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin",
           "DEPLOY_DEST": str(tmp_path / "dest"),
           "DEPLOY_MGR_ENV": str(tmp_path / "manager.env"),
           "DEPLOY_PROFILES_DEST": str(tmp_path / "models.d"),
           "DEPLOY_STRATA_DEST": str(tmp_path / "strata.d"),
           "DEPLOY_MODELS_DIR": str(tmp_path / "models"),
           "DEPLOY_PYTHON": sys.executable}
    env.update({k: str(v) for k, v in overrides.items() if v is not None})
    for k in [k for k, v in overrides.items() if v is None]:
        env.pop(k)
    # cwd is tmp_path, not pytest's: `python -m` puts the cwd ahead of
    # PYTHONPATH, so from this checkout the validator would import its
    # manager/ instead of the clone's, and a script that dropped
    # PYTHONPATH="$REPO" would still pass.
    return subprocess.run(
        ["bash", str(clone / "scripts/deploy-manager.sh"), *args],
        capture_output=True, text=True, env=env, cwd=tmp_path,
    )


def _deploy_everything(clone, tmp_path):
    """Make dest and models.d match the clone, as a finished deploy would."""
    dest = tmp_path / "dest"
    dest.mkdir(exist_ok=True)
    for src in [*(clone / "manager").glob("*.py"),
                clone / "manager" / "requirements.txt", clone / "manager" / "requirements.lock"]:
        if src.exists():
            shutil.copy(src, dest / src.name)
    profiles = tmp_path / "models.d"
    profiles.mkdir(exist_ok=True)
    for src in (clone / "config" / "models").glob("*.toml"):
        shutil.copy(src, profiles / src.name)
    configs = tmp_path / "strata.d"
    configs.mkdir(exist_ok=True)
    for src in (clone / "config" / "strata").glob("*.json"):
        shutil.copy(src, configs / src.name)


def _line(out: str, name: str) -> str:
    lines = [l for l in out.splitlines() if l.split()[:1] == [name]]
    assert len(lines) == 1, out
    return lines[0]


def test_deploy_refuses_a_dirty_tree_before_asking_for_root(tmp_path):
    clone = _clone(tmp_path)
    (clone / "manager" / "app.py").write_text("# dirty\n", encoding="utf-8")
    r = _run_script(clone, tmp_path=tmp_path)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "uncommitted" in r.stdout


def test_check_reports_an_absent_deployed_file_as_stale(tmp_path):
    # Tree is clean; DEST is an empty dir, so every deployed file is absent
    # and must be reported STALE instead of killing the script.
    clone = _clone(tmp_path)
    (tmp_path / "dest").mkdir()
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "STALE" in r.stdout


# --- profiles in the drift report ---------------------------------------------

def test_check_is_clean_when_code_and_profiles_match(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "current" in _line(r.stdout, f"{GOOD}.toml")


def test_check_reports_an_undeployed_profile_as_stale(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    (tmp_path / "models.d" / f"{GOOD}.toml").unlink()
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "STALE" in _line(r.stdout, f"{GOOD}.toml")
    assert "absent" in _line(r.stdout, f"{GOOD}.toml")


def test_check_reports_a_profile_edited_on_the_host_as_stale(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    with (tmp_path / "models.d" / f"{GOOD}.toml").open("a") as f:
        f.write("# edited on the host\n")
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "STALE" in _line(r.stdout, f"{GOOD}.toml")


def test_check_reports_a_profile_left_behind_on_the_host(tmp_path):
    """Review Focus 3: a profile deleted from the repo but still in
    models.d would keep serving. It is drift, even with all else current."""
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    (tmp_path / "models.d" / "Gone-Model-Q4.toml").write_text(_profile("main"))
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "EXTRA (removed on deploy)" in _line(r.stdout, "Gone-Model-Q4.toml")
    assert "current" in _line(r.stdout, f"{GOOD}.toml")


def test_a_missing_profiles_dest_reports_every_profile_absent(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    shutil.rmtree(tmp_path / "models.d")
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "absent" in _line(r.stdout, f"{GOOD}.toml")


# --- profile validation: exit 5, in --check too, before anything installs ------

def test_an_invalid_profile_exits_5_even_with_no_drift(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, {f"config/models/{GOOD}.toml": _profile("main").replace("ctx_size = 4096\n", "")})
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "profile validation failed; not deploying" in r.stdout
    assert "ctx_size" in r.stdout + r.stderr          # the validator's own reason is shown


def test_an_invalid_profile_exits_5_before_the_root_check(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, {"config/models/Broken-Q4.toml": "not toml ["})
    (tmp_path / "models" / "Broken-Q4.gguf").write_bytes(b"GGUF")
    r = _run_script(clone, tmp_path=tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr
    assert not (tmp_path / "models.d").exists()


def test_validation_ignores_a_manager_package_in_the_callers_cwd(tmp_path):
    """`python -m` puts the cwd ahead of PYTHONPATH, so run from a directory
    holding another manager/ (the main checkout, on this host) the script
    validated with that copy's code: no profiles.py there failed every deploy
    with exit 5, and a stale one would pass profiles it should refuse."""
    clone = _clone(tmp_path)
    _commit(clone, {f"config/models/{GOOD}.toml": _profile("main").replace("ctx_size = 4096\n", "")})
    decoy = tmp_path / "manager"                     # _run_script's cwd is tmp_path
    decoy.mkdir()
    (decoy / "__init__.py").write_text("")
    (decoy / "profiles.py").write_text("raise SystemExit(0)\n")
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "ctx_size" in r.stdout + r.stderr


def test_validation_uses_the_slots_from_manager_env(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, {f"config/models/{GOOD}.toml": _profile("main", "egpu")})
    _deploy_everything(clone, tmp_path)
    assert _run_script(clone, "--check", tmp_path=tmp_path, mgr_env="SLOTS=main\n").returncode == 5
    assert _run_script(clone, "--check", tmp_path=tmp_path, mgr_env="SLOTS=main,egpu\n").returncode == 0


def test_slots_default_to_main(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    assert _run_script(clone, "--check", tmp_path=tmp_path, mgr_env="").returncode == 0


def test_validation_needs_each_gguf_in_the_models_dir(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    r = _run_script(clone, "--check", tmp_path=tmp_path, DEPLOY_MODELS_DIR=empty)
    assert r.returncode == 5, r.stdout + r.stderr


def test_the_models_dir_defaults_to_manager_envs_models_dir(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    env_text = "SLOTS=main\nMODELS_DIR={}\n"
    assert _run_script(clone, "--check", tmp_path=tmp_path, DEPLOY_MODELS_DIR=None,
                       mgr_env=env_text.format(tmp_path / "models")).returncode == 0
    assert _run_script(clone, "--check", tmp_path=tmp_path, DEPLOY_MODELS_DIR=None,
                       mgr_env=env_text.format(empty)).returncode == 5


def test_a_repo_with_no_profiles_exits_5(tmp_path):
    clone = _clone(tmp_path)
    subprocess.run(["git", "-C", str(clone), "rm", "-q", "-r", "config/models"], check=True)
    subprocess.run(["git", *GIT_ID, "-C", str(clone), "commit", "-q", "-m", "rm"], check=True)
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr


# --- only committed profiles ship -----------------------------------------------

def test_deploy_refuses_an_untracked_profile(tmp_path):
    """The dirty-tree check ignores untracked files, and a profile dropped
    into config/models/ but never committed would ship unreviewed."""
    clone = _clone(tmp_path)
    (clone / "config" / "models" / "Stray-Q4.toml").write_text(_profile("main"))
    (tmp_path / "models" / "Stray-Q4.gguf").write_bytes(b"GGUF")
    r = _run_script(clone, tmp_path=tmp_path)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "Stray-Q4.toml" in r.stdout


# --- the provenance stamp when nothing has drifted ----------------------------
#
# A host whose manager was copied over (a move to a new machine) matches the
# checkout byte for byte but has no DEPLOYED_FROM. The script used to exit 0
# on "no drift" before the stamping step, so no run could ever write one.
#
# Writing the stamp needs root, and this host forbids unprivileged user
# namespaces, so the root path runs with stubs first on PATH: `id` that
# reports uid 0, and `chown`/`systemctl` that only record their arguments.

def _fake_root_path(tmp_path) -> str:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    stubs = {
        "id": 'if [ "${1:-}" = "-u" ]; then echo 0; else exec /usr/bin/id "$@"; fi\n',
        "chown": f'echo "chown $*" >> {log}\n',
        "systemctl": f'echo "systemctl $*" >> {log}\n',
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        stub.chmod(0o755)
    return f"{bin_dir}:/usr/bin:/bin"


def _head(clone) -> str:
    return subprocess.run(["git", "-C", str(clone), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_a_matching_host_with_no_stamp_gets_one_without_a_restart(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    stamp = tmp_path / "dest" / "DEPLOYED_FROM"
    assert not stamp.exists()
    r = _run_script(clone, tmp_path=tmp_path, PATH=_fake_root_path(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert stamp.exists(), r.stdout
    # First field is the commit, as every existing reader (`head -1`) expects.
    assert stamp.read_text().split()[0] == _head(clone)
    assert "adopted" in stamp.read_text()
    calls = (tmp_path / "calls.log").read_text()
    assert "chown _llama-mgr:_llama-mgr" in calls
    # The files did not change, so the running manager is already what the
    # stamp names: restarting it would only interrupt inference.
    assert "systemctl" not in calls


def test_stamping_a_matching_host_still_needs_root(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "needs root" in r.stdout
    assert not (tmp_path / "dest" / "DEPLOYED_FROM").exists()


def test_an_existing_stamp_is_left_alone_when_nothing_drifted(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    stamp = tmp_path / "dest" / "DEPLOYED_FROM"
    stamp.write_text("abc1234  deployed 2026-01-01T00:00:00Z from /x\n")
    before = stamp.read_bytes()
    r = _run_script(clone, tmp_path=tmp_path, PATH=_fake_root_path(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert stamp.read_bytes() == before
    assert not (tmp_path / "calls.log").exists()


def test_check_never_writes_a_stamp_but_says_how_to_get_one(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path, PATH=_fake_root_path(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / "dest" / "DEPLOYED_FROM").exists()
    assert "sudo" in r.stdout and "stamp" in r.stdout


# --- Strata run configs: shipped, drift-checked and validated with profiles ----

STRATA = "Strata-Model-Q3"
RUN_CONFIG = "strata-model-q3.json"


def _strata_files(model_name: str = STRATA.lower()) -> dict[str, str]:
    return {
        f"config/models/{STRATA}.toml":
            f'engine = "strata"\nhome = "main"\n\n[slots.main]\nconfig = "{RUN_CONFIG}"\n',
        f"config/strata/{RUN_CONFIG}": f'{{"model_name": "{model_name}", "aliases": []}}\n',
    }


def test_a_strata_profile_and_its_config_are_clean_when_deployed(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, _strata_files())
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "current" in _line(r.stdout, RUN_CONFIG)
    assert "current" in _line(r.stdout, f"{STRATA}.toml")


def test_an_undeployed_run_config_is_drift(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, _strata_files())
    _deploy_everything(clone, tmp_path)
    (tmp_path / "strata.d" / RUN_CONFIG).unlink()
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "absent" in _line(r.stdout, RUN_CONFIG)


def test_a_run_config_edited_on_the_host_is_drift(tmp_path):
    clone = _clone(tmp_path)
    _commit(clone, _strata_files())
    _deploy_everything(clone, tmp_path)
    (tmp_path / "strata.d" / RUN_CONFIG).write_text('{"model_name": "other"}\n')
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "STALE" in _line(r.stdout, RUN_CONFIG)


def test_a_run_config_left_behind_on_the_host_is_drift(tmp_path):
    clone = _clone(tmp_path)
    _deploy_everything(clone, tmp_path)
    (tmp_path / "strata.d" / "gone.json").write_text("{}\n")
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "EXTRA (removed on deploy)" in _line(r.stdout, "gone.json")


def test_a_strata_profile_is_validated_against_the_repos_run_config(tmp_path):
    """The validator must read config/strata/ from the checkout: with no
    --strata-config-dir it would look in /etc/llama/strata and judge the
    host, not the commit being deployed."""
    clone = _clone(tmp_path)
    _commit(clone, _strata_files(model_name="some-other-model"))
    _deploy_everything(clone, tmp_path)
    r = _run_script(clone, "--check", tmp_path=tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "some-other-model" in r.stdout + r.stderr


def test_deploy_refuses_an_untracked_run_config(tmp_path):
    clone = _clone(tmp_path)
    (clone / "config" / "strata").mkdir(exist_ok=True)
    (clone / "config" / "strata" / "stray.json").write_text("{}\n")
    r = _run_script(clone, tmp_path=tmp_path)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "stray.json" in r.stdout
