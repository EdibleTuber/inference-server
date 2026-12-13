"""Behavioural tests for scripts/install-strata.sh.

Each test builds a small Strata-shaped git checkout in tmp and installs it
under a tmp STRATA_ROOT as the current user (STRATA_OWNER): the host's
/opt/strata is never touched and nothing needs root. requirements.txt holds
only a comment, so the venv step runs pip without the network.
"""
import hashlib
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install-strata.sh"
GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t"]


def _git(repo, *args):
    return subprocess.run(["git", *GIT_ID, "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    src = tmp_path / "strata"
    term = src / "terminal"
    (term / "serve").mkdir(parents=True)
    (term / "serve" / "server.py").write_text("print('server')\n")
    (term / "requirements.txt").write_text("# nothing to install in tests\n")
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    _git(src, "add", "terminal")
    _git(src, "commit", "-q", "-m", "one")
    engine_dir = term / "engine-cuda12"           # untracked build output, as in a real checkout
    engine_dir.mkdir()
    (engine_dir / "strata").write_bytes(b"\x7fELF engine")
    (engine_dir / "strata").chmod(0o755)
    (engine_dir / "BUILD.json").write_text('{"version": "test"}\n')
    reader = tmp_path / "strata-vision"
    reader.write_bytes(b"\x7fELF reader")
    reader.chmod(0o755)
    return src, reader


def _run(tmp_path, src, reader, **env_extra):
    env = {"PATH": "/usr/bin:/bin", "STRATA_ROOT": str(tmp_path / "opt-strata"),
           "STRATA_OWNER": f"{os.getuid()}:{os.getgid()}", **env_extra}
    return subprocess.run(["bash", str(SCRIPT), str(src), str(reader)],
                          capture_output=True, text=True, env=env)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_installs_the_commit_and_points_current_at_it(tmp_path, checkout):
    src, reader = checkout
    r = _run(tmp_path, src, reader)
    assert r.returncode == 0, r.stdout + r.stderr
    commit = _git(src, "rev-parse", "HEAD")
    root = tmp_path / "opt-strata"
    assert os.readlink(root / "current") == commit      # relative: the tree can move as a whole
    home = root / "current"
    assert (home / "serve" / "server.py").read_text() == "print('server')\n"
    assert (home / "engine-cuda12" / "strata-vision").read_bytes() == reader.read_bytes()
    assert (home / ".venv" / "bin" / "python").exists()
    prov = (home / "PROVENANCE").read_text()
    assert f"commit {commit}" in prov
    for name, path in [("strata", src / "terminal/engine-cuda12/strata"), ("strata-vision", reader)]:
        assert f"{_sha(path)}  {name}" in prov


def test_only_the_committed_tree_is_installed(tmp_path, checkout):
    """Logs, run configs and other untracked files in the checkout stay out."""
    src, reader = checkout
    (src / "terminal" / "strata-x.log").write_text("log\n")
    (src / "terminal" / "strata-x.json").write_text("{}\n")
    assert _run(tmp_path, src, reader).returncode == 0
    home = tmp_path / "opt-strata" / "current"
    assert not (home / "strata-x.log").exists()
    assert not (home / "strata-x.json").exists()


def test_a_modified_tracked_file_is_refused(tmp_path, checkout):
    src, reader = checkout
    (src / "terminal" / "serve" / "server.py").write_text("print('edited')\n")
    r = _run(tmp_path, src, reader)
    assert r.returncode == 3, r.stdout + r.stderr
    assert not (tmp_path / "opt-strata").exists()


def test_an_install_is_never_changed_in_place(tmp_path, checkout):
    src, reader = checkout
    assert _run(tmp_path, src, reader).returncode == 0
    reader.write_bytes(b"\x7fELF another reader")
    r = _run(tmp_path, src, reader)
    assert r.returncode == 3, r.stdout + r.stderr
    home = tmp_path / "opt-strata" / "current"
    assert (home / "engine-cuda12" / "strata-vision").read_bytes() == b"\x7fELF reader"


def _build_output(src, reader, which):
    return {"engine": src / "terminal" / "engine-cuda12" / "strata",
            "build.json": src / "terminal" / "engine-cuda12" / "BUILD.json",
            "reader": reader}[which]


@pytest.mark.parametrize("which", ["engine", "build.json", "reader"])
def test_missing_build_output_installs_nothing(tmp_path, checkout, which):
    src, reader = checkout
    _build_output(src, reader, which).unlink()
    r = _run(tmp_path, src, reader)
    assert r.returncode == 4, r.stdout + r.stderr
    commit = _git(src, "rev-parse", "HEAD")
    assert not (tmp_path / "opt-strata" / commit).exists()


@pytest.mark.parametrize("which", ["engine", "reader"])
def test_a_build_output_that_is_not_executable_installs_nothing(tmp_path, checkout, which):
    src, reader = checkout
    _build_output(src, reader, which).chmod(0o644)
    r = _run(tmp_path, src, reader)
    assert r.returncode == 4, r.stdout + r.stderr
    assert not (tmp_path / "opt-strata" / _git(src, "rev-parse", "HEAD")).exists()


def test_a_second_install_moves_current_to_it(tmp_path, checkout):
    """`current` is then a link to a directory: a rename without -T would
    move current.new into that directory and leave current on the first."""
    src, reader = checkout
    assert _run(tmp_path, src, reader).returncode == 0
    first = _git(src, "rev-parse", "HEAD")
    (src / "terminal" / "serve" / "server.py").write_text("print('two')\n")
    _git(src, "commit", "-q", "-am", "two")
    second = _git(src, "rev-parse", "HEAD")
    r = _run(tmp_path, src, reader)
    assert r.returncode == 0, r.stdout + r.stderr
    root = tmp_path / "opt-strata"
    assert os.readlink(root / "current") == second
    assert not (root / "current.new").exists()
    assert not (root / first / "current.new").exists()


def test_a_failure_after_the_tree_is_made_removes_it(tmp_path, checkout):
    """Not the venv step, which cleans up on its own: here chown fails, and
    only the ERR trap removes the partial tree."""
    src, reader = checkout
    r = _run(tmp_path, src, reader, STRATA_OWNER="no-such-user-for-this-test")
    assert r.returncode != 0, r.stdout + r.stderr
    root = tmp_path / "opt-strata"
    assert not (root / _git(src, "rev-parse", "HEAD")).exists()
    assert not (root / "current").exists()


def test_a_failed_venv_leaves_current_on_the_previous_install(tmp_path, checkout):
    src, reader = checkout
    assert _run(tmp_path, src, reader).returncode == 0
    first = _git(src, "rev-parse", "HEAD")
    (src / "terminal" / "serve" / "server.py").write_text("print('two')\n")
    _git(src, "commit", "-q", "-am", "two")
    second = _git(src, "rev-parse", "HEAD")
    r = _run(tmp_path, src, reader, STRATA_PYTHON="/bin/false")
    assert r.returncode == 5, r.stdout + r.stderr
    root = tmp_path / "opt-strata"
    assert not (root / second).exists()                 # no partial tree left to be refused or pointed at
    assert os.readlink(root / "current") == first
    assert not (root / "current.new").exists()


def test_nothing_installed_is_group_or_world_writable(tmp_path, checkout):
    src, reader = checkout
    assert _run(tmp_path, src, reader).returncode == 0
    home = (tmp_path / "opt-strata" / "current").resolve()
    writable = [str(p) for p in [home, *home.rglob("*")]
                if not p.is_symlink() and p.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH)]
    assert writable == []


def test_a_checkout_owned_by_another_user_still_installs(tmp_path, checkout):
    """Run under sudo, the checkout belongs to someone else, and git refuses
    such a repository ("dubious ownership") unless told it is safe. Git's
    own test switch makes it behave as if the owner differed."""
    src, reader = checkout
    r = _run(tmp_path, src, reader, GIT_TEST_ASSUME_DIFFERENT_OWNER="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "opt-strata" / "current" / "serve" / "server.py").exists()
