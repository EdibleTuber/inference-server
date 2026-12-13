"""scripts/slot-exec: a slot unit's ExecStart picks the engine and execs it.

Spec: docs/superpowers/specs/2026-12-13-strata-engine-slot-design.md, s2.
The script runs for real under /bin/sh here; llama-server and Strata's
python are stubs that record their argv, PID and working directory.
"""
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SLOT_EXEC = REPO / "scripts" / "slot-exec"

RECORDER = """#!/bin/sh
{{ echo "pid=$$"; echo "cwd=$(pwd)"; for a in "$@"; do echo "arg=$a"; done; }} > {out}
"""


def recorder(path: Path, out: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(RECORDER.format(out=out))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def run_slot_exec(env: dict[str, str], cwd: Path) -> tuple[subprocess.CompletedProcess, int]:
    """Run the dispatcher with exactly `env` (plus PATH); return the result
    and the PID the dispatcher ran as."""
    full = {"PATH": "/usr/bin:/bin", **env}
    proc = subprocess.Popen(["/bin/sh", str(SLOT_EXEC)], env=full, cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate(timeout=10)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err), proc.pid


def recorded(out: Path) -> dict:
    lines = out.read_text().splitlines()
    return {
        "pid": int(next(l for l in lines if l.startswith("pid="))[4:]),
        "cwd": next(l for l in lines if l.startswith("cwd="))[4:],
        "args": [l[4:] for l in lines if l.startswith("arg=")],
    }


@pytest.fixture
def llama(tmp_path):
    out = tmp_path / "llama.out"
    stub = recorder(tmp_path / "bin" / "llama-server", out)
    env = {"HOST": "127.0.0.1", "PORT": "8081", "DEVICE": "CUDA0", "LLAMA_SERVER": str(stub),
           "MODEL_ARGS": "--model /m/x.gguf --ctx-size 4096 --jinja"}
    return env, out


@pytest.fixture
def strata(tmp_path):
    home = tmp_path / "strata"
    out = tmp_path / "strata.out"
    recorder(home / ".venv" / "bin" / "python", out)
    env = {"ENGINE": "strata", "HOST": "127.0.0.1", "PORT": "8081",
           "STRATA_HOME": str(home), "STRATA_CONFIG_DIR": "/etc/llama/strata",
           "STRATA_RUN_CONFIG": "flash.json"}
    return env, out, home


LLAMA_FIXED = ["--host", "127.0.0.1", "--port", "8081", "--device", "CUDA0", "--parallel", "1",
               "--cache-ram", "40960", "--slot-prompt-similarity", "0.5"]


# ---------------------------------------------------------------------------
# llama
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", [None, "llama"])
def test_llama_gets_the_fixed_flags_then_model_args(llama, tmp_path, engine):
    env, out = llama
    if engine:
        env["ENGINE"] = engine
    result, pid = run_slot_exec(env, tmp_path)
    assert result.returncode == 0, result.stderr
    got = recorded(out)
    assert got["args"] == LLAMA_FIXED + ["--model", "/m/x.gguf", "--ctx-size", "4096", "--jinja"]
    assert got["pid"] == pid, "exec, not fork: the engine is the unit's main process"


def test_llama_model_args_split_on_any_whitespace_and_never_glob(llama, tmp_path):
    env, out = llama
    (tmp_path / "x.gguf").write_text("")      # a glob of *.gguf would find this
    env["MODEL_ARGS"] = "--a\t1   --b  *.gguf"
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 0, result.stderr
    assert recorded(out)["args"] == LLAMA_FIXED + ["--a", "1", "--b", "*.gguf"]


@pytest.mark.parametrize("model_args", [None, ""])
def test_llama_without_model_args_gets_only_the_fixed_flags(llama, tmp_path, model_args):
    env, out = llama
    if model_args is None:
        del env["MODEL_ARGS"]
    else:
        env["MODEL_ARGS"] = model_args
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 0, result.stderr
    assert recorded(out)["args"] == LLAMA_FIXED


def test_a_hostile_ifs_does_not_change_the_split(llama, tmp_path):
    """The property, whatever provides it. Under dash (/bin/sh on Ubuntu)
    the shell itself resets IFS at startup, so this passes with or without
    the script's `unset IFS` (checked 2026-12-13); that line is for a /bin/sh
    that imports IFS from the environment."""
    env, out = llama
    env["IFS"] = "-"
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 0, result.stderr
    assert recorded(out)["args"] == LLAMA_FIXED + ["--model", "/m/x.gguf", "--ctx-size", "4096", "--jinja"]


# ---------------------------------------------------------------------------
# strata
# ---------------------------------------------------------------------------

def test_strata_runs_the_server_offline_from_its_home(strata, tmp_path):
    env, out, home = strata
    result, pid = run_slot_exec(env, tmp_path)
    assert result.returncode == 0, result.stderr
    got = recorded(out)
    assert got["args"] == ["-E", f"{home}/serve/server.py", "--engine", "strata",
                           "--config", "/etc/llama/strata/flash.json",
                           "--host", "127.0.0.1", "--port", "8081", "--offline"]
    assert got["cwd"] == str(home)
    assert got["pid"] == pid, "exec, not fork"


@pytest.mark.parametrize("config", ["../flash.json", "a/flash.json", "/etc/passwd", ".flash.json",
                                    "flash.toml", "fl ash.json", "flash$.json"])
def test_strata_refuses_a_config_that_is_not_a_bare_json_name(strata, tmp_path, config):
    env, out, _ = strata
    env["STRATA_RUN_CONFIG"] = config
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 2
    assert "STRATA_RUN_CONFIG" in result.stderr
    assert not out.exists()


def test_strata_refuses_a_missing_home(strata, tmp_path):
    env, out, _ = strata
    env["STRATA_HOME"] = str(tmp_path / "nowhere")
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 2
    assert not out.exists()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["vllm", "Strata", "llama ", "$(touch pwned)"])
def test_an_unknown_engine_execs_nothing(llama, strata, tmp_path, engine):
    env, llama_out = llama
    senv, strata_out, _ = strata
    env.update({k: v for k, v in senv.items() if k != "ENGINE"})
    env["ENGINE"] = engine
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 2
    assert "unknown ENGINE" in result.stderr
    assert not llama_out.exists() and not strata_out.exists()
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("how", ["unset", "empty"])
@pytest.mark.parametrize("var", ["HOST", "PORT", "DEVICE", "LLAMA_SERVER"])
def test_llama_needs_each_input(llama, tmp_path, var, how):
    """Unset alone is caught by `set -u` before the script's own check runs
    (the mutation run showed the check could go unnoticed); an empty value
    passes `set -u` and only the check stops it."""
    env, out = llama
    if how == "unset":
        del env[var]
    else:
        env[var] = ""
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 2
    assert var in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("var", ["HOST", "PORT", "STRATA_HOME", "STRATA_CONFIG_DIR",
                                 "STRATA_RUN_CONFIG"])
def test_strata_needs_each_input(strata, tmp_path, var):
    env, out, _ = strata
    env[var] = ""
    result, _ = run_slot_exec(env, tmp_path)
    assert result.returncode == 2
    assert var in result.stderr
    assert not out.exists()


def test_the_script_is_executable_and_posix_sh():
    assert os.access(SLOT_EXEC, os.X_OK)
    assert SLOT_EXEC.read_text().startswith("#!/bin/sh\n")
