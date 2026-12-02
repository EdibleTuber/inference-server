"""The port checker's own promises.

`scripts/opencode-port-check.py` documents what `check` verifies. A promise in
a docstring is only worth the code path that keeps it, so these tests pin the
promises that were silently bypassable rather than the current output text.
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "opencode-port-check.py"


def _config_dir(tmp_path, provider):
    """A minimal opencode config dir whose single agent uses `provider`."""
    cfg = tmp_path / "cfg"
    (cfg / "agents").mkdir(parents=True)
    (cfg / "opencode.json").write_text(json.dumps({
        "provider": {provider: {
            "models": {"m": {}},
            # An apiKey with NO baseURL: the token must still be checked.
            "options": {"apiKey": "{file:~/.config/llama/manager-token}"},
        }},
        "default_agent": "probe",
    }) + "\n")
    (cfg / "agents" / "probe.md").write_text(
        f"---\nmode: primary\nmodel: {provider}/m\n---\nprobe\n")
    return cfg


def _run(mode, cfg, manifest, *extra):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), mode, "-m", str(manifest),
         "-c", str(cfg), *extra],
        capture_output=True, text=True, timeout=60)


def test_token_is_checked_for_a_provider_with_no_baseurl(tmp_path):
    """The docstring promises the token check for every provider.

    It used to sit below a `continue` that fired when a provider had no
    baseURL, so a provider could carry a credential that was never verified.
    Deleting the hoist makes this test fail: no `:token` row is emitted at all.
    """
    cfg = _config_dir(tmp_path, "tokprov")
    manifest = tmp_path / "m.json"
    assert _run("manifest", cfg, manifest).returncode == 0
    out = _run("check", cfg, manifest).stdout
    token_rows = [ln for ln in out.splitlines() if "tokprov:token" in ln]
    assert token_rows, (
        "no token row for a provider with no baseURL; the check was skipped:\n" + out)


def test_no_baseurl_is_itself_reported(tmp_path):
    """Hoisting the token check must not drop the missing-baseURL report."""
    cfg = _config_dir(tmp_path, "tokprov")
    manifest = tmp_path / "m.json"
    assert _run("manifest", cfg, manifest).returncode == 0
    out = _run("check", cfg, manifest).stdout
    assert any("no baseURL" in ln and "tokprov" in ln for ln in out.splitlines()), out
