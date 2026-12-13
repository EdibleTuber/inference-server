# tests/test_unit_state.py
"""A refused probe asks systemd whether the backend is loading or dead.

Before this change every refused connection counted as a failed probe. An
engine that loads before it listens (Strata) would then be counted as dead
for its whole load. The probe now asks systemd: a process that exists or is
being started is loading (the judge still caps that at the loading grace); a
unit with no process, or one that restarted since the last refused probe, is
failed.
"""
import os
import stat

import httpx
import pytest

from manager import unit_state
from manager.slots import SlotState
from manager.supervisor import PROBE_FAILED, PROBE_LOADING
from manager.unit_state import UnitState, classify_refused, parse_show
from tests.test_state_machine import FakeProbeClient, make_slot, put

# Captured at import, before the autouse fixtures replace them.
REAL_PROBE = SlotState.probe
REAL_READ = unit_state.read_unit_state

RUNNING = UnitState("active", "running", 0)
AUTO_RESTART = UnitState("activating", "auto-restart", 1)
DEAD = UnitState("inactive", "dead", 0)
FAILED_UNIT = UnitState("failed", "failed", 3)


# ---------------------------------------------------------------------------
# classify_refused: the table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state, seen, expected", [
    (None, None, PROBE_FAILED),
    (RUNNING, None, PROBE_LOADING),
    (RUNNING, 0, PROBE_LOADING),
    (UnitState("activating", "start", 0), None, PROBE_LOADING),
    (AUTO_RESTART, None, PROBE_LOADING),
    (AUTO_RESTART, 1, PROBE_LOADING),
    (DEAD, None, PROBE_FAILED),
    (FAILED_UNIT, None, PROBE_FAILED),
    (UnitState("deactivating", "stop-sigterm", 0), None, PROBE_FAILED),
    (UnitState("active", "exited", 0), None, PROBE_FAILED),
    # A restart since the last refused probe is a death, whatever this read
    # lands on -- the process may already be back up and loading again.
    (UnitState("activating", "auto-restart", 2), 1, PROBE_FAILED),
    (UnitState("active", "running", 2), 1, PROBE_FAILED),
    # No count reported: the state words decide.
    (UnitState("active", "running", None), 1, PROBE_LOADING),
])
def test_classify_refused(state, seen, expected):
    assert classify_refused(state, seen) == expected


# ---------------------------------------------------------------------------
# parse_show
# ---------------------------------------------------------------------------

def test_parse_show_reads_the_three_properties():
    text = "ActiveState=active\nSubState=running\nNRestarts=4\n"
    assert parse_show(text) == UnitState("active", "running", 4)


def test_parse_show_ignores_other_keys_and_order():
    text = "NRestarts=0\nMainPID=12\nSubState=dead\nActiveState=inactive\n"
    assert parse_show(text) == UnitState("inactive", "dead", 0)


@pytest.mark.parametrize("text", ["", "SubState=running\n", "ActiveState=\nSubState=running\n",
                                  "garbage"])
def test_parse_show_without_both_states_is_none(text):
    assert parse_show(text) is None


def test_parse_show_keeps_a_bad_restart_count_as_none():
    assert parse_show("ActiveState=active\nSubState=running\nNRestarts=[not set]\n") == \
        UnitState("active", "running", None)


# ---------------------------------------------------------------------------
# read_unit_state against a stub systemctl
# ---------------------------------------------------------------------------

def stub(tmp_path, body: str) -> str:
    path = tmp_path / "systemctl"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.asyncio
async def test_read_passes_the_unit_and_properties(tmp_path, monkeypatch):
    log = tmp_path / "argv"
    monkeypatch.setattr(unit_state, "SYSTEMCTL", stub(
        tmp_path, f'printf "%s\\n" "$@" > {log}\n'
                  'printf "ActiveState=active\\nSubState=running\\nNRestarts=2\\n"'))
    assert await REAL_READ("llama-server.service") == UnitState("active", "running", 2)
    assert log.read_text().split() == [
        "show", "-p", "ActiveState", "-p", "SubState", "-p", "NRestarts",
        "--", "llama-server.service"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["exit 1", 'printf "nothing useful\\n"'])
async def test_read_is_none_on_a_bad_exit_or_output(tmp_path, monkeypatch, body):
    monkeypatch.setattr(unit_state, "SYSTEMCTL", stub(tmp_path, body))
    assert await REAL_READ("x.service") is None


@pytest.mark.asyncio
async def test_read_is_none_when_systemctl_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(unit_state, "SYSTEMCTL", str(tmp_path / "no-such-systemctl"))
    assert await REAL_READ("x.service") is None


@pytest.mark.asyncio
async def test_read_is_none_and_kills_the_child_on_timeout(tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    monkeypatch.setattr(unit_state, "SYSTEMCTL", stub(tmp_path, f"echo $$ > {pidfile}; exec sleep 30"))
    monkeypatch.setattr(unit_state, "READ_TIMEOUT", 0.3)
    assert await REAL_READ("x.service") is None
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------

class Reads:
    """A scripted read_unit_state: each call pops the next state."""

    def __init__(self, *states):
        self.states = list(states)
        self.units: list[str] = []

    async def __call__(self, unit):
        self.units.append(unit)
        return self.states.pop(0)


def refused():
    return httpx.ConnectError("refused")


@pytest.mark.asyncio
async def test_a_refused_probe_of_a_running_unit_is_loading(monkeypatch):
    reads = Reads(RUNNING)
    monkeypatch.setattr(unit_state, "read_unit_state", reads)
    slot = make_slot()
    assert await REAL_PROBE(slot, FakeProbeClient(slot, exc=refused())) == PROBE_LOADING
    assert reads.units == ["none.service"], "asks about the slot's own unit"


@pytest.mark.asyncio
async def test_a_refused_probe_of_a_restarting_unit_is_loading(monkeypatch):
    monkeypatch.setattr(unit_state, "read_unit_state", Reads(AUTO_RESTART))
    slot = make_slot()
    assert await REAL_PROBE(slot, FakeProbeClient(slot, exc=refused())) == PROBE_LOADING


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [DEAD, FAILED_UNIT, None])
async def test_a_refused_probe_of_a_dead_or_unknown_unit_is_failed(monkeypatch, state):
    monkeypatch.setattr(unit_state, "read_unit_state", Reads(state))
    slot = make_slot()
    assert await REAL_PROBE(slot, FakeProbeClient(slot, exc=refused())) == PROBE_FAILED


@pytest.mark.asyncio
async def test_a_restart_between_refused_probes_counts_as_failed(monkeypatch):
    """The slot remembers NRestarts across refused probes: the second read
    shows one more restart, so the process died in between."""
    monkeypatch.setattr(unit_state, "read_unit_state",
                        Reads(UnitState("active", "running", 1), UnitState("active", "running", 2),
                              UnitState("active", "running", 2)))
    slot = make_slot()
    client = FakeProbeClient(slot, exc=refused())
    assert await REAL_PROBE(slot, client) == PROBE_LOADING
    assert await REAL_PROBE(slot, client) == PROBE_FAILED
    assert await REAL_PROBE(slot, client) == PROBE_LOADING, "no new restart: loading again"


@pytest.mark.asyncio
async def test_a_loading_refused_probe_still_records_and_marks_unhealthy(monkeypatch):
    """Like a 503: the result is loading, but the slot is not usable."""
    monkeypatch.setattr(unit_state, "read_unit_state", Reads(RUNNING))
    slot = put(make_slot(), "idle")
    await REAL_PROBE(slot, FakeProbeClient(slot, exc=refused()))
    assert slot.state == "unhealthy"
    assert slot.last_error["code"] == "probe_failed"
    assert "active/running" in slot.last_error["message"]
    assert slot.last_probe_at is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow"),
                                 RuntimeError("boom")])
async def test_only_a_refused_connection_asks_systemd(monkeypatch, exc):
    """A timeout is a hung backend, not a loading one: failed, as before."""
    reads = Reads(RUNNING)
    monkeypatch.setattr(unit_state, "read_unit_state", reads)
    slot = make_slot()
    assert await REAL_PROBE(slot, FakeProbeClient(slot, exc=exc)) == PROBE_FAILED
    assert reads.units == []


@pytest.mark.asyncio
async def test_a_503_does_not_ask_systemd(monkeypatch):
    reads = Reads(DEAD)
    monkeypatch.setattr(unit_state, "read_unit_state", reads)
    slot = make_slot()
    resp = httpx.Response(503, json={"error": {"message": "Loading model"}})
    assert await REAL_PROBE(slot, FakeProbeClient(slot, response=resp)) == PROBE_LOADING
    assert reads.units == []


@pytest.mark.asyncio
async def test_the_suite_default_unit_is_dead():
    """The autouse fixture in conftest: a refused probe in any other test
    means a dead backend, as it did before systemd was asked."""
    slot = make_slot()
    # Not the real reader: on a host where systemd answers for an unknown
    # unit, the real one also says inactive/dead, and this would pass with
    # no fixture at all.
    assert unit_state.read_unit_state is not REAL_READ
    assert await unit_state.read_unit_state("anything.service") == DEAD
    assert await REAL_PROBE(slot, FakeProbeClient(slot, exc=refused())) == PROBE_FAILED
