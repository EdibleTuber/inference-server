# manager/unit_state.py
"""What systemd says about a slot's unit, for a probe that was refused.

A refused connection alone cannot tell a backend that is still loading from
one that is dead: llama-server listens while it loads (and answers 503), but
an engine may load before it listens at all (Strata starts its HTTP server
only after the model is loaded). systemd knows which it is: whether the
unit's process exists, and whether it has been restarted. The probe asks it
only when a connection is refused (manager/slots.py, SlotState.probe).

`systemctl show` is read-only and needs no privilege, so this runs as the
manager's own user, without sudo. Nothing here raises: any failure to read
the state is None, which the classifier treats as failed -- the answer the
probe gave before it asked systemd at all.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from manager.supervisor import PROBE_FAILED, PROBE_LOADING

logger = logging.getLogger(__name__)

#: The command run; a module constant so a test can point it at a stub.
SYSTEMCTL = "systemctl"
#: Seconds to wait for systemctl before giving up (the state is then None).
READ_TIMEOUT = 2.0

_PROPERTIES = ("ActiveState", "SubState", "NRestarts")


@dataclass(frozen=True)
class UnitState:
    """A unit's ActiveState, SubState and NRestarts, as systemctl reports them."""
    active: str
    sub: str
    restarts: int | None   # None when systemd did not report a number

    def describe(self) -> str:
        restarts = "?" if self.restarts is None else self.restarts
        return f"{self.active}/{self.sub}, {restarts} restarts"


def parse_show(text: str) -> UnitState | None:
    """Parse `systemctl show -p ActiveState -p SubState -p NRestarts` output.

    None unless both ActiveState and SubState are present and non-empty.
    An NRestarts that is missing or not a number is kept as None rather
    than failing the whole read: the state words alone still decide.
    """
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in _PROPERTIES:
            values[key] = value.strip()
    active, sub = values.get("ActiveState"), values.get("SubState")
    if not active or not sub:
        return None
    try:
        restarts: int | None = int(values.get("NRestarts", ""))
    except ValueError:
        restarts = None
    return UnitState(active=active, sub=sub, restarts=restarts)


async def read_unit_state(unit: str) -> UnitState | None:
    """Ask systemd for `unit`'s state. Never raises; None on any failure
    (systemctl missing, a non-zero exit, a timeout, unparsable output)."""
    argv = [SYSTEMCTL, "show"]
    for prop in _PROPERTIES:
        argv += ["-p", prop]
    argv += ["--", unit]
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), READ_TIMEOUT)
    except asyncio.TimeoutError:
        logger.warning("systemctl show %s timed out after %ss", unit, READ_TIMEOUT)
        if proc is not None and proc.returncode is None:
            proc.kill()
            await proc.wait()
        return None
    except Exception as exc:  # systemctl missing, or the spawn failed
        logger.warning("systemctl show %s failed: %s", unit, exc)
        return None
    if proc.returncode != 0:
        logger.warning("systemctl show %s exited %s: %s", unit, proc.returncode,
                       err.decode(errors="replace").strip())
        return None
    state = parse_show(out.decode(errors="replace"))
    if state is None:
        logger.warning("systemctl show %s gave no ActiveState/SubState", unit)
    return state


def classify_refused(state: UnitState | None, restarts_seen: int | None) -> str:
    """What a refused probe means, given the unit's state.

    restarts_seen is the NRestarts the slot saw at its previous refused
    probe (None if it has seen none). Returns PROBE_LOADING or PROBE_FAILED;
    the supervisor's judge still caps a loading result at the loading grace,
    so a load that never finishes is counted in the end.

      - no state (systemctl failed)                         -> failed
      - NRestarts went up since the last refused probe      -> failed
        (the process died between probes: a crash loop must count,
        whatever state this one read happens to land in)
      - active/running: the process exists, not listening   -> loading
      - activating (start, auto-restart, ...): systemd is
        starting it, or about to after a crash              -> loading
      - anything else (inactive, failed, deactivating, ...) -> failed
    """
    if state is None:
        return PROBE_FAILED
    if (restarts_seen is not None and state.restarts is not None
            and state.restarts > restarts_seen):
        return PROBE_FAILED
    if state.active == "active" and state.sub == "running":
        return PROBE_LOADING
    if state.active == "activating":
        return PROBE_LOADING
    return PROBE_FAILED
