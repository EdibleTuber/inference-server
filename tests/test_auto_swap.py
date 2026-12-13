# tests/test_auto_swap.py
"""Auto-swap: a chat request for a model loaded nowhere swaps its home slot,
when that slot has auto_swap on (spec:
docs/superpowers/specs/2026-12-13-manager-auto-swap-design.md).

Written before the implementation and checked against it in both directions:
every test here except the "unchanged" ones (T2, T11, T12) fails on the code
without auto-swap, and all pass on a reference implementation. Do not edit
these tests to make an implementation pass; a test that looks wrong is a
finding to report.

Harness: tests/test_swap_queue.py's World -- the backend is an
httpx.MockTransport whose handler can be held on a gate, ModelSwapper.swap_to
is a fake that records `swap:<model>` in order (and can be held on a gate or
made to fail), and probes are no-ops. Each request's message content is its
tag, so World.order reads like the timeline: `backend:<tag>:start`,
`backend:<tag>:end`, `swap:<model>:task=...`.
"""
import asyncio
import dataclasses
import re
import shutil
from pathlib import Path

import pytest
import pytest_asyncio

from manager import app as app_mod
from tests.test_swap_queue import (  # noqa: F401  (fixtures are used by name)
    REAL_ASYNC_CLIENT, chat, no_probe, running, swap, swap_lines, until, world,
)
import httpx

Q4, Q8, Q2 = "test-model-q4", "test-model-q8", "test-model-q2"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _add_profile(config, name: str, *, verified_on_main: bool = True) -> None:
    """A third model, copied from test-model-q8's profile and gguf. With
    verified_on_main False its main section loses its [verified] table."""
    pdir, mdir = Path(config.profiles_dir), Path(config.models_dir)
    text = (pdir / f"{Q8}.toml").read_text()
    if not verified_on_main:
        text, n = re.subn(r"\n\[slots\.main\.verified\]\n(?:[^\n\[]+\n)+", "\n", text, count=1)
        assert n == 1, "could not drop the main section's verified table"
    (pdir / f"{name}.toml").write_text(text)
    shutil.copy(Path(mdir) / f"{Q8}.gguf", Path(mdir) / f"{name}.gguf")


def _config(test_config, *, auto_swap: bool, queue_limit: int | None = None):
    main = test_config.slots[0]
    assert main.name == "main"
    changes = {"auto_swap": auto_swap}
    if queue_limit is not None:
        changes["queue_limit"] = queue_limit
    main = dataclasses.replace(main, **changes)
    return dataclasses.replace(test_config, slots=(main,) + tuple(test_config.slots[1:]))


def _make_app(config):
    a = app_mod.create_app(config)
    main = a.state.server.slots["main"]
    main.loaded_model, main.healthy = Q4, True
    return a


@pytest.fixture
def app(test_config):
    _add_profile(test_config, Q2)
    _add_profile(test_config, "test-model-unverified", verified_on_main=False)
    return _make_app(_config(test_config, auto_swap=True))


@pytest_asyncio.fixture
async def client(app):
    async with REAL_ASYNC_CLIENT(transport=httpx.ASGITransport(app=app),
                                 base_url="http://manager") as c:
        yield c


def _server(app):
    return app.state.server


def _swaps(world) -> list[str]:
    """The models swapped to, in order."""
    return [e.split(":")[1] for e in world.order if e.startswith("swap:")]


def _served_by(world, start_model: str = Q4) -> dict[str, str]:
    """tag -> the model the slot held when the backend took that request,
    replaying World.order (every swap the fake ran succeeded)."""
    current, out = start_model, {}
    for e in world.order:
        if e.startswith("swap:"):
            current = e.split(":")[1]
        elif e.startswith("backend:") and e.endswith(":start"):
            out[e.split(":")[1]] = current
    return out


async def _hold_slot(client, world, tag="a"):
    """Put a request for the loaded model in flight and hold it there."""
    world.backend_gate = asyncio.Event()
    task = asyncio.create_task(chat(client, tag, Q4))
    await until(lambda: f"backend:{tag}:start" in world.order, what=f"{tag} in flight")
    return task


def _queued(server, slot="main") -> list[dict]:
    """A snapshot of the slot's queue, FIFO order (RequestQueue.items())."""
    return server.slots[slot].queue.items()


# ---------------------------------------------------------------------------
# T1 / T2: the basic decision
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t1_a_request_for_an_unloaded_model_swaps_the_slot_and_is_served(app, client, world):
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "b", Q8), 5)
    assert r.status_code == 200, r.text
    assert _swaps(world) == [Q8]
    assert world.order.index(next(e for e in world.order if e.startswith("swap:"))) \
        < world.order.index("backend:b:start")
    assert _server(app).slots["main"].loaded_model == Q8


@pytest.mark.asyncio
async def test_t2_a_slot_without_auto_swap_still_answers_409(test_config, world):
    """At once, as today: not queued behind the request in flight and refused
    only when its turn comes."""
    a = _make_app(_config(test_config, auto_swap=False))
    async with REAL_ASYNC_CLIENT(transport=httpx.ASGITransport(app=a),
                                 base_url="http://manager") as c:
        async with running(a.state.server):
            held = await _hold_slot(c, world)
            r = await asyncio.wait_for(chat(c, "b", Q8), 2)
            assert a.state.server.slots["main"].queue.depth == 0
            world.backend_gate.set()
            await asyncio.wait_for(held, 5)
    assert r.status_code == 409 and r.json()["error"]["type"] == "model_not_loaded"
    assert _swaps(world) == []


@pytest.mark.asyncio
async def test_auto_swap_is_off_by_default(test_config):
    """SlotConfig.auto_swap defaults to False, and so does each SlotState --
    both built from config and built bare."""
    from manager.queue import RequestQueue
    from manager.slots import SlotState
    assert test_config.slots[0].auto_swap is False
    bare = SlotState(name="x", host="127.0.0.1", port=1, env_file="/dev/null",
                     systemd_unit="x.service", queue=RequestQueue(max_size=1))
    assert bare.auto_swap is False
    a = app_mod.create_app(test_config)
    assert all(s.auto_swap is False for s in a.state.server.slots.values())


# ---------------------------------------------------------------------------
# T3: never over work in flight (I1)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t3_the_swap_waits_for_the_request_in_flight(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        await asyncio.sleep(0.05)
        assert _swaps(world) == [], "the swap started while a was in flight"
        world.backend_gate.set()
        ra, rb = await asyncio.wait_for(asyncio.gather(a, b), 5)
    assert ra.status_code == 200 and rb.status_code == 200, (ra.text, rb.text)
    assert world.order.index("backend:a:end") < world.order.index(
        next(e for e in world.order if e.startswith("swap:")))


# ---------------------------------------------------------------------------
# T4: one swap per model (I4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t4_two_requests_for_the_same_model_cause_one_swap(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b1 = asyncio.create_task(chat(client, "b1", Q8))
        b2 = asyncio.create_task(chat(client, "b2", Q8))
        await until(lambda: len(_queued(_server(app))) == 3, what="swap + b1 + b2 queued")
        world.backend_gate.set()
        rs = await asyncio.wait_for(asyncio.gather(a, b1, b2), 5)
    assert [r.status_code for r in rs] == [200, 200, 200], [r.text for r in rs]
    assert _swaps(world) == [Q8]


@pytest.mark.asyncio
async def test_t4_concurrent_requests_for_the_same_model_cause_one_swap(app, client, world):
    """Four requests for the same model at once: still one swap. (The
    sequential test above is the one that catches an await between planning
    and queueing; this one does not reach that interleaving.)"""
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        bs = [asyncio.create_task(chat(client, f"b{i}", Q8)) for i in range(4)]
        await until(lambda: len(_queued(_server(app))) >= 5, what="all queued")
        world.backend_gate.set()
        rs = await asyncio.wait_for(asyncio.gather(a, *bs), 5)
    assert all(r.status_code == 200 for r in rs), [r.text for r in rs]
    assert _swaps(world) == [Q8]


# ---------------------------------------------------------------------------
# T5: routing plans against the slot's planned model, not its loaded one
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t5_a_request_for_the_old_model_after_a_swap_away_swaps_back(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        c = asyncio.create_task(chat(client, "c", Q4))
        await until(lambda: len(_queued(_server(app))) == 4, what="swap back + c queued")
        world.backend_gate.set()
        rs = await asyncio.wait_for(asyncio.gather(a, b, c), 5)
    assert [r.status_code for r in rs] == [200, 200, 200], [r.text for r in rs]
    assert _swaps(world) == [Q8, Q4]
    assert _served_by(world) == {"a": Q4, "b": Q8, "c": Q4}


@pytest.mark.asyncio
async def test_t5_a_request_arriving_during_a_running_swap_plans_against_that_swap(app, client, world):
    """The running swap is no longer in the queue and loaded_model is still
    the old model: planning must count the swap the consumer is running."""
    world.swap_gate = asyncio.Event()
    async with running(_server(app)):
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: any(e.startswith(f"swap:{Q8}") for e in world.order),
                    what="the swap to q8 running")
        c = asyncio.create_task(chat(client, "c", Q4))
        await asyncio.sleep(0.05)
        world.swap_gate.set()
        rb, rc = await asyncio.wait_for(asyncio.gather(b, c), 5)
    assert rb.status_code == 200 and rc.status_code == 200, (rb.text, rc.text)
    assert _swaps(world) == [Q8, Q4]
    assert _served_by(world) == {"b": Q8, "c": Q4}


@pytest.mark.asyncio
async def test_t5_a_request_for_a_model_already_planned_does_not_queue_another_swap(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        c = asyncio.create_task(chat(client, "c", Q8))
        await until(lambda: len(_queued(_server(app))) == 3, what="c queued")
        kinds = [i.get("kind") for i in _queued(_server(app))]
        assert kinds == ["swap", "request", "request"], kinds
        world.backend_gate.set()
        await asyncio.wait_for(asyncio.gather(a, b, c), 5)


# ---------------------------------------------------------------------------
# T6: deciding and queueing are one step (D4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t6_racing_requests_for_different_models_are_each_served_by_their_own(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        tags = [("b1", Q8), ("c1", Q2), ("b2", Q8), ("c2", Q2), ("d", Q4)]
        ts = [asyncio.create_task(chat(client, t, m)) for t, m in tags]
        await until(lambda: sum(i.get("kind") != "swap" for i in _queued(_server(app))) == 5,
                    what="all five requests queued")
        world.backend_gate.set()
        rs = await asyncio.wait_for(asyncio.gather(a, *ts), 10)
    assert all(r.status_code == 200 for r in rs), [(r.status_code, r.text) for r in rs]
    served = _served_by(world)
    for t, m in tags:
        assert served[t] == m, (t, served, world.order)


@pytest.mark.asyncio
async def test_t6_every_queued_swap_has_its_request_right_behind_it(app, client, world):
    """I3: a swap queued by a request is followed, in the queue, by that
    request -- nothing lands between them."""
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        ts = [asyncio.create_task(chat(client, t, m))
              for t, m in [("b", Q8), ("c", Q2), ("d", Q8), ("e", Q4)]]
        await until(lambda: sum(i.get("kind") != "swap" for i in _queued(_server(app))) == 4,
                    what="all four requests queued")
        items = _queued(_server(app))
        for i, item in enumerate(items):
            if item.get("kind") == "swap":
                nxt = items[i + 1]
                assert nxt.get("kind") != "swap" and nxt["body"]["model"] == item["model"], \
                    [(x.get("kind"), x.get("model") or x["body"]["model"]) for x in items]
        world.backend_gate.set()
        await asyncio.wait_for(asyncio.gather(a, *ts), 10)


# ---------------------------------------------------------------------------
# T7: all or nothing in a full queue (D4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t7_a_queue_with_room_for_one_refuses_the_pair_and_queues_nothing(test_config, world):
    a = _make_app(_config(test_config, auto_swap=True, queue_limit=2))
    server = a.state.server
    async with REAL_ASYNC_CLIENT(transport=httpx.ASGITransport(app=a),
                                 base_url="http://manager") as c:
        async with running(server):
            held = await _hold_slot(c, world)
            q = asyncio.create_task(chat(c, "q", Q4))
            await until(lambda: len(_queued(server)) == 1, what="q queued")
            r = await asyncio.wait_for(chat(c, "b", Q8), 5)
            assert r.status_code == 503, r.text
            assert [i.get("kind") for i in _queued(server)] == ["request"]
            world.backend_gate.set()
            await asyncio.wait_for(asyncio.gather(held, q), 5)
    assert _swaps(world) == []


# ---------------------------------------------------------------------------
# T8: a failed swap answers its requests; nothing is proxied to the wrong model
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t8_a_swap_that_falls_back_answers_its_request_with_swap_failed(app, client, world, monkeypatch):
    async def fake_swap_to(self, model_name, env_text):
        world.order.append(f"swap:{model_name}:task=-")
        return model_name != Q8        # q8 fails, the fallback to q4 lands

    monkeypatch.setattr("manager.swap.ModelSwapper.swap_to", fake_swap_to)
    _server(app).slots["main"].known_good = Q4
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "b", Q8), 5)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["type"] == "swap_failed"
    assert "backend:b:start" not in world.order
    assert _server(app).slots["main"].loaded_model == Q4


@pytest.mark.asyncio
async def test_t8_the_anthropic_endpoint_renders_swap_failed_as_an_api_error(app, client, world, monkeypatch):
    async def fake_swap_to(self, model_name, env_text):
        world.order.append(f"swap:{model_name}:task=-")
        return model_name != Q8

    monkeypatch.setattr("manager.swap.ModelSwapper.swap_to", fake_swap_to)
    _server(app).slots["main"].known_good = Q4
    async with running(_server(app)):
        r = await asyncio.wait_for(client.post(
            "/v1/messages",
            json={"model": Q8, "max_tokens": 8,
                  "messages": [{"role": "user", "content": "b"}]}), 5)
    assert r.status_code == 503, r.text
    assert r.json()["type"] == "error" and r.json()["error"]["type"] == "api_error", r.text
    assert "backend:b:start" not in world.order


@pytest.mark.asyncio
async def test_t8_a_swap_that_fails_outright_never_proxies_and_never_409s(app, client, world):
    world.swap_ok = False                # no known-good model either: the slot fails
    _server(app).slots["main"].known_good = None
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "b", Q8), 5)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["type"] in ("swap_failed", "slot_failed")
    assert "backend:b:start" not in world.order


@pytest.mark.asyncio
async def test_t8_an_internal_error_in_the_swap_answers_its_request_with_swap_failed(app, client, world, monkeypatch):
    """_run_swap_item's internal-exception tail must store the outcome on the
    item too (D6), or the request behind it reads no outcome and gets a 409
    telling it to swap. Found by the branch mutation run."""
    async def raises(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_server(app), "_ensure_model_on_slot_locked", raises)
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "b", Q8), 5)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["type"] == "swap_failed", r.text
    assert "backend:b:start" not in world.order
    assert _server(app).slots["main"].last_swap["outcome"] == "failed"


# ---------------------------------------------------------------------------
# T9: a swap nobody is waiting for is skipped (D7)
# ---------------------------------------------------------------------------

def _gone_when_tagged(monkeypatch):
    """Clients whose request tag starts with 'gone' have disconnected."""
    async def is_gone(slot_name, request):
        body = await request.json()
        return body["messages"][0]["content"].startswith("gone")
    monkeypatch.setattr(app_mod, "_client_is_gone", is_gone)


@pytest.mark.asyncio
async def test_t9_a_swap_whose_every_client_has_gone_is_skipped(app, client, world, monkeypatch):
    _gone_when_tagged(monkeypatch)
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "gone-b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        world.backend_gate.set()
        ra, rb = await asyncio.wait_for(asyncio.gather(a, b), 5)
    assert ra.status_code == 200
    assert rb.status_code == 499, rb.text
    assert _swaps(world) == []
    main = _server(app).slots["main"]
    assert main.loaded_model == Q4
    assert main.last_swap["outcome"] == "skipped" and main.last_swap["model"] == Q8


@pytest.mark.asyncio
async def test_t9_a_swap_with_one_client_still_waiting_runs(app, client, world, monkeypatch):
    _gone_when_tagged(monkeypatch)
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "gone-b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        c = asyncio.create_task(chat(client, "c", Q8))
        await until(lambda: len(_queued(_server(app))) == 3, what="c queued")
        world.backend_gate.set()
        ra, rb, rc = await asyncio.wait_for(asyncio.gather(a, b, c), 5)
    assert (ra.status_code, rb.status_code, rc.status_code) == (200, 499, 200), rc.text
    assert _swaps(world) == [Q8]


@pytest.mark.asyncio
async def test_t9_an_admin_swap_is_never_skipped(app, client, world, monkeypatch):
    _gone_when_tagged(monkeypatch)
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        r = await asyncio.wait_for(swap(client, Q8, "admin-1"), 5)
        assert r.status_code == 202
        world.backend_gate.set()
        await asyncio.wait_for(a, 5)
        await until(lambda: _server(app).slots["main"].last_swap is not None, what="swap done")
    assert _swaps(world) == [Q8]


@pytest.mark.asyncio
async def test_t9_an_admin_swap_a_gone_request_joined_still_runs(app, client, world, monkeypatch):
    """A request for the model an admin swap is headed to joins it as a
    dependent; that client going away must not skip the admin swap (D7).
    Found by the branch mutation run: test_t9_an_admin_swap_is_never_skipped
    never attaches a dependent, so it cannot see the trigger gate."""
    _gone_when_tagged(monkeypatch)
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        r = await asyncio.wait_for(swap(client, Q8, "admin-1"), 5)
        assert r.status_code == 202
        c = asyncio.create_task(chat(client, "gone-c", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="admin swap + c queued")
        assert len(_queued(_server(app))[0].get("dependents") or []) == 1, \
            "c should have joined the admin swap as its dependent"
        world.backend_gate.set()
        ra, rc = await asyncio.wait_for(asyncio.gather(a, c), 5)
    assert ra.status_code == 200 and rc.status_code == 499, rc.text
    assert _swaps(world) == [Q8]
    assert _server(app).slots["main"].last_swap["trigger"] == "admin"


@pytest.mark.asyncio
async def test_t9_a_request_queued_alone_does_not_keep_a_swap_alive(app, client, world, monkeypatch):
    """A request this slot may not swap for is queued alone and is no
    dependent of the planned swap (D3, D7): when the swap's own client has
    gone the swap is skipped, and the alone request is then served by the
    model that is still loaded. Found by the branch mutation run."""
    _gone_when_tagged(monkeypatch)
    main = _server(app).slots["main"]
    main.loaded_model, main.healthy = "test-model-unverified", True
    world.backend_gate = asyncio.Event()
    async with running(_server(app)):
        a = asyncio.create_task(chat(client, "a", "test-model-unverified"))
        await until(lambda: "backend:a:start" in world.order, what="a in flight")
        b = asyncio.create_task(chat(client, "gone-b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        c = asyncio.create_task(chat(client, "c", "test-model-unverified"))
        await until(lambda: len(_queued(_server(app))) == 3, what="c queued alone")
        world.backend_gate.set()
        ra, rb, rc = await asyncio.wait_for(asyncio.gather(a, b, c), 5)
    assert (ra.status_code, rb.status_code, rc.status_code) == (200, 499, 200), rc.text
    assert _swaps(world) == []
    assert main.last_swap["outcome"] == "skipped"


@pytest.mark.asyncio
async def test_t9_a_request_that_queued_its_own_swap_does_not_keep_the_previous_one_alive(app, client, world, monkeypatch):
    """A request that queues a swap of its own is a dependent of that swap
    only, never of the swap planned before it (D7): the earlier swap, whose
    client has gone, is skipped. Found by the branch mutation run."""
    _gone_when_tagged(monkeypatch)
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "gone-b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap q8 + b queued")
        c = asyncio.create_task(chat(client, "c", Q2))
        await until(lambda: len(_queued(_server(app))) == 4, what="swap q2 + c queued")
        world.backend_gate.set()
        ra, rb, rc = await asyncio.wait_for(asyncio.gather(a, b, c), 5)
    assert (ra.status_code, rb.status_code, rc.status_code) == (200, 499, 200), rc.text
    assert _swaps(world) == [Q2]
    assert _served_by(world)["c"] == Q2


# ---------------------------------------------------------------------------
# T10: visible (D8)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_t10_last_swap_and_the_swap_line_name_the_request_that_caused_it(app, client, world, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="manager.requests")
    async with running(_server(app)):
        r = await asyncio.wait_for(
            client.post("/v1/chat/completions",
                        json={"model": Q8, "messages": [{"role": "user", "content": "b"}]},
                        headers={"X-Request-Id": "req-b"}), 5)
    assert r.status_code == 200, r.text
    last = _server(app).slots["main"].last_swap
    assert last["trigger"] == "request" and last["request_id"] == "req-b", last
    lines = swap_lines(caplog)
    assert lines and lines[-1]["trigger"] == "request" and lines[-1]["request_id"] == "req-b", lines


@pytest.mark.asyncio
async def test_t10_an_admin_swap_says_so(app, client, world, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="manager.requests")
    async with running(_server(app)):
        r = await asyncio.wait_for(swap(client, Q8, "admin-2"), 5)
        assert r.status_code == 202
        await until(lambda: _server(app).slots["main"].last_swap is not None, what="swap done")
    last = _server(app).slots["main"].last_swap
    assert last["trigger"] == "admin" and last["request_id"] is None, last
    assert swap_lines(caplog)[-1]["trigger"] == "admin"


@pytest.mark.asyncio
async def test_t10_status_shows_the_planned_model(app, client, world):
    async with running(_server(app)):
        a = await _hold_slot(client, world)
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        st = (await asyncio.wait_for(client.get("/status"), 5)).json()
        world.backend_gate.set()
        await asyncio.wait_for(asyncio.gather(a, b), 5)
    main = st["slots"]["main"]
    assert main["loaded_model"] == Q4 and main["planned_model"] == Q8, main


# ---------------------------------------------------------------------------
# T11 / T12: unchanged cases (I5)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_status_reports_each_slots_auto_swap_setting(app, client):
    """/status says which slots may auto-swap, so the setting can be checked
    on a live manager without causing a swap (the env file is root-only and
    the manager's environment belongs to its service user)."""
    slots = (await client.get("/status")).json()["slots"]
    assert slots["main"]["auto_swap"] is True
    assert slots["egpu"]["auto_swap"] is False


@pytest.mark.asyncio
async def test_t11_an_unverified_home_section_is_not_auto_swapped(app, client, world):
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "u", "test-model-unverified"), 5)
    assert r.status_code == 409 and r.json()["error"]["type"] == "model_not_loaded", r.text
    assert _swaps(world) == []


@pytest.mark.asyncio
async def test_t11_a_request_never_queues_a_swap_back_to_an_unverified_pair(app, client, world):
    """U is loaded on main, as a trial /swap leaves it, but (U, main) is not
    verified. Once a swap away is planned, a request for U must not queue a
    non-trial swap back to U (I5, D9; the swap-back path must pass the same
    D1/D2 checks as a fresh auto-swap): it waits its turn and gets today's 409.
    Found in review of Tasks 3-4; fails on db164a6."""
    main = _server(app).slots["main"]
    main.loaded_model, main.healthy = "test-model-unverified", True
    world.backend_gate = asyncio.Event()
    async with running(_server(app)):
        a = asyncio.create_task(chat(client, "a", "test-model-unverified"))
        await until(lambda: "backend:a:start" in world.order, what="a in flight")
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: len(_queued(_server(app))) == 2, what="swap + b queued")
        c = asyncio.create_task(chat(client, "c", "test-model-unverified"))
        await until(lambda: len(_queued(_server(app))) >= 3, what="c queued")
        world.backend_gate.set()
        ra, rb, rc = await asyncio.wait_for(asyncio.gather(a, b, c), 5)
    assert ra.status_code == 200 and rb.status_code == 200, (ra.text, rb.text)
    assert _swaps(world) == [Q8]
    assert rc.status_code == 409 and rc.json()["error"]["type"] == "model_not_loaded", rc.text


@pytest.mark.asyncio
async def test_t12_a_model_loaded_on_another_slot_is_routed_there_without_a_swap(app, client, world):
    egpu = _server(app).slots["egpu"]
    egpu.loaded_model, egpu.healthy = Q8, True
    async with running(_server(app)):
        r = await asyncio.wait_for(chat(client, "b", Q8), 5)
    assert r.status_code == 200, r.text
    assert _swaps(world) == []
    assert _server(app).slots["main"].loaded_model == Q4


# ---------------------------------------------------------------------------
# The queue's new methods (D4)
# ---------------------------------------------------------------------------

def test_enqueue_all_is_all_or_nothing_and_does_not_suspend():
    import inspect
    from manager.queue import RequestQueue
    q = RequestQueue(max_size=3)
    assert not inspect.iscoroutinefunction(q.enqueue_all), \
        "enqueue_all must not be async: nothing may run between planning and queueing"
    q.enqueue_all(["x"])
    with pytest.raises(RequestQueue.QueueFullError):
        q.enqueue_all(["y", "z", "w"])
    assert q.items() == ["x"] and q.depth == 1
    q.enqueue_all(["y", "z"])
    assert q.items() == ["x", "y", "z"] and q.depth == 3
    assert q.oldest_wait_seconds(10**9) is not None


# ---------------------------------------------------------------------------
# T13: count_tokens never queues, so it never auto-swaps (I5)
# ---------------------------------------------------------------------------

def _count_tokens(client, tag, model):
    return client.post("/v1/messages/count_tokens",
                       json={"model": model, "messages": [{"role": "user", "content": tag}]})


@pytest.mark.asyncio
async def test_t13_count_tokens_for_an_unloaded_model_is_409_without_a_swap(app, client, world):
    async with running(_server(app)):
        r = await asyncio.wait_for(_count_tokens(client, "ct", Q8), 5)
    assert r.status_code == 409, r.text
    assert _swaps(world) == [] and "backend:ct:start" not in world.order


@pytest.mark.asyncio
async def test_t13_count_tokens_does_not_reach_a_slot_that_is_swapping(app, client, world):
    """The queued-request exemption from the health check (a swap back is
    planned) must not reach count_tokens, which calls the backend itself."""
    world.swap_gate = asyncio.Event()
    async with running(_server(app)):
        b = asyncio.create_task(chat(client, "b", Q8))
        await until(lambda: any(e.startswith(f"swap:{Q8}") for e in world.order),
                    what="the swap to q8 running")
        r = await asyncio.wait_for(_count_tokens(client, "ct", Q4), 5)
        world.swap_gate.set()
        await asyncio.wait_for(b, 5)
    assert r.status_code == 503, r.text
    assert "backend:ct:start" not in world.order


# ---------------------------------------------------------------------------
# Configuration: SLOT_<NAME>_AUTO_SWAP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [(None, False), ("0", False), ("1", True)])
def test_slot_auto_swap_is_read_from_its_env_var(raw, expected):
    from manager.slot_config import build_slots
    env = {"SLOTS": "main,egpu", "SLOT_EGPU_PORT": "8084"}
    if raw is not None:
        env["SLOT_MAIN_AUTO_SWAP"] = raw
    main, egpu = build_slots(getenv=env.get)
    assert main.auto_swap is expected
    assert egpu.auto_swap is False


@pytest.mark.parametrize("raw", ["yes", "true", "2", "", " 1"])
def test_a_malformed_auto_swap_value_is_a_configuration_error(raw):
    from manager.slot_config import build_slots
    with pytest.raises(ValueError, match="SLOT_MAIN_AUTO_SWAP"):
        build_slots(getenv={"SLOT_MAIN_AUTO_SWAP": raw}.get)
