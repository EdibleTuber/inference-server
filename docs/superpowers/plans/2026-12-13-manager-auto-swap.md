# Manager auto-swap — Implementation Plan

**Goal:** a chat request for a model loaded nowhere swaps that model's home slot, when the
slot has auto-swap on, instead of answering 409. A swap never cuts off work in flight, a
request is never served by a model it did not name, and slots with auto-swap off behave
exactly as today.

**Spec:** `docs/superpowers/specs/2026-12-13-manager-auto-swap-design.md` (decisions D1-D9,
D3a, D6a; invariants I1-I6). Read it before any task.

**Tech stack:** Python 3.12, FastAPI, httpx, asyncio; the manager at `origin/main` `0a7147f`.

## Global Constraints

- **Test command:** `PYTHONPATH=. /opt/llama/manager/venv/bin/python -m pytest tests/ -q -p no:cacheprovider`.
  (Not the repo's `.venv`.)
- **Live ports:** tests never touch 8080-8084 or 11434.
- **Client API:** responses only gain fields. New: `planned_model` in each `/status` slot;
  `trigger` and `request_id` in `last_swap` and in the swap log line; error type
  `swap_failed` (503). Nothing is renamed or removed.
- **Every queued item is answered exactly once**, its event set exactly once (I6).
- **Off means unchanged.** With `SLOT_<NAME>_AUTO_SWAP` unset, every existing test passes
  unmodified, apart from the three exact-key pins named below.
- **Never edit a test to make it pass.** Claude owns the tests.

## How this runs

This is concurrency and cross-component ordering, so it runs at the heavy setting:

- **Tests first, by Claude.** `tests/test_auto_swap.py` is committed before Task 1. Every
  test in it was checked against a scratch reference implementation: all pass there, the
  full suite passes there, and 25 runs in random order gave no flake. The same
  commit updates the three tests that pin exact key sets (below).
- **Mutation-checked.** The tests were run by the `mutator` agent against that reference
  (`/mnt/secondary/inference-server-wt-autoswap-ref`, branch `ref/auto-swap-reference`,
  local only, never merged). Its report is in that worktree's
  `.superpowers/sdd/2026-12-13-manager-auto-swap/`. Of 34 mutants, 26 were killed at once;
  3 more were killed once re-run correctly (the runner had broken the module); the rest
  closed with test changes: T2 now requires the 409 at once, the off-by-default test
  checks a bare `SlotState`, and a T8 test covers the Anthropic endpoint. Left as
  equivalent: the swap_failed branch's outright-failure case (answered `slot_failed`, D6a).
- **Code in the plan:** Task 1 only (mechanical). Tasks 2-4 give interfaces, invariants
  and failure modes; the implementer writes the code against the real files. Do not
  copy the reference worktree; it exists to check tests, and reading it defeats the
  review.
- **Review:** after every task, Claude reads the full diff, runs the task's tests against
  the pre-task commit (they must fail there), and runs the full suite. For Task 3 the
  review walks interleavings T3, T4, T5 (running swap) and T6 through the actual source,
  not through the tests. At most 4 findings per fix round.
- **Deploy:** none until all four tasks are merged. The implementer may be running on the
  main slot that this changes, so no intermediate commit is ever deployed.

## Implementer Rules

1. Do exactly one task, then stop and report "Done" plus a **Deviations** list.
2. Never edit a test file. If a test looks wrong, stop and report it.
3. Stop and report if a step's Expected result doesn't happen, including a test listed for
   a later task passing early, or one listed for this task failing.
4. Never run sudo, systemctl, deploy scripts or `git push`; never touch ports 8080-8084 or
   11434.
5. If anything in this plan turns out to be wrong, deviating is correct: say so in
   Deviations.
6. Commits stage explicit paths and end with the repo's attribution lines.

## Review Focus

1. **The pair is atomic.** Between reading the planned model and the queue holding both the
   swap and its request, nothing may suspend. → T6, T4 (concurrent), `test_enqueue_all_*`.
2. **The running swap counts.** A request for the old model arriving while the swap away is
   running must queue its own swap back, not be refused by the health check (D3a) and not
   be planned against `loaded_model`. → `test_t5_a_request_arriving_during_a_running_swap_*`.
3. **count_tokens is untouched.** The D3a exemption must not reach it. → T13.
4. **A failed swap never proxies.** → T8.
5. **Admin swaps are never skipped.** → `test_t9_an_admin_swap_is_never_skipped`.

## Claude's commit, before Task 1

- New: `tests/test_auto_swap.py`.
- Updated exact-key pins (each a set or list that gains the new keys; nothing else changes):
  - `tests/test_request_lines.py` `SWAP_KEYS`: `+ "trigger", "request_id"` (at the end).
  - `tests/test_status_read_only.py` `_KEYS_BEFORE`: `+ "planned_model"`.
  - `tests/test_swap_queue.py` `LAST_SWAP_KEYS`: `+ "trigger", "request_id"`.

After it, on the unchanged code: every test in `test_auto_swap.py` fails or errors (no
`auto_swap` setting yet), and the three pins fail. Everything else passes.

---

### Task 1: the setting, the slot fields, the queue (mechanical)

**Files:** `manager/slot_config.py`, `manager/slots.py`, `manager/queue.py`,
`manager/app.py` (`ServerState.__init__` only), `README.md` (configuration table).

**Code** (a sketch to be verified against the files, not transcribed blindly):

`manager/slot_config.py`: `SlotConfig` gains `auto_swap: bool = False` (last field, so
every existing constructor call still works). `build_slots` passes
`auto_swap=_as_flag(getenv(f"SLOT_{name.upper()}_AUTO_SWAP"), f"SLOT_{name.upper()}_AUTO_SWAP")`, with

```python
def _as_flag(raw, source: str) -> bool:
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f"Configuration error: {source}={raw!r} must be 0 or 1")
```

`manager/slots.py`: `SlotState` gains `auto_swap: bool = False` and
`running_swap: Optional[dict] = None` (the swap item the consumer is running; set and
cleared by the consumer only, Task 3).

`manager/queue.py`: `RequestQueue` gains

- `def items(self) -> list`: a snapshot of the queued items, FIFO order.
- `def enqueue_all(self, items: list) -> None`: **not async.** Raises `QueueFullError`
  unless there is room for every item; otherwise appends all, in order, keeping `depth`
  and the wait stamps in step, exactly as `enqueue` does per item. Never suspends.

`manager/app.py` `ServerState.__init__`: `SlotState(..., auto_swap=sc.auto_swap)`.

`README.md`: `SLOT_<NAME>_AUTO_SWAP` in the slot configuration table (0/1, default 0,
what it does, one line pointing at the spec).

**Tests that must pass after this task:** `test_auto_swap_is_off_by_default`,
`test_slot_auto_swap_is_read_from_its_env_var[*]`,
`test_a_malformed_auto_swap_value_is_a_configuration_error[*]`,
`test_enqueue_all_is_all_or_nothing_and_does_not_suspend`, `test_t2_*`, `test_t11_*`,
`test_t12_*`, `test_t13_count_tokens_for_an_unloaded_model_is_409_without_a_swap`,
`test_t9_an_admin_swap_is_never_skipped` (nothing skips yet). The rest of
`test_auto_swap.py` and the three pins still fail. (Checked on a Task-1-only build:
exactly these 15 pass.)

- [ ] Implement. Run `tests/test_auto_swap.py` and the full suite; compare with the lists above.
- [ ] Commit the four modules and README.

### Task 2: visible swaps (`trigger`, `request_id`, `planned_model`)

**Files:** `manager/request_log.py`, `manager/app.py` (`_run_swap_item`, the `/swap`
endpoint's item), `manager/slots.py`, `README.md` (`/status` table, swap line fields).

**Interfaces:**
- `log_swap(..., duration_ms, trigger: str = "admin", request_id: str | None = None)`; the
  line gains `"trigger"` and `"request_id"`, **after** `"duration_ms"` (the pin is an
  ordered list).
- A swap item gains `"trigger": "admin" | "request"` and `"request_id": str | None`. The
  `/swap` endpoint builds `"trigger": "admin", "request_id": None`. `_run_swap_item` reads
  both with `.get` and defaults `"admin"` / `None`, so any item built elsewhere still works.
- `last_swap` gains `"trigger"` and `"request_id"`, on the normal and the internal-error
  path alike, set in the same synchronous step as the line (the existing rule).
- `SlotState.planned_swap() -> dict | None`: the last swap item in `queue.items()`, else
  `running_swap`, else None. **Skips items that are not dicts** (a status test fills the
  queue with strings). `SlotState.planned_model` (property): `planned_swap()["model"]`, else
  `loaded_model`. `to_status_dict()` gains `"planned_model"`.

**Tests that must pass after this task:** the three pins, `test_t10_an_admin_swap_says_so`,
and the whole suite outside `test_auto_swap.py`. (Checked on a Task 1+2 build.)

- [ ] Implement. Run the suite; compare.
- [ ] Commit.

### Task 3: routing plans against the slot and queues the pair (the core)

**Files:** `manager/app.py`; `README.md` (the 409 section: when a request swaps instead).

**What changes, by function:**

1. `_validate_and_route(server, body, *, queued: bool = False)`. Only `_route_and_wait`
   passes `queued=True`; `count_tokens` keeps the default. After resolving a slot that holds
   the model: if `queued` and the slot has `auto_swap` and the request's model is not the
   slot's `planned_model`, return `(None, slot_name)` before the health checks (D3a).
2. `_auto_swap_target(server, model_name) -> str | None` (new, sync): the profile's home
   slot if the profile exists, that slot exists and has `auto_swap`, and the profile's
   section for it is verified (`section.verified is not None`); else None.
3. `_route_and_wait`: when `_validate_and_route` answers `model_not_loaded`, ask
   `_auto_swap_target`; None means return the 409 as today, a slot name means continue
   with that slot. Then, **for an auto-swap slot only**, in one synchronous step with no
   `await` from reading the plan to the queue holding the items (D4):
   - read `slot.planned_swap()` / `planned_model`;
   - model is the planned model: queue the request alone; its `"after_swap"` is the planned
     swap item (or None);
   - otherwise: build a swap item (`"kind": "swap"`, `"trigger": "request"`,
     `"request_id"`: the request record's id or None, `"dependents": [request item]`,
     `"trial": False`, a fresh `"id"`, `"client"`/`"user_agent"` from the record,
     `"accepted_at"`, its own `"event"`) and queue `[swap_item, request_item]`; the request's
     `"after_swap"` is that swap item;
   - `enqueue_all`; on `QueueFullError` answer 503 `queue_full` as today, with nothing
     queued and nothing recorded on any swap item.
   A slot with auto-swap off keeps today's `await slot.queue.enqueue(item)` path unchanged.
4. `_queue_consumer`: around running a swap item, set `slot.running_swap = item` and clear
   it in a `finally`.
5. `_run_swap_item`: store the outcome on the item (`item["outcome"]`,
   `item["outcome_message"]`) before setting its event.
6. `_process_request_item`: when readiness is `wrong_model` and the item's `"after_swap"`
   ended `failed` or `fell_back`, answer `error_code = "swap_failed"` with the swap's
   message, not `model_not_loaded`.
7. `_decision_from_item_error`: `swap_failed` → 503. `_openai_error_response`:
   `{"type": "swap_failed", ...}`. `_anthropic_error_response`: `"swap_failed": "api_error"`
   (a missing key there is a KeyError and a 500).

**Invariants (from the spec):** I1-I6. In particular:
- I3: every swap item queued by a request has that request directly behind it.
- I4: two requests for the same unloaded model cause one swap, however they interleave.
- The admin `/swap` path is unchanged apart from Task 2's fields.

**Failure modes to think through before writing it:**
- A request for the old model while the swap away is **running** (not queued): planned
  must come from `running_swap`, and D3a must stop the health check refusing it.
- A failed swap (no known-good model): the existing failure tail answers the queue with
  `slot_failed` and puts swaps back (D6a). Do not change that tail.
- An `await` anywhere between `planned_swap()` and `enqueue_all` (including inside a
  helper you call) breaks I3/I4.

**Tests that must pass after this task:** everything in `tests/test_auto_swap.py` except
`test_t9_a_swap_whose_every_client_has_gone_is_skipped`. (`test_t9_a_swap_with_one_client_still_waiting_runs`
and `test_t9_an_admin_swap_is_never_skipped` pass here: nothing is skipped yet.) Task 1 already
adds `running_swap` to `SlotState`; Task 3 is what sets it.

- [ ] Implement. Run the suite; compare.
- [ ] Commit.

### Task 4: skip a swap nobody is waiting for (D7)

**Files:** `manager/app.py` (`_run_swap_item`, `_route_and_wait`), `README.md`.

**Interfaces:**
- A request that joins a planned swap (queued alone behind a request-triggered swap) is
  appended to that swap's `"dependents"` **after** its `enqueue_all` succeeds.
- In `_run_swap_item`, before taking the swap lock: a swap with `"trigger": "request"`
  whose every dependent's client has gone is not run. Use the module's `_client_is_gone`
  (looked up at call time; tests patch it). A dependent with no `"request"` counts as
  present. Outcome `"skipped"`, message None; `last_swap`, the line and the event as for
  any outcome. Admin swaps are never skipped.

**Tests that must pass after this task:** all of `tests/test_auto_swap.py`, and the full
suite.

- [ ] Implement. Run the suite.
- [ ] Commit.

---

## After the four tasks

- Claude reviews the branch as a whole and runs the mutator against the real commits.
- Deploy is a separate, explicit step: `SLOT_MAIN_AUTO_SWAP=1` in the manager's env, and
  PAL must already name the model main is meant to hold (done 2026-12-13: Flash-Next).
- First real swap: measure opencode's behaviour across a ~1 minute wait (the spec's open
  item on client timeouts).
