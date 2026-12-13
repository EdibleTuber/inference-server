# Manager auto-swap: a request for an unloaded model swaps its slot

Status: design, for review. No code yet.
Base: `origin/main` at `0a7147f` (PR #32 merged). Line numbers below are at that commit.

## Why

The V100 now runs Strata, and the plan is two models on it: Qwen3.8-Flash-Next for the
planning agents and Inkling for the editing agents. One card holds one model. Today a chat
request for a model that is loaded nowhere gets **409 `model_not_loaded`**
(`manager/app.py:1174-1186`); only `POST /swap` changes a slot (`app.py:1801`). An agent
that delegates to a subagent on the other model fails until someone swaps by hand.

The work pattern this serves: a coordinator hands a task to a subagent and waits. While it
waits nothing else uses the card, so swapping the card is safe *if* the manager never
evicts a model with work still running on it. This design is that guarantee.

Cost, accepted: a swap is ~47-58 s of load (Flash-Next under the sandboxed unit, measured
2026-12-13), and Strata's in-RAM prompt cache does not survive the restart, so the
coordinator re-reads its context on return (~1,500 tok/s cold). Out of scope here;
see "Not in this design".

## Why this was forbidden, and what changed

The rule "chat requests never swap a slot" (finding O1) came from the main-slot lockup of
2026-10-27 (`docs/incidents/2026-10-27-main-slot-lockup.md`). There a chat path restarted
the slot while a **stream was still relaying**, killing it (timeline 23:14:37), because
streams were not serialized (F5): the consumer set the item's event and took the next
item while the stream ran.

That cause is fixed. A relayed stream now holds the slot's consumer until the stream's
closer runs (`app.py:758` `_process_request_item`, docstring at `:773`, phase 5 Q10), and
a swap is a FIFO item that the same consumer runs after everything ahead of it
(`app.py:996` `_run_swap_item`; `/swap` docstring at `:1815-1822`). So a swap placed in
the queue cannot overlap any request ahead of it, streaming or not. This design keeps
the 409 for every case it does not explicitly cover, and adds the swap only through
that queue.

## Behaviour

A chat request (OpenAI or Anthropic path, both through `_route_and_wait`,
`app.py:1227`) for model **M**:

1. **M loaded on some slot** (`resolve_slot`, `manager/routing.py:14`): unchanged, routed
   there. No swap, even if M's home slot is another one.
2. **M loaded nowhere, and all of these hold:**
   - M has a profile (else 404, unchanged);
   - M's home slot **H** has auto-swap turned on (D1);
   - M's profile section for H is verified (the same rule as `/swap`, `app.py:1899-1905`);

   then the request is queued on H **behind a swap to M** (D3), and is answered when
   the swap is done and the request served.
3. **Otherwise:** 409 `model_not_loaded`, unchanged. Its message should name why the
   swap did not happen (slot not auto-swap, not verified).

The request waits through the swap. A client sees a slow response, not an error.

## Decisions

**D1. Opt-in per slot, off by default.** A new per-slot setting
(`SLOT_<NAME>_AUTO_SWAP`, next to the slot's other `SLOT_<NAME>_*` settings,
`manager/slot_config.py:99`): `1` on, `0` or unset off, anything else a configuration
error, as a malformed port is. PAL/PARE and anything else that expects the 409 keep it on
slots left off. Proposed: on for `main` only.

**D2. Target is always the model's home slot.** Never "a slot that could take it", never
a slot the profile merely allows. Same rule as an untargeted `/swap` (`app.py:1880-1886`),
for the same reason (guessing a slot is what used to evict main).

**D3. The swap and its request go in together, and routing decides against the slot's
*planned* model.** The planned model of a slot is the model of the last swap item in its
queue, or its loaded model when none is queued. Routing compares M to the planned model,
not to `loaded_model`:
- M is the planned model: queue the request alone (it will run after the pending swap).
- M is not, and this slot may swap for M under the checks above (D1/D2: it is M's home
  slot, it has `SLOT_<NAME>_AUTO_SWAP=1`, the (M, slot) pair is verified): queue a swap to
  M, then the request, back to back. A swap back is decided by exactly those checks, the
  same ones a fresh auto-swap is decided by -- a request never queues a swap to a pair no
  `/swap` would accept (I5, D9).
- M is not, and this slot may not swap for M: queue the request alone, with no swap and
  not as a dependent of the swap already planned, and let the last guard answer it at
  dequeue (409 `model_not_loaded`, or the answer of a swap that lands first).

Without this, a request for the old model that arrives after a swap-away was queued is
routed (its model is still loaded), sits behind the swap, and is refused at dequeue with
409 (`app.py:833-838`). With it, that request queues its own swap back -- when the checks
above allow that swap; when they do not it is refused as it was before this decision.

The planned model counts the swap the consumer is **running**, too: once dequeued it is no
longer in the queue and `loaded_model` still names the old model until it lands. So the
slot keeps a reference to the swap it is running, and planning reads queue first, then
that, then `loaded_model`.

**D3a. A queued request whose model differs from the planned one skips the health
check.** Routing refuses a request for the loaded model on an unhealthy slot
(`app.py:1188-1225`), and a slot reads unhealthy while it swaps. Without the exemption, a
request for the old model arriving during a swap away gets 503 instead of queueing its
swap back (found by running the tests against a reference implementation). The exemption
is for **queued** requests only: `count_tokens` goes through the same validator
(`app.py:1838`) but calls the backend itself and never queues, so it keeps today's checks
and never auto-swaps. It covers only a request the swap back is allowed for (D3): a request
for a model this slot may not swap for keeps today's health check, because no pair is being
queued behind it.

**D4. Deciding and queueing are one step.** Nothing may run between reading the planned
model and putting both items in the queue, or two requests for different models can each
plan against the same state and interleave (swap-to-B, swap-to-C, request-B, request-C:
request-B finds C loaded). Today `RequestQueue.enqueue` is `async` and awaits
`asyncio.Queue.put` (`manager/queue.py:54-63`); on an unbounded queue that happens not to
suspend, but the design must not rest on that. The queue gets a non-suspending method
that admits several items or none: it checks there is room for all of them first, so a
full queue refuses both with 503 `queue_full` and never strands a swap with no request
behind it.

**D5. The readiness check stays.** At dequeue the consumer still calls `ready_for`
(`app.py:151`, used at `:833`), which refuses a request whose model is not the loaded one.
This is the last guard: whatever went wrong earlier (a failed swap, an admin `/swap` that
landed in between), a request is never served by a model other than the one it named.

**D6. A failed swap answers its requests with the swap's failure.** The slot falls back
to its known-good model as today (outcomes `fell_back` / `failed` from
`_ensure_model_on_slot_locked`, `app.py:245-341`). A request queued behind that swap gets 503 `swap_failed` naming the
swap's message, not a 409 that would tell the caller to swap.

**D7. An abandoned swap is skipped.** The swap item records the requests that depend on
it: the one that queued it and any later ones routed to its model before the next swap
(added only once their own enqueue has succeeded, so a request refused `queue_full` never
keeps a swap alive).
When the consumer reaches the swap and every one of those clients has gone (the existing
`_client_is_gone` check, `app.py:729`), it does not swap; it finishes the item with outcome
`skipped`. Otherwise a client that timed out costs a minute of load and, likely, a second
swap back.

**D6a. When a swap fails outright, the slot's queue is already answered.** The existing
failure tail (`_fail_slot_queue`, `app.py:356-385`) answers every queued request with
`slot_failed` and puts queued swaps back. Requests behind a failed auto-swap therefore get
`slot_failed`, not `swap_failed`; both are 503 and neither is proxied. A put-back
auto-swap still runs if a dependent's client is connected (D7), which reloads a model on
the failed slot: the same recovery an admin swap gives.

**D8. Visible.** `last_swap` and the swap log line gain `trigger: "request" | "admin"` and,
for a request, the id of the request that queued it. `/status` shows the slot's planned
model next to its loaded one.

**D9. Never a trial.** Auto-swaps are never `trial`; onboarding stays on `/swap`.

## Invariants

- **I1.** A swap never starts while a request is in flight on the slot, or while any item
  queued ahead of it is unserved. (Holds by the consumer's FIFO + stream hold; the tests
  must show it, not assume it.)
- **I2.** A request reaches a backend only when that backend's loaded model is the one it
  named (D5).
- **I3.** Every queued swap item has at least one request item after it that depends on
  it, at the moment it is queued (D4).
- **I4.** Each request causes at most one swap. Two requests for the same unloaded model
  cause one swap between them.
- **I5.** Slots without auto-swap, unverified sections, and models without a profile
  behave exactly as today.
- **I6.** Every request is still answered exactly once and its event set exactly once
  (the consumer contract, `app.py:691-695`), including a skipped or failed swap.

## Tests that must discriminate

Each test must be shown failing against the code without the change (or the named
mutant) before it counts. Fakes for the backend and swapper exist in the current suite;
the swap's fake must record when the restart starts.

| # | Scenario | Must fail if |
|---|---|---|
| T1 | B requested, A loaded, slot auto-swap | 409 is returned (today's code) |
| T2 | same, slot **not** auto-swap | a swap happens (I5) |
| T3 | a stream on A is relaying; B requested | the restart starts before A's stream closer runs (I1) |
| T4 | two requests for B arrive together | more than one swap runs (I4) |
| T5 | swap to B pending; request for A arrives | A gets 409, or A is served before the swap to B |
| T6 | requests for B and C race from two tasks | a request is served by the wrong model, or 409s; mutant: an `await asyncio.sleep(0)` between planning and queueing |
| T7 | queue has room for one item | a swap is queued without its request (D4) |
| T8 | the swap fails | the request is proxied, or gets 409 instead of `swap_failed` |
| T9 | every dependent client has gone | the swap runs; and with one client still there, it is skipped |
| T10 | auto-swap | `trigger`/request id missing from `last_swap` and the swap line |
| T11 | M's home section is unverified | a swap happens |
| T12 | M is loaded on a non-home slot | a swap happens |

## Not in this design

- **Thrash.** Two clients alternating models on one slot swap on every request. FIFO is
  kept (no reordering to batch same-model requests), so this design bounds nothing; it
  makes it visible (D8). A minimum residency, if wanted, is a follow-up after measuring.
- **Strata prompt cache across a swap.** Lost today. Whether Strata can write its RAM cache
  to disk at shutdown and adopt it at start (`--conversation-spill-persist`,
  `strata-inspect/src/engine/src/program/generate.cpp:1147`, only keeps entries already
  spilled) is a separate investigation.
- **The Inkling profile and run config.** Needed to use this with two models; separate
  task, same pattern as Flash-Next.

## Clients

A pinned client becomes a swapper. Any client that names a model is now able to evict
whatever else is on that model's home slot. What each one does today (read 2026-12-13):

| Client | Model it names | Request timeout | Effect of auto-swap on main |
|---|---|---|---|
| PAL daemon | `PAL_MODEL=Qwen3.8-27B-UD-Q6_K` (`~/.config/systemd/user/pal-daemon.service:13`) | 600 s (`agent_core/inference.py:121`) | its next request swaps main back to the 27B, evicting Flash-Next. **Must be repinned before auto-swap is turned on**, or the 27B profile removed. Today, with Flash-Next on main, PAL gets 409 |
| PARE daemon | `Qwen3.6-35B-A3B-UD-IQ4_NL_XL`, home egpu (`PARE/pare/config.py:30`, no `PARE_MODEL` override in its unit) | 600 s (agent_core) | none: egpu stays off (D1) |
| agent_core `/model` | whatever the user names | polls `last_swap` up to 1500 s (`agent_core/commands/_builtin_impls.py:274-280`) | unchanged: it uses `POST /swap`, which keeps its behaviour |
| opencode (this host, laptop) | per agent | unverified | the point of the change. Its timeout is checked on the first real swap |

agent_core no longer swaps on 409 (`model_not_loaded` appears nowhere in its client on
`main`), so finding F9 of `2026-09-23-dual-gpu-three-slot-design.md` is stale: nothing
retries into a swap loop.

Rules this adds for PAL and PARE:
- **Each daemon names the model the user meant it to have on that slot**, not a model
  that happens to share the slot. With auto-swap a wrong pin is an eviction, not a 409.
- **The `/model` command stays the way to change model deliberately.** Its message about
  a 409 becomes rare on main; no code change needed for this design.
- If a daemon must never cause a swap, a request header that turns auto-swap off for
  that request is a possible follow-up (`X-No-Auto-Swap`). Not proposed now: pinning
  correctly is enough while main is the only auto-swap slot.

## Decided (2026-12-13)

1. **D1:** auto-swap on `main` only.
2. **D7:** skip a swap whose waiting clients have all gone.
3. **Timeouts:** agent_core waits 600 s (enough). opencode's request timeout is
   unverified; it is measured on the first real swap, and if it is short, a streaming
   request gets an early SSE comment line to keep it open.

## Process

This is concurrency and cross-component ordering, so per the plan rules: the
implementation plan gives interfaces, invariants and these tests, not finished code;
every regression test is shown failing before its fix; review of the diff walks T3, T4,
T6 and T9 through the actual source, not through the tests.
