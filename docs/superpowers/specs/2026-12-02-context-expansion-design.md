# Context expansion on both slots — design

Status: **design, awaiting owner approval.** No slot has been changed. Phase 0
(the dry-run budget) is already executed; its results are below.

Date: 2026-12-02
Build in service: llama.cpp b11136 (`057494f93`), installed at
`/opt/llama/llamacpp-b11136`, compiled `CMAKE_CUDA_ARCHITECTURES=61;70`.

---

## Intent and why

opencode compacts context constantly, and compaction is the pain the owner
actually feels. That was measured, not assumed, from
`~/.local/share/opencode/opencode.db`. Since 2026-11-01:

- **189 of 194 compactions are the V100** (`Qwen3.8-27B-UD-Q6_K`). The P40
  (`Qwen3.6-35B-A3B-UD-IQ4_NL_XL`) compacted 3 times.
- The agent doing the work is `build` — opencode's stock primary — with 4964
  turns, **median context 66,587, p95 97,565, max 123,319** against a 131,072
  window.
- `reviewer-egpu` on the P40: 1921 turns, median 30,064, p95 68,625. It leaves
  ~100k of its window unused.

So the V100 is the slot that runs out, and `build` is what fills it.

A second, independent finding came out of the same data and is tracked
separately (see *Out of scope* below): opencode **does not auto-route** between
agents — `agent.cycle` is bound to `shift+tab` and `agent.list` to `<leader>a`
in `/home/edible/.opencode/bin/opencode` (v2.0.18), and all 120
`agent-switched` records in the db have `agent == previous`, i.e. not one
transition to a different agent, ever. The planner→editor pipeline in
`~/.config/opencode/agents/` has therefore essentially never run: `planner` has
16 turns, `delegate` 1, `plan-writer` 0, and `editor` last ran 2026-10-28.

## Goals

1. Raise the V100's usable context above `build`'s observed ceiling (123,319)
   with real headroom, without losing generation speed.
2. Raise the P40's context, since it is cheap to do there and the slot is
   otherwise idle.
3. Leave every number in the profiles re-derivable from a load log rather than
   from a projection.

## Non-goals

- Changing which models are in the lineup. PARE and PAL request models by name;
  nothing is being retired.
- Replacing the P40's model with a small coding model. The measurement says the
  P40 is not context-starved, it is under-loaded; a model swap addresses
  neither.
- Rebuilding llama.cpp. The checkout is ~2.3 months behind (`HEAD 057494f93`,
  2026-09-23; the local `origin/master` ref is itself stale, so
  `git rev-list HEAD..origin/master` reports a misleadingly small 3). A rebuild
  is a separate piece of work with its own risk, and it is not needed for
  anything here.

## Anti-goals — what would make this a failure even if context went up

- **Weights silently in host RAM.** Any outcome where `common_params_fit_impl`
  moves FFN or expert tensors off the card is a failed trial, not a tradeoff to
  accept. The documented precedent is 4.8 tok/s against ~47.
- **A context number that is allocated but unusable**, e.g. generation so slow
  or recall so degraded at depth that the extra window is theatre.
- **A stale number in a profile.** Every value this work writes must name the
  log line it came from.

## Constraints (all measured on this host, 2026-12-02)

| | V100 (`main`) | P40 (`egpu`) |
|---|---|---|
| card | Tesla PG500-216, sm_70 | Tesla P40, sm_61 |
| VRAM total | 32,768 MiB | 23,040 MiB |
| PCIe link | gen 3 **x16** | gen 3 **x4** |
| model | `qwen35`, **dense**, 20.46 GiB | `qwen35moe`, 256 experts / 8 used, 18.15 GiB |
| native context | 262,144 | 262,144 |
| KV layers | 16 of 64 (`full_attention_interval 4`) | 10 of 40 |
| KV per token (f16) | 64 KiB | 20 KiB |
| speculative decoding | `--spec-type draft-mtp`, `--spec-draft-n-max 1` | none |

- Host RAM: 31,458 MiB total, ~24,800 MiB available, shared by three
  llama-servers. Single-threaded page-cache read measured at **12.0 GB/s**.
  This host has a documented history of host-RAM OOM (hence `--cache-ram 0`).
- `--fit` defaults to **on** and `--fit-target` to **1024 MiB/device**
  (`common/common.h:476`, `:481`).

## Corrections to existing repo documentation

These were asserted in profiles and are wrong or stale. They matter because the
plan was being built on them.

1. **Flash attention is already enabled on both slots.**
   `config/models/Qwen3.8-27B-UD-Q6_K.toml:41-42` says quantized KV "depends on
   flash attention. Not enabled here yet." In fact `-fa auto` resolves to
   enabled on both cards with this build —
   `resolve_fused_ops: Flash Attention enabled` appears for sm_70 and for
   sm_61. The thing not yet enabled is the quantized cache, not FA.
2. **`llama_memory_recurrent` is 149.62 MiB, not 598.50 MiB.** The profile's
   figure was captured at 4 sequences; both slots run `--parallel 1`, where it
   is `149.62 MiB (1 cells, 64 layers, 1 seqs)`.
3. **The MTP draft context scales with `ctx_size`.** `common/speculative.cpp:2552`,
   with its own comment: `// the draft context holds as many tokens per sequence
   as the target context` / `cparams.n_ctx = llama_n_ctx(ctx_tgt);`. The
   profile's "~1.2 GiB" is a measurement at 131,072, not a constant. The draft
   also inherits the **main** cache type (`common/common.cpp:1751`, no override
   before `llama_init_from_model(model_tgt, cparams)` at
   `common/speculative.cpp:2582`), so `--spec-draft-type-k/-v` never reaches
   the MTP path.
4. **Qwen3.8-27B is confirmed dense.** The 2026-09-23 design doc lists this as
   unverified. The GGUF has no `expert_count` key and `general.architecture =
   qwen35`. Consequence: auto-fit step 4 (expert offload) is structurally
   unavailable on the V100.

## Phase 0 — dry-run budget (DONE, no slot touched)

`common/fit.cpp:56-58` sets `mparams_copy.no_alloc = true` and
`load_mode = LLAMA_LOAD_MODE_NONE`, so `llama-fit-params` measures the
requirement **without allocating weights**. It is therefore safe to run against
a card that is serving. Driver: `scripts/vram-budget-sweep.sh`.

Numbers are llama.cpp's own (`--fit-print on` → `device model context compute`,
MiB). They **exclude speculative decoding** — `llama-fit-params` rejects
`--spec-type`.

### V100 — Qwen3.8-27B (32,768 MiB card)

| ctx | K/V | model | ctx_mem | compute | total | left |
|---|---|---|---|---|---|---|
| 131,072 | f16 | 19,625 | 8,341 | 617 | 28,583 | 4,185 |
| 147,456 | f16 | 19,625 | 9,365 | 617 | 29,607 | 3,161 |
| 163,840 | f16 | 19,625 | 10,389 | 617 | 30,631 | 2,137 |
| 196,608 | f16 | 19,625 | 12,437 | 505 | 32,567 | 201 |
| 262,144 | f16 | 19,625 | 16,533 | 505 | 36,663 | −3,895 |
| 196,608 | q8_0 | 19,625 | 6,677 | 1,040 | 27,342 | 5,426 |
| 262,144 | q8_0 | 19,625 | 8,853 | 1,360 | 29,838 | 2,930 |

### P40 — Qwen3.6-35B-A3B (23,040 MiB card)

| ctx | K/V | model | ctx_mem | compute | total | left |
|---|---|---|---|---|---|---|
| 131,072 | f16 | 18,071 | 2,622 | 493 | 21,186 | 1,854 |
| 163,840 | f16 | 18,071 | 3,262 | 493 | 21,826 | 1,214 |
| 196,608 | f16 | 18,071 | 3,902 | 493 | 22,466 | 574 |
| 262,144 | f16 | 18,071 | 5,182 | 493 | 23,746 | −706 |
| 196,608 | q8_0 | 18,071 | 2,102 | 629 | 20,802 | 2,238 |
| 262,144 | q8_0 | 18,071 | 2,782 | 821 | 21,674 | 1,366 |

Two things to read off these tables:

- **The dequant scratch is visible in `compute`.** On Volta and Pascal,
  quantized-KV *prefill* is dispatched to TILE/MMA_F16, which set
  `need_f16_K = need_f16_V = true` (`ggml/src/ggml-cuda/fattn.cu:722-727`),
  and that allocates an f16 copy of the whole K and V views
  (`fattn-common.cuh:68-80`) and dequantizes into it on every call
  (`fattn-common.cuh:1026-1042`, `to_fp16(K_data, K_f16, ggml_nelements(K), …)`).
  V100 compute goes 617/505 → 1,040 at 196k and 1,360 at 262k; P40 493 → 629
  and 821. Generation is unaffected: at `Q->ne[1] == 1` the dispatch picks VEC,
  which reads q8_0 natively.
- **The projection is accurate where there is no draft.** P40 projected 21,186
  vs `nvidia-smi` 21,141 — over by 45 MiB. V100 projected 28,583 vs 30,161
  observed, a **1,578 MiB gap that is the MTP draft** (~335 MiB of fixed
  `blk.64` weights, ~1,243 MiB that tracks `ctx_size`).

### V100 budget with the draft added back

| candidate | optimistic (draft KV follows q8_0) | pessimistic (draft stays f16-sized) |
|---|---|---|
| f16 @ 147,456 | leaves ~1,428 | ~1,428 |
| f16 @ 163,840 | leaves ~248 — **under margin** | ~248 |
| q8_0 @ 196,608 | leaves ~4,103 | leaves ~3,226 |
| q8_0 @ 262,144 | leaves ~1,278 | leaves ~109 — **under margin** |

So `q8_0 @ 196,608` is safe under either assumption, and `q8_0 @ 262,144` is
exactly the case the experiment has to decide. `f16 @ 163,840` is out once the
draft is counted — the dry-run table's 2,137 MiB of apparent headroom is the
draft's.

## Approaches considered

**A. Raise `ctx_size` at f16.** Zero new code paths: no quantized cache, no
dequant, no change to kernel dispatch. Ceiling is 147,456 on the V100 and
163,840 on the P40. Covers `build`'s observed max of 123,319 with ~20% spare.
Cheapest and least risky, and it is a strict subset of B's risk.

**B. Quantize the KV cache to q8_0 and raise `ctx_size` further.** Buys
196,608–262,144 on the V100 and the full native 262,144 on the P40. Costs a
dequantization pass on prefill and some long-range precision. This is where the
real headroom is.

**C. Selective weight offload** (`-ncffn` dense / `-ncmoe` MoE / `-ot`).
**Rejected for the V100, kept in reserve for the P40.** Measured per layer:
V100 FFN is 198.36 MiB (`ffn_down` 67.03 + `ffn_up` 66.02 + `ffn_gate` 65.31)
and *all of it* is read every token — 1 MiB freed per 1 MiB/token of new host
traffic, buying 3,174 tokens of f16 context per layer. The P40's experts are
403.75 MiB per layer of which only 8/256 fire per token (~12.6 MiB read), a
~32:1 ratio. Even on the P40, q8_0 reaches full native context without putting
any weight in host RAM, so C is strictly worse there too.

**D. Smaller weight quant** (Q5_K_M on the V100, Q3 on the P40). Rejected: the
V100 holds the judgement roles, which is the wrong place to spend precision,
and Phase 0 shows it is unnecessary on the P40.

## Decision

Do **A then B**, V100 first, one slot at a time, each behind a trial and a
measured gate. A is not a throwaway step: it is the fallback position if B's
prefill or recall cost turns out to be unacceptable.

Target configurations:

- V100: `147456` f16 → then `196608` q8_0 → `262144` q8_0 only if E4 says it fits.
- P40: `262144` q8_0 (fallback `163840` f16).

## The experiments

Common rules:

- **One slot at a time.** VRAM, host RAM and the PCIe fabric are shared.
- Every trial loads via `POST /swap` with `{"model": …, "target": …,
  "trial": true}` (bearer `MANAGER_TOKEN`; 202 = queued, poll `GET /status`).
  A profile whose `ctx_size` or flags changed must have its
  `[slots.<s>.verified]` block **deleted** first — that is what makes `/swap`
  refuse it without `trial`.
- `scripts/onboard.py` is **not** the trial driver here: it swaps the slot back
  when it is done. It is the tool that records `[slots.<s>.verified]` once a
  configuration has been chosen.
- Every trial captures these from the load log at `-lv 5`, because all the fit
  lines are `LOG_TRC` (`common/fit.cpp:321-443`):
  - `llama_kv_cache: size =` and `llama_memory_recurrent: size =`
  - `common_params_fit_impl: projected to use … vs … free`
  - `common_params_fit_impl: will leave N >= 1024 MiB` — or any
    `context size reduced` / overflow / `-ot` output, which **fails the trial**
  - `… MiB of host memory vs … MiB of total host memory`
  - `resolve_fused_ops: Flash Attention enabled`
  - `llama_context: n_ctx = <the requested value>`
- Rollback for every experiment: `git checkout` the profile, `/swap` back,
  re-run E1 and confirm the numbers match the recorded baseline.

### E1 — baseline at depth (no change to anything)

**Question it answers:** what are prefill, generation, MTP acceptance and
long-context recall on today's configuration, measured at the depths that
matter? The repo's existing figures were taken at 0.3k–2.7k of context and
cannot serve as a baseline for a change whose cost scales with depth.

```
./scripts/ctx-depth-bench.py --out baseline-v100-f16-131072.json \
    --depths 1024,32768,65536,120000 --gen 64 --needles 5
```

Harness noise floor, measured by running it twice against an unchanged slot:
**under 1%** (−0.2%, +0.0% prefill; +0.0%, −0.1% generation). A real regression
will be unambiguous.

Provisional shallow readings already taken: prefill 658 tok/s @1k and 730 tok/s
@8k; generation 36.1 and 36.9 tok/s; draft acceptance 55–63%; recall 3/3. The
36.9 tok/s agrees with the profile's recorded `n-max 1` figure.

**Pass condition:** none — this is the reference. Record it before touching a
slot.

### E2 — V100, f16 @ 147,456

**Question:** does the risk-free capacity increase fit with margin, and is
speed unchanged?

Change: `ctx_size = 147456` in `config/models/Qwen3.8-27B-UD-Q6_K.toml`.
Nothing else. Delete `[slots.main.verified]`.

**Pass:** `will leave` ≥ 1024 MiB; no overflow and no `-ot`; `n_ctx = 147456`;
prefill and generation within 5% of E1 at shared depths; recall ≥ E1.

### E3 — V100, q8_0 at the **same** context (131,072)

**Question:** what does quantizing the cache cost, with context held constant?

This experiment exists because E4 changes two variables at once. Running q8_0
at the current 131,072 isolates the cache-type effect from the capacity effect.
Without it, a prefill regression and a depth effect are indistinguishable.

Change: `--cache-type-k q8_0 --cache-type-v q8_0` added to `flags`,
`ctx_size` left at 131072.

**Measures:** prefill at every depth (where the dequant pass lands),
generation (should be ~unchanged — VEC reads q8_0 natively), draft acceptance
(does speculative decoding still work against a quantized cache?), and recall
at depth (the one that decides whether the capacity is usable).

**Pass:** generation within 5% of E1; recall at 90% depth not worse than E1;
draft acceptance within 10 points of E1. Prefill is *expected* to regress —
E3's job is to quantify it, and the owner decides whether the number is
acceptable. A prefill loss beyond ~25% at 120k should send us back to E2's
configuration as the final answer.

### E4 — V100, q8_0 @ 196,608, then 262,144

**Question:** does the draft context shrink with the main cache type? That is
the difference between ~1,278 MiB and ~109 MiB of margin at 262,144.

Run 196,608 first (safe under both assumptions). Read the actual
`projected to use` and `will leave`, and compute the real draft term as
`nvidia-smi used − projected`. Only then decide whether to attempt 262,144.

**Pass:** as E2, plus recall at 90% depth ≥ E1's rate. **Hard stop:** if
262,144 reports `will leave` < 1024 MiB, or any overflow/`-ot`, revert to
196,608 and record why — do not accept a config that sits under llama.cpp's own
margin.

### E5 — P40, q8_0 @ 262,144

**Question:** can the P40 reach its full native context, and what does Pascal's
lack of fast FP16 do to the dequant pass?

The P40 has no speculative decoding, and Phase 0's projection is accurate there
(−45 MiB), so the budget is already known: 21,674 MiB, leaving 1,366. The open
question is speed, not memory.

```
./scripts/ctx-depth-bench.py --url http://127.0.0.1:8084 \
    --out p40-q8-262144.json --baseline p40-baseline.json \
    --depths 1024,32768,131072,250000 --gen 64 --needles 5
```

**Pass:** as E2. **Fallback:** `163840` f16 (leaves 1,214 MiB), which needs no
quantized cache at all.

## Deliverables already written

| path | status |
|---|---|
| `scripts/vram-budget-sweep.sh` | written, used for Phase 0 |
| `scripts/ctx-depth-bench.py` | written, smoke-tested against the live main slot |
| `scripts/opencode-port-check.py` | written, self-tested (47 checks, 0 FAIL) — the separate agent-portability track |

`ctx-depth-bench.py` carries a **recall probe self-check**: before measuring
anything it proves the probe can retrieve a needle from a trivial prompt, and
aborts if it cannot. This was added after the first version scored 0/2 at every
depth — these are reasoning models, and `n_predict` was truncating the answer
inside a `<think>` block. Without the self-check, a broken probe and a genuine
long-context failure both report 0% and the assertion is vacuous.

## What is left to the builder

- The exact `/swap` + `/status` poll loop for a trial, and the log capture. The
  manager answers 202 before taking the slot lock, so the swap must be decided
  by the `last_swap` entry carrying the request's own `X-Request-Id` — see
  `scripts/onboard.py`'s header, which already documents this trap.
- Whether to raise `--ctx-checkpoints` above 4 once there is more context. Out
  of scope here; it is a separate measurement and `ggml-org/llama.cpp#23181` is
  the reason it is currently pinned low.
- `opencode.json`'s declared `"context": 131072` for both models must be raised
  in the same change that lands a new `ctx_size`, or opencode will keep
  truncating at the old value and the whole exercise is invisible.

## Owner's answers, and the gates derived from them (2026-12-02)

1. **Is a prefill regression acceptable, and how much?** The owner had no
   number ("I don't know"), so the threshold was derived from their own
   compaction history rather than picked. See "Deriving the prefill gate"
   below. Result: **accept a prefill regression down to −30%**.
2. **Sequencing.** Owner's call was "whichever is easier or faster". Decided:
   one window per slot, P40 first (independent and already approved), then
   E1→E4 on the V100 back to back in a single session, so the baseline is
   captured once and nothing drifts between the reference and the comparison.
3. **The P40's `163840` f16 option.** Approved and **DONE** — see
   "Result: P40 f16 @ 163,840" below.

### The gates every arm must clear

| metric | gate | why |
|---|---|---|
| generation tok/s | within **5%**, hard fail | paid on every output token; the VEC kernel reads q8_0 natively, so there is no mechanism by which this should move |
| recall | the arm's **miss set** must be a subset of the baseline's, hard fail | see "Recall is deterministic" below; comparing sets rather than counts means a pre-existing miss cannot mask a new one |
| prefill tok/s | accept to **−30%**, prefer the f16 arm beyond that | derived below |
| load log | no `context size reduced`, no `overflow`, no `=CPU`, and `will leave N >= 1024` | these are the silent failures; a slot that quietly moved tensors to host RAM still answers requests |

### Deriving the prefill gate

From the owner's opencode database, 174 compactions since 2026-11-01 read a
median of **98,639 tokens** and write a median of **5,700** (output includes
the model's reasoning). The cost of one compaction is therefore a near-full
prefill plus a few thousand tokens of generation, and it also invalidates the
cache, forcing the next turn to re-prefill from the summary.

A prefill regression is paid **once per cold context** — session start, after
a compaction, or on cache invalidation. Generation is paid **per output
token**. That asymmetry is the whole argument: prefill is the cheap axis to
spend on, which is why the prefill gate is loose and the generation gate is
tight.

Taking the V100's prefill as 730 tok/s gives ~135 s + ~154 s ≈ **289 s per
compaction** against ~164 s for a cold 120k prefill, so a −30% prefill
regression (≈49 s) is repaid by avoiding roughly one compaction in six.

**That 289 s is an underestimate and must not be quoted as final.** It uses
730 tok/s, which was measured at only 8k of depth. The P40 baseline
subsequently showed prefill falling from 921 to 252 tok/s between 1k and 160k
— roughly a third — so the prefill term of a real ~99k compaction is likely
2–3× larger. E1 must measure the V100's prefill at ~99k before this figure is
used anywhere else. The gate itself is unaffected: the correction moves the
cost of compaction **up**, which only widens the margin over −30%.

## Measurement corrections found while running E1 (2026-12-02)

Both of these were found before any V100 configuration was changed, and both
would have corrupted the comparison had they gone unnoticed.

### A phantom 2.5x generation swing — the harness was at fault, not the model

E1's first run reported generation falling to 14.99 tok/s at depth 65,536 and
15.76 at 99,000, against 39.92 at 32,768 and 27.38 at 120,000 — non-monotonic,
with 32,768 somehow faster than 1,024. Investigation, in order:

1. **Ruled out contention.** The slot logged exactly 31 distinct task ids
   during the run, which is precisely the harness's own request count
   (6 per depth x 5 depths + 1 self-check). No foreign traffic.
2. **Ruled out throttling.** Sampled under 100% load: 1365-1380 MHz against a
   1380 MHz maximum, 72-74 degC, throttle register `0x0` throughout, 247 W
   against a 250 W cap with no cap event.
3. **Confirmed the numbers were real.** llama-server's own `print_timing`
   agreed with the harness exactly (task 385: `eval time = 2301.23 ms / 64
   tokens, 27.38 tokens per second`).
4. **Checked whether speculation explained it.** It did not — the fast and
   slow tasks reported *identical* draft statistics:
   `draft acceptance = 0.90909 (30 accepted / 33 generated), mean len = 1.91`.
   Same 33 target passes for 64 tokens; the cost per pass went 47.8 -> 127.4 ms
   and then back down to 69.7 ms at a greater depth.
5. **Tested reproducibility, which is what actually found it.** The same depth
   measured 36.99 tok/s in a two-depth run and 29.10 in a two-depth run with
   more needles. Three values at one depth: 14.99 / 29.10 / 36.99, ordered by
   how much content the cache already held.

The cause is that `measure_speed` took prefill *and* generation from a single
`cache_prompt: false` request. A cold prefill of a large prompt into a cache
still holding earlier prompts does eviction work, and the generation that
follows it in the same request absorbs that cost. **The slowdown tracked run
position, not depth** — which is what makes it an artifact.

Fixed in `scripts/ctx-depth-bench.py`: prefill is still measured cold, but
generation is now sampled on a warm cache and reported as the median of three,
with the cold figure retained as `gen_tok_s_cold` and a printed NOTE whenever
the two diverge by more than 15%. Warm is also the honest model of real use —
a prefill, then tokens off the back of it.

`POST /slots/:id?action=erase` would have been the cleaner reset but requires
`--slot-save-path`, which this slot does not set
(`tools/server/server-context.cpp:4773-4774`).

**The P40 result above is unaffected**: its baseline and trial both used the
old method, its generation curve was smooth and monotonic in both runs, and it
showed no cold/warm divergence. The artifact needs a nearly-full cache, and the
P40's 10-layer KV at 20 KiB/token leaves far more slack than the V100's
16-layer 64 KiB/token.

### Recall is deterministic, so compare miss sets

With a fixed seed and `temperature: 0`, recall is bit-identical across runs.
The same miss reproduced exactly, twice:

```
0.167 Aldermoor ok   -> 8J9X8JAF
0.333 Juniper   ok   -> YOL4Q57D
0.5   Dunhollow MISS -> 8J9X8JAF      <- Aldermoor's key, from 16.7% depth
0.667 Hartridge ok   -> IGL09KW8
0.833 Fernwick  ok   -> EDQV3833
```

Two things follow. First, **the baseline is not 100% recall** — at 65,536 the
model returns the wrong district's key, which is cross-needle confusion
(attending to the wrong needle) rather than a cache failing to represent the
value. Second, because it is deterministic, a recall difference between arms
is a real consequence of the configuration change rather than sampling noise.

So the gate compares miss *sets*. Baseline miss set:
`{65536 @ 0.5 "Dunhollow"}`. An arm passes if its miss set is a subset; any new
`(depth, fraction)` miss is a finding. Distinguish the failure modes when one
appears — a wrong-but-well-formed key is the model attending wrongly, while an
empty or garbled answer is what would implicate a quantized cache.

## The MTP draft term, derived from source

`llama-fit-params` cannot be given `--spec-type`, so every projection in this
document excludes the draft. Rather than guess, the sizing is in the source:

```c
// common/speculative.cpp:2549-2553
// the draft context holds as many tokens per sequence as the target context
cparams.n_ctx     = llama_n_ctx(ctx_tgt);
cparams.n_rs_seq  = 0;
cparams.ctx_other = ctx_tgt;
```

So the draft context scales **1:1 with `ctx_size`** and pays no recurrent
state. Its KV covers only the nextn head, because the MTP context filters to
layers at or beyond the trunk (`src/llama-model.cpp:2676-2682`):

```c
if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
    filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
} else {
    filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
}
```

Qwen3.8-27B has `n_layer_nextn = 1`, so the draft holds **one layer** of KV at
4 KiB/token (the trunk's 64 KiB/token over 16 full-attention layers), and it
inherits `--cache-type-k/-v`:

Qwen3.8-27B has `n_layer_nextn = 1`, so the draft holds **one layer** of KV at
4 KiB/token.

**MEASURED 2026-12-02 (E3 trial, `-lv 4`) — one prediction confirmed, one
wrong.** The trial printed both contexts:

```
llama_kv_cache: size = 4352.00 MiB (131072 cells, 16 layers, 1/1 seqs),
    K (q8_0): 2176.00 MiB, V (q8_0): 2176.00 MiB     <- target, quantized
llama_kv_cache: size =  512.00 MiB (131072 cells,  1 layers, 1/1 seqs),
    K (f16):  256.00 MiB, V (f16):  256.00 MiB       <- draft, STILL f16
```

Confirmed: the draft is **1 layer**, and 512 MiB is exactly 131,072 x 4 KiB.
The 4 KiB/token/layer model holds.

Wrong: the draft does **not** inherit `--cache-type-k/-v`. It stays f16 no
matter what the target is set to. So there is no q8_0 column — the draft term
is 4 KiB/token always:

| ctx_size | draft KV (any cache type) |
|---|---|
| 131,072 | 512 MiB |
| 147,456 | 576 MiB |
| 196,608 | 768 MiB |
| 262,144 | 1,024 MiB |

This matters for the top end. The earlier claim that 262,144 q8_0 looked
"comfortable rather than marginal" assumed a 544 MiB draft; the real figure is
1,024 MiB, 480 MiB worse. That claim is withdrawn — see the revised ceiling
below. (The 109-1,278 MiB range given before it is also withdrawn; it
conflated the draft with driver overhead and fragmentation.)

### The revised ceiling, calibrated on the E3 load

E3 gives a measured anchor point: at 131,072 q8_0 the card holds **26,393 MiB**
of 32,768, against 30,159 for the same context at f16 — so **q8_0 freed
3,766 MiB** and left 6,375 MiB.

Scaling from that measurement rather than from a projection: the target KV
grows 4,352 MiB per 131,072 tokens, the draft 512 MiB per 131,072 (f16), the
recurrent state not at all (it scales with sequences), and the q8_0 compute
scratch by ~0.0049 MiB/token (interpolated from the sweep's 1,040 at 196,608
and 1,360 at 262,144). That gives

```
used(c) ~= 20,889 + 0.041992 * c        MiB
```

| candidate | predicted used | predicted free | verdict |
|---|---|---|---|
| 196,608 q8_0 | 29,145 | **~3,623 MiB** | comfortable, +50% context |
| 245,760 q8_0 | 31,209 | ~1,559 MiB | fits, +87.5% context, tighter |
| 262,144 q8_0 | 31,897 | ~871 MiB | **under the 1024 target** |

Setting free = 1,024 solves to **c ~= 258,500**, so the model's full native
262,144 is just out of reach on this card once the f16 draft is accounted for
— and attempting it would trip llama.cpp's auto-fit remediation, which is the
silent failure this document is gating against.

These are predictions from a one-point calibration with an interpolated
compute term. Confirm with `scripts/vram-budget-sweep.sh` plus 768 MiB of
draft before trialling, and read the trial's own `will leave` line.

## Result: P40 f16 @ 163,840 — PASSED, in production

Executed 2026-12-02 against llama.cpp b11136 / commit `057494f93`. This is
E5's fallback arm, taken because it needs no quantized cache and so carries
none of E3's dequant risk.

Load log from the trial (slot run at `-lv 4`; these lines are `LOG_TRC` and
invisible at the default verbosity of 3):

```
common_params_fit_impl: projected to use 21595 MiB vs. 22691 MiB free
common_params_fit_impl: will leave 1096 >= 1024 MiB, no changes needed
llama_context:          n_ctx = 163840
llama_kv_cache:         size = 3200.00 MiB (163840 cells, 10 layers, 1/1 seqs)
llama_memory_recurrent: size = 62.81 MiB (1 cells, 40 layers, 1 seqs)
resolve_fused_ops:      Flash Attention enabled
```

`nvidia-smi` after load: 21,765 of 23,040 MiB. No `context size reduced`, no
`overflow`, no `=CPU` — nothing went to host RAM.

Measured against the 131,072 baseline, `--gen 64 --needles 5`:

| depth | prefill tok/s | gen tok/s | recall |
|---|---|---|---|
| 1,024 | 874.5 (−5.1%) | 48.94 (−0.3%) | 100% → 100% |
| 32,768 | 643.0 (+0.2%) | 42.63 (−0.7%) | 100% → 100% |
| 65,536 | 459.3 (+0.2%) | 38.07 (−0.4%) | 100% → 100% |
| 120,000 | 311.8 (+0.2%) | 32.12 (−0.2%) | 100% → 100% |
| 160,000 | 252.1 *(new)* | 28.80 *(new)* | 5/5 |

All gates cleared. The −5.1% at depth 1,024 is the shallowest and noisiest
sample; the three deeper comparable depths all came in at +0.2%, and the
harness's repeat-run noise floor is under 1%.

Two facts worth carrying forward:

- **The dry-run predictor runs ~230 MiB conservative** (21,826 projected vs
  21,595 actual) because `llama-fit-params` cannot be given the profile's
  other flags. It errs in the safe direction.
- **The recurrent state is 62.81 MiB on this model, not the 149.62 MiB the
  V100's model reports.** Different block counts (40 vs 64). This number must
  not be carried between profiles; doing so is what made an earlier P40
  estimate 41 MiB wrong while the V100's was exact.

`~/.config/opencode/opencode.json` was updated in the same change to declare
`"context": 163840` for this model. Without it opencode keeps truncating at
131,072 and the extra window does nothing — the server-side change is only
half of it.
