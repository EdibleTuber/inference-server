#!/usr/bin/env python3
"""Measure a slot's prefill, generation and long-context recall AT DEPTH.

Why depth: the cost of a quantized KV cache is proportional to how much cache
there is, and llama.cpp's Volta/Pascal dispatch sends prefill to a kernel that
dequantizes the whole cache back to f16 per call (ggml/src/ggml-cuda/fattn.cu
-> need_f16_K/V, fattn-common.cuh:1026). A benchmark at 2k of context cannot
see that. The numbers recorded in this repo's profiles were taken at
0.3k-2.7k, which is why they cannot be used as a baseline for this change.

Talks to a llama-server slot DIRECTLY (127.0.0.1:8081 main, :8084 egpu), not
through the manager, so manager queueing and routing are out of the figure.

Two independent measurements, reported separately:

  speed   per depth: prefill tok/s, generation tok/s, and the MTP draft
          acceptance rate. Prefill is measured cold (cache_prompt OFF) and
          generation is measured separately on a warm cache -- see
          measure_speed for why taking both from one request produced a
          2.5x phantom swing. cache_prompt is FORCED OFF so prefill is really
          measured and not a cache hit.

  recall  per depth: needles planted at fixed fractions of the context and
          queried one at a time. This is the measurement that matters for a
          quantized KV cache, because quantization degrades long-range
          attention -- exactly the capability the extra context is for. A
          short-prompt diff would pass and prove nothing.

Compare two runs with --baseline to get a verdict rather than two tables.

Usage:
  ctx-depth-bench.py --out before.json
  ctx-depth-bench.py --out after.json --baseline before.json
  ctx-depth-bench.py --url http://127.0.0.1:8084 --depths 1024,32768,131072 ...
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import string
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORDS = (
    "system module request buffer context window kernel tensor layer weight "
    "cache token stream handler service record index pointer segment channel "
    "process thread signal socket packet header payload routine vector matrix "
    "scalar gradient feature sample batch epoch metric latency throughput "
    "capacity boundary interface protocol registry schedule resource monitor"
).split()

DISTRICTS = ("Aldermoor Brightwater Calderon Dunhollow Eastmere Fernwick "
             "Graylin Hartridge Ironvale Juniper").split()


def post(url: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def get(url: str, path: str, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def n_tokens(url: str, text: str, timeout: float) -> int:
    return len(post(url, "/tokenize", {"content": text}, timeout)["tokens"])


def make_filler(rng: random.Random, n_words: int) -> str:
    out, i = [], 0
    while i < n_words:
        line = " ".join(rng.choice(WORDS) for _ in range(12))
        out.append(f"[{i:07d}] {line}.")
        i += 13
    return "\n".join(out)


def build_prompt(url: str, depth: int, rng: random.Random, timeout: float,
                 n_needles: int) -> tuple[str, list[dict]]:
    """Filler calibrated to `depth` tokens, with needles at fixed fractions."""
    # calibrate tokens-per-word on a sample rather than assuming a ratio
    probe = make_filler(random.Random(1), 400)
    tpw = n_tokens(url, probe, timeout) / max(1, len(probe.split()))

    needles = []
    if n_needles:
        codes = rng.sample(DISTRICTS, n_needles)
        for i, dist in enumerate(codes):
            key = "".join(rng.choice(string.ascii_uppercase + string.digits)
                          for _ in range(8))
            needles.append({
                "district": dist,
                "key": key,
                "fraction": round((i + 1) / (n_needles + 1), 3),
                "sentence": f"Operational note: the verification key for "
                            f"district {dist} is {key}. Record it exactly.",
            })

    # leave room for the needles and the trailing question
    reserve = sum(n_tokens(url, n["sentence"], timeout) for n in needles) + 128
    target_words = max(64, int((depth - reserve) / max(tpw, 0.01)))
    filler = make_filler(rng, target_words)

    lines = filler.split("\n")
    for n in needles:
        at = min(len(lines) - 1, max(0, int(len(lines) * n["fraction"])))
        lines.insert(at, n["sentence"])
    text = "\n".join(lines)

    # converge on the requested depth by trimming or padding whole lines
    for _ in range(12):
        have = n_tokens(url, text, timeout)
        if abs(have - depth) <= max(64, depth // 200):
            break
        lines = text.split("\n")
        if have > depth:
            drop = max(1, int(len(lines) * (have - depth) / have))
            # never drop a needle
            keep = [ln for ln in lines[: len(lines) - drop]
                    if True] + [ln for ln in lines[len(lines) - drop:]
                                if "verification key" in ln]
            lines = keep
        else:
            add = max(1, int(len(lines) * (depth - have) / max(have, 1)))
            lines = lines + make_filler(rng, add * 13).split("\n")
        text = "\n".join(lines)

    return text, needles


def measure_speed(url: str, prompt: str, gen: int, timeout: float,
                  warm_runs: int = 3) -> dict:
    """Measure prefill and generation SEPARATELY.

    Prefill comes from a cold request (cache_prompt off) -- it has to really
    process the prompt, or the number is meaningless.

    Generation does NOT come from that same request, and this is the whole
    point of the split. Measured 2026-12-02 on the V100 at 131072: taking
    both numbers from one cold request produced 14.99 tok/s at depth 65536
    inside a five-depth run and 36.99 tok/s at the same depth in a two-depth
    run -- a 2.5x swing with llama-server reporting IDENTICAL draft statistics
    (30/33 accepted, mean len 1.91) and no GPU throttling (clocks pinned at
    1365-1380 of 1380 MHz, throttle register 0x0). The cold prefill of a large
    prompt into a cache still holding earlier prompts does eviction work, and
    the generation that follows it in the same request absorbs that cost. The
    slowdown tracked run position, not depth, which is what makes it an
    artifact rather than a measurement.

    So generation is sampled on a WARM cache instead, which is also how it
    behaves in real use -- a prefill, then tokens off the back of it -- and the
    median of `warm_runs` samples is reported. The cold figure is kept as
    gen_tok_s_cold for diagnosis; a large gap between the two means the cache
    was doing work, not that the model got slower.

    Note llama-server's `POST /slots/:id?action=erase` cannot be used to force
    a clean state here: it requires --slot-save-path, which this slot does not
    set (tools/server/server-context.cpp:4773-4774).
    """
    r = post(url, "/completion", {
        "prompt": prompt,
        "n_predict": gen,
        "temperature": 0,
        "cache_prompt": False,      # prefill must be real, not a cache hit
        # A model may end its turn at once on a filler prompt: Flash-Next did,
        # at 32768 deep (2026-12-12), and generated 1 token, reported as 0 tok/s.
        # Speed requests must generate exactly `gen` tokens to time anything.
        "ignore_eos": True,
    }, timeout)
    t = r.get("timings") or {}
    dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0

    # Generation on the warm cache: the prefix is already resident, so these
    # cost a few seconds each rather than another full prefill.
    warm: list[dict] = []
    for _ in range(max(1, warm_runs)):
        w = post(url, "/completion", {
            "prompt": prompt,
            "n_predict": gen,
            "temperature": 0,
            "cache_prompt": True,
            "ignore_eos": True,     # see the cold request above
        }, timeout)
        wt = w.get("timings") or {}
        if wt.get("predicted_per_second"):
            warm.append(wt)

    gen_warm = [x["predicted_per_second"] for x in warm]
    wdn = sum((x.get("draft_n") or 0) for x in warm)
    wda = sum((x.get("draft_n_accepted") or 0) for x in warm)

    return {
        "prompt_n": t.get("prompt_n"),
        "prefill_tok_s": t.get("prompt_per_second"),
        "prefill_ms": t.get("prompt_ms"),
        "predicted_n": t.get("predicted_n"),
        # the reported generation rate: median over warm-cache samples
        "gen_tok_s": statistics.median(gen_warm) if gen_warm else None,
        "gen_tok_s_cold": t.get("predicted_per_second"),
        "gen_warm_samples": [round(x, 2) for x in gen_warm],
        "gen_warm_n": len(gen_warm),
        "draft_n": wdn or dn,
        "draft_accepted": wda or da,
        "draft_accept_rate": (round(wda / wdn, 4) if wdn
                              else (round(da / dn, 4) if dn else None)),
        "truncated": r.get("truncated"),
        "cache_n": t.get("cache_n"),
    }


# These models are reasoning models: a bare question emits a <think> block
# and any sane n_predict truncates it before the answer, which scores every
# needle as a miss whatever the model knew. Pre-closing the block makes the
# answer the first thing generated. Verified on Qwen3.8-27B 2026-12-02.
NO_THINK = "\n<think>\n\n</think>\n\n"

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def ask_needle(url: str, prompt: str, district: str, timeout: float,
               cache_prompt: bool = True) -> str:
    q = (f"{prompt}\n\nQuestion: what is the verification key for district "
         f"{district}? Reply with only the key and nothing else." + NO_THINK)
    r = post(url, "/completion", {
        "prompt": q, "n_predict": 32, "temperature": 0,
        "cache_prompt": cache_prompt,
    }, timeout)
    return THINK_RE.sub("", r.get("content") or "").strip()


def recall_self_check(url: str, timeout: float) -> tuple[bool, str]:
    """Prove the probe CAN retrieve a needle from a trivial prompt.

    Without this, a harness bug and a genuine long-context failure look
    identical -- both report 0% -- and the assertion is vacuous.
    """
    key = "ZQ4T7M2B"
    tiny = (f"Operational note: the verification key for district Juniper "
            f"is {key}. Record it exactly.")
    try:
        got = ask_needle(url, tiny, "Juniper", timeout, cache_prompt=False)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        return False, f"probe request failed: {exc}"
    return (key in got), f"expected {key}, got {got[:60]!r}"


def measure_recall(url: str, prompt: str, needles: list[dict],
                   timeout: float) -> dict:
    """One query per needle. cache_prompt is ON here: the shared prefix is
    identical across queries, so this is about correctness, not timing."""
    results = []
    for n in needles:
        try:
            got = ask_needle(url, prompt, n["district"], timeout)
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            results.append({"fraction": n["fraction"], "ok": False,
                            "error": str(exc)})
            continue
        results.append({
            "fraction": n["fraction"],
            "district": n["district"],
            "ok": n["key"] in got,
            "got": got[:40],
        })
    hits = sum(1 for r in results if r.get("ok"))
    return {"hits": hits, "of": len(results),
            "rate": round(hits / len(results), 4) if results else None,
            "detail": results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8081",
                    help="slot's llama-server (default main slot)")
    ap.add_argument("--depths", default="1024,32768,65536,120000",
                    help="comma-separated prompt depths in tokens")
    ap.add_argument("--gen", type=int, default=64, help="tokens to generate")
    ap.add_argument("--needles", type=int, default=5,
                    help="recall needles per depth; 0 skips the recall test")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261202,
                    help="fixed so two runs compare like with like")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--baseline", type=Path,
                    help="a previous --out file; prints deltas and a verdict")
    args = ap.parse_args()

    try:
        props = get(args.url, "/props", 30.0)
    except (urllib.error.URLError, OSError) as exc:
        print(f"FATAL: {args.url} unreachable: {exc}", file=sys.stderr)
        return 1

    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    model = props.get("model_path", "?")
    print(f"slot:  {args.url}")
    print(f"model: {model}")
    print(f"n_ctx: {n_ctx}")

    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    if n_ctx:
        usable = n_ctx - args.gen - 256
        skipped = [d for d in depths if d > usable]
        depths = [d for d in depths if d <= usable]
        for d in skipped:
            print(f"  skipping depth {d}: exceeds n_ctx {n_ctx} "
                  f"(usable {usable})")
    if not depths:
        print("FATAL: no usable depths", file=sys.stderr)
        return 1

    if args.needles:
        ok, detail = recall_self_check(args.url, args.timeout)
        print(f"recall probe self-check: {'PASS' if ok else 'FAIL'}  ({detail})")
        if not ok:
            print("FATAL: the recall probe cannot retrieve a needle from a "
                  "trivial prompt, so a miss at depth would be meaningless. "
                  "Fix the probe (or pass --needles 0) before trusting any "
                  "recall number.", file=sys.stderr)
            return 1

    run = {"url": args.url, "model": model, "n_ctx": n_ctx,
           "gen": args.gen, "seed": args.seed,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "depths": {}}

    for depth in depths:
        rng = random.Random(args.seed + depth)   # same prompt for both runs
        print(f"\n--- depth {depth} ---", flush=True)
        try:
            prompt, needles = build_prompt(args.url, depth, rng,
                                           args.timeout, args.needles)
        except (urllib.error.URLError, OSError) as exc:
            print(f"  build failed: {exc}")
            run["depths"][str(depth)] = {"error": str(exc)}
            continue

        speeds = []
        for i in range(args.repeat):
            try:
                s = measure_speed(args.url, prompt, args.gen, args.timeout)
            except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
                print(f"  speed run {i} failed: {exc}")
                continue
            speeds.append(s)
            print(f"  prefill {s['prefill_tok_s']:.1f} tok/s over "
                  f"{s['prompt_n']} tok   gen {s['gen_tok_s']:.2f} tok/s"
                  + (f" (warm n={s['gen_warm_n']} of "
                     f"{s['gen_warm_samples']})" if s.get("gen_warm_samples")
                     else "")
                  + (f"   draft {s['draft_accept_rate']:.0%}"
                     if s["draft_accept_rate"] is not None else ""))
            # Surface the cold/warm gap: a large one means the cold prefill
            # was doing cache eviction work, not that the model is slower.
            # This is the artifact that made depth 65536 read 14.99 tok/s in
            # one run and 36.99 in another; it must stay visible rather than
            # be silently averaged away.
            cold, wrm = s.get("gen_tok_s_cold"), s.get("gen_tok_s")
            if cold and wrm and wrm > 0 and abs(cold - wrm) / wrm > 0.15:
                print(f"  NOTE: cold-request gen was {cold:.2f} tok/s vs "
                      f"{wrm:.2f} warm ({(cold - wrm) / wrm:+.0%}); the cold "
                      f"figure absorbed prefill-time cache work and is NOT "
                      f"the generation rate")
            if s.get("truncated"):
                print("  WARNING: server reported the prompt TRUNCATED")

        entry = {"prompt_n": speeds[0]["prompt_n"] if speeds else None,
                 "speed_runs": speeds}
        if speeds:
            entry["prefill_tok_s"] = statistics.median(
                x["prefill_tok_s"] for x in speeds)
            entry["gen_tok_s"] = statistics.median(
                x["gen_tok_s"] for x in speeds)
            entry["draft_accept_rate"] = speeds[0]["draft_accept_rate"]

        if args.needles:
            rec = measure_recall(args.url, prompt, needles, args.timeout)
            entry["recall"] = rec
            print(f"  recall {rec['hits']}/{rec['of']}"
                  + ("" if rec["rate"] is None else f"  ({rec['rate']:.0%})"))
            for d in rec["detail"]:
                if not d.get("ok"):
                    print(f"    MISS at {d['fraction']:.0%}: got {d.get('got')!r}")

        run["depths"][str(depth)] = entry

    if args.out:
        args.out.write_text(json.dumps(run, indent=2) + "\n")
        print(f"\nwrote {args.out}")

    if args.baseline:
        try:
            base = json.loads(args.baseline.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"could not read baseline: {exc}", file=sys.stderr)
            return 1
        print(f"\n=== vs baseline {args.baseline} "
              f"(n_ctx {base.get('n_ctx')} -> {n_ctx}) ===")
        print(f"{'depth':>8} {'prefill tok/s':>22} {'gen tok/s':>20} {'recall':>16}")
        for d in sorted(run["depths"], key=int):
            a, b = run["depths"][d], base.get("depths", {}).get(d)
            if not b or "prefill_tok_s" not in a or "prefill_tok_s" not in b:
                print(f"{d:>8} {'(no comparable baseline)':>22}")
                continue
            def pct(new, old):
                return f"{new:8.1f} ({(new - old) / old * 100:+5.1f}%)" if old else "n/a"
            ra = (a.get("recall") or {}).get("rate")
            rb = (b.get("recall") or {}).get("rate")
            rtxt = ("n/a" if ra is None or rb is None
                    else f"{rb:.0%} -> {ra:.0%}")
            print(f"{d:>8} {pct(a['prefill_tok_s'], b['prefill_tok_s']):>22} "
                  f"{pct(a['gen_tok_s'], b['gen_tok_s']):>20} {rtxt:>16}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
