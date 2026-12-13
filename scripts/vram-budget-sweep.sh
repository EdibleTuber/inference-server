#!/usr/bin/env bash
# Measure llama.cpp's own projected VRAM requirement for a set of candidate
# context sizes and KV cache types, WITHOUT loading the model onto the card.
#
# Safe to run against a card that is already serving: common/fit.cpp sets
# mparams_copy.no_alloc = true and load_mode = LLAMA_LOAD_MODE_NONE, so no
# weights are allocated. Only a CUDA context (~300 MiB) is created.
#
# Reads the authoritative numbers out of llama.cpp rather than projecting:
#   --fit-print on  ->  "<device> <model> <context> <compute>" in MiB
#   the llama_kv_cache / llama_memory_recurrent lines give the split
#
# NOTE: llama-fit-params does not accept --spec-type, so these numbers
# EXCLUDE speculative decoding. For a slot running --spec-type draft-mtp the
# draft context must be added separately; derive it from a live load.
#
# Usage:
#   vram-budget-sweep.sh <gguf> <gpu-uuid> <ctx>[:<ctk>:<ctv>] [...]
# Example:
#   vram-budget-sweep.sh /opt/llama/models/X.gguf GPU-abc 131072 196608:q8_0:q8_0

set -u -o pipefail

BIN=${LLAMA_FIT_BIN:-/opt/llama/llamacpp-b11136/bin/llama-fit-params}
OUTDIR=${OUTDIR:-$(mktemp -d)}
mkdir -p "$OUTDIR" || { echo "FATAL: cannot create $OUTDIR" >&2; exit 1; }

if [ $# -lt 3 ]; then
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

MODEL=$1; shift
UUID=$1; shift

for p in "$BIN" "$MODEL"; do
    if [ ! -r "$p" ]; then
        echo "FATAL: cannot read $p" >&2
        exit 1
    fi
done

TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits \
            -i "$UUID" 2>/dev/null) || TOTAL_MIB=""
if [ -z "$TOTAL_MIB" ]; then
    echo "FATAL: nvidia-smi could not query $UUID" >&2
    exit 1
fi

echo "model:  $MODEL"
echo "card:   $UUID  (${TOTAL_MIB} MiB total)"
echo "binary: $BIN"
echo "logs:   $OUTDIR"
echo "margin: llama.cpp's default --fit-target is 1024 MiB; 'left' below must exceed it"
echo
printf '%-9s %-7s %-7s | %8s %9s %8s %8s | %7s  %s\n' \
       ctx ctk ctv model 'ctx_mem*' compute TOTAL left notes
printf -- '%.0s-' {1..92}; echo
echo "(* ctx_mem = KV cache + recurrent/SSM state, as llama.cpp reports it)"
printf -- '%.0s-' {1..92}; echo

rc_any=0
for spec in "$@"; do
    IFS=: read -r ctx ctk ctv <<<"$spec"
    ctk=${ctk:-f16}; ctv=${ctv:-f16}
    log="$OUTDIR/fit-${ctx}-${ctk}-${ctv}.log"

    CUDA_VISIBLE_DEVICES="$UUID" GGML_CUDA_DISABLE_GRAPHS=1 \
    timeout 600 "$BIN" --fit-print on \
        --model "$MODEL" --device CUDA0 --parallel 1 --n-gpu-layers -1 \
        --ctx-size "$ctx" --cache-type-k "$ctk" --cache-type-v "$ctv" \
        >"$log" 2>&1
    rc=$?

    if [ $rc -ne 0 ]; then
        reason=$(grep -m1 -iE "error|invalid|failed|abort|assert" "$log" || true)
        printf '%-9s %-7s %-7s | FAILED rc=%s  %s\n' \
               "$ctx" "$ctk" "$ctv" "$rc" "${reason:-see $log}"
        rc_any=1
        continue
    fi

    # "<device> <model> <context> <compute>" -- take the CUDA row
    read -r _ m c comp < <(grep -m1 '^CUDA' "$log")
    if [ -z "${comp:-}" ]; then
        printf '%-9s %-7s %-7s | NO CUDA ROW  (see %s)\n' "$ctx" "$ctk" "$ctv" "$log"
        rc_any=1
        continue
    fi
    total=$((m + c + comp))
    left=$((TOTAL_MIB - total))

    flag=''
    [ "$left" -lt 1024 ] && flag=' <-- under the 1024 MiB fit margin'
    [ "$left" -lt 0 ]    && flag=' <-- DOES NOT FIT'

    printf '%-9s %-7s %-7s | %8s %9s %8s %8s | %7s %s\n' \
           "$ctx" "$ctk" "$ctv" "$m" "$c" "$comp" "$total" "$left" "$flag"
done

echo
echo "logs kept in $OUTDIR"
exit $rc_any
