#!/usr/bin/env bash
set -euo pipefail

# Whole-project perf & heaptrack profiling driver for rslmfit.
#
# Usage:
#   scripts/profile.sh [OPTIONS]
#
# Options:
#   --mode <all|bench|zero-alloc|perf|heaptrack>  Profiling mode (default: all)
#   --target <name|all>                           Bench target or 'all' (default: all)
#   --scenario <name|all>                         Scenario filter forwarded to bench (default: all)
#   --scale <small|medium|large>                  Workload scale (default: medium)
#   --iters <n>                                   Override iteration count
#   --perf-event <event>                          perf event (default: cpu-clock)
#   --call-graph <fp|dwarf>                       perf call-graph method (default: fp)
#   --out <dir>                                   Output directory (default: target/profiling-reports)
#   --strict                                      Fail zero_alloc_stress on audit paths too
#   -h, --help                                    Show this help

ALL_TARGETS=(
    zero_alloc_stress
    models_and_operators
    solvers_and_smoothing
    ode_pde_deconv_gp
    specialized_fits
    inference_and_sampling
)

MODE="all"
TARGET="all"
SCENARIO="all"
SCALE="medium"
ITERS=""
PERF_EVENT="${PERF_EVENT:-cpu-clock}"
CALL_GRAPH="${CALL_GRAPH:-fp}"
OUT_DIR="target/profiling-reports"
STRICT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --target) TARGET="$2"; shift 2 ;;
        --scenario) SCENARIO="$2"; shift 2 ;;
        --scale) SCALE="$2"; shift 2 ;;
        --iters) ITERS="$2"; shift 2 ;;
        --perf-event) PERF_EVENT="$2"; shift 2 ;;
        --call-graph) CALL_GRAPH="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --strict) STRICT=1; shift ;;
        -h|--help)
            sed -n '3,19p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown option '$1' (use --help)" >&2
            exit 2
            ;;
    esac
done

case "$MODE" in
    all|bench|zero-alloc|perf|heaptrack) ;;
    *) echo "error: invalid --mode '$MODE'" >&2; exit 2 ;;
esac

if [[ "$TARGET" == "all" ]]; then
    TARGETS=("${ALL_TARGETS[@]}")
else
    TARGETS=("$TARGET")
fi

mkdir -p "$OUT_DIR"

# Build bench binaries with debug info + frame pointers for accurate unwinding.
echo "==> Building profiling binaries (profile=profiling, frame-pointers=yes)..."
BUILD_ARGS=(bench --profile profiling --no-run --message-format=json)
if [[ "$TARGET" != "all" ]]; then
    BUILD_ARGS+=(--bench "$TARGET")
else
    BUILD_ARGS+=(--benches)
fi

BIN_MAP_FILE="$OUT_DIR/.bin_map.tsv"
RUSTFLAGS="${RUSTFLAGS:-} -C force-frame-pointers=yes" \
    cargo "${BUILD_ARGS[@]}" | python3 -c '
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("{"):
        continue
    msg = json.loads(line)
    if msg.get("reason") == "compiler-artifact":
        target = msg.get("target", {})
        exe = msg.get("executable")
        if exe and "bench" in target.get("kind", []):
            print(target["name"] + "\t" + exe)
' > "$BIN_MAP_FILE"

get_bin() {
    local name="$1"
    awk -F'\t' -v n="$name" '$1 == n { print $2; exit }' "$BIN_MAP_FILE"
}

bench_cli_args() {
    local args=(--scale "$SCALE")
    if [[ "$SCENARIO" != "all" ]]; then
        args+=(--scenario "$SCENARIO")
    fi
    if [[ -n "$ITERS" ]]; then
        args+=(--iters "$ITERS")
    fi
    if [[ "$STRICT" -eq 1 ]]; then
        args+=(--strict)
    fi
    printf '%s\n' "${args[@]}"
}

mapfile -t BENCH_ARGS < <(bench_cli_args)

SUMMARY="$OUT_DIR/SUMMARY.md"
{
    echo "# rslmfit Profiling & Zero-Allocation Summary"
    echo ""
    echo "- **Scale:** \`$SCALE\`"
    echo "- **Mode:** \`$MODE\`"
    echo "- **perf event:** \`$PERF_EVENT\`"
    echo ""
} > "$SUMMARY"

# 1. Zero-allocation verification
if [[ "$MODE" == "all" || "$MODE" == "zero-alloc" ]]; then
    if [[ "$TARGET" == "all" || "$TARGET" == "zero_alloc_stress" ]]; then
        ZA_BIN="$(get_bin zero_alloc_stress)"
        if [[ -z "$ZA_BIN" ]]; then
            echo "error: could not locate compiled zero_alloc_stress binary" >&2
            exit 1
        fi
        echo "==> Running zero_alloc_stress..."
        "$ZA_BIN" "${BENCH_ARGS[@]}" | tee "$OUT_DIR/zero_alloc_stress.txt"
        {
            echo "## Zero-Allocation Verification (\`zero_alloc_stress\`)"
            echo ""
            echo '```text'
            cat "$OUT_DIR/zero_alloc_stress.txt"
            echo '```'
            echo ""
        } >> "$SUMMARY"
    fi
fi

# 2. Plain bench timing run (if --mode bench)
if [[ "$MODE" == "bench" ]]; then
    for t in "${TARGETS[@]}"; do
        BIN="$(get_bin "$t")"
        echo "==> Running bench: $t"
        "$BIN" "${BENCH_ARGS[@]}" | tee "$OUT_DIR/$t.bench.txt"
    done
    exit 0
fi

# 3. perf CPU profiling
if [[ "$MODE" == "all" || "$MODE" == "perf" ]]; then
    if ! command -v perf >/dev/null 2>&1; then
        echo "warning: 'perf' not found in PATH; skipping perf stage" >&2
    else
        echo "## CPU Hotspots (\`perf\`)" >> "$SUMMARY"
        echo "" >> "$SUMMARY"
        for t in "${TARGETS[@]}"; do
            # Skip zero_alloc_stress under perf when running 'all' (its CountingAlloc wrapper skews CPU)
            if [[ "$MODE" == "all" && "$t" == "zero_alloc_stress" ]]; then
                continue
            fi
            BIN="$(get_bin "$t")"
            if [[ -z "$BIN" ]]; then
                echo "warning: missing binary for $t" >&2
                continue
            fi
            echo "==> perf record ($PERF_EVENT): $t"
            PERF_DATA="$OUT_DIR/$t.perf.data"
            PERF_TXT="$OUT_DIR/$t.perf.txt"
            if perf record -e "$PERF_EVENT" -F 997 --call-graph "$CALL_GRAPH" -o "$PERF_DATA" -- "$BIN" "${BENCH_ARGS[@]}" >/dev/null 2>"$OUT_DIR/$t.perf.stderr"; then
                perf report --stdio --no-children --sort=overhead,symbol -i "$PERF_DATA" > "$PERF_TXT" 2>/dev/null || true
                {
                    echo "### \`$t\`"
                    echo ""
                    echo '```text'
                    awk '/^[[:space:]]+[0-9]+\.[0-9]+%/ { print; if (++n >= 15) exit }' "$PERF_TXT"
                    echo '```'
                    echo ""
                } >> "$SUMMARY"
            else
                echo "warning: perf record failed for $t (see $OUT_DIR/$t.perf.stderr)" >&2
                if grep -q "perf_event_paranoid" "$OUT_DIR/$t.perf.stderr" 2>/dev/null; then
                    echo "hint: lower kernel.perf_event_paranoid (e.g. 'sudo sysctl -w kernel.perf_event_paranoid=1') or run with CAP_PERFMON/sudo" >&2
                fi
                {
                    echo "### \`$t\`"
                    echo ""
                    echo "perf record failed (see \`$OUT_DIR/$t.perf.stderr\` — check \`kernel.perf_event_paranoid\` / \`CAP_PERFMON\`)."
                    echo ""
                } >> "$SUMMARY"
            fi
        done
    fi
fi

# 4. heaptrack memory & allocation profiling
if [[ "$MODE" == "all" || "$MODE" == "heaptrack" ]]; then
    if ! command -v heaptrack >/dev/null 2>&1 || ! command -v heaptrack_print >/dev/null 2>&1; then
        echo "warning: 'heaptrack' or 'heaptrack_print' not found; skipping heaptrack stage" >&2
    else
        echo "## Heap & Allocation Hotspots (\`heaptrack\`)" >> "$SUMMARY"
        echo "" >> "$SUMMARY"
        for t in "${TARGETS[@]}"; do
            # Skip zero_alloc_stress under heaptrack when running 'all' (already audited by CountingAlloc)
            if [[ "$MODE" == "all" && "$t" == "zero_alloc_stress" ]]; then
                continue
            fi
            BIN="$(get_bin "$t")"
            if [[ -z "$BIN" ]]; then
                echo "warning: missing binary for $t" >&2
                continue
            fi
            echo "==> heaptrack: $t"
            HT_BASE="$OUT_DIR/$t.heaptrack"
            rm -f "${HT_BASE}.zst" "${HT_BASE}.gz" "${HT_BASE}.raw.zst"
            heaptrack --record-only -o "$HT_BASE" "$BIN" "${BENCH_ARGS[@]}" >/dev/null 2>"$OUT_DIR/$t.heaptrack.stderr"
            HT_FILE=""
            if [[ -f "${HT_BASE}.zst" ]]; then
                HT_FILE="${HT_BASE}.zst"
            elif [[ -f "${HT_BASE}.gz" ]]; then
                HT_FILE="${HT_BASE}.gz"
            fi
            if [[ -n "$HT_FILE" ]]; then
                HT_TXT="$OUT_DIR/$t.heaptrack.txt"
                heaptrack_print -f "$HT_FILE" -p 1 -a 1 -T 1 -l 0 > "$HT_TXT" 2>/dev/null || true
                {
                    echo "### \`$t\`"
                    echo ""
                    echo '```text'
                    tail -n 8 "$HT_TXT"
                    echo '```'
                    echo ""
                } >> "$SUMMARY"
            else
                echo "warning: heaptrack output file not found for $t" >&2
            fi
        done
    fi
fi

echo "==> Profiling complete. Summary written to: $SUMMARY"
