#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

OUTER=40
INNER_LIST=(18 22 26 30 34 38)
SEED_LIST=(42 43 44)
NUM_ROUNDS=60
POLY=8192
FLOAT16="false"
PYTHON=python3.9

DITTO_DIR="$ROOT/experiments/ditto"
RESULTS_BASE="${PFL_RESULTS_BASE:-$ROOT/results}/round60_experiments"
LOG_DIR="$ROOT/logs/round60_experiments_logs/sentiment_ditto_outer40"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/master.log"
SKIP_LOG="$LOG_DIR/skipped.log"
FAIL_LOG="$LOG_DIR/failed.log"

> "$SKIP_LOG"
> "$FAIL_LOG"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$MASTER_LOG"; }

# ─── COMPLETION CHECK ─────────────────────────────────────────────────────────
is_run_complete() {
    local JSON_PATH="$1"
    [ -f "$JSON_PATH" ] || return 1
    [ -s "$JSON_PATH" ] || return 1
    $PYTHON -c "
import json, sys
try:
    d = json.load(open('$JSON_PATH'))
    h = d.get('history', d) if isinstance(d, dict) else d
    rounds_done = sum(1 for e in h if isinstance(e, dict) and 'aggregated_accuracy' in e)
    sys.exit(0 if rounds_done >= $NUM_ROUNDS else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null
}

# ─── RUN ONE EXPERIMENT ───────────────────────────────────────────────────────
run_one() {
    local INNER="$1" SEED="$2"

    local RUN_FOLDER="$RESULTS_BASE/ditto/results_sentiment_full_experiment_${SEED}/run_[${OUTER}, ${INNER}, ${OUTER}]"
    local JSON_PATH="$RUN_FOLDER/all_rounds_history.json"
    local TAG="Ditto_Sentiment140_seed${SEED}_[${OUTER},${INNER},${OUTER}]"

    # ── Skip if already complete ──────────────────────────────────────────────
    if is_run_complete "$JSON_PATH"; then
        log "  ✅ SKIP (already complete): $TAG"
        echo "$TAG" >> "$SKIP_LOG"
        return 0
    fi

    # ── Delete partial run ────────────────────────────────────────────────────
    if [ -d "$RUN_FOLDER" ]; then
        log "  ⚠️  PARTIAL — deleting and rerunning: $TAG"
        rm -rf "$RUN_FOLDER"
    else
        log "  ❌ MISSING — running fresh: $TAG"
    fi

    local RUN_LOG="$LOG_DIR/${TAG}.log"
    log "=== START: $TAG ==="
    local START=$(date +%s)

    cd "$DITTO_DIR"

    $PYTHON sentiment.py \
        --seed $SEED \
        --poly $POLY \
        --he true \
        --middle_prime $INNER \
        --outer $OUTER \
        --float_16 $FLOAT16 \
        --num_rounds $NUM_ROUNDS \
        --results_base "$RESULTS_BASE" \
        --exp_name "round60_experiments" \
        --embs_path ${EMBS_PATH:-$ROOT/data/embs.json} \
        2>&1 | tee "$RUN_LOG"

    local EXIT_CODE=${PIPESTATUS[0]}
    local ELAPSED=$(( $(date +%s) - START ))

    if [ $EXIT_CODE -eq 0 ] && is_run_complete "$JSON_PATH"; then
        log "=== DONE ✅: $TAG (${ELAPSED}s = $((ELAPSED/60))m $((ELAPSED%60))s) ==="
    else
        log "=== FAILED ❌: $TAG (exit=$EXIT_CODE, elapsed=${ELAPSED}s) ==="
        echo "$TAG (exit=$EXIT_CODE)" >> "$FAIL_LOG"
    fi
    log ""
}

# ─── MAIN ─────────────────────────────────────────────────────────────────────
OVERALL_START=$(date +%s)
TOTAL_PLANNED=$(( ${#INNER_LIST[@]} * ${#SEED_LIST[@]} ))

log "============================================"
log "Algorithm : Ditto"
log "Dataset   : Sentiment140"
log "Outer     : $OUTER"
log "Inner     : ${INNER_LIST[*]}"
log "Seeds     : ${SEED_LIST[*]}"
log "Rounds    : $NUM_ROUNDS"
log "Total     : $TOTAL_PLANNED runs"
log "Results   : $RESULTS_BASE"
log "Logs      : $LOG_DIR"
log "============================================"
log ""

for SEED in "${SEED_LIST[@]}"; do
    log "──── Seed: $SEED ────"
    for INNER in "${INNER_LIST[@]}"; do
        run_one "$INNER" "$SEED"
    done
    log ""
done

OVERALL_END=$(date +%s)
TOTAL_ELAPSED=$(( OVERALL_END - OVERALL_START ))

log "============================================"
log "ALL DONE"
log "Total time : $((TOTAL_ELAPSED/3600))h $((TOTAL_ELAPSED%3600/60))m $((TOTAL_ELAPSED%60))s"
log "Skipped    : $(wc -l < $SKIP_LOG 2>/dev/null || echo 0)"
log "Failed     : $(wc -l < $FAIL_LOG 2>/dev/null || echo 0)"
log "============================================"