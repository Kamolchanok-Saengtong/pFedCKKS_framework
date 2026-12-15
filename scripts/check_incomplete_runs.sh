#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# =============================================================================
# Scan round20_experiments/ and report incomplete runs.
# A run is INCOMPLETE if all_rounds_history.json:
#   - doesn't exist, OR
#   - is invalid JSON, OR
#   - has fewer than EXPECTED_ROUNDS rounds of aggregated_accuracy
#
# Usage:
#   bash check_incomplete_runs.sh           # just report
#   bash check_incomplete_runs.sh --clean   # report AND delete incomplete folders
# =============================================================================

RESULTS_BASE="${PFL_RESULTS_BASE:-$ROOT/results}/round20_experiments"
EXPECTED_ROUNDS=20
CLEAN_MODE="${1:-}"

# Collect all run folders (these are the leaf dirs containing all_rounds_history.json or that should)
echo "=========================================="
echo "Scanning: $RESULTS_BASE"
echo "Expected rounds per run: $EXPECTED_ROUNDS"
echo "=========================================="

complete=0
incomplete=0
incomplete_list=()

# Find every run_[...] directory under round20_experiments
while IFS= read -r run_dir; do
    json_path="$run_dir/all_rounds_history.json"

    status=$(python3.9 -c "
import json, sys, os
p = '$json_path'
expected = $EXPECTED_ROUNDS
try:
    if not os.path.exists(p):
        print('MISSING')
        sys.exit()
    size = os.path.getsize(p)
    if size == 0:
        print('EMPTY')
        sys.exit()
    d = json.load(open(p))
    h = d.get('history', d) if isinstance(d, dict) else d
    if not isinstance(h, list):
        print('BAD_FORMAT')
        sys.exit()
    rounds_done = sum(1 for e in h if isinstance(e, dict) and 'aggregated_accuracy' in e)
    if rounds_done < expected:
        print(f'PARTIAL:{rounds_done}/{expected}')
    else:
        print('COMPLETE')
except json.JSONDecodeError:
    print('CORRUPT')
except Exception as e:
    print(f'ERROR:{e}')
" 2>/dev/null)

    if [[ "$status" == "COMPLETE" ]]; then
        complete=$((complete + 1))
    else
        incomplete=$((incomplete + 1))
        incomplete_list+=("$status :: $run_dir")
    fi
done < <(find "$RESULTS_BASE" -type d -name "run_*" 2>/dev/null)

echo ""
echo "=========================================="
echo "SUMMARY"
echo "=========================================="
echo "Complete runs:   $complete"
echo "Incomplete runs: $incomplete"
echo ""

if [ $incomplete -gt 0 ]; then
    echo "Incomplete runs (will be re-run by smart-resume):"
    echo "--------------------------------------------------"
    for entry in "${incomplete_list[@]}"; do
        echo "  $entry"
    done
fi

# Optional cleanup
if [ "$CLEAN_MODE" == "--clean" ] && [ $incomplete -gt 0 ]; then
    echo ""
    echo "=========================================="
    echo "CLEANING incomplete folders..."
    echo "=========================================="
    for entry in "${incomplete_list[@]}"; do
        folder=$(echo "$entry" | sed 's/.* :: //')
        if [ -d "$folder" ]; then
            echo "  Removing: $folder"
            rm -rf "$folder"
        fi
    done
    echo "Cleanup done. Smart-resume will redo these from scratch."
fi

echo ""
echo "Done."