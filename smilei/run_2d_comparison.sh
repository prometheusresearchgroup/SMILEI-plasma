#!/bin/bash
# ==============================================================================
# SMILEI 2D COMPARISON — 4 CONFIG SWEEP
# ==============================================================================
# Runs all 4 configs sequentially on Hetzner (8 cores)
# Estimated total runtime: ~32-60 hours (1.5-2.5 days)
#
# Config A: Multi-mode  + Continuous  (baseline)
# Config B: Single-mode + Continuous  (diamond filtering)
# Config C: Multi-mode  + f|t pulsed  (timing only)
# Config D: Single-mode + f|t pulsed  (full design)
#
# Usage: nohup bash run_2d_comparison.sh > run_2d_comparison.log 2>&1 &
# ==============================================================================

set -e

SMILEI=/root/Smilei/smilei
INPUT=/root/smilei_2d_comparison.py
RESULTS_BASE=/root/smilei_2d_results
MPI_NP=8

echo "========================================"
echo "  SMILEI 2D COMPARISON SWEEP"
echo "  Start: $(date -u +%Y-%m-%dT%H:%M:%S)Z"
echo "========================================"

for CONFIG in A B C D; do
    OUTDIR="${RESULTS_BASE}/config_${CONFIG}"
    mkdir -p "$OUTDIR"

    echo ""
    echo "========================================"
    echo "  CONFIG ${CONFIG} — Starting $(date -u +%Y-%m-%dT%H:%M:%S)Z"
    echo "  Output: ${OUTDIR}"
    echo "========================================"

    cd "$OUTDIR"

    # Copy input deck
    cp "$INPUT" ./smilei_2d_comparison.py

    # Run Smilei with config selection via environment variable
    # -x flag passes env var to all MPI ranks
    export SMILEI_CONFIG=${CONFIG}
    mpirun --allow-run-as-root --oversubscribe -np ${MPI_NP} -x SMILEI_CONFIG \
        ${SMILEI} smilei_2d_comparison.py \
        2>&1 | tee smilei_config_${CONFIG}.log

    echo "  CONFIG ${CONFIG} — Completed $(date -u +%Y-%m-%dT%H:%M:%S)Z"
    echo ""
done

echo "========================================"
echo "  ALL CONFIGS COMPLETE"
echo "  End: $(date -u +%Y-%m-%dT%H:%M:%S)Z"
echo "========================================"
