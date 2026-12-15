#!/bin/bash
# Slurm job array for the per-fit Ep/Eq safety search (python/cli/boxsearch.py).
# One array task = one chunk of (fit, Ep, Eq) points, single core, no
# communication; embarrassingly parallel, same shape as normgrid.sbatch.  A
# TEMPLATE: adjust the #SBATCH lines (partition/account/time) for your
# cluster.  Locally tested against real registry fits, but not run on a live
# cluster.
#
# Unlike normgrid.sbatch, boxsearch.py is pure Python (python/Ppq_py.py --
# no Fortran bindings at all), so PDF_NATIVE=1 needs nothing built, just a
# Python env with numpy/scipy; the container path below works too (it has
# both), whichever is already set up.
#
# Usage (from the repository root, after `mkdir -p logs results`):
#
#   python python/cli/boxsearch.py make-spec --band ER --out search_ER.json
#          # --fits defaults to every registry fit of the band
#   N=$(python python/cli/boxsearch.py chunks search_ER.json --size 500 | wc -l)
#   sbatch --array=0-$((N-1))%200 table_building/slurm/boxsearch.sbatch search_ER.json 500 results
#
#   # when the array is done (quick; run on a login node or interactively):
#   python python/cli/boxsearch.py merge --spec search_ER.json \
#          --results 'results/res_search_ER_*.txt' --out box_ranges_ER.json
#
# Arguments: SPEC.json  [CHUNK_SIZE=500]  [RESULTS_DIR=results]
#   Pick CHUNK_SIZE so a task runs ~10-30 min. A 'full'-corner ER point costs
#   up to ~2 s on one core (measured on a laptop; a dedicated cluster core
#   should do at least as well, and genuinely unsafe points exit far faster
#   since they fail at the first bad corner), so CHUNK_SIZE=500 is up to
#   ~15 min worst case (every point safe). 'reduced' corners (ER only; see
#   boxsearch.corners_for) are ~4x cheaper if the default box's extremes are
#   enough margin for your purposes.
#
# Robustness: `boxsearch run` is resumable and crash-tolerant -- a point
# whose peak lands outside the fit's valid region calls normgrid.fatal()
# (os._exit, adr/0017, uncatchable by design: the worker restarts past it
# and records it as unsafe directly, no ambiguity the way normgrid.py's own
# GLConvergenceError/nan case has). If tasks are killed (time limit,
# preemption) or fail, just submit the same command again -- finished
# points are skipped, so only unfinished chunks do real work.
#
# Environment: same PDF_SIF/PDF_NATIVE/PDF_PYTHON/PDF_CONTAINER_CMD/
# PDF_PYTHON_FROM_REPO as normgrid.sbatch (see its header) -- this script
# only swaps which CLI entry point gets run.

#SBATCH --job-name=boxsearch
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/boxsearch_%A_%a.out
#SBATCH --error=logs/boxsearch_%A_%a.err

set -euo pipefail

: "${SLURM_ARRAY_TASK_ID:?submit as a job array: sbatch --array=0-N-1 table_building/slurm/boxsearch.sbatch SPEC [SIZE] [DIR] (see the header)}"
SPEC=${1:?usage: table_building/slurm/boxsearch.sbatch SPEC.json [CHUNK_SIZE] [RESULTS_DIR]}
SIZE=${2:-500}
OUT_DIR=${3:-results}
mkdir -p "$OUT_DIR"

# One thread per task, same reasoning as normgrid.sbatch: numpy/scipy's own
# BLAS threading can oversubscribe a shared or single-core allocation.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [[ "${PDF_NATIVE:-0}" == "1" ]]; then
    RUN=()
    PY=${PDF_PYTHON:-python}
    BOXSEARCH=python/cli/boxsearch.py
else
    if [[ -n "${PDF_CONTAINER_CMD:-}" ]]; then
        CONTAINER_CMD=$PDF_CONTAINER_CMD
    elif command -v apptainer >/dev/null 2>&1; then
        CONTAINER_CMD=apptainer
    elif command -v singularity >/dev/null 2>&1; then
        CONTAINER_CMD=singularity
    else
        echo "neither apptainer nor singularity is on PATH on $(hostname);" >&2
        echo "set PDF_CONTAINER_CMD, or PDF_NATIVE=1 to use a local Python env" >&2
        exit 1
    fi

    BINDS=(--bind "$PWD:$PWD")
    if [[ "${PDF_PYTHON_FROM_REPO:-0}" == "1" ]]; then
        BINDS+=(--bind "$PWD/python:/app/python")
    fi

    SIF=${PDF_SIF:-/scratch/$USER/containers/pdf.sif}
    [[ -f "$SIF" ]] || { echo "no container at $SIF on $(hostname): set PDF_SIF" >&2; exit 1; }
    RUN=("$CONTAINER_CMD" exec "${BINDS[@]}" --pwd "$PWD" "$SIF")
    PY=${PDF_PYTHON:-/opt/anaconda/envs/pdf/bin/python}
    BOXSEARCH=/app/python/cli/boxsearch.py
fi

CHUNKS=$(${RUN[@]+"${RUN[@]}"} "$PY" "$BOXSEARCH" chunks "$SPEC" --size "$SIZE")
read -r START STOP <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" <<< "$CHUNKS")"
if [[ -z "${START:-}" ]]; then
    echo "array task $SLURM_ARRAY_TASK_ID is past the last chunk of $SPEC; nothing to do"
    exit 0
fi

STEM=$(basename "$SPEC" .json)
OUT="$OUT_DIR/res_${STEM}_${START}.txt"
echo "[$(date +%T)] $STEM points [$START, $STOP) -> $OUT on $(hostname)"

# Unlike normgrid.sbatch, a nonzero exit here is not an expected/benign
# outcome (every point's verdict, safe or unsafe, is recorded by
# run_range's crash-recovery loop before it returns) -- so this is let to
# fail loudly under set -e rather than warned-and-continued.
${RUN[@]+"${RUN[@]}"} "$PY" "$BOXSEARCH" run --spec "$SPEC" --start "$START" --stop "$STOP" --out "$OUT"
