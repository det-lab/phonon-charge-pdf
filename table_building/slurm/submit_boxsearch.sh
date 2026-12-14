#!/bin/bash
# Submit the per-fit Ep/Eq safety search (python/cli/boxsearch.py) on
# math-alderaan: for every registry fit of a band (python/erecoil_fits/),
# how far down can Ep/Eq go before the resolution-smeared likelihood needs
# a recoil energy outside that fit's own valid region (see boxsearch.py's
# module docstring for why this is a dense 2D sweep, not a bisection).
#
#   ./table_building/slurm/submit_boxsearch.sh            # both bands
#   ./table_building/slurm/submit_boxsearch.sh ER         # one band only
#
# Unlike submit_alderaan.sh (which submits pre-built table_building/specs/
# spec_*.json), this writes its own search spec each time -- make-spec only
# reads each fit's valid_min, no integrals, so regenerating it is cheap and
# keeps the search spec in sync with whatever is in python/erecoil_fits/
# right now (re-run this whenever those fits change: it is the reason this
# tool exists as a reusable CLI instead of a one-off script).
#
# Re-running is safe and cheap: `boxsearch run` skips points already in the
# result files, so a resubmission only redoes unfinished chunks (use it
# after a time-limit kill or preemption).
#
# Options (environment, all optional): GRID_MAX, GRID_SPAN, GRID_STEP,
# ERECOIL_STEP, CORNERS (full|reduced; reduced is ER-only, see
# boxsearch.corners_for) -- passed straight to `boxsearch.py make-spec`.
# CHUNK (points per array task), THROTTLE (max concurrent array tasks),
# ACCOUNT/PARTITION/TIME as submit_alderaan.sh's. PDF_NATIVE=1 skips the
# container entirely (boxsearch.py is pure Python, no Fortran needed) --
# otherwise requires $PDF_SIF as normgrid.sbatch's.

set -euo pipefail
cd "$(dirname "$0")/../.."

ACCOUNT=${ACCOUNT:-dark-matter-salting}
PARTITION=${PARTITION:-math-alderaan-short}
TIME=${TIME:-01:00:00}
CHUNK=${CHUNK:-500}
THROTTLE=${THROTTLE:-200}

GRID_MAX=${GRID_MAX:-40.0}
GRID_SPAN=${GRID_SPAN:-4.0}
GRID_STEP=${GRID_STEP:-1.0}
ERECOIL_STEP=${ERECOIL_STEP:-0.02}
CORNERS=${CORNERS:-full}

if [[ "${PDF_NATIVE:-0}" != "1" ]]; then
    : "${PDF_SIF:=/scratch/$USER/containers/pdf.sif}"
    [[ -f "$PDF_SIF" ]] || { echo "no container at $PDF_SIF (set PDF_SIF, or PDF_NATIVE=1 for a local Python env)" >&2; exit 1; }
    export PDF_SIF
fi

mkdir -p logs results table_building/specs

submit() {   # submit SPEC CHUNK_SIZE
    local spec=$1 size=$2
    local n
    n=$(python3 python/cli/boxsearch.py chunks "$spec" --size "$size" | wc -l)
    echo -n "$(basename "$spec" .json): $n tasks -> "
    sbatch --account="$ACCOUNT" --partition="$PARTITION" --time="$TIME" \
           --array=0-$((n - 1))%"$THROTTLE" --job-name="bs_$(basename "$spec" .json)" \
           table_building/slurm/boxsearch.sbatch "$spec" "$size" results
}

BANDS=("$@")
[[ ${#BANDS[@]} -eq 0 ]] && BANDS=(NR ER)

for band in "${BANDS[@]}"; do
    spec="table_building/specs/boxsearch_${band}.json"
    python3 python/cli/boxsearch.py make-spec --band "$band" --grid-max "$GRID_MAX" \
        --grid-span "$GRID_SPAN" --grid-step "$GRID_STEP" --erecoil-step "$ERECOIL_STEP" \
        --corners "$CORNERS" --out "$spec"
    submit "$spec" "$CHUNK"
done

cat <<EOF

When the arrays finish (squeue -u \$USER), merge each band:

  for b in NR ER; do
    python3 python/cli/boxsearch.py merge --spec table_building/specs/boxsearch_\$b.json \\
        --results "results/res_boxsearch_\${b}_*.txt" --out box_ranges_\$b.json
  done

merge refuses to finish a fit with missing points (re-run those chunks) and
flags any fit whose "hit_grid_edge" is true in the output -- that fit's
unsafe region reached this search's own grid_max/grid_span, meaning the
search window was too small for it; re-run just that fit with a larger
GRID_MAX/GRID_SPAN (--fits lets make-spec target one fit at a time).
EOF
