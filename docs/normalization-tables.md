# Computing new normalization tables: `python/cli/normgrid.py`

Even at ~1-2 s, computing the normalization integral at every MCMC step is out of the
question. But the region is fixed for a whole run and the integral is a very smooth
function of the physics parameters the MCMC varies, so `normgrid.py` evaluates it once on
a small tensor grid (one independent integral per grid point — a good fit for the OSG) and
interpolates it at tens of microseconds per step. Separate tables for the NR band
(`k, F0, V, p0, p10, q0, q10`) and the ER band (same, no `k`); `Z` and `eps` are fixed
inside a table and checked on every call.

## Design points

- **Axes.** `k`, `F0` (used *linearly* — the integral is smooth in F0 but not in log F0, so
  3 nodes give ~3e-9 where log F0 needs 9+), `V`, `p0`, `dp = p10 - p0`, `q0`,
  `dq = q10 - q0`. The resolution model (`sigp² = p0² + (p10² - p0²)(Ep/c)²` -- see
  [The resolution model](resolution-model.md) for what `c` and every term means) is only
  defined for `p10 >= p0` (likewise `q10 >= q0`), so a plain `(p0, p10)` or `(q0, q10)` box
  would
  contain unphysical corners (the `q0` and `q10` ranges overlap); `dp >= 0` and `dq >= 0`
  keep the box rectangular. Query the table with the physical `p10`/`q10`; it converts.
  `Ppq_region_NR`/`Ppq_region_ER` now error out in ~0.3 s on such inputs (and on
  `F0, eps, p0, q0, k, Z <= 0`, an empty region, or NaN) instead of grinding for minutes.
- **Interpolant.** Tensor-product Chebyshev series through Chebyshev–Lobatto nodes, built
  and evaluated with `numpy.polynomial.chebyshev` (`chebfit`/`chebval`; exact at the nodes,
  ~40 µs per lookup natively — about 0.1% of a 20,000-event likelihood evaluation). It
  **never extrapolates** — a query outside the table's box kills the process with
  `OutOfBoxError` (adr/0017: uncatchable, not a Python exception), so keep
  the MCMC prior inside the box (see [Fits and MCMC with the tables](#fits-and-mcmc-with-the-tables)
  below; default box: `k` 0.13–0.22, `F0` 1e-5–1 (ER: 0.01–0.4 -- wider than the ~0.2–0.3
  effective low-field electron-recoil Fano factor it brackets, since fits keep driving
  `F0_ER` low and landing on a tighter box's edge), `V` 2.7–3.3, `p0` 0.0128–0.1156 and
  `q0` 0.0474–0.4 (the ±4σ range of Gaussian priors centred on 0.0642 and 0.2372 with a 20%
  1σ width, `q0` capped at the maximum `q10`), `dp = p10-p0` 0.18–0.59 and `dq = q10-q0`
  0–0.353 (from `p10` 0.3–0.6, `q10` 0.2–0.4); for a different one, rebuild with `BOX=`,
  e.g. `BOX="V=2.5:4" sbatch table_building/slurm/build_table.job ...`, or change the defaults
  `DEFAULT_BOX`/`PDF_BOX_OVERRIDES`).
- **Node counts** (`RECOMMENDED_NODES`, from per-axis studies against directly computed
  held-out points; region-dependent): NR `k=8 F0=3 V=4 p0=4 dp=3 q0=16 dq=4` (73,728
  points); ER `F0=3 V=9 p0=4 dp=6 q0=11 dq=9` (64,152 points). The counts depend on the
  region: these are for the analysis ROI Ep 2.5–350 / Eq 0.75–200 (the earlier 2–200 /
  4–100 region needed far fewer, e.g. 5 nodes in `q0`). `q0` is the hard axis for NR — its
  error falls only ~4x per two nodes — so check it with `validate`. At roughly 1–3 s per
  point on one core that is tens of core-hours. These target ~1e-7 worst-case error per
  axis, i.e. ~0.02 in the log-likelihood at 20,000 events (the error is
  `N_events x δN/N`). Always confirm with `validate` — the per-axis studies cannot see
  cross terms.

## Building a table by hand

```bash
# describe the grid (ep-range/eq-range and epsrel are required; nodes default to
# RECOMMENDED_NODES and the box to the one above -- a wrong region makes a table
# that looks fine and isn't)
python python/cli/normgrid.py make-spec --band NR --ep-range 2.5 350 --eq-range 0.75 200 --epsrel 1e-7 --out spec_NR.json
python python/cli/normgrid.py make-random-spec --band NR --n 200 --ep-range 2.5 350 --eq-range 0.75 200 --epsrel 1e-7 --out held_NR.json

# run it: on one machine, or as batch jobs (table_building/osg/normgrid.sub + table_building/osg/normgrid_job.sh are an HTCondor template)
python python/cli/normgrid.py chunks spec_NR.json --size 100        # "start stop" ranges, one per job
python python/cli/normgrid.py run --spec spec_NR.json --start 0 --stop 100 --out res_0.txt
python python/cli/normgrid.py run --spec held_NR.json --out res_held.txt

# combine into one HDF5 file and check it against the held-out points
python python/cli/normgrid.py merge --spec spec_NR.json --results 'res_*.txt' --out norm_NR.h5
python python/cli/normgrid.py validate --table norm_NR.h5 --heldout-spec held_NR.json --results res_held.txt

# what's actually in a table file: band, box, node counts, ep_range/eq_range, fixed
# Z/eps, epsrel/epsabs, the PErecoil spectrum it was built against (closed_form, or a
# fit's own detector/calibration_source/sha256), achieved error_estimate, and build
# provenance (library_version, git_commit, created, n_missing) -- as JSON
python python/cli/normgrid.py inspect norm_NR.h5
```

`inspect` reads only the file's attrs and node coordinates, never the (possibly large)
`values` array, and needs no Fortran library loaded -- unlike actually querying the table.
The same information is available from Python without the CLI as
`normgrid.NormInterpolator.describe("norm_NR.h5")`.

**On a Slurm cluster** use the **ifx (or flang) container, not gfortran** — gfortran runs
the band integrals ~25x slower — via `table_building/slurm/normgrid.sbatch`, a job-array template (one
single-core task per chunk of grid points; `OMP_NUM_THREADS=1` so an ifx build doesn't
oversubscribe cores; a header comment gives the exact `sbatch` and `merge`/`validate`
commands, and resubmitting the same array only redoes unfinished chunks). It runs the
container `$PDF_SIF` (default `/scratch/$USER/containers/pdf.sif`, as pulled by
`table_building/slurm/pull_container.job`), a `pdf.sif` built from `Dockerfile_intel` or `Dockerfile_llvm`
(see [Docker/Apptainer images](building-from-source.md#dockerapptainer-images)), or set
`PDF_NATIVE=1` to use a library you built on the cluster. `table_building/osg/` holds a similar HTCondor
template.

## One command for a whole table

How many nodes an axis needs depends on the fit region (the same box needed 5 nodes in
`q0` for Eq 4–100 and about 16 for Eq 0.75–200), so `table_building/slurm/build_table.sh` measures instead
of assuming. For a region it (1) evaluates 33 Chebyshev–Lobatto nodes along each axis at
three baseline points (`python/cli/normplan.py points`, about 700 integrals), (2) reads the
Chebyshev coefficients of each axis to find the fewest nodes whose truncation error is
below `TOL` (`python/cli/normplan.py analyze`; it stops with an error if an axis is not
resolved by 33 nodes, rather than guessing), (3) evaluates the resulting grid and a set of
held-out points, and (4) merges and validates, exiting with status 1 if the worst held-out
error exceeds `ACCEPT`:

```bash
sbatch table_building/slurm/build_table.job NR 2.5 350 0.75 200              # -> tables/norm_NR_ep2.5-350_eq0.75-200.h5
TOL=2.5e-8 sbatch table_building/slurm/build_table.job NR 2.5 350 0.75 200   # retry with more nodes; earlier results are reused
```

Each Slurm stage is `sbatch --wait table_building/slurm/normgrid.sbatch ...`, so `table_building/slurm/build_table.sh`
runs until the whole chain is done; `table_building/slurm/build_table.job` runs it as a single-core driver
job that waits in the queue like any other (the environment at submission, e.g. `TOL`, is
passed on). Every array is checked with `sacct` when it ends and a failed task stops the
chain (`sbatch --wait` exits 0 on Alderaan even when tasks fail). The container is
`PDF_SIF`, by default `/scratch/$USER/containers/pdf.sif` where `table_building/slurm/pull_container.job`
puts it. Options (`TOL`, `EPSREL`, `ACCEPT`, chunk sizes, `ACCOUNT`/`PARTITION`/`TIME`) are
documented in the script header. The one-axis-at-a-time study cannot see cross terms
between axes, which is why the held-out check is the gate.
`table_building/test/test_build_table.sh` runs the whole chain locally against a mock `sbatch` and
an analytic stand-in for the integrals.

`run` is resumable and crash-tolerant: a point whose quadrature can't certify
`epsrel=1e-7` raises `GLConvergenceError`, uncaught by design -- same net effect as the
Fortran `error stop` it replaced: this kills the process, so a supervisor records that
point as `nan` and restarts past it; re-run failures with a looser tolerance via
`run --retry-failed --epsrel 1e-6`. `merge` refuses to build a table with missing points.
The HDF5 file records the `ep_range`/`eq_range`, fixed parameters, library version and git
commit it was built with — rebuild if any of those change — plus, per grid point, the achieved
Gauss-Legendre doubling residual (`error_estimate`, from `Ppq_region_NR_with_error`/`ER_with_error`):
a numerical-convergence diagnostic, not a statistical uncertainty on the PErecoil model, recorded for
inspection only (by design it should be far smaller than `epsrel_used`, the tolerance that was
requested — nothing currently acts on it; see
[adr/0010](https://github.com/det-lab/phonon-charge-pdf/blob/main/adr/0010-region-integral-precision-vs-dataset-size.md)).
(`h5py` is in `environment.yaml`.) Then hand the tables to `Ppq_compiled`; nothing else in the fit changes:

```python
from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

# define the data region: must match what the tables were built for exactly
ep_range = (2.5, 350.0)
eq_range = (0.75, 200.0)

fit_pdf = pdf.Ppq_compiled(ep_range, eq_range, ep_data, eq_data,
                      PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER,
                      Ppq_table_NR="norm_NR.h5", Ppq_table_ER="norm_ER.h5")
# fit_pdf.Ppq_integral_NR(...) / fit_pdf.Ppq_integral_ER(...) now interpolate instead of integrating
```

**Published tables** are listed in `python/cli/table_registry.json` and can be passed by
name instead of a path: `python/cli/normtables.py` downloads them from
[Zenodo](https://doi.org/10.5281/zenodo.23048215) on first use, checks their SHA-256, and
caches them (`$PDF_TABLES_DIR`, else `~/.cache/phonon_charge_pdf`; the containers ship
with every registered table in `/app/tables`). `python python/cli/normtables.py list` shows
what is available.

**Building your own table for your own region/box?** Just pass its file path to
`Ppq_table_NR=`/`Ppq_table_ER=`, as above — `fetch()` (the registry/Zenodo/Pooch machinery)
only runs when the argument *isn't* an existing file, so a local `.h5` never touches it.
The registry is specifically for *this project's* own published, standard-region tables;
getting a table listed there (`normtables.py register`) means a PR against this repo's
`table_registry.json`, and `--doi` uploads to det-lab's own Zenodo record specifically
(`--url-base` works for any other host, but the registry entry itself still has to land in
this repo). There's no self-service way to register a table without that — if you're not
on this project, your own table stays a local (or self-hosted) file path, not a name.

## Tables built with a PErecoil fit

By default `normgrid.py` evaluates the region integral with the closed-form
PErecoil spectrum, same as always. If a band instead uses a fitted real
recoil spectrum (`erecoil_fit.py` -- a sum of exponentials plus a constant,
fit to real calibration data; **not** a raw table, `erecoil_table.py`: a
table was found to make the region integral untrustworthy in part of the
parameter space, see `adr/0012-perecoil-handles-register-a-fit-not-a-
table.md`), the normalization table built for it has to use the *same*
spectrum, or `Ppq_compiled` divides a density computed from one spectrum by
an integral computed from the other -- wrong, silently
(`adr/0002-normalization-tables-record-perecoil.md`). Pass
`--perecoil-fit-json` (a small JSON file: `a`, `b`, `C`, `erecoil_max`,
optional `family`/`detector`/`calibration_source`/`source`/`valid_min`/
`valid_max`; `x_on`/`w_on` are also required when `family` is
`turnon_times_sum_of_exponentials_plus_const` -- see
`normgrid._perecoil_from_fit_json`'s own docstring and
`adr/0016-perecoil-valid-region-and-turnon-family.md` for `valid_min`/
`valid_max`/the turn-on family. Four more pieces compose orthogonally on
top of either family, each independent and optional: `x0_off`/`w0_off` (a
turn-off gating `C` alone), `e_line`/`w_line` (a single monoenergetic
delta line), the seven `bump_...` fields (an erf-windowed
two-exponential "bump"), and the three `gauss_...` fields (a Gaussian
line) -- see `adr/0018-composable-perecoil-terms-and-delta-line.md`,
`adr/0019-bump-term-for-perecoil.md`, and
`adr/0020-gaussian-line-term-for-perecoil.md`) to both
`make-spec` and `make-random-spec`:

```bash
python python/cli/normgrid.py make-spec --band NR --ep-range 2.5 350 --eq-range 0.75 200 --epsrel 1e-7 \
    --perecoil-fit-json X17_NR_Cf_fit.json --out spec_NR.json
python python/cli/normgrid.py make-random-spec --band NR --n 200 --ep-range 2.5 350 --eq-range 0.75 200 --epsrel 1e-7 \
    --perecoil-fit-json X17_NR_Cf_fit.json --out held_NR.json
```

The spec (and the merged HDF5 table) embed that fit's own `(family, a, b,
C)` directly, not just a path to a file -- a worker needs nothing
file-based at all (it runs on whatever Slurm/OSG node picked up the chunk),
and the published table alone records what spectrum it assumed,
indefinitely. Then pass the *same* `PErecoilFit` to `Ppq_compiled`'s
`PErecoil_fit_NR`/`PErecoil_fit_ER` alongside `Ppq_table_NR`/`Ppq_table_ER`
-- construction raises `ValueError`, naming both, if they don't match.

This also bumped `normgrid.TABLE_FORMAT_VERSION` (2 -> 3): a table built
before this records no `perecoil` at all, and `NormInterpolator.from_hdf5`
now refuses anything older than the current version outright, with **no
migration path** -- rebuild it from scratch (`make-spec`/`run`/`merge`)
instead. A table rebuilt with the normal closed-form flow (no
`--perecoil-fit-json`) gets `perecoil={"kind": "closed_form"}` automatically,
with nothing extra to do. This includes the two tables already published to
Zenodo and listed in `table_registry.json`: they need a full rebuild and
re-publish, with the registry's `sha256` updated to match, before they're
usable from this version onward.

`--perecoil-fit-json` is for a brand-new fit's own raw, not-yet-normalized
coefficients. For one of this project's own already-fitted, already-
normalized detectors (`python/erecoil_fits/<detector>_<band>_<short
source tag>.json`, e.g. the 28 real Cf-252/Ba-133 ER refits from
`adr/0019`/`adr/0020`), call `erecoil_fit.load_fit("432_ER_Ba")` instead --
one name resolves to a real `PErecoilFit`, usable unchanged for
`--perecoil-fit-json`'s same integration path (`.fortran_params`) or, via
`erecoil_table.PErecoilTable.from_fit(fit)`, for sampling
(`event_generator.py`'s `PErecoil_NR`/`PErecoil_ER`) -- see
`adr/0021-perecoil-fit-registry-and-loader.md`.

## Finding a fit's own safe Ep/Eq floor: `python/cli/boxsearch.py`

A table's `ep_range`/`eq_range` is a shared box across every fit of a band, but each
`PErecoil` fit's own `valid_min`/`valid_max` (adr/0016) differs by detector, and
`Ppq_compiled`'s region check only validates a mode's own located position -- not the
+/-8 sigma integration window built around it, which can poke past `valid_min`/`valid_max`
at one node and turn the whole window's integral quietly `NaN` there (see
`adr/0025-boxsearch-per-fit-ep-eq-floor.md`). `boxsearch.py` finds each fit's actual safe
floor with the same `make-spec`/`chunks`/`run`/`merge` shape as `normgrid.py`:

```bash
python python/cli/boxsearch.py make-spec --band ER --out search_ER.json     # --fits defaults to every registry fit
python python/cli/boxsearch.py chunks search_ER.json --size 500
python python/cli/boxsearch.py run --spec search_ER.json --start 0 --stop 500 --out res_0.txt
python python/cli/boxsearch.py merge --spec search_ER.json --results 'res_*.txt' --out box_ranges_ER.json
```

`box_ranges_ER.json` maps each fit name to `{ep_min, eq_min, valid_min, valid_max,
grid_hi, n_points, n_unsafe, hit_grid_edge}` -- `ep_min`/`eq_min` is this fit's safe floor
(a dense sweep, not a bisection: a simple bisection was found to silently walk past a real
non-monotonic unsafe pocket for two detectors). `hit_grid_edge: true` means the search
window itself was too small for that fit; re-run it with a larger `--grid-max`/
`--grid-span` (or `GRID_MAX`/`GRID_SPAN` on the Slurm wrapper below). This is a reusable
tool, not a one-off: `--fits` with no arguments re-derives the search from whatever is
currently in `python/erecoil_fits/`, so re-run it whenever those fits change.

**On a Slurm cluster** use `table_building/slurm/submit_boxsearch.sh` (mirrors
`submit_alderaan.sh`'s `PDF_SIF`/`PDF_NATIVE`/account/partition conventions) -- unlike
table building, `boxsearch.py` is pure Python (`python/Ppq_py.py`, no Fortran bindings at
all), so `PDF_NATIVE=1` needs only a Python env with numpy/scipy, no compiled library.

### Current committed results and the adopted floor per calibration source

`table_building/specs/box_ranges_ER.json`/`box_ranges_NR.json` are the checked-in record
of the full-grid (`--corners full`, `GRID_MAX=40.0`) search run on Alderaan, covering every
registry fit as of 2026-12-15 -- re-run `boxsearch.py` and replace these files whenever
`python/erecoil_fits/` changes.

Each calibration source needs its own combination rule, because Cf-252 data is fit as an
NR/ER mixture while Ba-133 is ER-only (no `_NR_Ba` fits exist):

- **Ba (ER-only)**: use `box_ranges_ER.json`'s `*_ER_Ba` floor directly. `ep_min` ranges
  8.5-20.5 keV, `eq_min` 4.5-10.5 keV across the 14 Ba detectors (`436_ER_Ba` is the
  outlier at the top of both).
- **Cf (NR/ER mixture)**: the adopted floor per detector is
  `max(ep_min of *_ER_Cf, ep_min of *_NR_Cf)` (and the same for `eq_min`) -- the more
  restrictive of the two, since both likelihoods must be safe simultaneously. In practice
  this currently reduces to **just the ER floor**: every one of the 14 `*_NR_Cf` fits came
  back with `n_unsafe: 0` across its entire searched grid (`ep_min`/`eq_min` sitting at the
  grid's own lowest sampled point, `valid_min: 0.0`) -- the NR family's `TurnOn` term gates
  the density to zero below threshold by construction, so there's no separate
  "fit becomes untrustworthy" boundary for the +/-8 sigma window to run past the way ER's
  smooth exponential model has one a few keV above zero. So Cf's floor is `*_ER_Cf`'s
  `ep_min`/`eq_min` unchanged (3.5-11.5 keV / 1.5-5.5 keV across the 14 Cf detectors) --
  the `max(...)` rule is kept explicit here rather than hardcoding "use ER" because it is
  not guaranteed to stay non-binding after a future NR refit.

## Fits and MCMC with the tables

A table covers a fixed box of parameters and never extrapolates, so the rule for a fit or
an MCMC is the same: **keep every parameter inside the tables' box, with `p10 >= p0` and
`q10 >= q0`**. See [Fitting](fitting.md#the-parameter-box-step-2) for the full rules
(`prior_bounds`, `check_points()`, `table_bounds()`, `OutOfBoxError`/`PriorNotCoveredError`,
and the `dp`/`dq` reparameterization for an optimizer) and
[Using MCMC to get errors](mcmc.md) for the walkthrough that uses them with emcee instead —
both use the same flat `BOUNDS` shape, `F0_NR`/`F0_ER` for the one parameter that differs
per band.
