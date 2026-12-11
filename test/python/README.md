# Python tests

Everything in this directory validates the phonon-charge-pdf PDFs; the code
that *computes* the PDFs lives in `python/` at the repository root.  If
you're looking for how to *use* the library (a fit or MCMC), that's
`Ppq_compiled` in `python/Ppq_fort.py`; if you want simulated events instead, that's
`event_generator.py` in `python/event_generator.py`; if you want the pure-
Python reference implementation directly, that's `python/Ppq_py.py`; if you
want to check the goodness of fit of your own result, that's
`python/goodness_of_fit.py` (see the "Testing goodness of fit" docs page) --
these tests validate `Ppq_compiled`/`event_generator.py` against `Ppq_py.py`,
and `Ppq_py.py` against the raw, unnormalized Fortran PDF
(`python/internal/_Ppq_fort_bindings.py`, private), using
`goodness_of_fit.py`'s own chi-square machinery to do it; each test that
needs the raw PDF says why in a comment at its import.  Run all scripts from
the repository root; see the main README for expected timings and for how to
build `lib/libphonon_charge_pdf.so` first.

## How to run these (not pytest)

Every script in this directory is a standalone program, not a pytest test
suite: there is no `def test_*` anywhere here
(`grep -rl '^def test_' test/python/` returns nothing), and each one
reports its own PASS/FAIL lines and exits nonzero on failure. Run a script
the way its own docstring says --
usually `python test/python/<name>.py` from the repository root, sometimes
with `LD_LIBRARY_PATH=lib` or another prerequisite first (the compiled
library, `pip install -e ".[test]"`, `h5py`, ...) -- never
`pytest test/python/<name>.py` or `pytest test/python/`.

**Running one of these under pytest doesn't fail loudly -- it looks like
success while telling you nothing.** pytest imports the file to look for
tests; since the whole script body executes at import time (that's how
these report PASS/FAIL), pytest pays the script's *full* runtime as a
side effect -- a multi-minute multi-restart fit really runs, a build of the
Fortran library's bindings really happens -- and then, finding zero
`def test_*` functions, reports `no tests ran` with exit code 0. Nothing
in that output distinguishes "the script's own checks passed" from "the
script's own checks failed" from "the script's own checks never got
reached because an import blew up" -- the real PASS/FAIL lines, if the
script prints its own progress rather than staying silent until the end,
scroll by as ordinary collection noise, not as a result pytest reports on.
CI (`.github/workflows/build.yml`) invokes these scripts the same direct
way, e.g. `python test/python/test_PpqFort.py`.

## Test scripts

| Script | What it checks |
|--------|----------------|
| `test_PpqFort.py` | Fortran functions against the python reference implementation, one value at a time (machine-precision parity). |
| `test_PpqFort_vectorFuncs.py` | The vectorized `Ppq_vector_NR` / `Ppq_vector_ER` entry points. |
| `verify_sample_from_pdf.py` | Moments of the grid sampler used by the self-consistency tests. |
| `test_chisquare_ppqn.py` | Self-consistency: events sampled *from* the Fortran `Ppq_NR` follow `Ppq_NR`. |
| `test_chisquare_simulator_nr.py` | Physics: events from the independent NR simulator follow the Fortran `Ppq_NR`. |
| `test_chisquare_simulator_er.py` | Physics: events from the independent ER simulator follow the Fortran `Ppq_ER`. |
| `test_chisquare_simulator_nr_table.py` | Table-aware sibling of `test_chisquare_simulator_nr.py`: events sampled from a (synthetic, seeded-noise) tabulated `PErecoilTable` follow the Fortran `Ppq_NR`, when the compiled side's fit is built to track that same table closely -- also, incidentally, checks the fit tracks the table well enough for the two sides to agree. Synthetic rather than a real detector's table since `erecoil_tables/*.h5` is private collaboration data not published in this repo. |
| `test_erecoil_fit.py` | `python/erecoil_fit.py`'s fit families (`fit_sum_of_exponentials`, `fit_turnon_times_sum_of_exponentials`, `fit_turnoff_const_plus_delta`, `fit_sum_of_exponentials_plus_bump`) and `PErecoilFit`/`check_fit_against_events`/`load_fit`: pure Python/numpy/scipy, no Fortran needed. Regression-guards the positivity bug a plain bin-centers-only `curve_fit` check can miss. |
| `test_erecoil_table.py` | `python/erecoil_table.py`'s `PErecoilTable`: built from an HDF5 fixture table, reproduces the closed-form `PErecoil_NR` it was sampled from; a query past the table's range kills the process (`normgrid.fatal`, adr/0017), never extrapolates. Needs `h5py`. No Fortran needed. |
| `test_erecoil_table_integration.py` | `PErecoilTable` wired into `Ppq_py.py`'s integration path (`pq_given_Erecoil_NR/ER`, `integrate_inspect`'s `erecoil_bounds`): a table covering the needed range reproduces the closed-form result; a too-narrow table kills the process rather than silently truncating. Needs `h5py`. No Fortran needed. |
| `test_erecoil_table_fortran.py` | The fitted `PErecoil`'s Fortran port: `PErecoil_fit_register` -> `eval_fit`, via the handle-based registry (adr/0003, adr/0012), plus `Ppq_compiled`'s construction-time band-metadata check. |
| `test_generate_events_perecoil_required.py` | adr/0011: `generate_events()`'s `PErecoil_NR`/`PErecoil_ER` are required, no default -- omitting either raises `TypeError`, and `None` for a band `fraction_ER` says is actually used raises `TypeError` naming it; the returned DataFrame's `.attrs` carries each band's `perecoil_identity()` (`None` for a band not used). Pure Python, no Fortran needed. |
| `test_integrate_inspect_multimodal.py` | Regression: `integrate_inspect` merges overlapping padded peak ranges for multimodal integrands instead of double-counting or dropping one -- each case sums unit-normalized Gaussians, so the exact answer is the peak count. |
| `test_Ppq_compiled.py` | `Ppq_compiled`'s own core behavior: rejecting data outside the region (adr/0004) and accepting a flat params dict alongside per-band keywords (adr/0006). Needs the compiled Fortran library. |
| `test_rpath_origin.py` | adr/0007: the installed `libphonon_charge_pdf.so` has `RUNPATH $ORIGIN` and loads with no `LD_LIBRARY_PATH` set, on Linux (macOS's `@loader_path` equivalent is a separate, deferred item -- this just confirms the library still loads there). Must run after the library is installed to `lib/`. |
| `test_adr0005_openmp_threads.py` | adr/0005: `n_workers` defaults to 1 (not `os.cpu_count()`) in `Ppq_compiled`/`Ppq_densities`/`make_Ppq_densities_NR`/`ER`, and `phonon_charge_pdf.set_threads`/`get_threads` wrap the compiled `PpqFort_set_threads`/`get_threads` symbols. Needs the compiled Fortran library. |
| `test_adr0008_no_data_shipping.py` | adr/0008: `Ppq_compiled`/`Ppq_densities` refuse to pickle; a `Ppq_compiled`'s cost ordering/thread pool are computed once at construction and reused; constructing one from an unguarded multiprocessing script's top level warns. Needs the compiled Fortran library. |
| `test_region_integral.py` | The region-normalization integral (`Ppq_region_NR`/`Ppq_region_ER`) against nested `scipy.integrate.quad`, timing, the non-convergence safety net, and the fast error-out on invalid parameters (p10 < p0 etc.). |
| `test_normgrid.py` | The precomputed-table pipeline (`python/cli/normgrid.py`): interpolant exactness, no-extrapolation, crash-tolerant worker, HDF5 round trip. No Fortran needed. |
| `test_normplan.py` | The node-count planner (`python/cli/normplan.py`): study layout, the coefficient-tail criterion on functions of known smoothness, the study → analyze path with analytic stand-in evaluators, and that a rough axis stops the plan.  `table_building/test/test_build_table.sh` runs `table_building/slurm/build_table.sh` end to end against a mock `sbatch` (needs h5py). |
| `test_normtables.py` | Published tables fetched by name (`python/cli/normtables.py`): register/fetch round trip, hash verification, cache reuse, a bad-hash cached file is not trusted. Needs `pooch`. |
| `test_Ppq_fort_tables.py` | `Ppq_compiled`'s MCMC setup checks against tables: `prior_bounds` (shared and band-specific keys), `check_points`, `table_bounds`, and an unregistered table name. |
| `test_version.py` | The compiled library's reported version (`PpqFort_version()`) matches `fpm.toml`'s `version` field — the regression guard for `scripts/generate_version_include.py` (see the main README's fpm section). |
| `test_pip_packaging.py` | Runs against a `pip install -e ".[test]"` of this repository, before the Fortran library is built: `import phonon_charge_pdf` and `event_generator.py`'s functions work with no compiled library anywhere, and `Ppq_compiled` fails clearly at construction instead of silently succeeding. |

The two simulator tests are the strongest statement: the event generator
(`python/event_generator.py`, the public module -- see the main README's
"Generating simulated events" section) knows nothing about the PDF's
integrals — it draws Erecoil from the recoil spectrum, N from a truncated
normal, and applies the detector response — so agreement means the PDFs
describe the physics.

## Supporting modules

`chisquare_harness.py`/`band_breakpoints.py` used to live here, but the
machinery they held (equibin binning, expected counts by per-bin quadrature,
batched chi-square throws, `debug_bin`, and the band-specific breakpoints
that per-bin quadrature requires) is genuinely useful to anyone checking the
goodness of fit of their own result, not just this repo's own tests -- it's
now the public `python/goodness_of_fit.py` (see "Testing goodness of fit" in
the docs). These tests import it from there, the same way they import
`Ppq_fort`/`Ppq_py`.

| Module | Role |
|--------|------|
| `sample_from_pdf.py` | Grid-based sampling from an arbitrary PDF (lintsampler), used by the self-consistency tests. |
| `quad_breakpoints_demo.py` | Self-contained demonstration (no repo dependencies) of why adaptive quadrature silently misses narrow peaks and how `points=` fixes it. |
| `debug_bin_example.py` | Example driver for `goodness_of_fit.debug_bin`: point it at one (Ep, Eq) bin and a parameter set to see why that bin's expected count looks the way it does. |

## Integrating the PDF over bins

The expected count in a bin is the PDF integrated over the bin rectangle.
This is the subtlest part of the tests, because the band is a narrow ridge:
adaptive quadrature over a wide tail bin can sample only the flat ~zero
region, agree with itself that the integral is zero, and never subdivide
toward the peak — a silent wrong answer, not an error.

Suggested reading order:

1. `quad_breakpoints_demo.py` — run it and watch plain `quad` return ~0 for
   a narrow peak, then fix it with the `points=` argument.
2. `goodness_of_fit.make_ridge_breakpoints_NR`/`ER` — where the ridge is physically:
   the noiseless band centroid Erecoil → (Ep, Eq) from the yield model and
   Neganov-Luke amplification, inverted to give the most probable Eq at
   each Ep, plus the local band width setting the breakpoint window.
3. `goodness_of_fit.expected_counts_from_pdf` — the nested quadrature that
   requires those breakpoints (`inner_points_func`) and normalizes the
   per-bin integrals into expected counts.

## Debugging a single bin

When a bin's expected count comes out at 0 or suspiciously small, it isn't
automatically a quadrature bug: a wide tail bin can genuinely sit mostly (or
entirely) off the band, in which case a tiny expected count is the correct
answer. `goodness_of_fit.debug_bin(pdf_func, bin_rect, inner_points_func)`
tells the two cases apart by computing the same bin three independent ways:

- **naive** — nested quad with no breakpoints (what you'd get without
  `inner_points_func`; reproduces the missed-peak failure mode).
- **fixed** — nested quad with `inner_points_func`, exactly as
  `expected_counts_from_pdf` computes it.
- **grid_ref** — a brute-force fixed-grid Simpson integral, independent of
  quad's adaptive logic entirely.

It also prints where `inner_points_func`'s breakpoints land relative to the
bin at a few Ep values, flagging when all of them fall outside `[ymin,
ymax]` — a sign the ridge has drifted off the bin's Eq range there rather
than quad having missed anything.

If all three numbers agree, the small value is real (the bin is genuinely
mostly off the ridge). If `naive` disagrees with `fixed`/`grid_ref`, that's
the silent-miss failure from the "Integrating the PDF over bins" section
above, on this specific bin.

`debug_bin_example.py` is a ready-to-edit driver: set `BIN` and the
parameter dict to the case you're chasing and run

```
LD_LIBRARY_PATH=lib python test/python/debug_bin_example.py
```
