# Decision records (ADRs)

This is a maintainer workflow, like [Profiling](PROFILING.md) -- not needed to use
`phonon_charge_pdf` for a fit or MCMC. See [Two ways to use this](two-ways.md) for that.

Significant technical decisions this project has made -- the kind where a later
maintainer could reasonably ask "why didn't we just do the obvious thing instead?" --
are recorded in `adr/` at the repo root, not under `docs/`. That's deliberate: `adr/`
sits outside mkdocs' `docs_dir`, so it's never part of this rendered site. These records
are for whoever is reading the source later, not for a user of the library.

Current records:

| record | status | subject |
|---|---|---|
| `0001-batched-fortran-quadrature.md` | Accepted | batched Fortran quadrature instead of per-point `scipy.integrate.quad` |
| `0002-normalization-tables-record-perecoil.md` | Accepted | normalization tables embed the PErecoil spectrum (closed form, or a fit's own family/coefficients) they were built with, checked against `Ppq_compiled`'s `PErecoil_fit_NR`/`ER` at construction |
| `0003-per-instance-perecoil-tables.md` | Accepted | PErecoil per instance, stateless handle argument, not process-global (joint Cf + Ba fits) |
| `0004-reject-data-outside-region.md` | Accepted | `Ppq_compiled` rejects events outside its region, naming the count, side and extreme value |
| `0005-openmp-is-the-thread-layer.md` | Accepted | `n_workers` defaults to 1; `set_threads()`/`get_threads()` for OpenMP |
| `0006-one-flat-parameter-dict.md` | Accepted | one flat parameter dict (`_band_view`) alongside the existing per-band keywords for every density/integral method; mixture/joint docs |
| `0007-runpath-origin.md` | Accepted | the shared library finds `libassert`/`libjulienne` itself |
| `0008-no-per-call-data-shipping.md` | Accepted | workers build their own `Ppq_compiled`; it refuses to be pickled and warns on unguarded scripts |
| `0009-convergence-errors-in-likelihoods.md` | Accepted | likelihoods let `GLConvergenceError` propagate, never `-inf`; its message carries the full parameter set; `MPIPool` aborts the whole job on a worker's uncaught exception |
| `0010-region-integral-precision-vs-dataset-size.md` | Proposed | a converged region integral's precision floor isn't checked against dataset size; the per-event term has no analog at all |
| `0011-recoil-spectrum-always-explicit.md` | Accepted | `generate_events`/`Ppq_py.py` gain a required, no-default `PErecoil_NR/ER` (any `PErecoilFit` or `PErecoilTable`), distinct from `Ppq_compiled`'s already-required, narrower `PErecoil_fit_NR/ER`; no silent Cf-252 default on either side |
| `0012-perecoil-handles-register-a-fit-not-a-table.md` | Accepted | a PErecoil handle registers a smooth, curated fit (sum of exponentials + constant), not an arbitrary table -- a table was found to reintroduce the precision floor 0010 measured |
| `0013-kde-table-with-bandwidth-margin-for-non-monotonic-spectra.md` | Superseded by `0019`, `0020` | proposed a KDE-table handle kind for recoil spectra (Ba-133's ER contamination bump) the curated fit family structurally cannot represent -- `0019`/`0020`'s composable bump/Gaussian-line terms represent that exact case without a table; its separate error-reporting proposal for `Ppq_NR`/`ER` remains open, not yet its own record |
| `0014-rebuild-commands-keep-perecoil-fit.md` | Accepted | a fit-based table's `perecoil` entry also records `fit_json_path`/`fit_json` (the build's own input, verbatim), so `rebuild_command` can emit `PERECOIL_FIT_JSON=` and a table stays rebuildable from itself; a new `normgrid.py export-fit-json` recovers the fit JSON from a table when the recorded path is missing or has drifted |
| `0016-perecoil-valid-region-and-turnon-family.md` | Accepted | `PErecoilFit` gains `valid_min`/`valid_max`, enforced on evaluation (Python `OutOfBoxError`, a quiet NaN for a transient Fortran probe, `error stop` for a genuinely accepted bad mode); a new curated turn-on family for Cf NR's near-threshold rise |
| `0017-uncatchable-for-structural-not-retry-fixable-failures.md` | Accepted | a failure meaning the analysis's own configuration doesn't cover what's needed should be uncatchable, not a Python exception -- reclassifies `OutOfBoxError`/`PriorNotCoveredError` under the same principle as `0016`'s `check_valid_region`, via a new `normgrid.fatal()`; the downstream raise/catch-site audit [issue #60](https://github.com/det-lab/phonon-charge-pdf/issues/60) tracked is complete and closed |
| `0018-composable-perecoil-terms-and-delta-line.md` | Accepted | a mandatory turn-off folded into the constant floor itself, no separate `const` term; one optional exact-collapse delta line (`e_line`/`w_line`) per fit; one generic `PErecoil_fit_register` replacing the plain/turnon pair; a dedicated 2D region pass for the delta, measured (not assumed) necessary |
| `0019-bump-term-for-perecoil.md` | Accepted | an erf-windowed two-exponential "bump" term for Cf-252 ER's own recoil spectrum, ported from ad hoc notebook code -- one more optional composable piece on `PErecoilFit`; `locate_modes`'s existing mode-finding needed no change, measured (not assumed) to already find the bump's own added peak correctly |
| `0020-gaussian-line-term-for-perecoil.md` | Accepted | a Gaussian-in-Erecoil line term for Ba-133 ER's own 4 line-carrying detectors, ported from ad hoc notebook code -- one more optional composable piece on `PErecoilFit`, distinct from `e_line`/`w_line`'s exact-collapse delta; `locate_modes` re-verified (not assumed to generalize from `0019`) against this narrower peak shape |
| `0021-perecoil-fit-registry-and-loader.md` | Accepted | a named, self-describing `PErecoilFit` registry (`python/erecoil_fits/`) plus `load_fit`/`PErecoilFit.from_identity`/`PErecoilTable.from_fit` -- one name resolves to one real fit object, usable unchanged for both the integration path and sampling, with no recompilation either way |
| `0022-resolution-calibration-line-energy-is-10.37-kev.md` | Accepted | `sigp`/`sigq`'s reference energy (what `p10`/`q10` are "sigma at") was a round `10` in both `Ppq_fort_s.f90` and `Ppq_py.py`; replaced with a named `calib_line_keV`/`CALIB_LINE_KEV` = 10.37, the Ba-133 calibration line's true energy -- a numerical, not cosmetic, change; every prior fit/table needs rebuilding against it |
| `0023-flat-toml-parameter-files.md` | Accepted | a flat TOML file (`python/params.py`'s `load_params`/`save_params`) for the ten scalar simulate/fit parameters `generate_events`/`Ppq_compiled`/`normgrid.py`'s `fixed=` already share by name -- one hand-editable, commentable file in place of each call site retyping the same numbers; the PErecoil band choice and `normgrid.py`'s own table-building spec stay separate on purpose |
| `0024-perecoil-fit-terms-and-readable-names.md` | Accepted | `PErecoilFit`'s five optional pieces become named, self-validating `Term` objects (`TurnOn`/`TurnOff`/`DeltaLine`/`Bump`/`GaussLine`) passed via `terms=[...]`, replacing 25 keyword parameters and `family=`'s redundant bookkeeping; `a`/`b`/`C` renamed to `amplitudes`/`decay_lengths`/`floor`; both on-disk JSON schemas and the Fortran ABI stay byte-for-bit unchanged |
| `0025-boxsearch-per-fit-ep-eq-floor.md` | Accepted | `python/cli/boxsearch.py`: a dense 2D (Ep, Eq) sweep, not a bisection (which was found to silently walk past a real non-monotonic unsafe pocket for two detectors), finds each PErecoil fit's own safe floor against the +/-8 sigma integration window's unvalidated edges; `merge()` resolves eq_min before ep_min so an Eq-regardless-of-Ep unsafe point cannot inflate ep_min to the grid's own edge |
| `0026-boxsearch-fork-isolation-on-linux.md` | Accepted | `boxsearch.py`'s `run_range` isolates a crashing point's check with `os.fork()` on Linux (cheap: no re-import) instead of relaunching a whole `_worker` subprocess, which dominated runtime in a fit's non-monotonic unsafe pockets where nearly every point crashes; macOS keeps the subprocess fallback (fork-after-GCD/Accelerate hazard) |

0002–0009 came out of building `MCMC_demo/` (a Cf fit + MCMC on Expanse) on 2026-11-09.
`0014`/`0015` are deliberately absent: both numbers were claimed independently by a
different branch (`adr/0014-rebuild-commands-keep-perecoil-fit`) that forked from the
same base commit; this project's own two were renumbered to `0016`/`0017` to clear the
collision rather than contest it, since the other branch already had an open issue
referencing its `0014`.
Wherever a record mentions `MCMC_demo/`, it means
[`nrFanoII_paper2022/MCMC_demo/`](https://github.com/villano-lab/nrFanoII_paper2022/tree/master/MCMC_demo),
the analysis repository that uses this library; it isn't part of this repository.
0010 came out of validating `Ppq_densities`/`generate_events` against a real tabulated
`PErecoil` on `feature/erecoil-table-pdf`; 0011 and 0012 came out of following up on
0010's own measurement, independently -- 0011 on making every spectrum choice explicit,
0012 on what representation is actually safe to register with the compiled quadrature.
0013 came out of finding a real recoil spectrum (Ba-133's ER band) that 0012's own
curated fit family cannot represent at all, and revisiting 0012's own table-vs-fit
measurement with that case in mind.

## Writing one

Read `adr/README.md` first -- it has the format and the one rule that matters: a record
is immutable once accepted. A later change of mind gets a new, numbered record that
supersedes the old one; it doesn't rewrite history by editing it in place.

Not every decision needs one -- see `adr/README.md`'s "When to write one" for where the
line is.
