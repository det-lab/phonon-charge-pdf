# 0025. A dense 2D sweep, not a bisection, finds each PErecoil fit's own Ep/Eq floor

Status: Accepted
Date: 2026-12-14

## Context

A table built with a real `PErecoilFit` (adr/0002, adr/0012) is normalized over a fixed
Ep/Eq region shared by every fit of a band (e.g. the analysis ROI Ep 2.5-350 / Eq
0.75-200). But each fit's own `[valid_min, valid_max]` (adr/0016) differs by detector, and
`Ppq_compiled`'s region check only validates a mode's own located position -- not the
+/-8 sigma integration window built around it (`integrate_Ppq_continuous`,
`src/Ppq_fort_s.f90`; see `python/Ppq_py.py`'s `integrate_inspect`, the pure-Python
reference for the same window). If even one node of that window falls outside
`valid_min`/`valid_max`, the whole window's trapezoid sum goes quietly NaN there, and that
NaN propagates up through the region integral. So the *true* floor on Ep/Eq for a given
fit is not `valid_min` itself -- it's wherever the resolution-smeared window first clears
it, which is detector-specific and not derivable from `valid_min` by any closed-form
margin.

The natural first approach is a bisection: for a candidate Ep, bisect on Eq to find the
smallest safe value, then bisect back on Ep at that Eq, alternating to convergence. This
was tried (scratchpad, not committed) and found to give wrong answers for two detectors
(413_ER_Cf, 426_ER_Cf): at a fixed Ep near the eventual floor, the located peak's position
is not monotonic in Eq -- safe at Eq 1.5-4, unsafe at Eq 5-9 (the window dips just 0.009 keV
below `valid_min` there), safe again at Eq >= 9.84. A simple bisection assumes a single
safe/unsafe crossing and can converge on either side of an isolated unsafe pocket,
silently reporting a far looser (or tighter) floor than the true one depending on which
side it happened to land on. This was confirmed directly, not inferred: bisecting at the
affected Ep landed on the far (Eq ~ 9.84) side for both detectors, giving eq_min values
6-7x every other detector's.

A dense grid is the fix: sample the whole (Ep, Eq) plane near threshold and take the
bounding box of every unsafe point found -- correct regardless of how jagged the true
boundary is, since it never assumes a single crossing. The remaining subtlety (found while
first writing `merge()`'s bounding-box logic) is that taking the max Ep and max Eq
independently over *every* unsafe point is too conservative in a self-defeating way: Eq
alone can be unsafe regardless of how large Ep is (ER's Y=1 ties Eq almost directly to
Erecoil, confirmed empirically this session -- raising Ep from 60 to 800 keV at fixed low
Eq barely moved the located peak), so a point like (Ep=150, Eq=1) is unsafe purely on Eq's
account. Once eq_min is correctly raised past 1, that point falls outside the declared box
and should stop inflating ep_min -- but a naive `max(unsafe Ep)` still counts it, and
reports ep_min == the grid's own edge for every fit that has any such point, which is
every fit (confirmed: this was the very first symptom caught, before the two-stage fix).
`boxsearch.merge()` instead resolves eq_min first (the tighter constraint, by the same Eq
dominance) by finding the highest Eq value whose column is unsafe even at the grid's own
far edge in Ep, then computes ep_min only from the surviving (Eq >= eq_min) columns.

Isolating each check was itself load-bearing, not incidental: an unsafe point's peak
location check ends in `normgrid.fatal()` (`os._exit`, adr/0017, uncatchable by design --
nothing should retry its way past "this fit doesn't cover what's needed"). A dense sweep
needs many thousands of these per fit, so each one has to run in a subprocess that can die
without taking the rest of the sweep with it. `normgrid.py`'s own `run_range`/`_worker`
(a subprocess-relaunch loop that already exists for exactly this pattern, built for
`GLConvergenceError`) is the proven mechanism; `boxsearch.py`'s version of it is simpler in
one respect -- there, a crash is ambiguous (did the quadrature fail, or is the point
genuinely bad?) and worth a `--retry-failed` escape hatch; here a crash unambiguously means
unsafe, so there is nothing to retry.

A first attempt at running this search locally (16 workers, `ThreadPoolExecutor` around
many `subprocess.run` calls) produced results that were *wrong*, not just slow: under CPU
contention from unrelated processes on a shared machine, individual checks that are
genuinely safe came back as spurious `OutOfBoxError` failures, which then fed the
grid-widening retry logic into chasing a phantom unsafe region tens of keV past where the
real boundary was (confirmed directly: a point the sweep reported unsafe at high
concurrency came back cleanly safe when re-checked alone). This is why the search belongs
on a cluster rather than a laptop: Alderaan's existing job-array convention
(`normgrid.sbatch`: one single-core array task per chunk, `OMP_NUM_THREADS=1`, no
within-task concurrency) sidesteps the problem entirely rather than needing a defensive
re-verification pass -- the correctness bug was in sharing cores, not in the search
algorithm.

## Decision

Add `python/cli/boxsearch.py`, mirroring `normgrid.py`'s own `make-spec`/`chunks`/`run`/
`merge` pipeline shape:

1. **`make-spec`**: for a band and a set of registry fits (default: every fit of that
   band, via `erecoil_fit.list_fits()` -- so re-running this after the fits change needs
   no edits, just a re-run), write a uniform (Ep, Eq) grid per fit from `--grid-min` up to
   `max(--grid-max, --grid-span * fit.valid_min)` -- small-`valid_min` fits get less
   headroom automatically, and the floor is cheap insurance for the rest.
2. **`chunks`/`run`**: identical shape to `normgrid.py`'s, but the worker checks each
   (fit, Ep, Eq) point against every corner of the band's resolution box
   (`normgrid.default_box`, `normgrid.BAND_AXES`) via `Ppq_inspect_NR`/`Ppq_inspect_ER`
   (`python/Ppq_py.py` -- pure Python/numpy/scipy, no Fortran dependency, honoring the
   explicit preference not to add one to this search). `--corners full` (the default) is
   every independent axis-extreme combination (2**6 for ER, 2**7 for NR); `--corners
   reduced` collapses `p0`/`dp` and `q0`/`dq` to just their tight-tight/loose-loose pairs
   (a 4x speedup spot-checked against `full` for several ER fits this session, where the
   two mixed corners never bound) -- gated to ER only, since it has not been checked for
   NR.
3. **`merge`**: the two-stage bounding-box algorithm above, returning
   `{fit_name: {ep_min, eq_min, valid_min, valid_max, grid_hi, n_points, n_unsafe,
   hit_grid_edge}}`. `hit_grid_edge` (the search window itself was too small for this fit)
   replaces the fragile heuristic tried first (flagging *any* unsafe point with a large Ep
   or Eq, which misfires for exactly the same Eq-regardless-of-Ep reason above) with a
   direct check: is the grid's own far corner, or the eq_min/ep_min just computed, still at
   the grid's edge.

`table_building/slurm/boxsearch.sbatch` + `submit_boxsearch.sh` wrap this the same way
`normgrid.sbatch` + `submit_alderaan.sh` wrap table building, down to the same
`PDF_SIF`/`PDF_NATIVE`/`OMP_NUM_THREADS=1` conventions -- `boxsearch.py` needing no Fortran
library at all makes `PDF_NATIVE=1` lighter here (no `lib/` build required, just
numpy/scipy), but the container path is kept for consistency with the rest of this
project's cluster tooling.

## Consequences

- **ep_min/eq_min are empirical per-fit floors, not a closed-form function of
  `valid_min`.** The ratio to `valid_min` varies by detector (confirmed: most of the 28
  ER fits land near 1.1-1.4x `valid_min` in `eq_min`, a few further out) -- there is no
  shortcut that skips the sweep for a newly refit detector.
- **This tool is reusable, by design.** The explicit reason for building it as a CLI
  subcommand pipeline plus Slurm templates, rather than a one-off script, is that a fit
  refit (a new `adr/0019`/`adr/0020`-style bump/line addition, a recalibration) is expected
  to recur, and `make-spec --fits` with no arguments re-derives everything from whatever is
  currently in `python/erecoil_fits/` with no code change.
- **Resolving Eq before Ep in `merge()` is a real asymmetry, not an arbitrary tie-break.**
  It follows directly from Eq's empirically dominant constraint for ER (Y=1 ties it almost
  directly to Erecoil); this has not been re-derived for NR, where Eq tracks Erecoil only
  after the yield model's own Ep-dependent Luke-phonon correction, so `merge()`'s ordering
  should be re-examined before trusting it for NR without a similar check.
- `--corners reduced` is explicitly not the default and explicitly gated to ER for the same
  reason: it encodes an empirical finding (which corners bind) that has not been re-derived
  for NR, and the brute-force `full` corner set is cheap enough on a real cluster (an
  Alderaan array task gets a dedicated core, unlike the contended laptop run above) that
  there is little reason to reach for the shortcut by default.
- New tests: `test/python/test_boxsearch.py` -- grid/index bookkeeping, corner counts for
  both bands, `merge`'s two-stage logic against hand-built synthetic safety grids
  (including the self-defeating naive-bounding-box case and a non-monotonic-in-Eq case
  mirroring the real 413_ER_Cf finding), and an end-to-end run against a real registry fit
  exercising `run_range`'s subprocess-relaunch loop against genuine `OutOfBoxError` crashes.
