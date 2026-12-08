# 0018. A mandatory turn-off, and an exact-collapse delta line for PErecoil

Status: Accepted
Date: 2026-12-08

## Context

A request came in for a monoenergetic-line (delta-function) component in the PErecoil
true-recoil-energy spectrum -- a detector calibration line at a known, fixed energy, on top
of an existing continuum, with the continuum itself needing a "flat background with a
turn-off" option. Three things shaped the design before any code was written:

1. **The delta collapses exactly, it doesn't need approximating.** The observable density
   is `P(Ep,Eq) = integral[ P(Ep,Eq|Erecoil) * P(Erecoil) dErecoil ]`. A delta term
   `w*delta(Erecoil - E_line)` in `P(Erecoil)` makes that integral collapse to
   `w * P(Ep,Eq|Erecoil=E_line)` -- one evaluation of the resolution-convolution piece
   alone, at a fixed point. That piece already existed: `PpqCondN`
   (`src/Ppq_fort_s.f90`, *"P(Ep,Eq|Erecoil): the 21-point Simpson N integral, without the
   recoil spectrum factor"*), used internally but never exposed for a registered fit's own
   line. No Gaussian-in-Erecoil approximation, mode-finding, or window-integration is needed
   for this term at all -- it is exact, not a convenient stand-in.
2. **A bare flat constant with no cutoff is a known footgun, not a hypothetical one.**
   `adr/0013`'s Cf ER step-floor investigation found exactly this: a non-vanishing floor
   makes the compiled quadrature's adaptive window expand indefinitely chasing it. Any new
   "flat background" capability needed to make that mistake structurally unavailable, not
   just discouraged in a docstring.
3. **Nothing here has shipped publicly.** The latest published tag is `v2.1.0`; everything
   in `erecoil_fit.py`/the Fortran registry at the time of this record is still unreleased,
   only on `feature/erecoil-table-pdf`. That made it safe to migrate the *existing* plain
   and turn-on families onto whatever new mechanism this needed, rather than build a third,
   parallel one just for the delta -- avoiding `adr/0012`'s own already-rejected path (an
   arbitrary, user-pluggable expression; its reasoning holds even more strongly for a delta,
   which isn't smooth and needs genuinely special handling, not more generality).

Three rounds of design redirect converged on a small, curated vocabulary rather than either
a one-off bespoke family or a fully general term system:
- A bare constant was rejected outright (never normalizable, and the exact footgun above).
- A separate `const` term always paired with a mandatory turn-off modifier was simplified
  one step further: since the two can never appear apart, the turn-off's own amplitude *is*
  the constant -- one atomic term, not two concepts that always travel together.
- Turn-on stays independent and optional, applying to the whole sum rather than per-term --
  mathematically identical to per-term application, since a scalar multiplier distributes
  over a sum, and simpler to reason about.

## Decision

1. **`PErecoilFit` gains a mandatory-turn-off guardrail.** `C != 0` now requires both
   `x0_off` and `w0_off` at construction (plain `ValueError` otherwise); `C == 0` needs
   neither, since a zero term contributes nothing regardless of any modifier. The
   turn-off itself is the amplitude-bearing step
   `C * 0.5*(1 - erf((Erecoil - x0_off)/w0_off))` -- there is no separate bare `const` term
   in the vocabulary at all, new or legacy: every existing fitting function in this module
   (`fit_sum_of_exponentials`, `fit_turnon_times_sum_of_exponentials`) now attaches a
   default turn-off (`_default_turnoff_at_edge`: centered at `2*erecoil_max`, width
   `0.1*erecoil_max`) to whatever it returns, regardless of whether its own fitted `C`
   happens to land on exactly `0.0` -- real calibration data essentially never does. That
   placement (ten widths past the fit's own `erecoil_max`) leaves every existing fit's own
   behavior within `[0, erecoil_max]` -- the only range any of this module's fitting
   functions actually fit against -- numerically indistinguishable from having no turn-off
   at all (`1 - erf(10) ~ 1e-45`), so this is a real resolution of the "does the plain
   family's bare constant get folded into a turn-off too" question this migration raised,
   not a silent default: yes, unconditionally, for every family, closing the same gap
   `adr/0013`/`0016` already found for one specific detector's background.
2. **One optional delta line per fit** (`e_line`, `w_line`), structurally separate from the
   term sum (it bypasses the continuous machinery entirely, per the exact-collapse argument
   above). `e_line` must be given with `w_line` (`ValueError` otherwise) and must fall
   inside `[valid_min, valid_max]` at construction (also a plain `ValueError`) -- `e_line`
   is a known, deliberately-chosen constant set once at registration, not adaptively
   *found* the way a continuous fit's peak is (`adr/0016`'s `check_valid_region`), so this
   is a construction-time sanity check, not that record's runtime `error stop`.
3. **Fortran: one generic registration, replacing the per-family ones.** Bind(c) procs
   can't take optional arguments, so "not present" is a non-positive sentinel
   (`w_on<=0`, `w0_off<=0`, `w_line<=0`) rather than a separate boolean flag -- none of
   these is ever physically meaningful at a non-positive value anyway. `PErecoil_fit_
   register` and `PErecoil_turnon_fit_register` collapse into one `PErecoil_fit_register`
   (`a, b, n, C, x_on, w_on, x0_off, w0_off, e_line, w_line, valid_min, valid_max`);
   `perecoil_fit_t` drops `is_turnon` for `x0_off`/`w0_off`/`e_line`/`w_line` fields, and
   `eval_fit` is unconditional (no more `is_turnon` branch) -- a real simplification, not
   just added generality. Safe as a breaking `bind(c)` change for the same reason as
   `adr/0012`/`0016`'s own version bumps: nothing at the current version has shipped.
4. **The delta's per-point contribution is added inside `integrate_Ppq` itself**, once:

   ```fortran
   res = <existing integrate_Ppq result, continuous part>
   if (pars%table_handle > 0) then
       associate (f => fit_registry(pars%table_handle))
           if (f%w_line > 0.0d0) res = res + f%w_line * PpqCondN(f%e_line, Ep, Eq, pars, is_ER)
       end associate
   end if
   ```

   `integrate_Ppq` was split into a thin wrapper (adds this once) calling a renamed
   `integrate_Ppq_continuous` (the original body, unchanged, with multiple early returns) --
   this one insertion point is inherited by every caller: `Ppq_NR`, `Ppq_ER`, and
   `gl_region_pass`'s own inner loop.
5. **The region integral needed real new code, not a free ride.** Whether `gl_region_pass`'s
   existing outer-Ep-GL-node windowing (sized from the continuum's own ridge width) already
   resolved a delta-carrying fit's narrow `(Ep,Eq)` peak was an open question, measured
   rather than assumed (`adr/0018_delta_region_integral_measurement.py`): it compares, per
   box, (a) `Ppq_region_NR` on a delta-carrying handle minus the same call on an otherwise-
   identical `w_line=0` handle, against (b) a direct 2D `scipy.dblquad` of
   `w_line * pq_N_integral(e_line, Ep, Eq, ...)` over the same box (`Ppq_py.py`'s own
   independent reference, never touching `gl_region_pass`). Measured result: **2-3%
   disagreement** across boxes centered on, near the edge of, and spanning many outer-node
   spacings around the line's own deterministic `(Ep0, Eq0)` -- well outside the requested
   `epsrel=1e-5`, confirming the existing machinery does *not* reliably capture the delta.
   (A box deliberately missing the line entirely showed a much larger *relative* number, but
   that is float noise from subtracting two independently-epsrel-converged quantities whose
   true difference is ~0, not a real signal -- the three boxes that do contain the line are
   the ones that matter here, and they agree with each other in direction and magnitude.)

   Built a dedicated `delta_region_pass`: a 2D Gauss-Legendre pass windowed in *both*
   directions (not just Eq, since the delta has no Ep ridge to sweep -- it is a single
   deterministic point, not a continuous curve) around `(Ep0, Eq0)` (`Eq0 = Y(e_line)*e_line`,
   `Ep0 = e_line*(1 + Y(e_line)*V/(1000*eps))`, the same mapping `build_ridge_table` already
   uses; widths from `sigp(Ep0)`/`sigq(Eq0)`, same `n_window_widths=8.0` convention as the
   continuum). `full_region_pass` wraps `gl_multi_segment_pass` plus this addition at the
   *same order* as the continuum pass, so `region_integral_gl`'s existing doubling/
   convergence ladder (32/64/128/256) verifies both parts together -- no second, separate
   convergence check needed. `region_integral_gl`'s four `gl_multi_segment_pass` calls now
   go through `full_region_pass` instead; `gl_region_pass`'s own inner loop switches from
   `integrate_Ppq` to `integrate_Ppq_continuous`, so the delta is never counted through the
   continuum's own coarse nodes at all -- confirmed necessary by a first attempt that counted
   it both ways and landed at ~2x the independent reference, not by inspection alone.
   Re-running the same measurement script against the fixed code (point 5's own gap closed)
   now agrees with the independent reference to ~1e-15 (machine precision) on every box that
   contains the line, and to its absolute floor (not a meaningful relative comparison) on the
   one box that doesn't.

## Consequences

- **Every existing fitting function's own output changes very slightly.** `fit_sum_of_
  exponentials`/`fit_turnon_times_sum_of_exponentials` now always carry a far-out turn-off
  (point 1 above); `narrow_fit`-style direct constructions with a non-zero `C` and no
  turn-off (found in `adr/0012_dp_scan_fit.py` and three fixtures in
  `test/python/test_normgrid.py`) needed one added. Measured, not assumed, to be
  negligible: all three existing test suites
  (`test/python/test_erecoil_fit.py`, `test_erecoil_table_fortran.py`, `test_normgrid.py`)
  pass with their existing tolerances unchanged, including checks that depend on the fitted
  shape (decay-length recovery, KS self-consistency, chi2/dof).
- `fortran_params`/`perecoil_identity()`/`sha256` all grow to carry `x0_off`/`w0_off`/
  `e_line`/`w_line`; `_load_erecoil_fit`/`normgrid.py`'s `_erecoil_handle_for`/
  `_perecoil_from_fit_json` updated to the new generic registration call and the wider
  JSON field set.
- **`check_fit_against_events`'s delta gap is resolved, as a follow-up to this record** (not
  in the original pass -- initially flagged, then fixed once it became clear the obvious fix
  doesn't work): a delta-carrying fit's own CDF jump at `e_line` cannot go through the
  classical one-sample KS test directly against the combined CDF. Confirmed by a direct
  sorted-rank derivation, not just observed: comparing a model CDF with a jump at `e_line`
  against a sample that itself concentrates mass there (exactly, for a self-consistent
  synthetic draw -- the correct comparison for this mechanism, since the delta's own
  zero-width assumption is a claim about the TRUE Erecoil, not a resolution-smeared
  reconstructed estimate) makes the classical `dminus`/`dplus` formula report at least the
  line's own full weight as the KS statistic, *regardless of whether the fit is otherwise
  correct* -- a genuine breakdown of the test's continuity assumption at a matching atom,
  not a tie-handling nuance. `check_fit_against_events` now splits into two checks instead
  of one combined statistic whenever `e_line` falls inside the events' own range: a classical
  KS test of the continuous background's own shape (using events away from `e_line`, where
  the test is valid again) and a binomial z-test of whether the observed fraction of events
  within a tiny epsilon of `e_line` matches the model's own predicted fraction. Returns
  whichever check has the worse p-value. `fit_turnoff_const_plus_delta` picked up the same
  KS-based distinct-local-optima tie-breaking `fit_turnon_times_sum_of_exponentials` already
  used (it was chi2-only before, specifically because this gap made KS meaningless for it) --
  gained a new required `erecoil_events` parameter as a result. New tests cover the
  self-consistent happy path and confirm the split actually rejects a wrong line weight and,
  separately, a wrong continuum shape, not just a tautological pass.
- **Fortran compilation verified both locally (syntax only) and via `Dockerfile_gfortran`.**
  Local `gfortran` (Homebrew GCC 16.2.0) compiles `Ppq_fort_m.f90`/`Ppq_fort_s.f90` cleanly
  under `-fsyntax-only`, but a full `fpm build`/`test` still hits a pre-existing, unrelated
  ABI mismatch in the `julienne` dependency on this toolchain (confirmed unrelated: it
  surfaces compiling `julienne_string_s.F90`, never a file this record touched). Built and
  tested instead via `Dockerfile_gfortran` (Ubuntu's gfortran 15, the project's documented
  build path): `fpm test`, `test/python/test_erecoil_fit.py`, `test_erecoil_table_fortran.py`
  (including a new per-point cross-check of a delta-carrying fit's `Ppq_NR` against an
  independently-computed exact-collapse reference built from `Ppq_py.py`'s
  `pq_N_integral`/`Nbar_NR`), and `test_normgrid.py` all pass.
- `test/python/test_erecoil_fit.py` gained direct tests for the mandatory-turn-off
  guardrail actually rejecting (and `C == 0` correctly not requiring one), the `e_line`/
  `w_line`-must-travel-together and `e_line`-outside-`[valid_min, valid_max]` construction
  checks, a round-trip fit via the new `fit_turnoff_const_plus_delta`, and that `__call__`
  evaluates only the continuous part (the delta has no density value of its own to return).
- `adr/0018_delta_region_integral_measurement.py` is kept as a real, runnable artifact of
  the measurement (same spirit as `adr/0012_dp_scan_fit.py`/`adr/0015_hdf5_crash_
  experiment.py`), not just a one-off throwaway script -- its printed verdict and the
  before/after Fortran change are both part of this record's own evidence.
