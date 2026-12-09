module Ppq_fort_m
  !! TODO: Add comment for FORD describing the module's purpose
  use iso_c_binding, only : c_double, c_int
  implicit none

  interface

  pure module subroutine Ppq_vector_NR(Ep_arr, Eq_arr, n, k, Z, F0, eps, V, p0, p10, q0, q10, &
      table_handle, res_arr) bind(c, name="Ppq_vector_NR")
    !! Ppq_NR evaluated at n (Ep, Eq) points via do concurrent, which compiles to
    !! genuine multi-threaded parallelism under ifx/flang but runs serially under
    !! gfortran. Measured at roughly 6 microseconds per point under ifx/flang (18
    !! threads, x86 emulation, over a representative grid); gfortran builds run this
    !! loop serially and are roughly 25x slower.
    !!
    !! table_handle: 0 for the closed-form PErecoil_NR spectrum, or a handle
    !! returned by PErecoil_fit_register for a fitted one -- an
    !! explicit argument of this call, not ambient state, so two callers
    !! with different fits (e.g. a joint Cf + Ba fit's two Ppq_compiled
    !! instances) can't interfere with each other, under any concurrency
    !! pattern. See adr/0003-per-instance-perecoil-tables.md and
    !! adr/0012-perecoil-handles-register-a-fit-not-a-table.md.
    integer(c_int), value :: n
    real(c_double), intent(in) :: Ep_arr(n), Eq_arr(n)
    real(c_double), value :: k, Z, F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double), intent(out) :: res_arr(n)
  end subroutine Ppq_vector_NR

  pure module subroutine Ppq_vector_ER(Ep_arr, Eq_arr, n, F0, eps, V, p0, p10, q0, q10, &
      table_handle, res_arr) bind(c, name="Ppq_vector_ER")
    !! Same as Ppq_vector_NR but for Ppq_ER.
    integer(c_int), value :: n
    real(c_double), intent(in) :: Ep_arr(n), Eq_arr(n)
    real(c_double), value :: F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double), intent(out) :: res_arr(n)
  end subroutine Ppq_vector_ER

  pure module function Ppq_NR(Ep, Eq, k, Z, F0, eps, V, p0, p10, q0, q10, table_handle) &
      result(res) bind(c, name="Ppq_NR")
    !! The nuclear-recoil band probability density at one (Ep, Eq) point. Integrates
    !! over a window placed around the located peak(s) of the Erecoil integrand
    !! rather than sampling the full physical range, since the ridge location/width
    !! is already known exactly (see Ppq_region_NR).
    !!
    !! table_handle: see Ppq_vector_NR's own comment -- this takes it only
    !! because Ppq_vector_NR's per-point loop calls this and must forward
    !! it, not because this is meant to be called directly with a table in
    !! mind.
    real(c_double), value :: Ep, Eq, k, Z, F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double) :: res
  end function Ppq_NR

  pure module function Ppq_ER(Ep, Eq, F0, eps, V, p0, p10, q0, q10, table_handle) &
      result(res) bind(c, name="Ppq_ER")
    !! Same as Ppq_NR but for the electron-recoil band (Y=1).
    real(c_double), value :: Ep, Eq, F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double) :: res
  end function Ppq_ER

  pure module function Y(Erecoil, k, Z) result(res) bind(c, name="Y")
    !! the ionization yield, using the Lindhard model
    !! Y(Erecoil) = k*g(eps_L) / (1 + k*g(eps_L)), with
    !! eps_L = 11.5*Erecoil*Z**(-7/3) and g(eps_L) = 3*eps_L**0.15 + 0.7*eps_L**0.29 + eps_L
    real(c_double), value :: Erecoil, k, Z
    real(c_double) :: res
  end function Y

  pure module function sigp(Ep, eps, V, p0, p10) result(res) bind(c, name="sigp")
    !! phonon sensor resolution
    real(c_double), value :: Ep, eps, V, p0, p10
    real(c_double) :: res
  end function sigp

  pure module function sigq(Eq, q0, q10) result(res) bind(c, name="sigq")
    !! charge sensor resolution
    real(c_double), value :: Eq, q0, q10
    real(c_double) :: res
  end function sigq

  pure module function PErecoil_NR(Erecoil) result(res) bind(c, name="PErecoil_NR")
    !! the Erecoil (energy) distribution of neutrons
    real(c_double), value :: Erecoil
    real(c_double) :: res
  end function PErecoil_NR

  pure module function PErecoil_ER(Erecoil) result(res) bind(c, name="PErecoil_ER")
    !! the Erecoil (energy) distribution of gamma events/electron recoils
    real(c_double), value :: Erecoil
    real(c_double) :: res
  end function PErecoil_ER

  module function PErecoil_fit_register(a, b, n, C, x_on, w_on, x0_off, w0_off, &
      e_line, w_line, bump_amplitude, bump_onset, bump_offset, bump_edge_width, &
      bump_decay_1, bump_decay_2, bump_decay_mix, gauss_amplitude, gauss_mu, gauss_sigma, &
      valid_min, valid_max) result(handle) &
      bind(c, name="PErecoil_fit_register")
    !! Register a fitted true-recoil-energy spectrum and get back a
    !! **handle** -- that's `handle`, this function's *return value*
    !! (`result(handle)` above), not any of the listed arguments.
    !! Pass the returned handle, in place of `0` (which always means the
    !! closed-form spectrum instead), to Ppq_NR/ER, Ppq_vector_NR/ER, or
    !! Ppq_region_NR/ER(_with_error) to evaluate against this fit.
    !!
    !! One generic entry point for every curated combination this library
    !! supports (adr/0018-composable-perecoil-terms-and-delta-line.md,
    !! adr/0019's own bump term, adr/0020's own Gaussian line), replacing
    !! the separate PErecoil_fit_register/PErecoil_turnon_fit_register
    !! pair adr/0016 introduced -- deliberately still a *small, curated*
    !! vocabulary, not an arbitrary user-specified function (adr/0012):
    !! every piece is independently vetted and globally smooth (erf
    !! included -- smooth and bounded everywhere), and a delta line is
    !! handled by exact collapse (see PpqCondN), never as an ordinary
    !! density value. The full spectrum:
    !!
    !! `density(Erecoil) = turnon(Erecoil) * (sum(a(i)*exp(-Erecoil/b(i)), i=1..n)`
    !! `                                       + C * turnoff(Erecoil))`
    !! `                    + bump(Erecoil) + gauss_line(Erecoil)`
    !! `                    + w_line * delta(Erecoil - e_line)`
    !!
    !! where `turnon(x) = 0.5*(1 + erf((x-x_on)/w_on))` if `w_on > 0`,
    !! else 1 (no turn-on); `turnoff(x) = 0.5*(1 - erf((x-x0_off)/w0_off))`
    !! if `w0_off > 0`, else 1 (no turn-off); the delta term is included
    !! if `w_line > 0`, else omitted; `bump(x)` (adr/0019) is included if
    !! `bump_amplitude > 0`, else omitted (see below), and is added outside
    !! any turn-on gating -- a bump models a feature at its own fixed
    !! energy, physically independent of a near-threshold trigger-
    !! efficiency ramp; `gauss_line(x)` (adr/0020) is included if
    !! `gauss_amplitude > 0`, else omitted (see below), likewise added
    !! outside any turn-on/turn-off gating. No separate boolean flags:
    !! each modifier/delta/bump/gauss_line is enabled by its own
    !! width/weight being positive, the same sentinel convention
    !! throughout, since a non-positive width or a zero-weight
    !! line/bump/gauss_line is never physically meaningful on its own --
    !! nothing is lost by using it as "disabled" instead of a fourth
    !! argument per toggle.
    !!
    !! Arguments, concretely:
    !!
    !! - `n`: number of exponential terms, i.e. `size(a) == size(b)`
    !!   (0 is fine: no exponential terms at all, e.g. a pure
    !!   turnoff-const-plus-delta spectrum).
    !! - `a(n)`, `b(n)`: each exponential term's amplitude and decay
    !!   length (keV).
    !! - `C`: the constant floor (0 if unused).
    !! - `x_on`, `w_on`: turn-on location/width -- `w_on <= 0` disables it.
    !!   A **non-zero `C` with no turn-off is never registered** at the
    !!   Python layer (erecoil_fit.PErecoilFit's own construction-time
    !!   guardrail): an unconditionally flat floor is exactly the
    !!   never-decays case adr/0013's Cf ER step-floor investigation (and
    !!   this record) exist to avoid -- the compiled quadrature's own
    !!   adaptive window expansion would chase it indefinitely. `C == 0`
    !!   needs no turn-off (a zero term contributes nothing regardless).
    !! - `x0_off`, `w0_off`: turn-off location/width, multiplying `C`
    !!   only (not the exponential terms) -- `w0_off <= 0` disables it.
    !! - `e_line`, `w_line`: a monoenergetic line's energy (keV) and its
    !!   **already-normalized** probability weight -- `w_line <= 0`
    !!   disables it (no delta line). Not an ordinary density term: see
    !!   PpqCondN and this record's own exact-collapse derivation.
    !! - `bump_amplitude`, `bump_onset`, `bump_offset`, `bump_edge_width`,
    !!   `bump_decay_1`, `bump_decay_2`, `bump_decay_mix` (adr/0019): an
    !!   erf-windowed two-exponential "bump" --
    !!   `bump_amplitude * (erf((x-bump_onset)/bump_edge_width) -`
    !!   `erf((x-bump_offset)/bump_edge_width)) *`
    !!   `(bump_decay_mix*exp(-(x-bump_offset)/bump_decay_1) +`
    !!   `(1-bump_decay_mix)*exp(-(x-bump_offset)/bump_decay_2))` --
    !!   `bump_amplitude <= 0` disables it (no bump; the other six are then
    !!   unused). Unlike the delta line, this is a genuinely continuous
    !!   term, evaluated by the ordinary quadrature machinery (eval_fit),
    !!   never an exact collapse. Ported from Cf-252 ER's own bump+step-
    !!   floor family -- see the Python-side fit module's own docstring.
    !! - `gauss_amplitude`, `gauss_mu`, `gauss_sigma` (adr/0020): a
    !!   Gaussian line -- `gauss_amplitude * exp(-0.5*((x-gauss_mu)/`
    !!   `gauss_sigma)**2)` -- `gauss_amplitude <= 0` disables it (no
    !!   Gaussian line; `gauss_mu`/`gauss_sigma` are then unused). Like the
    !!   bump, a genuinely continuous term through the ordinary quadrature
    !!   machinery, never an exact collapse. Ported from Ba-133 ER's own
    !!   bump+line family -- a real, resolution-broadened gamma line
    !!   (distinct from `e_line`/`w_line`'s own exact-delta mechanism, used
    !!   for a line narrow enough to be treated as exactly monoenergetic).
    !! - `valid_min`, `valid_max`: the Erecoil range (keV) this fit is
    !!   actually trustworthy over (adr/0016-perecoil-valid-region-and-
    !!   turnon-family.md) -- pass `0.0d0`, `huge(1.0d0)` for "valid
    !!   everywhere this family stays smooth" (every fit registered
    !!   before this record existed behaved this way). Evaluating this
    !!   fit (via Ppq_NR/ER, Ppq_vector_NR/ER, or Ppq_region_NR/ER) at any
    !!   Erecoil >= 0 outside `[valid_min, valid_max]` returns a quiet
    !!   NaN -- the same "invalid input surfaces as NaN, not a crash"
    !!   convention `Ppq_region_NR/ER_with_error` already uses for a
    !!   failed Gauss-Legendre doubling. This protects a caller using
    !!   this library directly from Fortran the same way
    !!   `erecoil_fit.PErecoilFit.__call__`'s own `valid_min`/`valid_max`
    !!   check already protects a Python one -- nobody hand-types these
    !!   either in practice; they come from the same fit the rest of this
    !!   call's arguments do (`erecoil_fit.PErecoilFit.valid_min`/
    !!   `.valid_max`, already resolved to concrete numbers by the
    !!   Python-side fit module's own defaults). A delta's own `e_line` is
    !!   checked against `[valid_min, valid_max]` by the Python layer at
    !!   construction time instead, not here -- it is a known, fixed
    !!   constant, never an adaptively *located* mode, so it does not need
    !!   `integrate_Ppq`'s own runtime `error stop` guard the way an
    !!   accepted continuous mode does.
    !!
    !! Nobody hand-types any of this in practice -- it comes from a
    !! weighted least-squares fit to real calibration data (`e_line` is
    !! the one exception: a known, fixed nuclear transition energy, never
    !! fit), checked against the data it was fit to (a Kolmogorov-Smirnov
    !! test against the real, unbinned events is the recommended check --
    !! see the Python-side fit module). Called directly from Fortran,
    !! though, the plain family looks like:
    !!
    !! ```fortran
    !! use iso_c_binding, only: c_double, c_int
    !! use Ppq_fort_m, only: PErecoil_fit_register, Ppq_NR
    !! integer(c_int) :: handle
    !! real(c_double) :: a(n), b(n), C, density
    !! ! ... a, b, C come from a weighted fit to real calibration data ...
    !! handle = PErecoil_fit_register(a, b, n, C, 0.0d0, 0.0d0, 0.0d0, 0.0d0, &
    !!                                 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, &
    !!                                 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, &
    !!                                 0.0d0, huge(1.0d0))   ! the RESULT
    !! density = Ppq_NR(Ep, Eq, k, Z, F0, eps, V, p0, p10, q0, q10, handle)
    !! ```
    !!
    !! The only non-pure procedure in this file: copies its arguments into
    !! a new, append-only registry slot (never overwriting one an earlier
    !! caller already holds a handle to -- see adr/0003-per-instance-
    !! perecoil-tables.md), fixed capacity, not grown by reallocation.
    !! Call once per fit a Ppq_compiled/Ppq_densities registers at
    !! construction.
    integer(c_int), value :: n
    real(c_double), intent(in) :: a(n), b(n)
    real(c_double), value :: C, x_on, w_on, x0_off, w0_off, e_line, w_line
    real(c_double), value :: bump_amplitude, bump_onset, bump_offset, bump_edge_width
    real(c_double), value :: bump_decay_1, bump_decay_2, bump_decay_mix
    real(c_double), value :: gauss_amplitude, gauss_mu, gauss_sigma
    real(c_double), value :: valid_min, valid_max
    integer(c_int) :: handle
  end function PErecoil_fit_register

  pure module function pq_given_Erecoil_NR(Erecoil, Ep, Eq, k, Z, F0, eps, V, p0, p10, q0, q10) result(res) bind(c, name="pq_given_Erecoil_NR")
    !! An internal bind(c) handle on the per-Erecoil N-integral piece of
    !! Ppq_NR, exposed only so test_PpqFort.py can cross-check it against
    !! Python at machine precision -- not a stable public API, no end
    !! user needs this.
    real(c_double), value :: Erecoil, Ep, Eq, k, Z, F0, eps, V, p0, p10, q0, q10
    real(c_double) :: res
  end function pq_given_Erecoil_NR

  pure module function pq_given_Erecoil_ER(Erecoil, Ep, Eq, F0, eps, V, p0, p10, q0, q10) result(res) bind(c, name="pq_given_Erecoil_ER")
    !! Same as pq_given_Erecoil_NR but for the ER band -- see its comment.
    real(c_double), value :: Erecoil, Ep, Eq, F0, eps, V, p0, p10, q0, q10
    real(c_double) :: res
  end function pq_given_Erecoil_ER

  pure module function Ppq_region_NR(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      k, Z, F0, eps, V, p0, p10, q0, q10, table_handle) result(res) bind(c, name="Ppq_region_NR")
    !! Integral of Ppq_NR over the rectangle [ep_min,ep_max] x [eq_min,eq_max],
    !! e.g. for normalizing a likelihood to its fit region.  Computed with
    !! a doubling-verified nested Gauss-Legendre quadrature: the ridge
    !! location/width machinery (ridge_eq_and_width in Ppq_fort_s.f90)
    !! already tells this exactly where the band is, so it needs far
    !! fewer points than a naive fixed grid for the same accuracy.
    !! epsrel/epsabs set how tightly two successive doubled quadrature
    !! orders (32 vs 64, 64 vs 128, 128 vs 256) must agree before the
    !! result is trusted: this stops refining once
    !! |result_2N - result_N| <= max(epsabs, epsrel*|result_2N|).  Returns
    !! NaN (not a value you can mistake for a real one), rather than an
    !! unverified number, if order 256 still hasn't converged -- the
    !! Python wrapper (_Ppq_fort_bindings.Ppq_region_NR) turns that into a
    !! catchable GLConvergenceError.  Parameter sets the model cannot
    !! evaluate (p10 < p0 or q10 < q0, which make the resolution variance
    !! negative at high energy; F0, eps, p0, q0, k, Z <= 0; empty region;
    !! NaN inputs) error-stop immediately instead of grinding -- that guard
    !! is a different, genuinely fatal case (a logic error in the caller),
    !! unlike ordinary non-convergence above.
    !!
    !! table_handle: see Ppq_vector_NR's own comment.
    real(c_double), value :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
    real(c_double), value :: k, Z, F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double) :: res
  end function Ppq_region_NR

  pure module function Ppq_region_ER(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      F0, eps, V, p0, p10, q0, q10, table_handle) result(res) bind(c, name="Ppq_region_ER")
    !! Same as Ppq_region_NR but for Ppq_ER (electron-recoil band, Y=1).
    real(c_double), value :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
    real(c_double), value :: F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double) :: res
  end function Ppq_region_ER

  pure module subroutine Ppq_region_NR_with_error(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      k, Z, F0, eps, V, p0, p10, q0, q10, table_handle, res, error_estimate) &
      bind(c, name="Ppq_region_NR_with_error")
    !! Same as Ppq_region_NR, plus the achieved Gauss-Legendre doubling
    !! residual in error_estimate: |result_2N - result_N| for whichever
    !! pair of successive orders (32/64, 64/128, 128/256) satisfied
    !! epsrel/epsabs (or, if none did, the 128/256 pair just before
    !! returning NaN) -- a numerical convergence diagnostic, in the same
    !! units as res, not a statistical uncertainty on the PErecoil model
    !! itself (a tabulated PErecoil's own calibration-statistics
    !! uncertainty is a separate question this says nothing about -- see
    !! erecoil_table.py). By design this should be far smaller than
    !! epsrel/epsabs asked for; a caller propagating it into e.g. a
    !! likelihood's error budget is checking that it's negligible, not
    !! normally expecting it to matter. A second, separate entry point
    !! (not an extra argument on Ppq_region_NR itself) so that function's
    !! existing bind(c) signature never changes. A subroutine, not a
    !! function: a pure FUNCTION's dummy arguments must all be
    !! intent(in)/value, unlike a pure SUBROUTINE (same reason
    !! PpqFort_version is a subroutine) -- res is this entry point's
    !! equivalent of Ppq_region_NR's own function result, just passed out
    !! as an ordinary argument instead.
    real(c_double), value :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
    real(c_double), value :: k, Z, F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double), intent(out) :: res, error_estimate
  end subroutine Ppq_region_NR_with_error

  pure module subroutine Ppq_region_ER_with_error(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      F0, eps, V, p0, p10, q0, q10, table_handle, res, error_estimate) &
      bind(c, name="Ppq_region_ER_with_error")
    !! Same as Ppq_region_NR_with_error but for Ppq_ER (electron-recoil
    !! band, Y=1) -- see that function's comment.
    real(c_double), value :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
    real(c_double), value :: F0, eps, V, p0, p10, q0, q10
    integer(c_int), value :: table_handle
    real(c_double), intent(out) :: res, error_estimate
  end subroutine Ppq_region_ER_with_error

  module subroutine PpqFort_set_threads(n) bind(c, name="PpqFort_set_threads")
    !! adr/0005-openmp-is-the-thread-layer.md: set the OpenMP thread count
    !! (omp_set_num_threads) used by every do concurrent loop this library
    !! runs from here on, in this process. A no-op under a build with no
    !! OpenMP (gfortran -- its do concurrent loops run serially regardless
    !! of this setting; see Ppq_vector_NR's own comment). n < 1 is also a
    !! no-op (OpenMP itself ignores it); there is no way to query whether
    !! this call had any effect other than calling PpqFort_get_threads
    !! after it.
    integer(c_int), value :: n
  end subroutine PpqFort_set_threads

  module subroutine PpqFort_get_threads(n) bind(c, name="PpqFort_get_threads")
    !! The thread count PpqFort_set_threads (or OMP_NUM_THREADS, or the
    !! OpenMP runtime's own default) currently governs do concurrent loops
    !! with, in this process -- 1 under a build with no OpenMP (gfortran).
    integer(c_int), intent(out) :: n
  end subroutine PpqFort_get_threads

  pure module subroutine PpqFort_version(major, minor, patch) bind(c, name="PpqFort_version")
    !! Report the package version: fpm.toml's version field, verbatim --
    !! see version.f90.inc (generated by scripts/generate_version_include.py,
    !! not committed; run it before building, same as every Dockerfile does).
    integer(c_int), intent(out) :: major, minor, patch
  end subroutine PpqFort_version

  end interface

  ! Package version (semver): version_major/minor/patch, generated from
  ! fpm.toml by scripts/generate_version_include.py.  Not hand-typed here
  ! any more -- that was two copies of the same number that had to be kept
  ! in sync by hand, and they drifted (v1.1.0 and v1.1.1 both shipped still
  ! reporting 1.1.0).
  include "version.f90.inc"

end module Ppq_fort_m
