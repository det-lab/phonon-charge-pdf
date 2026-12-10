submodule(Ppq_fort_m) Ppq_fort_s
  implicit none

  ! Number of composite Simpson 1/3 points for the N integral (must be
  ! odd).  If this changes, update the simps_w weights below to match:
  ! the pattern is 1, 4, 2, 4, ..., 2, 4, 1.  (Generating the weights
  ! from n_quad_N with a typed implied-do is F2018 that gfortran 15
  ! does not yet parse.)  21 points reproduce adaptive quadrature to
  ! ~1e-12; 15 points are ~25% faster at ~4e-5 relative error, too
  ! coarse for likelihood work.
  integer, parameter :: n_quad_N = 21

  ! Simpson 1/3 weights, matching n_quad_N
  real(c_double), parameter :: simps_w(n_quad_N) = &
      [1.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, &
       4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 2.0d0, 4.0d0, 1.0d0]

  ! Reference energy (keV) sigp/sigq's resolution formula is anchored to --
  ! p10/q10 are literally "sigma at this line": the Ba-133 calibration
  ! line's true energy, not the round "10" the name abbreviates (adr/0022).
  real(c_double), parameter :: calib_line_keV = 10.37d0

  ! Cap on the number of Erecoil sample points in any one integration piece.
  ! Protects against point-count blow-up when a window's step comes from
  ! a mode much narrower than the window it ends up in (e.g. after
  ! merging): 20,000 uniform points are denser than the old full-range
  ! 0.01 keV grid for any piece narrower than 200 keV.
  integer, parameter :: max_pts = 20000

  ! Lower edge of the Erecoil integration domain (keV)
  real(c_double), parameter :: erecoil_min = 1.0d-6

  ! Shortest decay length in the gamma recoil spectrum PErecoil_ER (keV); must
  ! stay in sync with PGb inside the PErecoil_ER module procedure.  The Erecoil
  ! sampling step is capped at a fraction of this scale when the
  ! integration window reaches down to the low-Erecoil spectrum spike.
  real(c_double), parameter :: PGb_scale = 0.169520023d0

  ! The Erecoil integrand can be multimodal (typically bimodal, usually
  ! dominated by the first, sharp peak).  Rather than assume dominance,
  ! every local maximum of the closed-form log-integrand gets its own
  ! integration window; overlapping windows are merged.
  integer, parameter :: max_modes = 4

  ! Fitted PErecoil registry (adr/0003-per-instance-perecoil-tables.md,
  ! adr/0012-perecoil-handles-register-a-fit-not-a-table.md): the fit is
  ! an explicit argument of evaluation (table_handle, carried inside
  ! detector_params_t below), not ambient global state -- a
  ! Ppq_compiled/Ppq_densities registers its own fit(s) once at
  ! construction (PErecoil_fit_register, the only non-pure procedure in
  ! this file) and passes its own handle on every call after that.
  ! Registration is append-only: it never overwrites a slot another
  ! instance is already holding a handle to, so two instances with
  ! different fits coexist in one process fine, including evaluated
  ! alternately (a joint Cf + Ba fit, say). handle 0 always means "use
  ! the closed-form PErecoil_NR_impl/ER_impl below", for both bands.
  !
  ! a/b/C describe a sum of exponentials plus a constant floor:
  !   density(Erecoil) = sum(a(i) * exp(-Erecoil/b(i))) + C.
  ! Deliberately a small, curated family rather than an arbitrary
  ! user-specified function: every term is globally smooth (no local
  ! structure at any scale, unlike a table built from real calibration
  ! data), which is what this library's quadrature actually needs --
  ! adr/0012 found that a table (even noise-free: smoothing the raw data
  ! only partly helped) introduces a parameter-dependent Gauss-Legendre
  ! precision floor near the phonon resolution model's degenerate edge
  ! (p10 -> p0) that this family is immune to, same as the closed form.
  ! Pre-normalized on the Python side, so no extra normalization constant
  ! is carried here.
  !
  ! Fixed capacity, not a reallocate-to-grow array: avoids any risk of a
  ! registration (slot fit_registry_count+1) invalidating another
  ! thread's in-progress read of an earlier, already-registered handle's
  ! arrays via reallocation. One Ppq_compiled/Ppq_densities instance per
  ! registered fit, so 256 is generous -- registration is still meant
  ! to happen at construction, before any concurrent evaluation begins,
  ! same requirement PErecoil_set_table_NR/ER used to document.
  integer(c_int), parameter :: max_perecoil_fits = 256
  ! x_on/w_on, x0_off/w0_off, e_line/w_line: the composable term
  ! vocabulary adr/0018 adds on top of the plain sum-of-exponentials-
  ! plus-floor shape, replacing the single is_turnon boolean adr/0016
  ! introduced -- each is independently enabled by its own width/weight
  ! being positive (w_on/w0_off/w_line <= 0 means "not present"), not a
  ! separate boolean flag per toggle (see PErecoil_fit_register's own
  ! comment in Ppq_fort_m.f90 for why that sentinel is safe: none of
  ! these is ever physically meaningful at a non-positive width/weight
  ! anyway). A plain fit's registration (every width/weight left at its
  ! default 0) never has to think about any of this.
  !   turnon:  multiplies the WHOLE sum(a*exp)+C*turnoff by
  !            0.5*(1+erf((x-x_on)/w_on)) -- adr/0016's near-threshold
  !            rising step, unchanged in meaning.
  !   turnoff: multiplies C alone by 0.5*(1-erf((x-x0_off)/w0_off)) --
  !            adr/0018's falling step, the same mechanism adr/0013's Cf
  !            ER step-floor investigation used, now in production. A
  !            non-zero C with no turn-off is never registered (enforced
  !            Python-side, erecoil_fit.PErecoilFit's constructor): an
  !            unconditionally flat floor is exactly the never-decays
  !            case that investigation exists to avoid.
  !   e_line/w_line: a monoenergetic line, handled by exact collapse
  !            (adr/0018), NOT as an ordinary density term -- see
  !            integrate_Ppq's own addition of
  !            w_line * PpqCondN(e_line, Ep, Eq, pars, is_ER) and this
  !            record's derivation of why that collapse is exact.
  !
  ! valid_min/valid_max: the Erecoil range this fit is actually
  ! trustworthy over (adr/0016) -- separate from whether the underlying
  ! family stays merely smooth, which is unconditional for every family
  ! here. PErecoil_NR_impl/ER_impl return a quiet NaN for any Erecoil >= 0
  ! outside this range, the same "invalid input surfaces as NaN, not a
  ! crash" convention region_integral_gl already uses for a GL doubling
  ! failure -- the point being this guard protects a *direct* Fortran
  ! caller the same way PErecoilFit.__call__ already protects a Python
  ! one; it is not about deriving a safe bound from the Ep/Eq analysis
  ! box (no such bound exists in general -- integrate_Ppq's own window
  ! expansion is governed by the registered fit's own decay shape, not by
  ! Ep/Eq, so capping it externally isn't the right fix for that
  ! separate question). Defaults (0, huge) are "valid everywhere",
  ! matching every fit registered before this record existed. A delta
  ! line's own e_line is checked against this range by the Python layer
  ! at construction time, not here -- see adr/0018.
  type :: perecoil_fit_t
      real(c_double), allocatable :: a(:), b(:)
      real(c_double) :: C = 0.0d0
      real(c_double) :: x_on = 0.0d0, w_on = 0.0d0
      real(c_double) :: x0_off = 0.0d0, w0_off = 0.0d0
      real(c_double) :: e_line = 0.0d0, w_line = 0.0d0
      real(c_double) :: bump_amplitude = 0.0d0, bump_onset = 0.0d0, bump_offset = 0.0d0
      real(c_double) :: bump_edge_width = 0.0d0, bump_decay_1 = 0.0d0, bump_decay_2 = 0.0d0
      real(c_double) :: bump_decay_mix = 0.0d0
      real(c_double) :: gauss_amplitude = 0.0d0, gauss_mu = 0.0d0, gauss_sigma = 0.0d0
      real(c_double) :: valid_min = 0.0d0, valid_max = huge(1.0d0)
  end type perecoil_fit_t
  type(perecoil_fit_t) :: fit_registry(max_perecoil_fits)
  integer(c_int) :: fit_registry_count = 0

  ! Bundles the scalar model/detector constants that are fixed for one
  ! Ppq_NR/Ppq_ER/pq_given_Erecoil_NR call, so the internal engine below threads one
  ! argument instead of nine.  Internal-only: never crosses the bind(c)
  ! boundary itself, so the public interface in Ppq_fort_m.f90 is
  ! unaffected by this type's own shape -- table_handle (a plain
  ! integer(c_int), which does cross it on every public entry point that
  ! needs a PErecoil, per adr/0003) just rides along in here afterward so
  ! the internal engine (integrate_Ppq, locate_modes, ...) reads it from
  ! the one bundle it already threads everywhere instead of as a second,
  ! separate argument.
  ! Zfac = Z**(-7/3) (not raw Z) since that's the form the hot path needs,
  ! computed once here rather than once per Erecoil sample.
  type :: detector_params_t
      real(c_double) :: k, Zfac, F0, eps, V, p0, p10, q0, q10
      integer(c_int) :: table_handle
  end type detector_params_t

  ! ---------------------------------------------------------------------
  ! Gauss-Legendre doubling-verified quadrature: Ppq_region_NR / Ppq_region_ER.
  ! Replaces an earlier fixed-grid trapezoid implementation (superseded
  ! entirely -- no reason to keep both once this is faster and more
  ! accurate) and, before that, a Cuba/Cuhre-based implementation
  ! (generic adaptive cubature) dropped after real testing showed
  ! Cuhre's own convergence flag is not trustworthy for this integrand at
  ! loose tolerances (it reported success on the ER-band target region at
  ! ~180x worse than the requested accuracy).  Unlike Cuhre, we already
  ! know exactly where the band ridge is (ridge_eq_and_width/
  ! build_ridge_table) so no generic subdivision is needed to find it;
  ! what actually made the old fixed grid slow was trapezoid's O(h^2)
  ! convergence, not "not knowing where to look". Gauss-Legendre converges
  ! spectrally for the smooth integrand integrate_Ppq is once inside the
  ! ridge window, so a modest order reaches the same accuracy as the fixed
  ! grid's ~97,000 points in ~2,500-8,000 -- confirmed empirically in
  ! Python before writing this (see gl_experiment.py in session history).
  ! Because we own the quadrature rule completely, convergence is verified
  ! by computing at order N and 2N and requiring agreement (doubling,
  ! escalating up to a cap, erroring out rather than guessing if it's
  ! never reached) instead of trusting an external library's heuristic.
  !
  ! Nodes/weights on [-1,1] from numpy.polynomial.legendre.leggauss(N)
  ! (float64); regenerate with, e.g.:
  !   python3 -c "import numpy as np; x,w = np.polynomial.legendre.leggauss(32); print(x); print(w)"
  include "gl_tables.f90.inc"

  ! Table resolution used by build_ridge_table below.
  integer(c_int), parameter :: region_ridge_n_tab = 4000

  ! pi, used by the N-integral's normalization constant below. Lives here
  ! rather than in Ppq_fort_m.f90: nothing in the public interface module
  ! needs it, only this submodule's implementation does.
  real(c_double), parameter :: pi = 3.14159265358979323846_c_double

contains

  ! Zfac is 0 (and unused downstream) when is_ER is .true.: Ppq_ER passes
  ! a placeholder Z that may be 0, and Z**(-7/3) would be invalid there.
  pure function make_params(k, Z, F0, eps, V, p0, p10, q0, q10, is_ER, table_handle) result(pars)
      real(c_double), intent(in) :: k, Z, F0, eps, V, p0, p10, q0, q10
      logical, intent(in) :: is_ER
      integer(c_int), intent(in) :: table_handle
      type(detector_params_t) :: pars

      pars%k   = k
      pars%F0  = F0
      pars%eps = eps
      pars%V   = V
      pars%p0  = p0
      pars%p10 = p10
      pars%q0  = q0
      pars%q10 = q10
      pars%table_handle = table_handle
      if (is_ER) then
          pars%Zfac = 0.0d0
      else
          pars%Zfac = Z**(-7.0d0/3.0d0)
      end if
  end function make_params

  module procedure Ppq_vector_NR
      integer :: i

      do concurrent(i = 1:n) default (none) &
          shared(res_arr, Ep_arr, Eq_arr, k, Z, F0, eps, V, p0, p10, q0, q10, table_handle)
          res_arr(i) = Ppq_NR(Ep_arr(i), Eq_arr(i), k, Z, F0, eps, V, p0, p10, q0, q10, table_handle)
      end do
  end procedure Ppq_vector_NR

  module procedure Ppq_vector_ER
      integer :: i

      do concurrent(i = 1:n) default (none) &
          shared(res_arr, Ep_arr, Eq_arr, F0, eps, V, p0, p10, q0, q10, table_handle)
          res_arr(i) = Ppq_ER(Ep_arr(i), Eq_arr(i), F0, eps, V, p0, p10, q0, q10, table_handle)
      end do
  end procedure Ppq_vector_ER

  ! Ppq_NR, Ppq_ER: integrate P(Ep,Eq|Erecoil)*P(Erecoil) dErecoil.
  !
  ! The integrand is a narrow bump in Erecoil: the phonon and ionization
  ! measurements each constrain Erecoil to within a few sigma, so sampling the
  ! full physical range wastes almost every evaluation.  Instead, locate
  ! the peak of the closed-form log-integrand (Laplace approximation) and
  ! integrate only over peak +/- 8 sigma with a uniform trapezoid rule.
  ! For a smooth integrand that vanishes at both window edges the uniform
  ! trapezoid rule converges spectrally, so ~100 points reproduce the old
  ! full-range fine grid (~35,000 points) to near machine precision.

  module procedure Ppq_NR
      type(detector_params_t) :: pars

      pars = make_params(k, Z, F0, eps, V, p0, p10, q0, q10, .false., table_handle)
      call validate_params(pars, .false.)
      res = integrate_Ppq(Ep, Eq, pars, .false.)
  end procedure Ppq_NR

  module procedure Ppq_ER
      type(detector_params_t) :: pars

      ! k, Z are unused when is_ER is .true. (electron-recoil yield is
      ! always 1); the placeholders below are never read.
      pars = make_params(0.0d0, 0.0d0, F0, eps, V, p0, p10, q0, q10, .true., table_handle)
      call validate_params(pars, .true.)
      res = integrate_Ppq(Ep, Eq, pars, .true.)
  end procedure Ppq_ER

  module procedure Y
      real(c_double) :: eps_L, g

      eps_L = 11.5d0 * abs(Erecoil) * Z**(-7.0d0/3.0d0)
      g     = 3.0d0*eps_L**0.15d0 + 0.7d0*eps_L**0.29d0 + eps_L
      res   = k*g / (1.0d0 + k*g)
  end procedure Y

  module procedure sigp
      real(c_double) :: e2pre, e2e

      e2pre = (p10**2 - p0**2)
      e2e = (Ep / (calib_line_keV * (1.0d0 + (V / eps / 1000.0d0))))**2
      res = sqrt(p0**2 + e2pre * e2e)
  end procedure sigp

  module procedure sigq
      real(c_double) :: e2pre, e2e

      e2pre = (q10**2 - q0**2)
      e2e = (Eq / calib_line_keV)**2
      res = sqrt(q0**2 + e2pre * e2e)
  end procedure sigq

  ! The bind(c) module procedures cannot themselves be elemental, so the
  ! spectrum formulas live in elemental implementations that array-valued
  ! internal code (the mode scan) can evaluate in vectorizable form.
  !
  ! PErecoil_NR/ER themselves stay closed-form-only (table_handle=0,
  ! hardcoded, not a parameter of these two) -- see
  ! adr/0003-per-instance-perecoil-tables.md: their own docstrings already
  ! say they're not a stable public API, used only by test_PpqFort.py to
  ! cross-check the closed form against Ppq_py.py's reference, and the
  ! real compute path (Ppq_integrand, below) calls PErecoil_NR_impl/ER_impl
  ! directly with its own pars%table_handle instead of through these, so
  ! keeping these two closed-form-only doesn't cost the real path anything
  ! while keeping the bind(c) surface that changed as small as possible.
  module procedure PErecoil_NR
      res = PErecoil_NR_impl(Erecoil, 0)
  end procedure PErecoil_NR

  module procedure PErecoil_ER
      res = PErecoil_ER_impl(Erecoil, 0)
  end procedure PErecoil_ER

  ! Evaluate a sum of exponentials plus a constant floor at Erecoil (see
  ! the module-level comment on fit_registry above). Shared by both
  ! bands' fit path -- not elemental itself (its array dummies are
  ! whole, un-sliced parameter vectors, never a per-element broadcast),
  ! only called from inside the elemental *_impl functions below, which
  ! each pass their own band's arrays.
  !
  ! Erecoil < 0 returns 0, matching the closed-form PErecoil_NR_impl/
  ! ER_impl's own convention (the integration/mode scan can transiently
  ! probe just below zero). No upper bound to enforce: unlike a table,
  ! this family is defined (and smooth) for every Erecoil >= 0, which is
  ! exactly the property adr/0012 needed -- so integrate_Ppq/locate_modes
  ! below have no finite Erecoil range to clip their search window to,
  ! unlike when a registered handle could be a table with a real edge.
  ! The same holds with x_on/w_on or x0_off/w0_off present (adr/0016,
  ! adr/0018): erf is smooth and bounded everywhere, so multiplying by it
  ! doesn't reopen that question.
  !
  ! w_on <= 0 disables the turn-on; w0_off <= 0 disables the turn-off --
  ! sentinels, not a separate present()/optional-argument mechanism (see
  ! PErecoil_fit_register's own comment in Ppq_fort_m.f90 for why), so
  ! every call site passes all four unconditionally.
  ! A quiet NaN, same convention region_integral_gl already uses ("invalid
  ! input surfaces as NaN, not a crash") -- factored out here since
  ! PErecoil_NR_impl/ER_impl's own valid-region guard (adr/0016) needs the
  ! identical one-liner in two places. Still used for a *transient* probe
  ! past a fit's valid region (Newton's own search, or any other internal
  ! evaluation that never becomes an accepted mode) -- see
  ! check_valid_region below for the loud, process-ending counterpart used
  ! once a mode is actually accepted.
  elemental function quiet_nan() result(res)
      use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
      real(c_double) :: res
      res = ieee_value(res, ieee_quiet_nan)
  end function quiet_nan

  ! A genuinely accepted Erecoil value (a located mode, or the upper bound
  ! of the last-resort full-range grid) landing outside a registered fit's
  ! valid region (adr/0016) is not a transient numerical overshoot the way
  ! Newton's own search can be -- it means the real physics this analysis
  ! needs lies where this fit was never checked against data, a structural
  ! mismatch between the fit and the analysis using it. Nothing about
  ! retrying with a looser tolerance fixes that (unlike a failed
  ! Gauss-Legendre doubling, which genuinely can be retried), so this is
  ! error stop, not a NaN a caller might catch-and-continue past: whoever
  ! is fitting needs new data or different parameters before any MCMC or
  ! table-building result that used this fit can be trusted. table_handle
  ! = 0 (closed form) is always valid everywhere, so this is a no-op then.
  pure subroutine check_valid_region(x, pars)
      real(c_double), intent(in) :: x
      type(detector_params_t), intent(in) :: pars
      type(perecoil_fit_t) :: f

      if (pars%table_handle > 0) then
          ! A genuine local copy, not `associate`: associating a name with a
          ! SAVE'd (module-level) variable inside a pure procedure is flagged
          ! by flang (correctly, per the standard) even though the equivalent
          ! copy below is fine.
          f = fit_registry(pars%table_handle)
          if (x < f%valid_min .or. x > f%valid_max) &
              error stop "integrate_Ppq: a PErecoil evaluation this analysis actually needs " // &
                  "(a located mode, or the full-range fallback's own upper bound) landed " // &
                  "outside this fit's registered valid region -- this fit does not cover the " // &
                  "Erecoil range this analysis needs. Rebuild the analysis region, or refit " // &
                  "this detector over a wider/different range, before trusting any result " // &
                  "(MCMC, table-building, or otherwise) that used it."
      end if
  end subroutine check_valid_region

  pure function eval_fit(Erecoil, a, b, C, n, x_on, w_on, x0_off, w0_off, &
                        bump_amplitude, bump_onset, bump_offset, bump_edge_width, &
                        bump_decay_1, bump_decay_2, bump_decay_mix, &
                        gauss_amplitude, gauss_mu, gauss_sigma) result(res)
      real(c_double), intent(in) :: Erecoil
      integer, intent(in) :: n
      real(c_double), intent(in) :: a(n), b(n)
      real(c_double), intent(in) :: C, x_on, w_on, x0_off, w0_off
      real(c_double), intent(in) :: bump_amplitude, bump_onset, bump_offset, bump_edge_width
      real(c_double), intent(in) :: bump_decay_1, bump_decay_2, bump_decay_mix
      real(c_double), intent(in) :: gauss_amplitude, gauss_mu, gauss_sigma
      real(c_double) :: res, c_term, bump_window, bump_decay

      if (Erecoil < 0.0d0) then
          res = 0.0d0
          return
      end if
      c_term = C
      if (w0_off > 0.0d0) c_term = c_term * 0.5d0 * (1.0d0 - erf((Erecoil - x0_off) / w0_off))
      res = sum(a * exp(-Erecoil / b)) + c_term
      if (w_on > 0.0d0) res = 0.5d0 * (1.0d0 + erf((Erecoil - x_on) / w_on)) * res
      ! Added outside the turn-on gate above, same as the Python side's
      ! _raw_density: a bump models a feature at its own fixed energy,
      ! physically independent of a near-threshold trigger-efficiency ramp.
      if (bump_amplitude > 0.0d0) then
          bump_window = erf((Erecoil - bump_onset) / bump_edge_width) &
                      - erf((Erecoil - bump_offset) / bump_edge_width)
          bump_decay = bump_decay_mix * exp(-(Erecoil - bump_offset) / bump_decay_1) &
                     + (1.0d0 - bump_decay_mix) * exp(-(Erecoil - bump_offset) / bump_decay_2)
          res = res + bump_amplitude * bump_window * bump_decay
      end if
      ! Same reasoning as the bump: a Gaussian line models a real,
      ! resolution-broadened gamma line at its own fixed energy, added
      ! outside any turn-on/turn-off gating (adr/0020).
      if (gauss_amplitude > 0.0d0) then
          res = res + gauss_amplitude * exp(-0.5d0 * ((Erecoil - gauss_mu) / gauss_sigma)**2)
      end if
  end function eval_fit

  ! table_handle = 0 always means closed-form, for both bands -- see
  ! adr/0003. Otherwise looks up fit_registry(table_handle), populated
  ! once by PErecoil_fit_register below.
  elemental function PErecoil_NR_impl(Erecoil, table_handle) result(res)
      real(c_double), intent(in) :: Erecoil
      integer(c_int), intent(in) :: table_handle
      real(c_double) :: res
      real(c_double), parameter :: PNa = 0.53693208d0
      real(c_double), parameter :: PNb = 6.41515782d0
      real(c_double), parameter :: PNd = 23.71789286d0
      real(c_double), parameter :: PNa_over_PNb   = PNa / PNb
      real(c_double), parameter :: one_minus_PNa_over_PNd = (1.0d0 - PNa) / PNd
      type(perecoil_fit_t) :: f

      if (table_handle > 0) then
          ! A genuine local copy, not `associate` -- see check_valid_region's
          ! own comment on this.
          f = fit_registry(table_handle)
          if (Erecoil >= 0.0d0 .and. (Erecoil < f%valid_min .or. Erecoil > f%valid_max)) then
              res = quiet_nan()
              return
          end if
          res = eval_fit(Erecoil, f%a, f%b, f%C, size(f%a), f%x_on, f%w_on, f%x0_off, f%w0_off, &
                        f%bump_amplitude, f%bump_onset, f%bump_offset, f%bump_edge_width, &
                        f%bump_decay_1, f%bump_decay_2, f%bump_decay_mix, &
                        f%gauss_amplitude, f%gauss_mu, f%gauss_sigma)
          return
      end if
      res = PNa_over_PNb * exp(-Erecoil / PNb) + one_minus_PNa_over_PNd * exp(-Erecoil / PNd)
  end function PErecoil_NR_impl

  elemental function PErecoil_ER_impl(Erecoil, table_handle) result(res)
      real(c_double), intent(in) :: Erecoil
      integer(c_int), intent(in) :: table_handle
      real(c_double) :: res
      real(c_double), parameter :: PGa = 0.573211975d0
      real(c_double), parameter :: PGb = 0.169520023d0
      real(c_double), parameter :: PGd = 279.552394d0
      real(c_double), parameter :: PGa_over_PGb   = PGa / PGb
      real(c_double), parameter :: one_minus_PGa_over_PGd = (1.0d0 - PGa) / PGd
      type(perecoil_fit_t) :: f

      if (table_handle > 0) then
          ! A genuine local copy, not `associate` -- see check_valid_region's
          ! own comment on this.
          f = fit_registry(table_handle)
          if (Erecoil >= 0.0d0 .and. (Erecoil < f%valid_min .or. Erecoil > f%valid_max)) then
              res = quiet_nan()
              return
          end if
          res = eval_fit(Erecoil, f%a, f%b, f%C, size(f%a), f%x_on, f%w_on, f%x0_off, f%w0_off, &
                        f%bump_amplitude, f%bump_onset, f%bump_offset, f%bump_edge_width, &
                        f%bump_decay_1, f%bump_decay_2, f%bump_decay_mix, &
                        f%gauss_amplitude, f%gauss_mu, f%gauss_sigma)
          return
      end if
      res = PGa_over_PGb * exp(-Erecoil / PGb) + one_minus_PGa_over_PGd * exp(-Erecoil / PGd)
  end function PErecoil_ER_impl

  ! The only non-pure procedure in this file: copies its arguments into a
  ! new, append-only registry slot and returns its index as a handle --
  ! see adr/0003-per-instance-perecoil-tables.md for why a handle (not a
  ! raw pointer, not ambient "current fit" state) and why the registry is
  ! fixed-capacity rather than grown by reallocation. Call once per fit a
  ! Ppq_compiled/Ppq_densities registers at construction, never
  ! concurrently with another registration (ordinary evaluation calls
  ! elsewhere, by any number of instances/threads, are unaffected either
  ! way, since they only ever read an already-registered slot). One
  ! generic entry point for every curated combination (adr/0018),
  ! replacing the separate plain/turnon registration functions adr/0016
  ! introduced -- see this procedure's interface comment in
  ! Ppq_fort_m.f90 for the sentinel convention (w_on/w0_off/w_line <= 0
  ! means "not present").
  module procedure PErecoil_fit_register
      fit_registry_count = fit_registry_count + 1
      if (fit_registry_count > max_perecoil_fits) &
          error stop "PErecoil_fit_register: exceeded max_perecoil_fits PErecoil fits " // &
              "registered in this process"
      associate (f => fit_registry(fit_registry_count))
          allocate (f%a(n), f%b(n))
          f%a = a
          f%b = b
          f%C = C
          f%x_on = x_on
          f%w_on = w_on
          f%x0_off = x0_off
          f%w0_off = w0_off
          f%e_line = e_line
          f%w_line = w_line
          f%bump_amplitude = bump_amplitude
          f%bump_onset = bump_onset
          f%bump_offset = bump_offset
          f%bump_edge_width = bump_edge_width
          f%bump_decay_1 = bump_decay_1
          f%bump_decay_2 = bump_decay_2
          f%bump_decay_mix = bump_decay_mix
          f%gauss_amplitude = gauss_amplitude
          f%gauss_mu = gauss_mu
          f%gauss_sigma = gauss_sigma
          f%valid_min = valid_min
          f%valid_max = valid_max
      end associate
      handle = fit_registry_count
  end procedure PErecoil_fit_register

  ! Lindhard yield, hot-path form: takes Zfac = Z**(-7/3) precomputed once
  ! per Ppq_NR/Ppq_ER call (by integrate_Ppq) instead of recomputing the Z
  ! power at every one of the thousands of Erecoil samples in the mode scan and
  ! window integration.  Matches the public Y module procedure's formula.
  elemental function lindhard_yield_zfac(Erecoil, k, Zfac) result(res)
      real(c_double), intent(in) :: Erecoil, k, Zfac
      real(c_double) :: res
      real(c_double) :: eps_L, g

      eps_L = 11.5d0 * abs(Erecoil) * Zfac
      g     = 3.0d0*eps_L**0.15d0 + 0.7d0*eps_L**0.29d0 + eps_L
      res   = k*g / (1.0d0 + k*g)
  end function lindhard_yield_zfac

  module procedure PpqFort_set_threads
      ! adr/0005: a no-op under a build with no OpenMP (gfortran) -- see
      ! this procedure's own interface comment (Ppq_fort_m.f90).
#ifdef _OPENMP
      use omp_lib, only : omp_set_num_threads
      call omp_set_num_threads(n)
#endif
  end procedure PpqFort_set_threads

  module procedure PpqFort_get_threads
#ifdef _OPENMP
      use omp_lib, only : omp_get_max_threads
      n = omp_get_max_threads()
#else
      n = 1
#endif
  end procedure PpqFort_get_threads

  module procedure PpqFort_version
      major = version_major
      minor = version_minor
      patch = version_patch
  end procedure PpqFort_version

  ! pq_given_Erecoil_NR: integrand for the Erecoil integral, P(Ep,Eq|Erecoil)*P(Erecoil), NR case.
  ! Evaluates the N integral numerically via 21-point Simpson's rule.
  ! sigp and sigq are evaluated at exact noiseless energies (Erecoil+V*N/1000,
  ! eps*N) per sample point, matching the data simulator exactly.
  module procedure pq_given_Erecoil_NR
      type(detector_params_t) :: pars

      ! table_handle=0 (closed form): this is a test-only cross-check
      ! against Ppq_py.py's own closed-form reference, not a real
      ! compute-path entry point -- see adr/0003.
      pars = make_params(k, Z, F0, eps, V, p0, p10, q0, q10, .false., 0)
      res = PpqCondN(Erecoil, Ep, Eq, pars, .false.) * PErecoil_NR(Erecoil)
  end procedure pq_given_Erecoil_NR

  ! Same as pq_given_Erecoil_NR but for the ER case. The only consumer of
  ! either is test_PpqFort.py's machine-precision cross-check against
  ! Ppq_py.py's pq_given_Erecoil_NR/ER: PpqCondN itself isn't bind(c), so
  ! this is the only C-callable handle on the per-Erecoil integrand Python
  ! can reach directly, rather than only through an already-integrated
  ! Ppq_NR/Ppq_ER value.
  module procedure pq_given_Erecoil_ER
      type(detector_params_t) :: pars

      ! k, Z are unused when is_ER is .true.; placeholders as elsewhere.
      ! table_handle=0: see pq_given_Erecoil_NR's comment.
      pars = make_params(0.0d0, 0.0d0, F0, eps, V, p0, p10, q0, q10, .true., 0)
      res = PpqCondN(Erecoil, Ep, Eq, pars, .true.) * PErecoil_ER(Erecoil)
  end procedure pq_given_Erecoil_ER

  ! Ppq_region_NR / Ppq_region_ER: integral of Ppq_NR/Ppq_ER over a rectangular
  ! (Ep,Eq) region, e.g. to normalize a likelihood to its fit region.
  ! See region_integral_gl for the algorithm.
  module procedure Ppq_region_NR
      type(detector_params_t) :: pars
      real(c_double) :: unused_error_estimate

      pars = make_params(k, Z, F0, eps, V, p0, p10, q0, q10, .false., table_handle)
      call region_integral_gl(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
                              pars, .false., res, unused_error_estimate)
  end procedure Ppq_region_NR

  module procedure Ppq_region_ER
      type(detector_params_t) :: pars
      real(c_double) :: unused_error_estimate

      ! k, Z are unused when is_ER is .true.; placeholders as elsewhere.
      pars = make_params(0.0d0, 0.0d0, F0, eps, V, p0, p10, q0, q10, .true., table_handle)
      call region_integral_gl(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
                              pars, .true., res, unused_error_estimate)
  end procedure Ppq_region_ER

  ! Ppq_region_NR_with_error / Ppq_region_ER_with_error: same as
  ! Ppq_region_NR/ER, also reporting the Gauss-Legendre doubling residual
  ! -- a separate entry point (see Ppq_fort_m.f90's comment) so
  ! Ppq_region_NR/ER's own signature never changes.
  module procedure Ppq_region_NR_with_error
      type(detector_params_t) :: pars

      pars = make_params(k, Z, F0, eps, V, p0, p10, q0, q10, .false., table_handle)
      call region_integral_gl(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
                              pars, .false., res, error_estimate)
  end procedure Ppq_region_NR_with_error

  module procedure Ppq_region_ER_with_error
      type(detector_params_t) :: pars

      ! k, Z are unused when is_ER is .true.; placeholders as elsewhere.
      pars = make_params(0.0d0, 0.0d0, F0, eps, V, p0, p10, q0, q10, .true., table_handle)
      call region_integral_gl(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
                              pars, .true., res, error_estimate)
  end procedure Ppq_region_ER_with_error

  ! ---------------------------------------------------------------------
  ! Private helpers
  ! ---------------------------------------------------------------------

  ! P(Ep,Eq|Erecoil): the 21-point Simpson N integral, without the recoil
  ! spectrum factor.  is_ER selects the electron-recoil yield (Y=1)
  ! instead of the Lindhard NR yield; pars%Zfac is Z**(-7/3), precomputed
  ! once per Ppq_NR/Ppq_ER call (unused when is_ER is .true.).
  ! (The "N" here and below is the number of electron-hole pairs, the
  ! model's latent variable integrated out below -- not a species marker;
  ! this file predates and is unrelated to the NR/ER rename.)
  pure function PpqCondN(Erecoil, Ep, Eq, pars, is_ER) result(res)
      real(c_double), intent(in) :: Erecoil, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double) :: res
      real(c_double) :: F_val, Nbar_val, sigma_N, norm_const
      real(c_double) :: sp0, sp1, sq0, sq1
      real(c_double) :: EP_mean, EQ_mean, sigp_mean_sq, sigq_mean_sq
      real(c_double) :: a_coeff, b_coeff, N_star, sigma_Neff
      real(c_double) :: N_lo, N_hi, h_N
      real(c_double) :: N_j, EP_nl, EQ_nl, sig_p2, sig_q2
      real(c_double) :: integrand_arr(n_quad_N), exp_args(n_quad_N), inv_sig(n_quad_N)
      integer :: j

      F_val = pars%F0
      if (is_ER) then
          Nbar_val = abs(Erecoil) / pars%eps
      else
          Nbar_val = lindhard_yield_zfac(Erecoil, pars%k, pars%Zfac) * Erecoil / pars%eps
      end if
      if (Nbar_val <= 0.0d0 .or. F_val <= 0.0d0) then
          res = 0.0d0
          return
      end if
      sigma_N    = sqrt(Nbar_val * F_val)
      norm_const = 1.0d0 / ((2.0d0 * pi)**1.5d0)
      sp0 = pars%p0**2
      sp1 = (pars%p10**2 - pars%p0**2) / (calib_line_keV * (1.0d0 + pars%V / (pars%eps * 1.0d3)))**2
      sq0 = pars%q0**2
      sq1 = (pars%q10**2 - pars%q0**2) / calib_line_keV**2

      EP_mean      = Erecoil + (pars%V * 1.0d-3) * Nbar_val
      EQ_mean      = pars%eps * Nbar_val
      sigp_mean_sq = sp0 + sp1 * EP_mean**2
      sigq_mean_sq = sq0 + sq1 * EQ_mean**2
      a_coeff = (pars%V * 1.0d-3) * (Ep - Erecoil) / sigp_mean_sq &
              + pars%eps * Eq / sigq_mean_sq &
              + 1.0d0 / F_val
      b_coeff = 1.0d0 / (2.0d0 * Nbar_val * F_val) &
              + pars%eps**2 / (2.0d0 * sigq_mean_sq) &
              + pars%V**2 / (2.0d0 * 1.0d6 * sigp_mean_sq)
      N_star     = a_coeff / (2.0d0 * b_coeff)
      sigma_Neff = 1.0d0 / sqrt(2.0d0 * b_coeff)
      if (N_star - 5.0d0*sigma_Neff < 0.0d0) then
          N_lo = 0.0d0
          N_hi = 10.0d0 * sigma_Neff
      else
          N_lo = N_star - 5.0d0 * sigma_Neff
          N_hi = N_star + 5.0d0 * sigma_Neff
      end if
      h_N = (N_hi - N_lo) / real(n_quad_N - 1, c_double)
      ! Two branch-free loops so both SIMD-vectorize (a single loop with
      ! a conditional exp defeats the auto-vectorizer).  No underflow
      ! guard is needed: exp_arg <= 0 by construction and exp underflows
      ! smoothly to zero for very negative arguments, which is exactly
      ! the behaviour the old skip-below--700 branch hand-coded.  With
      ! the integration window centred on the peak, nearly every point
      ! is within 8 sigma anyway.
      do j = 1, n_quad_N
          N_j   = N_lo + (j - 1) * h_N
          EP_nl = Erecoil + (pars%V * 1.0d-3) * N_j
          EQ_nl = pars%eps * N_j
          sig_p2 = sp0 + sp1 * EP_nl**2
          sig_q2 = sq0 + sq1 * EQ_nl**2
          inv_sig(j) = 1.0d0 / sqrt(sig_p2 * sig_q2)
          exp_args(j) = -0.5d0*(Ep - EP_nl)**2/sig_p2 &
                        - 0.5d0*(Eq - EQ_nl)**2/sig_q2 &
                        - 0.5d0*((N_j - Nbar_val)/sigma_N)**2
      end do
      do j = 1, n_quad_N
          integrand_arr(j) = exp(exp_args(j)) * inv_sig(j)
      end do
      res = (norm_const / sigma_N) * (h_N / 3.0d0) * dot_product(simps_w, integrand_arr)
  end function PpqCondN

  ! The full integrand P(Ep,Eq|Erecoil)*P(Erecoil) with the spectrum and yield
  ! selected by is_ER (electron recoils: Y=1, PErecoil_ER; nuclear recoils:
  ! Lindhard(k,Zfac), PErecoil_NR).
  pure function Ppq_integrand(Erecoil, Ep, Eq, pars, is_ER) result(res)
      real(c_double), intent(in) :: Erecoil, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double) :: res

      res = PpqCondN(Erecoil, Ep, Eq, pars, is_ER)
      ! PErecoil_*_impl directly, not the closed-form-only public
      ! PErecoil_NR/ER wrapper -- this is the real compute path, which
      ! must respect pars%table_handle (see adr/0003).
      if (is_ER) then
          res = res * PErecoil_ER_impl(Erecoil, pars%table_handle)
      else
          res = res * PErecoil_NR_impl(Erecoil, pars%table_handle)
      end if
  end function Ppq_integrand

  ! Closed-form approximation to log of the Erecoil integrand WITHOUT the
  ! recoil spectrum: complete the square in N analytically, with
  ! sigp/sigq frozen at the measured energies.  Not accurate enough for
  ! the PDF value itself -- the real integrand evaluates sigp/sigq at
  ! noiseless energies -- but the peak location and curvature agree to
  ! well within a fraction of the peak width, which is all the window
  ! placement needs.
  !
  ! Branch-free on purpose: the validity guards are computed with
  ! clamped-safe values and applied with merge (a blend, not a branch)
  ! so the mode scan's array evaluation vectorizes cleanly.
  elemental function log_N_exponent(Erecoil, Ep, Eq, pars, sp2, sq2, is_ER) result(H)
      real(c_double), intent(in) :: Erecoil, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      real(c_double), intent(in) :: sp2, sq2
      logical, intent(in) :: is_ER
      real(c_double) :: H
      real(c_double) :: Erecoil_s, F_s, Nbar_s, aN, bN, cN
      logical :: valid

      Erecoil_s = max(Erecoil, 1.0d-30)
      F_s  = max(pars%F0, 1.0d-30)
      if (is_ER) then
          Nbar_s = max(Erecoil_s / pars%eps, 1.0d-30)
      else
          Nbar_s = max(lindhard_yield_zfac(Erecoil_s, pars%k, pars%Zfac) * Erecoil_s / pars%eps, 1.0d-30)
      end if
      valid = Erecoil > 0.0d0 .and. pars%F0 > 0.0d0 .and. (is_ER .or. pars%k > 0.0d0)

      aN = (pars%V * 1.0d-3) * (Ep - Erecoil_s) / sp2 + pars%eps * Eq / sq2 + 1.0d0 / F_s
      bN = 1.0d0 / (2.0d0 * Nbar_s * F_s) + pars%eps**2 / (2.0d0 * sq2) &
         + pars%V**2 / (2.0d0 * 1.0d6 * sp2)
      cN = -(Ep - Erecoil_s)**2 / (2.0d0 * sp2) - Eq**2 / (2.0d0 * sq2) &
         - Nbar_s / (2.0d0 * F_s)
      H = merge(cN + aN**2 / (4.0d0 * bN), -1.0d30, valid)
  end function log_N_exponent

  ! Scalar convenience for the Newton refinement: N exponent plus the
  ! log recoil spectrum.
  pure function log_integrand_approx(Erecoil, Ep, Eq, pars, sp2, sq2, is_ER) result(H)
      real(c_double), intent(in) :: Erecoil, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      real(c_double), intent(in) :: sp2, sq2
      logical, intent(in) :: is_ER
      real(c_double) :: H

      H = log_N_exponent(Erecoil, Ep, Eq, pars, sp2, sq2, is_ER)
      if (is_ER) then
          H = H + log(PErecoil_ER_impl(Erecoil, pars%table_handle))
      else
          H = H + log(PErecoil_NR_impl(Erecoil, pars%table_handle))
      end if
  end function log_integrand_approx

  ! Locate every mode of the Erecoil integrand and estimate their widths.
  !
  ! An unconditional log-spaced scan of the closed-form log-integrand
  ! (cheap: no N integral) finds all candidate local maxima -- log
  ! spacing so the sharp low-Erecoil peak cannot fall between scan points.
  ! Each candidate is refined with Newton iterations; sigma = 1/sqrt(-H'')
  ! from the curvature at the refined peak.  A candidate at the low-Erecoil
  ! boundary with the integrand monotonically decaying away from it is
  ! kept as a boundary mode whose sigma is the exponential decay length.
  ! Modes more than ~100 log units below the best one cannot contribute
  ! and are dropped; near-duplicate refinements are merged.
  !
  ! n_modes = 0 signals failure; the caller falls back to the original
  ! full-range grid.
  pure subroutine locate_modes(Ep, Eq, pars, sp2, sq2, is_ER, &
                               erecoil_m, sig_m, H_m, bnd_m, n_modes)
      real(c_double), intent(in) :: Ep, Eq
      type(detector_params_t), intent(in) :: pars
      real(c_double), intent(in) :: sp2, sq2
      logical, intent(in) :: is_ER
      real(c_double), intent(out) :: erecoil_m(max_modes), sig_m(max_modes), H_m(max_modes)
      logical, intent(out) :: bnd_m(max_modes)
      integer, intent(out) :: n_modes

      ! n_scan = 512 is a deliberately conservative choice, not a tuned
      ! minimum.  A log-spaced scan finds every mode of a well-behaved
      ! landscape regardless of point count -- the only failure mode is
      ! two peaks separated by a valley narrower than the local scan
      ! spacing, which would show up as a large (order-unity) relative
      ! error, not a small one.  Empirically, dropping to n_scan = 64
      ! changed Ppq_NR/Ppq_ER values by at most ~1e-8 relative (vs a 4096-
      ! point reference) across the physical parameters and 10 random
      ! draws from the fit-parameter space, including the draws that
      ! produced genuine multimodality -- no mode was ever lost, and
      ! the achievable speedup from shrinking the scan is only ~10-15%
      ! (the scan is a small fraction of the total cost).  512 is kept
      ! as headroom against a genuinely narrow valley outside this
      ! tested ensemble, since the cost of being wrong (silently
      ! dropping a mode) is far higher than the ~1 us/eval this buys.
      integer, parameter :: n_scan = 512
      real(c_double), parameter :: x_scan_min = 1.0d-4
      real(c_double) :: xs(n_scan), Hs(n_scan)
      real(c_double) :: maxx_scan, dlx, x, d, H1, H2, sig, Hv
      integer :: ik, m, j, ncand, cand(n_scan), best
      logical :: ok, duplicate

      n_modes = 0
      maxx_scan = max(1.1d0 * max(Ep, Eq), max(Ep, Eq) + 10.0d0)

      dlx = (log(maxx_scan) - log(x_scan_min)) / (n_scan - 1)
      do ik = 1, n_scan
          xs(ik) = exp(log(x_scan_min) + (ik - 1) * dlx)
      end do
      ! Branch-free N exponent over the whole grid, then the log
      ! spectrum as a second array pass with the band choice hoisted out
      ! of the loop: everything the scan does is vectorizable.
      Hs = log_N_exponent(xs, Ep, Eq, pars, sp2, sq2, is_ER)
      if (is_ER) then
          Hs = Hs + log(PErecoil_ER_impl(xs, pars%table_handle))
      else
          Hs = Hs + log(PErecoil_NR_impl(xs, pars%table_handle))
      end if

      ! Candidate local maxima (including the low-Erecoil boundary)
      ncand = 0
      do ik = 1, n_scan
          if (Hs(ik) < -1.0d29) cycle
          if ((ik == 1      .or. Hs(ik) >= Hs(ik - 1)) .and. &
              (ik == n_scan .or. Hs(ik) >  Hs(ik + 1))) then
              ncand = ncand + 1
              cand(ncand) = ik
          end if
      end do
      if (ncand == 0) return

      ! Sort candidates by scan height, tallest first (ncand is small)
      do m = 1, ncand - 1
          best = m
          do j = m + 1, ncand
              if (Hs(cand(j)) > Hs(cand(best))) best = j
          end do
          ik = cand(m); cand(m) = cand(best); cand(best) = ik
      end do

      refine_candidates: do m = 1, ncand
          if (n_modes == max_modes) exit
          ! Anything this far below the tallest mode contributes nothing
          if (n_modes > 0) then
              if (Hs(cand(m)) < maxval(H_m(1:n_modes)) - 100.0d0) cycle
          end if

          ik = cand(m)
          if (ik == 1) then
              ! Boundary mode: integrand decays away from the low-Erecoil edge
              x = xs(1)
              d = 1.0d-5
              H1 = (log_integrand_approx(x + d, Ep, Eq, pars, sp2, sq2, is_ER) &
                  - Hs(1)) / d
              if (H1 >= 0.0d0) cycle
              n_modes = n_modes + 1
              erecoil_m(n_modes)  = x
              sig_m(n_modes) = min(-1.0d0 / H1, maxx_scan)
              H_m(n_modes)   = Hs(1)
              bnd_m(n_modes) = .true.
              cycle
          end if

          x = xs(ik)
          call newton_refine(x, ok, H1, H2)
          if (.not. ok) then
              ! Accept the scan point with finite-difference curvature if usable
              x = xs(ik)
              d = max(1.0d-5, 1.0d-5 * x)
              H2 = (log_integrand_approx(x + d, Ep, Eq, pars, sp2, sq2, is_ER) &
                  - 2.0d0 * Hs(ik) &
                  + log_integrand_approx(max(x - d, 0.0d0), Ep, Eq, pars, sp2, sq2, is_ER)) / d**2
              if (H2 >= 0.0d0) cycle
          end if
          sig = 1.0d0 / sqrt(-H2)
          Hv  = log_integrand_approx(x, Ep, Eq, pars, sp2, sq2, is_ER)
          if (sig /= sig .or. sig <= 1.0d-6 .or. sig > maxx_scan) cycle

          ! Drop refinements that landed on an already-recorded mode
          duplicate = .false.
          do j = 1, n_modes
              if (abs(x - erecoil_m(j)) < 0.5d0 * (sig + sig_m(j))) then
                  duplicate = .true.
                  exit
              end if
          end do
          if (duplicate) cycle

          n_modes = n_modes + 1
          erecoil_m(n_modes)  = x
          sig_m(n_modes) = sig
          H_m(n_modes)   = Hv
          bnd_m(n_modes) = .false.
      end do refine_candidates

      if (n_modes == 0) then
          ! Every candidate failed to refine (pathological closed-form
          ! shapes far off band).  Accept the tallest scan point with a
          ! conservative width -- the local scan spacing -- and let the
          ! edge guard grow the window as needed.  Far cheaper than the
          ! full-range-grid fallback this used to trigger.
          ik = cand(1)
          n_modes  = 1
          erecoil_m(1)  = xs(ik)
          sig_m(1) = max(xs(min(ik + 1, n_scan)) - xs(max(ik - 1, 1)), 1.0d-3)
          H_m(1)   = Hs(ik)
          bnd_m(1) = .false.
      end if

  contains

      pure subroutine newton_refine(xx, converged, H1_out, H2_out)
          real(c_double), intent(inout) :: xx
          logical, intent(out) :: converged
          real(c_double), intent(out) :: H1_out, H2_out
          integer :: it
          real(c_double) :: dd, Hm, H0, Hp, step

          converged = .false.
          H1_out = 0.0d0
          H2_out = 0.0d0
          do it = 1, 60
              dd = max(1.0d-4, 1.0d-4 * xx)
              Hm = log_integrand_approx(max(xx - dd, 0.0d0), Ep, Eq, pars, sp2, sq2, is_ER)
              H0 = log_integrand_approx(xx,      Ep, Eq, pars, sp2, sq2, is_ER)
              Hp = log_integrand_approx(xx + dd, Ep, Eq, pars, sp2, sq2, is_ER)
              H1_out = (Hp - Hm) / (2.0d0 * dd)
              H2_out = (Hp - 2.0d0 * H0 + Hm) / dd**2
              if (H2_out >= 0.0d0) return
              step = -H1_out / H2_out
              step = sign(min(abs(step), 0.5d0 * xx + 1.0d0), step)
              if (xx + step <= 0.0d0) then
                  xx = 0.5d0 * xx
              else
                  xx = xx + step
              end if
              if (xx > 1.5d0 * maxx_scan) return
              if (abs(step) < 1.0d-4) then
                  converged = .true.
                  return
              end if
          end do
      end subroutine newton_refine

  end subroutine locate_modes

  ! Trapezoid rule over [lo, lo + (npts-1)*h].  For a smooth integrand
  ! vanishing at both edges this is spectrally accurate on a uniform grid.
  pure function integrate_window(lo, h, npts, Ep, Eq, pars, is_ER) result(total)
      real(c_double), intent(in) :: lo, h, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      integer, intent(in) :: npts
      logical, intent(in) :: is_ER
      real(c_double) :: total
      integer :: i
      real(c_double) :: f_i, w_i

      total = 0.0d0
      do concurrent(i = 1:npts) default(none) reduce(+: total) &
          shared(lo, h, npts, Ep, Eq, pars, is_ER) &
          local(f_i, w_i)
          f_i = Ppq_integrand(lo + (i - 1) * h, Ep, Eq, pars, is_ER)
          w_i = merge(0.5d0, 1.0d0, i == 1 .or. i == npts)
          total = total + w_i * f_i
      end do
      total = total * h
  end function integrate_window

  ! Integrate one window, refining the sampling step only over the part
  ! of the window that overlaps the sharp low-Erecoil component of the gamma
  ! spectrum (decay length PGb).  The two pieces share their split point,
  ! whose two trapezoid half-weights sum to the exact union.
  pure function integrate_piecewise(lo, hi, h_target, Ep, Eq, pars, is_ER) result(total)
      real(c_double), intent(in) :: lo, hi, h_target, Ep, Eq
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double) :: total
      real(c_double), parameter :: spike_edge = 5.0d0 * PGb_scale
      real(c_double) :: h_fine

      if (is_ER .and. lo < spike_edge) then
          h_fine = min(h_target, PGb_scale / 6.0d0)
          if (hi > spike_edge) then
              total = one_piece(lo, spike_edge, h_fine) + one_piece(spike_edge, hi, h_target)
          else
              total = one_piece(lo, hi, h_fine)
          end if
      else
          total = one_piece(lo, hi, h_target)
      end if

  contains

      pure function one_piece(p_lo, p_hi, p_ht) result(piece)
          real(c_double), intent(in) :: p_lo, p_hi, p_ht
          real(c_double) :: piece
          integer :: npts
          real(c_double) :: h

          npts  = min(max(int((p_hi - p_lo) / p_ht) + 2, 25), max_pts)
          h     = (p_hi - p_lo) / (npts - 1)
          piece = integrate_window(p_lo, h, npts, Ep, Eq, pars, is_ER)
      end function one_piece

  end function integrate_piecewise

  ! Shared driver for Ppq_NR / Ppq_ER: the continuous density from
  ! integrate_Ppq_continuous, plus a registered fit's own delta line
  ! (adr/0018), added once here rather than inside that function itself
  ! -- it has several early returns (the n_modes==0 fallback, the
  ! predicted-peak-underflows-to-zero case, and its own normal fall-
  ! through), and a delta's contribution is not part of any of those
  ! Erecoil-window integrations at all: it is a single, separate
  ! evaluation of the resolution-convolution piece at the fixed e_line
  ! (PpqCondN), added on top regardless of which path produced the
  ! continuous value. This is the right (and only) insertion point for a
  ! direct per-point caller (Ppq_NR/Ppq_ER). gl_region_pass's own inner
  ! loop calls integrate_Ppq_continuous instead, deliberately NOT this
  ! function: adr/0018 measured that sweeping the delta through the
  ! continuum's own coarse Ep-node spacing disagrees with an independent
  ! reference by 2-3%, and -- confirmed by a first attempt that counted
  ! it there AND in full_region_pass's own dedicated delta_region_pass,
  ! landing at ~2x the correct value -- it is the same quantity computed
  ! twice, not two different ones, so it must come from exactly one path.
  ! full_region_pass is that one path for a region integral.
  pure function integrate_Ppq(Ep, Eq, pars, is_ER) result(res)
      real(c_double), intent(in) :: Ep, Eq
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double) :: res
      type(perecoil_fit_t) :: f

      res = integrate_Ppq_continuous(Ep, Eq, pars, is_ER)
      if (pars%table_handle > 0) then
          ! A genuine local copy, not `associate` -- see check_valid_region's
          ! own comment on this.
          f = fit_registry(pars%table_handle)
          if (f%w_line > 0.0d0) res = res + f%w_line * PpqCondN(f%e_line, Ep, Eq, pars, is_ER)
      end if
  end function integrate_Ppq

  ! The continuous-density part of integrate_Ppq, renamed out of that
  ! function unchanged (adr/0018) so a registered fit's own delta line
  ! can be added exactly once, in the thin wrapper above, regardless of
  ! which of this function's several early returns produced the result.
  pure function integrate_Ppq_continuous(Ep, Eq, pars, is_ER) result(res)
      real(c_double), intent(in) :: Ep, Eq
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double) :: res
      real(c_double) :: sp2, sq2, maxx_scan, resolution
      real(c_double) :: erecoil_m(max_modes), sig_m(max_modes), H_m(max_modes)
      logical :: bnd_m(max_modes)
      real(c_double) :: w_lo(max_modes), w_hi(max_modes), w_ht(max_modes), w_sig(max_modes)
      real(c_double) :: f_star, f_lo, f_hi, lo_limit, hi_limit, tmp
      integer :: n_modes, n_win, m, j, npts, guard
      logical :: need_lo, need_hi

      sp2 = sigp(Ep, pars%eps, pars%V, pars%p0, pars%p10)**2
      sq2 = sigq(Eq, pars%q0, pars%q10)**2

      call locate_modes(Ep, Eq, pars, sp2, sq2, is_ER, &
                        erecoil_m, sig_m, H_m, bnd_m, n_modes)

      if (n_modes == 0) then
          ! Last resort: the original fine grid over the full range.
          ! Guaranteed correct, rarely taken -- but still reaches this
          ! fit's own registered range the same as any other path, so it
          ! gets the same valid-region guard (adr/0016), not a silent
          ! exemption just because it's the rare case.
          maxx_scan  = max(1.1d0 * max(Ep, Eq), max(Ep, Eq) + 10.0d0)
          call check_valid_region(maxx_scan, pars)
          resolution = merge(0.002d0, 0.01d0, maxx_scan < 15.0d0)
          npts = int((maxx_scan - erecoil_min) / resolution) + 1
          res  = integrate_window(erecoil_min, resolution, npts, Ep, Eq, pars, is_ER)
          return
      end if

      ! Every accepted mode (however locate_modes arrived at it -- Newton-
      ! refined, finite-difference fallback, or its own "nothing refined
      ! cleanly" last resort) must itself be inside the registered fit's
      ! valid region. A transient Newton search step landing outside it is
      ! not checked here, and isn't worrying (see check_valid_region's own
      ! comment) -- only what locate_modes actually accepted as real.
      do m = 1, n_modes
          call check_valid_region(erecoil_m(m), pars)
      end do

      ! Predicted peak log-value so small the integral underflows to zero
      if (maxval(H_m(1:n_modes)) < -600.0d0) then
          res = 0.0d0
          return
      end if

      ! One window per mode: +/- 8 sigma around an interior peak; for a
      ! boundary decay, 35 decay lengths puts the truncated tail below
      ! 1e-15 relative.
      do m = 1, n_modes
          if (bnd_m(m)) then
              w_lo(m) = erecoil_min
              w_hi(m) = erecoil_m(m) + 35.0d0 * sig_m(m)
          else
              w_lo(m) = max(erecoil_min, erecoil_m(m) - 8.0d0 * sig_m(m))
              w_hi(m) = erecoil_m(m) + 8.0d0 * sig_m(m)
          end if
          w_ht(m)  = sig_m(m) / 6.0d0
          w_sig(m) = sig_m(m)
      end do

      ! Sort windows by lower edge (n_modes <= 4)
      do m = 1, n_modes - 1
          do j = 1, n_modes - m
              if (w_lo(j) > w_lo(j + 1)) then
                  tmp = w_lo(j);  w_lo(j)  = w_lo(j + 1);  w_lo(j + 1)  = tmp
                  tmp = w_hi(j);  w_hi(j)  = w_hi(j + 1);  w_hi(j + 1)  = tmp
                  tmp = w_ht(j);  w_ht(j)  = w_ht(j + 1);  w_ht(j + 1)  = tmp
                  tmp = w_sig(j); w_sig(j) = w_sig(j + 1); w_sig(j + 1) = tmp
              end if
          end do
      end do

      ! Merge overlapping windows, keeping the finer step
      n_win = 1
      do m = 2, n_modes
          if (w_lo(m) <= w_hi(n_win)) then
              w_hi(n_win)  = max(w_hi(n_win), w_hi(m))
              w_ht(n_win)  = min(w_ht(n_win), w_ht(m))
              w_sig(n_win) = min(w_sig(n_win), w_sig(m))
          else
              n_win = n_win + 1
              w_lo(n_win)  = w_lo(m)
              w_hi(n_win)  = w_hi(m)
              w_ht(n_win)  = w_ht(m)
              w_sig(n_win) = w_sig(m)
          end if
      end do

      ! Edge-guard threshold: the tallest mode sets the scale
      f_star = 0.0d0
      do m = 1, n_modes
          f_star = max(f_star, Ppq_integrand(erecoil_m(m), Ep, Eq, pars, is_ER))
      end do

      res = 0.0d0
      do m = 1, n_win
          ! Guard expansions must not cross into neighbouring windows:
          ! adjacent edges share a point, whose two half-weights sum to
          ! the full trapezoid weight of the union.
          lo_limit = erecoil_min
          if (m > 1) lo_limit = w_hi(m - 1)
          hi_limit = huge(1.0d0)
          if (m < n_win) hi_limit = min(hi_limit, w_lo(m + 1))
          w_lo(m) = max(w_lo(m), lo_limit)

          do guard = 1, 4
              tmp = integrate_piecewise(w_lo(m), w_hi(m), w_ht(m), Ep, Eq, pars, is_ER)
              ! Edge guard: expand if the integrand has not died off at the
              ! window edges (protects against an underestimated sigma)
              f_lo = Ppq_integrand(w_lo(m), Ep, Eq, pars, is_ER)
              f_hi = Ppq_integrand(w_hi(m), Ep, Eq, pars, is_ER)
              need_lo = f_lo > 1.0d-10 * f_star .and. w_lo(m) > lo_limit
              need_hi = f_hi > 1.0d-10 * f_star .and. w_hi(m) < hi_limit
              if (.not. (need_lo .or. need_hi)) exit
              if (need_lo) w_lo(m) = max(lo_limit, w_lo(m) - 4.0d0 * w_sig(m))
              if (need_hi) w_hi(m) = min(hi_limit, w_hi(m) + 4.0d0 * w_sig(m))
          end do
          res = res + tmp
      end do
  end function integrate_Ppq_continuous

  ! Linear interpolation of ytab(xtab) at x, matching numpy.interp:
  ! clamps to the table's end values outside its range.  xtab must be
  ! sorted ascending.
  pure function interp1d(x, xtab, ytab, n) result(y)
      real(c_double), intent(in) :: x
      integer, intent(in) :: n
      real(c_double), intent(in) :: xtab(n), ytab(n)
      real(c_double) :: y
      integer :: lo, hi, mid
      real(c_double) :: t

      if (x <= xtab(1)) then
          y = ytab(1)
      else if (x >= xtab(n)) then
          y = ytab(n)
      else
          ! Binary search for xtab(lo) <= x < xtab(lo+1): xtab is sorted
          ! (build_ridge_table's geomspace), so O(log n) instead of the
          ! O(n) linear scan this replaced -- matters now that
          ! find_window_breakpoints's scan+bisect calls this thousands
          ! of times per region_integral_gl call.
          lo = 1
          hi = n
          do while (hi - lo > 1)
              mid = (lo + hi) / 2
              if (xtab(mid) <= x) then
                  lo = mid
              else
                  hi = mid
              end if
          end do
          t = (x - xtab(lo)) / (xtab(lo + 1) - xtab(lo))
          y = ytab(lo) + t * (ytab(lo + 1) - ytab(lo))
      end if
  end function interp1d

  ! Tabulate the noiseless band ridge Erecoil -> (Ep(Erecoil), Eq(Erecoil)) on a
  ! log-spaced Erecoil grid from 1e-3 keV to erecoil_hi.  Same physics as
  ! band_breakpoints.py: Eq = Y(Erecoil)*Erecoil, Ep = Erecoil*(1 + Y(Erecoil)*V/(1000*eps)),
  ! with Y=1 for the ER band (is_ER) and the Lindhard yield otherwise.
  ! Both are monotone increasing in Erecoil, so this table is invertible by
  ! interpolation (interp1d, via ridge_eq_and_width below).
  pure subroutine build_ridge_table(pars, is_ER, erecoil_hi, n_tab, ep_tab, eq_tab)
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(in) :: erecoil_hi
      integer, intent(in) :: n_tab
      real(c_double), intent(out) :: ep_tab(n_tab), eq_tab(n_tab)
      real(c_double), parameter :: erecoil_lo = 1.0d-3
      real(c_double) :: dlx, erecoil, y_val
      integer :: i

      dlx = (log(erecoil_hi) - log(erecoil_lo)) / real(n_tab - 1, c_double)
      do i = 1, n_tab
          erecoil = exp(log(erecoil_lo) + real(i - 1, c_double) * dlx)
          if (is_ER) then
              y_val = 1.0d0
          else
              y_val = lindhard_yield_zfac(erecoil, pars%k, pars%Zfac)
          end if
          eq_tab(i) = y_val * erecoil
          ep_tab(i) = erecoil * (1.0d0 + y_val * pars%V / (1000.0d0 * pars%eps))
      end do
  end subroutine build_ridge_table

  ! The band's local ridge Eq value and width in the Eq direction at a
  ! given Ep, inverting the tabulated ridge by interpolation.  Mirrors
  ! band_breakpoints.py's eq_ridge()/inner_points_func width derivation
  ! exactly: width = hypot(sigq(ridge), slope * sigp(ep)), slope by
  ! central finite difference of the interpolated ridge.
  pure subroutine ridge_eq_and_width(ep, ep_tab, eq_tab, n_tab, pars, eqr, width)
      real(c_double), intent(in) :: ep
      integer, intent(in) :: n_tab
      real(c_double), intent(in) :: ep_tab(n_tab), eq_tab(n_tab)
      type(detector_params_t), intent(in) :: pars
      real(c_double), intent(out) :: eqr, width
      real(c_double) :: dep, eqr_plus, eqr_minus, slope, sigp_val, sigq_val

      eqr = interp1d(ep, ep_tab, eq_tab, n_tab)
      dep = max(1.0d-3, 0.01d0 * ep)
      eqr_plus  = interp1d(ep + dep, ep_tab, eq_tab, n_tab)
      eqr_minus = interp1d(ep - dep, ep_tab, eq_tab, n_tab)
      slope = (eqr_plus - eqr_minus) / (2.0d0 * dep)
      sigp_val = sigp(ep, pars%eps, pars%V, pars%p0, pars%p10)
      sigq_val = sigq(eqr, pars%q0, pars%q10)
      width = sqrt(sigq_val**2 + (slope * sigp_val)**2)
  end subroutine ridge_eq_and_width

  ! One nested Gauss-Legendre pass at order n_ord: outer do concurrent
  ! over Gauss-Legendre nodes on Ep, inner sequential loop over
  ! Gauss-Legendre nodes spanning the local ridge-centred Eq window from
  ! ridge_eq_and_width (nodes/weights mapped from [-1,1] onto each real
  ! interval). A degenerate window (ridge entirely outside
  ! [eq_min,eq_max]) simply contributes 0.
  ! nodes_ep/n_ord_ep and nodes_eq/n_ord_eq are independent parameters,
  ! but region_integral_gl below always calls this with them equal:
  ! pairing the inner Eq sweep with a lower order than the outer Ep sweep
  ! was tried (reasoning the ridge-centred window needs less resolution)
  ! and measured *slower* overall, since the coarser Eq resolution made
  ! coarse/fine agreement harder to reach, forcing escalation to a higher
  ! Ep order than the matched-order scheme needed -- see the
  ! doubling ladder's pairing below).
  pure function gl_region_pass(ep_min, ep_max, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
      pars, is_ER, n_window_widths, &
      nodes_ep, weights_ep, n_ord_ep, nodes_eq, weights_eq, n_ord_eq) result(res)
      real(c_double), intent(in) :: ep_min, ep_max, eq_min, eq_max
      integer, intent(in) :: n_tab
      real(c_double), intent(in) :: ep_tab(n_tab), eq_tab(n_tab)
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(in) :: n_window_widths
      integer, intent(in) :: n_ord_ep, n_ord_eq
      real(c_double), intent(in) :: nodes_ep(n_ord_ep), weights_ep(n_ord_ep)
      real(c_double), intent(in) :: nodes_eq(n_ord_eq), weights_eq(n_ord_eq)
      real(c_double) :: res

      real(c_double) :: ep_half, ep_mid, ep_i, ep_w_i
      real(c_double) :: eqr, width, eq_lo, eq_hi, eq_half, eq_mid, eq_i, eq_w_i, inner
      integer :: i, j

      ep_half = 0.5d0 * (ep_max - ep_min)
      ep_mid  = 0.5d0 * (ep_max + ep_min)

      res = 0.0d0
      do concurrent (i = 1:n_ord_ep) default(none) reduce(+: res) &
          shared(nodes_ep, weights_ep, nodes_eq, weights_eq, ep_half, ep_mid, &
                 eq_min, eq_max, n_window_widths, &
                 ep_tab, eq_tab, n_tab, pars, is_ER, n_ord_ep, n_ord_eq) &
          local(ep_i, ep_w_i, eqr, width, eq_lo, eq_hi, eq_half, eq_mid, j, eq_i, eq_w_i, inner)

          ep_i   = ep_mid + ep_half * nodes_ep(i)
          ep_w_i = ep_half * weights_ep(i)

          call ridge_eq_and_width(ep_i, ep_tab, eq_tab, n_tab, pars, eqr, width)
          eq_lo = max(eq_min, eqr - n_window_widths * width)
          eq_hi = min(eq_max, eqr + n_window_widths * width)

          inner = 0.0d0
          if (eq_hi > eq_lo) then
              eq_half = 0.5d0 * (eq_hi - eq_lo)
              eq_mid  = 0.5d0 * (eq_hi + eq_lo)
              do j = 1, n_ord_eq
                  eq_i   = eq_mid + eq_half * nodes_eq(j)
                  eq_w_i = eq_half * weights_eq(j)
                  inner  = inner + eq_w_i * integrate_Ppq_continuous(ep_i, eq_i, pars, is_ER)
              end do
          end if

          res = res + ep_w_i * inner
      end do
  end function gl_region_pass

  ! Whether two successive doubling levels agree tightly enough to trust
  ! the finer one -- the auditable check that replaces Cuhre's own
  ! (demonstrably unreliable, at loose tolerances) internal heuristic.
  pure function gl_converged(a, b, epsrel, epsabs) result(ok)
      real(c_double), intent(in) :: a, b, epsrel, epsabs
      logical :: ok
      ok = abs(b - a) <= max(epsabs, epsrel * abs(b))
  end function gl_converged

  ! Locate where the ridge-following Eq window's lower edge crosses
  ! eq_min, or its upper edge crosses eq_max, as Ep sweeps [ep_min,
  ! ep_max] -- i.e. where the max()/min() clipping in gl_region_pass
  ! switches on or off.  A single global Gauss-Legendre rule converges
  ! poorly across that kink (measured: the user's own MCMC target region,
  ! which clips at low Ep, needed order 256 -- ~17s -- to converge without
  ! splitting; ~1s once split at the crossing).  This mirrors why
  ! band_breakpoints.py hands scipy.integrate.quad explicit breakpoints
  ! for the same shape of problem.  A monotone scan-then-bisect: the
  ! window's edges are expected to cross each bound at most once over the
  ! range (they track the monotone ridge), so a modest scan reliably
  ! brackets each crossing before refining it.
  pure subroutine find_window_breakpoints(ep_min, ep_max, eq_min, eq_max, &
      ep_tab, eq_tab, n_tab, pars, n_window_widths, brk, n_brk)
      real(c_double), intent(in) :: ep_min, ep_max, eq_min, eq_max
      integer, intent(in) :: n_tab
      real(c_double), intent(in) :: ep_tab(n_tab), eq_tab(n_tab)
      type(detector_params_t), intent(in) :: pars
      real(c_double), intent(in) :: n_window_widths
      real(c_double), intent(out) :: brk(2)
      integer, intent(out) :: n_brk

      integer, parameter :: n_scan = 200, n_bisect = 60
      real(c_double) :: h, ep_a, ep_b, g_a, g_b, ep_m, g_m, eqr, width
      integer :: i, it

      n_brk = 0
      h = (ep_max - ep_min) / real(n_scan - 1, c_double)

      ! Lower-edge crossing of eq_min
      ep_a = ep_min
      call ridge_eq_and_width(ep_a, ep_tab, eq_tab, n_tab, pars, eqr, width)
      g_a = (eqr - n_window_widths * width) - eq_min
      do i = 2, n_scan
          ep_b = ep_min + real(i - 1, c_double) * h
          call ridge_eq_and_width(ep_b, ep_tab, eq_tab, n_tab, pars, eqr, width)
          g_b = (eqr - n_window_widths * width) - eq_min
          if ((g_a < 0.0d0) .neqv. (g_b < 0.0d0)) then
              do it = 1, n_bisect
                  ep_m = 0.5d0 * (ep_a + ep_b)
                  call ridge_eq_and_width(ep_m, ep_tab, eq_tab, n_tab, pars, eqr, width)
                  g_m = (eqr - n_window_widths * width) - eq_min
                  if ((g_m < 0.0d0) .eqv. (g_a < 0.0d0)) then
                      ep_a = ep_m; g_a = g_m
                  else
                      ep_b = ep_m; g_b = g_m
                  end if
              end do
              n_brk = n_brk + 1
              brk(n_brk) = 0.5d0 * (ep_a + ep_b)
              exit
          end if
          ep_a = ep_b; g_a = g_b
      end do

      ! Upper-edge crossing of eq_max
      ep_a = ep_min
      call ridge_eq_and_width(ep_a, ep_tab, eq_tab, n_tab, pars, eqr, width)
      g_a = (eqr + n_window_widths * width) - eq_max
      do i = 2, n_scan
          ep_b = ep_min + real(i - 1, c_double) * h
          call ridge_eq_and_width(ep_b, ep_tab, eq_tab, n_tab, pars, eqr, width)
          g_b = (eqr + n_window_widths * width) - eq_max
          if ((g_a < 0.0d0) .neqv. (g_b < 0.0d0)) then
              do it = 1, n_bisect
                  ep_m = 0.5d0 * (ep_a + ep_b)
                  call ridge_eq_and_width(ep_m, ep_tab, eq_tab, n_tab, pars, eqr, width)
                  g_m = (eqr + n_window_widths * width) - eq_max
                  if ((g_m < 0.0d0) .eqv. (g_a < 0.0d0)) then
                      ep_a = ep_m; g_a = g_m
                  else
                      ep_b = ep_m; g_b = g_m
                  end if
              end do
              n_brk = n_brk + 1
              brk(n_brk) = 0.5d0 * (ep_a + ep_b)
              exit
          end if
          ep_a = ep_b; g_a = g_b
      end do
  end subroutine find_window_breakpoints

  ! Sum of gl_region_pass over a set of adjacent Ep sub-intervals
  ! (n_seg segments, ep_bounds(1:n_seg+1) the sorted boundaries) -- lets
  ! region_integral_gl split at the breakpoints found above while reusing
  ! gl_region_pass unchanged on each piece.
  pure function gl_multi_segment_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
      pars, is_ER, n_window_widths, &
      nodes_ep, weights_ep, n_ord_ep, nodes_eq, weights_eq, n_ord_eq) result(res)
      integer, intent(in) :: n_seg
      real(c_double), intent(in) :: ep_bounds(n_seg + 1)
      real(c_double), intent(in) :: eq_min, eq_max
      integer, intent(in) :: n_tab
      real(c_double), intent(in) :: ep_tab(n_tab), eq_tab(n_tab)
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(in) :: n_window_widths
      integer, intent(in) :: n_ord_ep, n_ord_eq
      real(c_double), intent(in) :: nodes_ep(n_ord_ep), weights_ep(n_ord_ep)
      real(c_double), intent(in) :: nodes_eq(n_ord_eq), weights_eq(n_ord_eq)
      real(c_double) :: res
      integer :: s

      res = 0.0d0
      do s = 1, n_seg
          res = res + gl_region_pass(ep_bounds(s), ep_bounds(s + 1), eq_min, eq_max, &
                                      ep_tab, eq_tab, n_tab, pars, is_ER, n_window_widths, &
                                      nodes_ep, weights_ep, n_ord_ep, nodes_eq, weights_eq, n_ord_eq)
      end do
  end function gl_multi_segment_pass

  ! adr/0018's own empirical finding: gl_region_pass's outer Ep-GL-node
  ! spacing (sized from the *continuous* ridge width) does not reliably
  ! resolve a registered fit's delta line -- measured ~2-3% disagreement
  ! against an independent reference (adr/0018_delta_region_integral_
  ! measurement.py) at the requested epsrel, well outside tolerance. This
  ! is a dedicated 2D Gauss-Legendre pass instead, windowed in BOTH
  ! directions (not just Eq, since the delta has no Ep ridge to sweep --
  ! it is a single deterministic point, not a continuous curve) around
  ! the line's own (Ep0, Eq0), same mapping build_ridge_table uses and
  ! same n_window_widths/sigp/sigq convention as the continuum's own
  ! ridge window. Returns the integral of bare PpqCondN over the box
  ! (clipped to the window) -- the caller multiplies by w_line, mirroring
  ! how integrate_Ppq's own per-point delta term is applied.
  pure function delta_region_pass(ep_min, ep_max, eq_min, eq_max, pars, is_ER, e_line, &
      n_window_widths, nodes, weights, n_ord) result(res)
      real(c_double), intent(in) :: ep_min, ep_max, eq_min, eq_max
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(in) :: e_line, n_window_widths
      integer, intent(in) :: n_ord
      real(c_double), intent(in) :: nodes(n_ord), weights(n_ord)
      real(c_double) :: res

      real(c_double) :: y_val, ep0, eq0, sp_val, sq_val
      real(c_double) :: ep_lo, ep_hi, eq_lo, eq_hi
      real(c_double) :: ep_half, ep_mid, ep_i, ep_w_i, eq_half, eq_mid, eq_i, eq_w_i, inner
      integer :: i, j

      if (is_ER) then
          y_val = 1.0d0
      else
          y_val = lindhard_yield_zfac(e_line, pars%k, pars%Zfac)
      end if
      eq0 = y_val * e_line
      ep0 = e_line * (1.0d0 + y_val * pars%V / (1000.0d0 * pars%eps))
      sp_val = sigp(ep0, pars%eps, pars%V, pars%p0, pars%p10)
      sq_val = sigq(eq0, pars%q0, pars%q10)

      ep_lo = max(ep_min, ep0 - n_window_widths * sp_val)
      ep_hi = min(ep_max, ep0 + n_window_widths * sp_val)
      eq_lo = max(eq_min, eq0 - n_window_widths * sq_val)
      eq_hi = min(eq_max, eq0 + n_window_widths * sq_val)

      res = 0.0d0
      if (ep_hi <= ep_lo .or. eq_hi <= eq_lo) return

      ep_half = 0.5d0 * (ep_hi - ep_lo)
      ep_mid  = 0.5d0 * (ep_hi + ep_lo)
      eq_half = 0.5d0 * (eq_hi - eq_lo)
      eq_mid  = 0.5d0 * (eq_hi + eq_lo)

      do concurrent (i = 1:n_ord) default(none) reduce(+: res) &
          shared(nodes, weights, ep_half, ep_mid, eq_half, eq_mid, pars, is_ER, e_line, n_ord) &
          local(ep_i, ep_w_i, j, eq_i, eq_w_i, inner)
          ep_i   = ep_mid + ep_half * nodes(i)
          ep_w_i = ep_half * weights(i)
          inner = 0.0d0
          do j = 1, n_ord
              eq_i   = eq_mid + eq_half * nodes(j)
              eq_w_i = eq_half * weights(j)
              inner  = inner + eq_w_i * PpqCondN(e_line, ep_i, eq_i, pars, is_ER)
          end do
          res = res + ep_w_i * inner
      end do
  end function delta_region_pass

  ! region_integral_gl's own doubling ladder calls this instead of
  ! gl_multi_segment_pass directly: adds the registered fit's delta
  ! contribution (if any) at the SAME order as the continuum pass, so the
  ! existing doubling/convergence machinery verifies both parts together
  ! rather than needing a second, separate convergence check.
  pure function full_region_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
      pars, is_ER, n_window_widths, nodes, weights, n_ord) result(res)
      integer, intent(in) :: n_seg
      real(c_double), intent(in) :: ep_bounds(n_seg + 1)
      real(c_double), intent(in) :: eq_min, eq_max
      integer, intent(in) :: n_tab
      real(c_double), intent(in) :: ep_tab(n_tab), eq_tab(n_tab)
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(in) :: n_window_widths
      integer, intent(in) :: n_ord
      real(c_double), intent(in) :: nodes(n_ord), weights(n_ord)
      real(c_double) :: res
      type(perecoil_fit_t) :: f

      res = gl_multi_segment_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                   pars, is_ER, n_window_widths, &
                                   nodes, weights, n_ord, nodes, weights, n_ord)
      if (pars%table_handle > 0) then
          ! A genuine local copy, not `associate` -- see check_valid_region's
          ! own comment on this.
          f = fit_registry(pars%table_handle)
          if (f%w_line > 0.0d0) then
              res = res + f%w_line * delta_region_pass(ep_bounds(1), ep_bounds(n_seg + 1), &
                  eq_min, eq_max, pars, is_ER, f%e_line, n_window_widths, nodes, weights, n_ord)
          end if
      end if
  end function full_region_pass

  ! Reject parameter sets the physics model cannot evaluate, up front and
  ! loudly.  The resolution model sigp^2 = p0^2 + (p10^2 - p0^2)(Ep/c)^2
  ! (likewise sigq) goes negative at high energy whenever p10 < p0 (q10 <
  ! q0), and the resulting NaNs previously sent the integrator into its
  ! slowest fallback paths -- minutes per call instead of a fast failure --
  ! which is intolerable inside an MCMC where a bad proposal must just be
  ! rejected.  All checks are written as .not. (x > ...) so NaN inputs
  ! fail them too.  Shared by every entry point that builds a
  ! detector_params_t (Ppq_NR/Ppq_ER directly; Ppq_region_NR/Ppq_region_ER
  ! via validate_region_inputs below) -- Ppq_NR/Ppq_ER used to only check
  ! F0 == 0.0d0, so e.g. a negative F0 or p10 < p0 reached the integrator
  ! and came back as a silent NaN instead of failing here.
  pure subroutine validate_params(pars, is_ER)
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER

      if (.not. (pars%table_handle >= 0 .and. pars%table_handle <= fit_registry_count)) &
          error stop "invalid parameters: table_handle is not 0 (closed form) or a handle " // &
              "returned by PErecoil_fit_register"
      if (.not. (pars%F0 > 0.0d0)) &
          error stop "invalid parameters: Fano factor F0 must be > 0"
      if (.not. (pars%eps > 0.0d0)) &
          error stop "invalid parameters: eps must be > 0"
      if (.not. (1.0d0 + pars%V / (pars%eps * 1.0d3) > 0.0d0)) &
          error stop "invalid parameters: need 1 + V/(1000*eps) > 0"
      if (.not. (pars%p0 > 0.0d0 .and. pars%q0 > 0.0d0)) &
          error stop "invalid parameters: p0 and q0 must be > 0"
      if (.not. (pars%p10 >= pars%p0)) &
          error stop "invalid parameters: p10 < p0 makes the phonon resolution sigp^2 negative at high energy"
      if (.not. (pars%q10 >= pars%q0)) &
          error stop "invalid parameters: q10 < q0 makes the charge resolution sigq^2 negative at high energy"
      if (.not. is_ER) then
          if (.not. (pars%k > 0.0d0)) &
              error stop "invalid parameters: k must be > 0"
          if (.not. (pars%Zfac > 0.0d0 .and. pars%Zfac < huge(1.0d0))) &
              error stop "invalid parameters: Z must be > 0"
      end if
  end subroutine validate_params

  ! Region-bound/tolerance checks specific to Ppq_region_NR/Ppq_region_ER,
  ! plus the shared physics checks above.
  pure subroutine validate_region_inputs(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      pars, is_ER)
      real(c_double), intent(in) :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER

      if (.not. (ep_max > ep_min .and. eq_max > eq_min)) &
          error stop "Ppq_region_NR/Ppq_region_ER: invalid region: need ep_max > ep_min and eq_max > eq_min"
      if (.not. (epsrel >= 0.0d0 .and. epsabs >= 0.0d0)) &
          error stop "Ppq_region_NR/Ppq_region_ER: invalid tolerance: epsrel and epsabs must be >= 0"
      call validate_params(pars, is_ER)
  end subroutine validate_region_inputs

  ! Doubling-verified driver for Ppq_region_NR/Ppq_region_ER:
  ! order 32 vs 64, then 64 vs 128, then 128 vs 256; accepts the finer
  ! estimate the first time two successive orders agree within
  ! max(epsabs, epsrel*|result|), or returns NaN (see below) if order
  ! 256 still hasn't converged rather than silently returning an
  ! unverified number -- see the module header comment above for why this
  ! replaced an earlier Cuba/Cuhre implementation.  The outer Ep range is
  ! first split at any window-clipping breakpoints (find_window_breakpoints)
  ! so each Gauss-Legendre pass only ever integrates a smooth piece.
  !
  ! A subroutine, not a function returning res: a pure FUNCTION's dummy
  ! arguments must all be intent(in)/value (unlike a pure SUBROUTINE,
  ! which may have intent(out) ones -- gfortran rejects the function form
  ! with error_estimate as a second output), matching PpqFort_version's
  ! own subroutine-not-function precedent for the same reason.
  pure subroutine region_integral_gl(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, &
      pars, is_ER, res, error_estimate)
      use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
      real(c_double), intent(in) :: ep_min, ep_max, eq_min, eq_max, epsrel, epsabs
      type(detector_params_t), intent(in) :: pars
      logical, intent(in) :: is_ER
      real(c_double), intent(out) :: res
      ! |result_2N - result_N| for whichever doubling pair converged (or,
      ! on failure, the 128/256 pair) -- see
      ! Ppq_region_NR_with_error/ER_with_error's own comment in
      ! Ppq_fort_m.f90 for what this is and is not. Every caller gets
      ! this computed (negligible cost next to the GL passes themselves);
      ! Ppq_region_NR/ER just don't pass it on to their own caller.
      real(c_double), intent(out) :: error_estimate

      real(c_double), parameter :: n_window_widths = 8.0d0
      integer, parameter :: n_tab = region_ridge_n_tab
      real(c_double) :: ep_tab(n_tab), eq_tab(n_tab)
      real(c_double) :: erecoil_hi, brk(2), tmp
      integer :: n_brk, n_seg
      real(c_double) :: ep_bounds(4)
      real(c_double) :: res32, res64, res128, res256

      call validate_region_inputs(ep_min, ep_max, eq_min, eq_max, epsrel, epsabs, pars, is_ER)

      erecoil_hi = max(ep_max, eq_max) * 1.5d0 + 10.0d0
      call build_ridge_table(pars, is_ER, erecoil_hi, n_tab, ep_tab, eq_tab)

      call find_window_breakpoints(ep_min, ep_max, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                    pars, n_window_widths, brk, n_brk)
      if (n_brk == 2 .and. brk(1) > brk(2)) then
          tmp = brk(1); brk(1) = brk(2); brk(2) = tmp
      end if
      select case (n_brk)
      case (0)
          n_seg = 1
          ep_bounds(1:2) = [ep_min, ep_max]
      case (1)
          n_seg = 2
          ep_bounds(1:3) = [ep_min, brk(1), ep_max]
      case default
          n_seg = 3
          ep_bounds(1:4) = [ep_min, brk(1), brk(2), ep_max]
      end select

      ! Tried pairing the inner Eq sweep with the next-LOWER order than
      ! the outer Ep sweep (32/16, 64/32, ...), reasoning that the
      ! ridge-centred window needs less resolution -- measured slower
      ! overall despite each level costing less, because the coarser Eq
      ! resolution made coarse/fine agreement harder to reach, forcing
      ! escalation to a higher Ep order than the matched-order scheme
      ! needed.  Kept both orders equal per level instead.
      res32 = full_region_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                pars, is_ER, n_window_widths, gl_nodes_32, gl_weights_32, 32)
      res64 = full_region_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                pars, is_ER, n_window_widths, gl_nodes_64, gl_weights_64, 64)
      if (gl_converged(res32, res64, epsrel, epsabs)) then
          res = res64
          error_estimate = abs(res64 - res32)
          return
      end if

      res128 = full_region_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                 pars, is_ER, n_window_widths, gl_nodes_128, gl_weights_128, 128)
      if (gl_converged(res64, res128, epsrel, epsabs)) then
          res = res128
          error_estimate = abs(res128 - res64)
          return
      end if

      res256 = full_region_pass(ep_bounds, n_seg, eq_min, eq_max, ep_tab, eq_tab, n_tab, &
                                 pars, is_ER, n_window_widths, gl_nodes_256, gl_weights_256, 256)
      if (gl_converged(res128, res256, epsrel, epsabs)) then
          res = res256
          error_estimate = abs(res256 - res128)
          return
      end if

      ! NaN, not error stop: this is a legitimate, sometimes-expected
      ! outcome (a tight epsrel/epsabs against a region with genuinely
      ! hard-to-resolve small-scale behavior -- adr/0012-perecoil-
      ! handles-register-a-fit-not-a-table.md found exactly this near the
      ! phonon resolution model's degenerate edge, p10 -> p0, which is
      ! why a registered PErecoil must be a smooth fit, not a table),
      ! not a programming error like the validate_region_inputs guards
      ! above. error stop would kill the whole process with no recourse
      ! -- including a long MCMC run or table-building pass over a
      ! single bad grid point. Ppq_region_NR/Ppq_region_ER's Python
      ! wrapper turns this NaN into a catchable GLConvergenceError
      ! instead, preserving the original "never return an unverified
      ! number silently" guarantee while letting a caller (e.g.
      ! goodness_of_fit.make_region_integral_NR/ER) decide to retry
      ! with a looser tolerance rather than dying outright.
      res = ieee_value(res, ieee_quiet_nan)
      error_estimate = abs(res256 - res128)
  end subroutine region_integral_gl

end submodule Ppq_fort_s
