# 0020. A Gaussian line term for PErecoil, ported from Ba-133 ER

Status: Accepted
Date: 2026-12-08

## Context

`adr/0019`'s own Consequences section flagged this as the deliberately deferred second half
of the same underlying gap: Ba-133 ER's own real recoil spectrum needs the same bump term
`adr/0019` just added, **plus** a genuine Gaussian-in-Erecoil line for 4 of its 14 detectors
-- a real, resolution-broadened gamma line, not `adr/0018`'s exact-delta `e_line`/`w_line`
mechanism (meant for a line narrow enough to treat as exactly monoenergetic; Ba-133's own
350-390 keV line structure is wide enough, at this detector's own resolution, that treating
it as an exact delta would be the wrong model, not merely an approximation of one).

`nrFanoII_paper2022/analysis_notebooks/Ba_ER_Bump_and_Line_Fitting_amy.ipynb`'s own already-
reviewed investigation, across all 14 Ba-133 ER detectors, settled on three detector groups
sharing one uniform formula:

```
base(x)       = sum(a_i*exp(-x/b_i), i=1..n) + C          # n = 1 or 2, per detector
bump(x)       = Abump * (erf((x-s)/w) - erf((x-s1)/w)) * (B*exp(-(x-s1)/e) + (1-B)*exp(-(x-s1)/f))
gauss_line(x) = Agauss * exp(-0.5*((x-mu)/sigma)**2)        # amplitude 0 for 10 of 14 detectors
density       = base(x) + bump(x) + gauss_line(x)
```

- **432, 434, 435, 444** (a real, resolvable 350-390 keV line, confirmed independently for
  all four and consistent with `extract_erecoil_tables_ba.py`'s own documented Ba-133 gamma
  line list): keep the Gaussian. `mu` lands at 352-372 keV (an interior optimum, not pinned
  to either edge of the fit's own `[330, 400]` search window) with `sigma` ~12-32 keV (~3-9%
  fractional resolution at this energy). Dropping the Gaussian changes the *normalization
  integral* enough to matter for two of the four (432: +1.44%, 434: +1.33%, at
  `erecoil_max=450`) -- not free to omit even though evaluating it costs nothing in the
  production analysis's own low-Erecoil range, where it is indistinguishable from 0.
  `erecoil_max`/`valid_max` = 450 keV (converges to <1% bias from the true, much larger
  physical range); `valid_min` = each detector's own near-threshold trust boundary (from
  `extract_erecoil_tables.py`'s `correct_nr_threshold_turnon`).
- **402, 405, 413, 415, 422, 424, 425, 426** (no line feature, full real-data range): no
  Gaussian (`Agauss` absent), same `erecoil_max`/`valid_max` = 450 keV, same `valid_min`
  convention.
- **436, 445** (an unrepresentable 330-390 keV feature neither the bump nor a Gaussian
  fits): no Gaussian either, but truncated to a `<=290 keV`-only fit instead of the full
  range -- a real improvement for 436 specifically (chi2/dof 2.339 -> 1.239), no cost for
  445 (1.380 -> 1.034). `erecoil_max`/`valid_max` match that fit's own real data extent
  exactly (~286-290 keV, detector-specific) rather than the round 450 keV the other two
  groups get -- there is no reason to push the normalization integral's own upper bound past
  the one place real data (and the fit trained on it) actually ends.

A uniform production *formula* across all three groups despite the different parameter
sets, per that notebook's own recommendation: always evaluate base+bump+gauss_line, with
`Agauss` simply absent (not a value forced to `0.0` by a conditional branch) for 10 of 14
detectors -- the same "a group of params is either all present or all absent" convention
`PErecoilFit` already uses for the bump and for `e_line`/`w_line`, so no new mechanism is
needed to support this.

As with `adr/0019`, two questions shaped this record before any code was written:

1. **Is the Gaussian line a new family, a new composable piece, or a variant of the bump?**
   Not the bump: a Gaussian and an erf-windowed two-exponential mixture are different
   shapes, and Ba's own 4 line-carrying detectors also need the bump term *independently*
   (both features are present together). Not a new family either, for the same reason
   `adr/0018`/`0019` already gave for the turn-off, delta line, and bump: present or absent,
   orthogonal to family, additive. One more optional, composable piece.
2. **Does `locate_modes` need new machinery for a narrower peak than the bump's own?** A
   Gaussian (sigma ~12-32 keV here) is narrower and a structurally different shape than the
   bump's own erf-windowed double-exponential mixture -- `adr/0019`'s own measurement does
   not automatically transfer, and was treated as a real, separate empirical question rather
   than assumed to generalize.

## Decision

1. **The Gaussian line is one more optional, composable piece on `PErecoilFit`**, not a new
   family and not a variant of the bump: `gauss_amplitude`, `gauss_mu`, `gauss_sigma`. All
   three required together; `gauss_sigma` must be `> 0`. Added OUTSIDE any turn-on/turn-off
   gating, same reasoning as the bump: a real gamma line is a feature at its own fixed
   energy, physically independent of a near-threshold trigger-efficiency ramp or a far-edge
   floor cutoff. `gauss_amplitude` is folded into this fit's own normalization integral,
   exactly like `C`, `a`, `w_line`, and `bump_amplitude` already are; `gauss_mu`/`gauss_sigma`
   (a location/width, not an amplitude) cross through unnormalized. Unlike `e_line`, `gauss_mu`
   is not checked against `[valid_min, valid_max]` at construction -- it is an ordinary
   smooth term through the general quadrature machinery, not the delta line's exact
   collapse that needs its own location validated the way a true point mass does.
2. **Fortran: one more extension to the existing generic registration.** `perecoil_fit_t`
   gains the three gauss fields (defaulted to `0.0d0`); `PErecoil_fit_register`'s `bind(c)`
   signature gains them, inserted between the bump's own seven fields and `valid_min`/
   `valid_max` -- another breaking ABI change, safe for the same reason every prior one was:
   nothing at the current version has shipped. The Gaussian line's own presence sentinel is
   `gauss_amplitude` (required `> 0` when present, same convention as `w_line`/
   `bump_amplitude`). `eval_fit` gains the Gaussian's own contribution, added after the
   bump's, mirroring the Python side exactly.
3. **`locate_modes` needed no change for this narrower peak either -- measured, not
   assumed.** Registered a fit carrying both a bump (Erecoil in [150, 160]) and a Gaussian
   line (`gauss_mu=360`, `gauss_sigma=15`, consistent with the real fitted range) on the ER
   band (Ba's own band; `y=1` fixed, no Lindhard-yield conversion needed, unlike the bump's
   own NR cross-check in `adr/0019`) and compared the compiled `Ppq_ER` against
   `Ppq_py.py`'s own independent `Ppq_inspect_ER` at the Gaussian's own deterministic ridge
   location (`Ep0 = gauss_mu*(1 + V/(1000*eps))`, `Eq0 = gauss_mu`) and a point far from it.
   Both agree with the independent reference to within the requested tolerance (`rtol=1e-2`)
   -- the existing log-spaced-scan-plus-Newton-refine finds this narrower peak correctly
   too, with no seeding from the Gaussian's own known `gauss_mu` needed. This cross-check
   lives permanently in `test/python/test_erecoil_table_fortran.py`, same reasoning as
   `adr/0019`'s own bump cross-check for not keeping a separate standalone measurement
   script.
4. **`fit_sum_of_exponentials_plus_bump` gains an optional `fit_gauss_line` toggle**, rather
   than a separate dedicated function: the fitting procedure (many independent rng seeds,
   `check_fit_against_events`-based distinct-local-optima selection) is identical either
   way, and the function already varies its own parameter count by `n_terms` (1 or 2
   exponentials, needed for Ba's own 432/434/444 vs 435 split) -- `fit_gauss_line` is the
   same kind of variation, not a reason to duplicate ~150 lines of shared restart/selection
   logic. `gauss_mu` is fit via a logistic transform mapped into `gauss_mu_bounds` (default
   `(330.0, 400.0)`, matching the notebook's own `MU_LO`/`MU_HI`) so it always stays within
   the window a real, known gamma line is expected to fall in; `gauss_sigma` as
   `exp(log_sigma_g)`. A candidate whose fitted `gauss_sigma` falls below
   `gauss_sigma_floor` (default `3.0`, matching the notebook's own `SIGMA_G_FLOOR`) is
   discarded outright -- the notebook's own guard against a numerically-degenerate
   near-delta collapse masquerading as a real, resolution-broadened line.
5. **Real per-detector numbers, and the 436/445 truncated-fit and valid-region conventions,
   are a separate follow-up**, same reasoning as `adr/0019`'s own Decision point 5: the
   notebook's own fitted `popt` arrays were never saved at full precision, so a real refit
   directly against the real calibration data in `nrFanoII_paper2022` is needed; only the
   resulting coefficients, not raw per-event data, then cross into this (public) repo.

## Consequences

- **One more optional piece on `PErecoilFit`, `fortran_params` (now 21 positional fields),
  `sha256`, and `perecoil_identity()`** -- every existing fit is unaffected
  (`gauss_amplitude or 0.0` crosses as the same "not present" sentinel every prior optional
  piece already uses).
- **Ba-133 ER's own bump+line family, flagged as deferred by `adr/0019`'s own Consequences
  section, is no longer ad hoc notebook code once the real per-detector numbers (Decision
  point 5) land** -- the mechanism itself is complete and tested; only the real-data refit
  remains, mirroring exactly where Cf-252 ER's own step-floor+bump family stood after
  `adr/0019` landed.
- A single uniform evaluator (Python and Fortran) now serves all three of Ba's own detector
  groups, differing only in which optional pieces (bump always; Gaussian for 4; a narrower
  `erecoil_max`/`valid_max` for 2) each detector's own stored coefficients carry -- no
  per-group branching needed anywhere in `erecoil_fit.py` or `Ppq_fort_s.f90`.
- Fortran compilation verified via `Dockerfile_gfortran`; all three existing test suites
  (`test_erecoil_fit.py`, `test_erecoil_table_fortran.py`, `test_normgrid.py`) pass unchanged
  alongside the new Gaussian-line-specific tests in each.
