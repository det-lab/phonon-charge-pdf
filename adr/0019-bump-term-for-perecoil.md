# 0019. An erf-windowed "bump" term for PErecoil, ported from Cf-252 ER

Status: Accepted
Date: 2026-12-08

## Context

`adr/0016` flagged, and left unresolved, that Cf-252 ER's own real recoil spectrum needs a
baseline (two exponentials plus a step-gated constant floor -- already representable by
`PErecoilFit`'s `x0_off`/`w0_off`, `adr/0018`) **plus** a separate, localized feature a plain
sum of exponentials cannot represent at all: `nrFanoII_paper2022/analysis_notebooks/
Cf_ER_Bump_Fitting_amy.ipynb` found this, ad hoc, as a notebook-local model never ported into
this library, with its own local `ValidRegionError`/`evaluate_checked` standing in for what
`PErecoilFit`'s real `valid_min`/`valid_max` mechanism (`adr/0016`) already does properly.

That notebook's own investigation, measured against all 14 Cf-252 ER detectors (chi2/dof
0.93-1.80, KSp mostly 0.69-0.998):

```
step(x)  = 0.5 * (1 - erf((x - x0) / w0))          # x0 = detector's own data_max, w0 = 0.05*x0
base(x)  = a1*exp(-x/b1) + a2*exp(-x/b2) + C*step(x)
bump(x)  = Abump * (erf((x-s)/w) - erf((x-s1)/w)) * (B*exp(-(x-s1)/e) + (1-B)*exp(-(x-s1)/f))
density  = base(x) + bump(x)                        # s1 = s + gap, gap > 0
```

Two alternatives were tried against the same data and rejected before settling on this
shape: a plain third exponential term in place of the bump (worse for detector 436; no
single decay length consistent across all 14 detectors), and dropping the step floor's `C`
entirely (436 needs it; 422 doesn't -- a model-wide choice is wrong for one of them either
way).

Two questions shaped this record before any code was written:

1. **Is this a new family, or a new composable piece?** `adr/0018` already established the
   pattern -- `x0_off`/`w0_off`, `x_on`/`w_on`, `e_line`/`w_line` are independent, optional
   additions on top of either base family, not new family strings. The bump fits the same
   shape: present or absent, orthogonal to whether a turn-on is present, additive rather
   than multiplicative.
2. **Does the compiled quadrature's mode-finding (`locate_modes`, `src/Ppq_fort_s.f90`)
   need new machinery to handle a second, separate peak in Erecoil space?** Unlike
   `adr/0018`'s delta line, a bump is genuinely continuous and must go through the ordinary
   quadrature path, not an exact collapse. `locate_modes` was already built to locate
   *every* local maximum of `log(registered density) + closed-form log-N-approximation` on
   a log-spaced scan, refined by Newton iteration, into a `max_modes`-sized array -- not
   just a single ridge -- so this was a real but answerable empirical question, not an
   assumed architecture gap, and was measured rather than assumed (see Decision point 3).

## Decision

1. **The bump is one more optional, composable piece on `PErecoilFit`**, not a new family:
   `bump_amplitude`, `bump_onset`, `bump_offset`, `bump_edge_width`, `bump_decay_1`,
   `bump_decay_2`, `bump_decay_mix` (named for their role, not the notebook's own
   single-letter fit-time variables `Abump, s, s1, w, e, f, B` -- `PErecoilFit` stores
   already-fitted values, not fit-time parameters, so there's no reparametrization reason to
   keep them terse). All seven required together; `bump_offset` must be `>` `bump_onset`
   (checked directly, rather than carrying a separate "gap" value the way the notebook's own
   `log_gap` reparametrization did -- not needed once this is a stored, already-fitted
   value instead of something a nonlinear fit needs to keep positive on every iteration);
   `bump_decay_mix` must fall in `[0, 1]`. Added OUTSIDE any turn-on/turn-off gating: a bump
   models a feature at its own fixed energy, physically independent of a near-threshold
   trigger-efficiency ramp or a far-edge floor cutoff -- `_density_bump`/`eval_fit`
   (Python/Fortran) both add it after, not inside, the turn-on multiplication.
   `bump_amplitude` is folded into this fit's own normalization integral, exactly like `C`,
   `a`, and `w_line` already are; the other six (locations/widths/a mixing fraction) cross
   through unnormalized, like `x0_off`/`w0_off`/`e_line` already do. No closed-form
   antiderivative exists once the bump is combined with the rest (numeric quadrature,
   `scipy.integrate.quad`), same dispatch precedent the turn-on/turn-off pieces already
   established in `_raw_integral`.
2. **Fortran: one more extension to the existing generic registration, not a new entry
   point.** `perecoil_fit_t` gains the seven bump fields (defaulted to `0.0d0`, so every
   existing registration is unaffected); `PErecoil_fit_register`'s `bind(c)` signature gains
   them, inserted between `e_line`/`w_line` and `valid_min`/`valid_max` -- another breaking
   ABI change, safe for the same reason `adr/0012`/`0016`/`0018`'s own version bumps were:
   nothing at the current version has shipped. The bump's own presence sentinel is
   `bump_amplitude` specifically (required `> 0` when present, same convention as `w_line`)
   -- **not** `bump_decay_mix`, which can legitimately be `0.0` on a present bump (fully
   weighted to `bump_decay_2`). `eval_fit` gains the bump's own contribution, added after the
   turn-on multiplication, mirroring the Python side exactly.
3. **`locate_modes` needed no change -- measured, not assumed.** Registered a bump-carrying
   NR fit (two exponentials, a far-edge turn-off, and a bump at Erecoil in [150, 160]) and
   compared the compiled `Ppq_NR` against `Ppq_py.py`'s own independent, brute-force
   reference (`Ppq_inspect_NR`, a from-scratch Python peak scan + `scipy.integrate.quad`,
   never touching `locate_modes` at all) at two points: the bump's own deterministic ridge
   location (`Ep0, Eq0` from the same `Erecoil -> (Ep, Eq)` mapping `adr/0018`'s own
   measurement used) and a low-energy point far from the bump. Both agree with the
   independent reference to within the requested tolerance (`rtol=1e-2`) -- `locate_modes`'s
   existing log-spaced-scan-plus-Newton-refine already finds the bump's own added peak
   correctly, with no seeding from the bump's own known `bump_onset`/`bump_offset` needed.
   This cross-check now lives permanently in `test/python/test_erecoil_table_fortran.py`
   (not just a one-off measurement script, unlike `adr/0018`'s delta region-integral
   measurement, since there was no separate new Fortran code path here to keep a standalone
   artifact of -- the existing mode-finding machinery is the thing under test, and it
   already has its own regression coverage for every other family).
4. **New fitting function `fit_sum_of_exponentials_plus_bump`**, mirroring
   `fit_turnon_times_sum_of_exponentials`'s own established conventions: reparametrized
   space internal to `curve_fit` (squared amplitudes, log decay-lengths/widths, the
   onset-offset gap as `exp(log_gap)` so the offset always stays past the onset, the decay
   mix via a logistic transform), many independent rng seeds, and selecting among the best
   few *distinct* local optima (`_popt_distance`-deduplicated) by a Kolmogorov-Smirnov check
   against the real unbinned events via `check_fit_against_events`, not chi2 alone.
   `x0_off`/`w0_off` are NOT fit -- fixed at the real events' own `max(erecoil_events)` and
   `0.05 * that`, matching the notebook's own convention exactly (the detector's own real
   data edge, not `_default_turnoff_at_edge`'s far-out placement meant only to make an
   otherwise-unconstrained `C` numerically inert).
5. **Real per-detector numbers are a separate follow-up, not part of this record.** The
   notebook's own fitted `popt` arrays for all 14 Cf-252 ER detectors were never saved at
   full precision (only printed chi2/KSp summaries) -- porting them with real fidelity needs
   a fresh refit directly against the real calibration data in `nrFanoII_paper2022` (using
   the mechanism and conventions this record establishes), which only the resulting
   coefficients -- not raw per-event data -- then need to cross into this (public) repo.

## Consequences

- **One more optional piece on `PErecoilFit`, `fortran_params`, `sha256`, and
  `perecoil_identity()`** -- every existing fit is unaffected (`bump_amplitude or 0.0`
  crosses as the same "not present" sentinel every prior optional piece already uses).
- **`fit_turnoff_const_plus_delta`'s own docstring claim -- "there is no remaining reason to
  treat this family differently from the turn-on one" -- now also applies to this one**:
  `fit_sum_of_exponentials_plus_bump` uses the same multi-seed/KS-selection pattern from the
  start, never needed a chi2-only interim stage the way the delta family briefly did
  (`adr/0018`'s own follow-up, closed in this same working session).
- **Cf-252 ER's step-floor family, flagged as an open gap since `adr/0013`/`0016`, is no
  longer ad hoc notebook code once the real per-detector numbers (Decision point 5) land** --
  the mechanism itself is complete and tested; only the real-data refit remains.
- **Ba-133 ER's own bump+line family (a similar bump, plus a genuine Gaussian-in-Erecoil
  line for 4 of its 14 detectors) is a separate, later record**, not part of this one --
  phased deliberately so the bump term lands and gets its own `locate_modes` verification in
  the simpler case (no Gaussian line) first.
- Fortran compilation verified via `Dockerfile_gfortran`; all three existing test suites
  (`test_erecoil_fit.py`, `test_erecoil_table_fortran.py`, `test_normgrid.py`) pass unchanged
  alongside the new bump-specific tests in each.
