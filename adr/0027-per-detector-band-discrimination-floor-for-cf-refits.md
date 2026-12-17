# 0027. A per-detector NR/ER classification-confidence floor for the Cf-252 refits

Status: Accepted
Date: 2026-12-16

## Context

`adr/0019`/`adr/0021`'s Cf-252 ER/NR refits (`nrFanoII_paper2022/analysis_notebooks/
cf_er_bump_refit.py`, `cf_nr_turnon_refit.py`) train on `band_mask`-classified data above
only a single global `EP_MIN=2.0` floor (`nrFanoII_paper2022/scripts/
extract_erecoil_tables.py`). `band_mask` itself is a fixed, hand-drawn line in `(Ep, Eq)`
space -- it says which side of the line an event is on, not how confidently that side is
the correct one. Both NR and ER are, to good approximation, fixed-angle rays from the
origin with different slopes, so they geometrically converge toward each other near the
origin regardless of how real the underlying separation is further out -- below some
detector-specific radius, a meaningful fraction of events `band_mask` calls "NR" or "ER"
are plausibly the other band, misclassified purely from proximity, not from a real
statistical basis. `NR_EQ_MIN` (same module) is a different, NR-only cut -- a noise-tail
population within the NR band, not a classification-confidence problem between the two
bands.

`nrFanoII_paper2022/analysis_notebooks/band_separation_significance_413.ipynb` and
`band_separation_significance_all14.ipynb` (2026-12-16) quantified this directly: for each
detector, found the critical radius `r*` where a fixed-anchor `valley_ratio` metric (KDE
density at the `band_mask` boundary's own angle, relative to each population's own
characteristic angle in a safe, always-separated radius range) first drops below 0.6 --
i.e., where a real (not just geometrically-shrunk) dip first appears between the two
populations. Converted to `(Ep, Eq)` via the boundary's own fixed angle
(`atan(HSLOPE)`, not a per-detector searched minimum -- searching was tried first and found
unstable wherever one population is a tiny sliver at `r*`, confirmed by plotting the raw
KDE directly: a long, flat, near-zero plateau rather than a clean dip, with the located
angle swinging non-monotonically as the search window changed). Visually validated per
detector against all 14 real `(Ep, Eq)` scatters.

## Decision

1. **Two new per-detector dicts**, `BAND_DISCRIM_EP_MIN`/`BAND_DISCRIM_EQ_MIN`
   (`extract_erecoil_tables.py`, next to `EP_MIN`/`NR_EQ_MIN`), applied as an `AND` cut
   (`pt >= BAND_DISCRIM_EP_MIN[det] and qi >= BAND_DISCRIM_EQ_MIN[det]`) in both refit
   scripts, immediately after each script's existing `pt > EP_MIN` cut and before
   `band_mask` classification -- applies equally to both bands (this is about
   classification confidence prior to the NR/ER split, not a band-specific cut), stacks on
   top of `EP_MIN` and (for NR) `NR_EQ_MIN` rather than replacing either.
2. **Cf-252 only.** Ba-133 has no NR component at all (`extract_erecoil_tables_ba.py`'s
   `load_ba()` never calls `band_mask`), so this cut does not apply there.
3. **Both refits re-run for all 14 detectors** with the new cut applied
   (`cf_er_bump_refit_results.json`/`cf_nr_turnon_refit_results.json`, same multi-seed
   procedure `adr/0019` established), and the resulting coefficients ported into
   `python/erecoil_fits/{det}_{ER,NR}_Cf.json` via a new script,
   `nrFanoII_paper2022/scripts/port_refit_results.py` (the unwrap-identity-plus-band
   transform was previously done by hand per file; this makes it repeatable across 28
   files).

## A latent bug found and fixed while re-running the ER refit

`fit_sum_of_exponentials_plus_bump` (`python/erecoil_fit.py`) selects its best candidate by
constructing a `PErecoilFit` for each of up to `n_candidates` *distinct* local optima and
comparing their KS p-values (`ksp_of`) -- but only filtered each restart's `a`/`b` pre-`PErecoilFit`
construction for `pred_dense` (the predicted density curve) being finite and positive, not
for `b` (decay lengths) themselves being positive. `b = np.exp(log_b)` is analytically
always positive, but can numerically underflow to exactly `0.0` for sufficiently negative
`log_b` -- invisible to the `pred_dense` check whenever that candidate's own amplitude is
also tiny enough that its contribution to the predicted curve stays negligible everywhere,
but still failing `PErecoilFit.__init__`'s own `decay_lengths > 0` assertion the moment
`ksp_of` tries to construct one. Hit immediately on re-running 402's ER refit under the new
cut (`ValueError: decay_lengths (keV) must be positive`, reproduced directly: the crash
traces to `ksp_of`'s own `PErecoilFit(...)` call during `max(distinct, key=...)`'s
evaluation, confirming a degenerate candidate reached `distinct`, not that the final
selection itself was degenerate). Fixed by filtering `unpack_bump(popt)[1] <= 0` in the
same restart loop as the other degenerate-candidate checks, before a bad candidate can ever
reach `distinct`/`ksp_of`.

## A further refinement: an Erecoil upper cap and a simplified ER model

Visual review of the per-detector cut's own refit (`cf_refit_fits_vs_data_all14.ipynb`)
found the ER fits systematically undershooting the real low-energy "bump" feature for most
detectors once zoomed past the full-range plot's own compressed log scale (e.g. 434's fit
sat at roughly half the real peak height in the 100-200 keV range) -- not visible on the
original, full-range (0-2700ish keV) plot. This paper's own physics interest is low-energy
NR/ER discrimination; ER's multi-hundred-to-thousand-keV tail was never claimed trustworthy
either.

Added `ERECOIL_MAX=300.0` (`extract_erecoil_tables.py`, next to `BAND_DISCRIM_EP_MIN`),
applied as an upper truncation on both refits' own input events before binning/fitting.
Confirmed directly, not assumed: truncating to `Erecoil <= 300` and re-fitting fixes the
undershoot almost perfectly for every detector reviewed -- the truncated fit visually
overlays the real data closely across the whole range, unlike the old full-range fit.

Also tested, under that cap, whether ER's 2nd exponential term (`fit_sum_of_exponentials_
plus_bump`'s `n_terms=2`) is still needed: it produces an *identical* fit curve to
`n_terms=1` (chi2/dof within 0.03, ksp matching to 4 decimal places, for every detector
tested) -- the 2nd term existed only to describe the now-out-of-scope long tail, so
`cf_er_bump_refit.py` now fits with `n_terms=1` and passes `erecoil_max=ERECOIL_MAX`
explicitly (the same inert, far-past-the-edge turn-off placement the function's own
docstring already establishes for Ba-133: 300 keV is an analysis-scope choice here, not a
real physical cutoff, so the turn-off should not sit as a sharp "real" feature right at the
boundary). NR was checked the same way and needs no such change: its own data was already
~99.9-100% below 300 keV per detector naturally (the cap mainly tightens 413/422's own
`valid_max`, previously dragged out past 900-1100 keV by 1-2 sparse tail events), and
dropping NR to `n_terms=1` was tested and found measurably worse (one detector's ksp
collapsed from 0.83 to 0.0000) -- `cf_nr_turnon_refit.py` keeps `n_terms=2`, truncating only
its own input events (this function has no `erecoil_max` override; the data's own natural
edge after truncation is a real edge here, not an inert placement, since NR's data was
already almost entirely contained in range).

Both refits re-run again for all 14 detectors under this cap; `port_refit_results.py`
re-run unchanged; `cf_refit_fits_vs_data_all14.ipynb` updated and re-executed to show the
new, range-capped fits.

## A fourth refinement: a near-threshold turn-on for ER

Even under the 300 keV cap, a smaller, separate systematic remained: the data/model density
ratio in the first ~15 keV past each ER fit's own `valid_min` was 1.0-1.4 for every
detector (confirmed directly, not assumed) -- real, fine-binned (1 keV, fixed-width, not
equal-count) ER data shows a genuine few-keV-wide deficit near Erecoil=0 that the
bump+exponential+floor family has no term to describe, unlike NR, whose `TurnOn` already
covers exactly this region (`adr/0016`).

Checked whether this is the same near-threshold trigger-efficiency effect `adr/0016`
established for NR: **ruled out**. NR's own `x_on`/`w_on` are justified there because
`Erecoil ~ pt` almost directly for NR (small yield, so `qi` is only a small correction) --
a turn-on in NR's Erecoil is close to a turn-on in the raw measured phonon energy, i.e.
actually near hardware threshold. That reasoning does not transfer to ER: `Erecoil = pt -
qi` there is a near-cancellation of two comparably-sized, individually-large measured
quantities -- confirmed directly that events in detector 434's low-Erecoil slice have `pt`
spanning ~6-52 keV, nowhere near threshold, and that only ~4% of that slice sits within
1 keV of the `BAND_DISCRIM` floor (ruling out a cut-boundary artifact too).

Checked two physical-smearing candidates against the project's own resolution/Fano model
(`Ppq_py.py`, using `python/detector_params.txt`'s resolution parameters -- a
simulation/truth parameter set used elsewhere for testing the likelihood code, not a
confirmed per-detector calibration, so scale only): intrinsic Fano/charge-number
fluctuation near Erecoil~0 is tiny (<0.1 keV at Erecoil=1-15 keV, far too small to explain
the effect); plain instrumental `(Ep, Eq)` resolution predicts 0.3-1.4 keV across the
relevant `pt` range -- same order of magnitude as, though somewhat smaller than, what was
eventually fit (see below). Best current explanation: resolution-driven smearing of a
smooth underlying density, truncated at the `Erecoil >= 0` boundary (an erf-shaped artifact
of the estimator itself, not a detector-efficiency effect) -- plausible given the scale
match, not confirmed without the real per-detector resolution calibration.

Added an optional `fit_turn_on` to `fit_sum_of_exponentials_plus_bump`
(`python/erecoil_fit.py`), reusing `_base_density`'s already-orthogonal `x_on`/`w_on`
support (the same mechanism `fit_turnon_times_sum_of_exponentials` already uses for NR;
`PErecoilFit.__call__`/`_raw_integral` already handled a simultaneous turn-on, turn-off,
and bump generically, needing no further architecture change). Two guards were found
necessary by direct testing, not added speculatively:

- **`turn_on_window=30.0`** (keV past the data's own low edge): `x_on`/`w_on` bounded into
  this window via a logistic transform (same pattern as `gauss_mu`'s own bounds).
  Unconstrained, `curve_fit`'s `method="lm"` has no bounds support, and for 3 of 4
  detectors first tried, the optimizer parked the "turn-on" at `x_on=90-160` keV --
  aliasing with `Bump`'s own onset (which typically sits 50+ keV out) instead of describing
  the actual near-threshold deficit.
- **`turn_on_width_floor=0.1`** (keV): discards a candidate whose `w_on` collapses toward
  0 outright, in the same restart loop and for the same reason as the existing
  `gauss_sigma_floor` guard. Found necessary directly: one detector (415) converged
  unconstrained to `w_on=0.009` keV, matching the binned chi2 about as well as a real
  few-keV ramp (wide equal-count bins average over either shape similarly) while
  catastrophically failing the real, unbinned KS check (ksp~1e-23).

With both guards in place, all 14 detectors converge to a consistent, physically-plausible
`x_on` 2.98-5.98 keV / `w_on` 0.32-5.0 keV -- matching NR's own precedent scale (`adr/0016`:
`x_on` 3.4-8.8 keV) even though the underlying mechanism is apparently different -- and the
low-E undershoot is gone everywhere (ratio 0.95-1.02). `cf_er_bump_refit.py` now fits with
`fit_turn_on=True`; both refits re-run again for all 14 detectors; `port_refit_results.py`
re-run unchanged; `cf_refit_fits_vs_data_all14.ipynb` updated and re-executed again.

## A fifth refinement: the turn-on was (mostly) an artifact of `BAND_DISCRIM` itself

Unsatisfied with "plausible, not confirmed" for the turn-on's physical origin above, two
further checks were run directly rather than left as an open question:

1. **Simulated from a known, turn-on-free truth.** Using `python/event_generator.py`
   (an independent forward simulator: true `Erecoil` -> Fano-fluctuated `N` -> resolution-
   smeared `Ep`/`Eq`, never touching `Ppq_NR`/`Ppq_ER` or this fitting code at all) with
   detector 434's own fitted exponential+bump shape, `TurnOn` term removed, as the "true"
   density: the reconstructed `Erecoil = Ep - Eq` (same zeroth-order estimator the real
   analysis uses) matched the truth almost exactly down to the second keV bin (ratio
   0.97-1.02, reference-matched at 30-50 keV) -- no turn-on-like deficit appeared.
   Repeating this with the library's own `CF252_BIEXPONENTIAL_ER` (which actually is
   peaked at `Erecoil=0`) produced a *pileup* at the boundary instead of a deficit. Neither
   result resembles the observed data: resolution smearing-then-truncation can reshape a
   sharp feature locally, but it does not manufacture extra suppression in a region where
   the true density is otherwise smooth and non-small -- so the earlier "plausible"
   resolution-smearing explanation is **ruled out**, not just unconfirmed.
2. **Checked `BAND_DISCRIM` itself.** `BAND_DISCRIM_EP_MIN/EQ_MIN` is applied in
   `load_cf_er` as a raw `(pt, qi)` rectangular cut *before* computing `Erecoil` --
   removing it entirely (keeping only the original `EP_MIN` floor) and re-measuring the
   same first-3-keV-vs-plateau ratio: it dropped from ~0.00-0.19 (severe deficit, every
   detector) to ~0.40-2.86 (mostly flat or in *excess*) with no other change. The fitted
   `x_on` also correlates with `BAND_DISCRIM`'s own implied `Erecoil` value
   (`ep_min - eq_min`) at r=0.76 across all 14 detectors. Mechanism: `BAND_DISCRIM_EP_MIN/
   EQ_MIN` sits on the NR/ER *boundary* line (`qi = HSLOPE*pt = 0.35*pt`, see
   `extract_erecoil_tables.py`'s own derivation comment), not on ER's own characteristic
   line (`Y=1`, `qi=pt/2`) -- but since `Erecoil` is roughly proportional to radius along
   ER's own line, a rectangular cut anchored near the origin mechanically truncates
   exactly the smallest-`Erecoil` ER events, regardless of whether classification would
   actually have been reliable for them. This also resolves an inconsistency noticed while
   reading `extract_erecoil_tables.py`'s own docstring: it explicitly states Cf's ER data
   "shows no equivalent rise... keeps the simpler flat-hold" -- written before
   `BAND_DISCRIM` existed. The deficit only appeared once that cut was added.

**Fix:** keep `BAND_DISCRIM`'s own radius `r* = sqrt(ep_min^2 + eq_min^2)` (it still
usefully marks where classification confidence was measured to hold), but project it onto
ER's own line instead of applying it as a `(pt, qi)` cut: the point on `qi=pt/2` at radius
`r*` has `Erecoil = pt/2 = r*/sqrt(5)`. `load_cf_er` no longer removes any raw `(pt, qi)`
events beyond `EP_MIN`; `band_mask`/`band_mode_outliers` run on the full population as
before; the resulting `er` is then floored at this new `er_floor(det)` value (replacing
the old `er >= 0`). Confirmed flat (ratio 0.86-1.12, no residual deficit) in the first
3 keV above this floor, for all 14 detectors.

Refit with this new floor and `fit_turn_on=False`: all 14 detectors converge to
chi2/dof 0.88-1.27, ksp 0.80-1.00 (426, the hardest case throughout this ADR, now a
comfortable 0.80) -- as good as or better than the turn-on version, with a simpler model
(no `TurnOn` term, two fewer free parameters). `fit_turn_on`/`turn_on_window`/
`turn_on_width_floor` remain in `fit_sum_of_exponentials_plus_bump` (generically useful,
already tested against real degenerate-fit failure modes) but ER's own refit no longer
uses them; NR is untouched by this refinement (its own `TurnOn` term remains justified by
`adr/0016`'s separate, still-valid near-threshold-trigger reasoning, and its own loading
code still applies the original `BAND_DISCRIM` `(pt, qi)` cut, unchanged).

## A sixth refinement: NR's turn-on wasn't hardware threshold either

Prompted by the ER fix, the same question was asked of NR's own `TurnOn` term, in place
since `adr/0016` and never previously doubted: "I promise this is not hardware threshold.
Is there another cut we're applying to the data?" Checked directly (NR's own loading
applies the same `BAND_DISCRIM` cut ER's did, plus a second, NR-only `NR_EQ_MIN` qi floor,
carefully derived via per-detector KDE to separate a confirmed diffuse noise population
from the real NR band):

- Removing `BAND_DISCRIM` alone: little change (ratio stayed ~0.00-0.23, severely
  suppressed, for every detector).
- Removing `NR_EQ_MIN` alone (keeping `BAND_DISCRIM`): no change at all (`BAND_DISCRIM`
  alone already fully suppresses the first 3 keV for every detector on its own).
- Removing **both**: ratio jumps to ~0.54-1.63 -- flat, no systematic deficit.

So, unlike ER, NR's own near-zero deficit is NOT a single avoidable cut-geometry bug --
both cuts independently suppress it. But the events that reappear when both are removed
are not clean signal: in every detector, 81-100% of the readmitted events in the first
3 keV sit below `NR_EQ_MIN`'s own KDE-verified noise/signal valley, and 3-35% have
outright **negative** `qi` -- not physically possible as a real ionization energy, and a
direct, concrete sign of pedestal/electronic-noise contamination, not recoverable signal.
`EP_MIN`/`NR_EQ_MIN`/`BAND_DISCRIM` are each legitimately removing confirmed noise here
(unlike ER's cut, which was simply anchored on the wrong line) -- but `adr/0016`'s
"hardware trigger-threshold efficiency" explanation for *why* a turn-on term was needed
is likely the wrong physical story for what's actually a confirmed data-quality boundary,
not a describable efficiency curve.

**Fix:** handle NR's near-threshold region the same way Ba's own ER band already does
(rather than inventing a new mechanism): find where trustworthy data begins and exclude
below it via `valid_min`, with no model term pretending to describe the shape there.
Reused `correct_nr_threshold_turnon`'s existing peak-finder (`model="exp"`, already
validated for NR's own shape in the older table-extraction pipeline, not something built
new for this) to locate each detector's own trust boundary, then added `fit_turn_on=True`
as the (backward-compatible) default to `fit_turnon_times_sum_of_exponentials` -- set
`fit_turn_on=False` for NR to fit the plain `sum_of_exponentials_plus_const` family above
that boundary, both the histogram inputs and the real events used for the KS check masked
to `>= valid_min` before fitting (same convention `ba_er_bump_gauss_refit.py` already
uses). All 14 detectors converge well: chi2/dof 0.83-1.25, ksp 0.25-0.98, `valid_min`
9.2-18.6 keV.

## A seventh refinement: valid_min-excluding fits were normalizing over the wrong domain

After the sixth refinement shipped, a visual check caught it immediately: NR's refit
curves sat noticeably below the real data even within the trusted region. Root cause,
confirmed and quantified directly: `PErecoilFit.__init__` normalizes its amplitudes to
integrate to 1 over `[0, erecoil_max]`, regardless of `valid_min`. For a fit whose own
shape is a bare `sum_of_exponentials_plus_const` (no `TurnOn` suppressing density near
zero), extrapolating that shape back to `Erecoil=0` assigns a large chunk of its own total
mass to the very region `valid_min` exists to exclude -- measured at 50-67% of NR's own
normalized mass for the three detectors checked. Normalizing over the full `[0,
erecoil_max]` domain then starves the trusted region of amplitude to compensate for mass
nothing ever measured or claimed was there. ER's and Ba's own `valid_min`-exclusion fits
have the same issue in principle, just negligibly (2-5%, since their decay lengths are
long relative to their much smaller `valid_min`) -- not visible by eye, but not actually
correct either.

Fixed at the source, not the symptom: `PErecoilFit.__init__` now normalizes over
`[valid_min, erecoil_max]`, matching what `valid_min` is already documented to mean
("asserts nothing below here" -- and `__call__` already refuses to evaluate there). A
global change, not NR-specific, since the inconsistency was real everywhere a `valid_min`
exclusion is used, even where it didn't visibly matter yet.

This also exposed a second, independent, **pre-existing** bug, unrelated to this session's
own work: two of Ba's ER fits (402, 405; later also found to a smaller degree in 413) had
a second exponential term with a near-zero decay length (0.14-0.19 keV) -- a term whose
own contribution is concentrated almost entirely below `valid_min`. Under the old
normalization convention this term silently absorbed nearly all the normalized mass,
leaving the *actually trusted* region's density at an absurdly tiny, already-broken scale
(~1e-26 for 402) well before this session touched anything. Re-fit 402 and 405 with
`n_terms=1` (joining Ba's existing `ONE_EXP_DETECTORS` group): 402 now chi2/dof=0.99,
ksp=0.99; 405 chi2/dof=1.14, ksp=0.10 -- both clean, no more degenerate term. 413 showed
the same pattern more mildly (a=1.49e6 vs 402's 1e24) and was fixed the same way once
found: chi2/dof=1.39, ksp=0.37.

Also fixed at the source: `fit_sum_of_exponentials_plus_bump` and
`fit_turnon_times_sum_of_exponentials` now accept `valid_min` directly and pass it straight
into their own `PErecoilFit(...)` construction, instead of the old pattern (construct with
the default `valid_min=0.0`, then mutate `.valid_min` on the returned object afterward) --
that mutation never actually renormalized anything, so every fresh refit was silently
reintroducing this exact bug regardless of what valid_min was eventually recorded.

## An eighth refinement: erecoil_min, mirroring erecoil_max/valid_max's existing split

The sixth refinement above used `valid_min` directly as the normalization integral's own
lower bound. But `erecoil_max` (the normalization integral's upper bound) and `valid_max`
(the evaluation-trust upper bound, defaulting to `erecoil_max`) have always been two
independent parameters in this module -- equal in every fit shipped so far, but
independent in principle (a model can be normalized over a wider range than it's
considered trustworthy to evaluate). Conflating `valid_min` with the normalization
integral's own lower bound broke that symmetry on the low side.

Added `erecoil_min` (optional, defaults to `valid_min`) as `PErecoilFit`'s own
normalization-only lower bound, independent of `valid_min`'s evaluation-trust role, the
same way `erecoil_max` is independent of `valid_max`. A pure API clarification: since no
call site passes `erecoil_min` explicitly, every fit's own stored coefficients are
unaffected (confirmed: reconstructing all 42 shipped fits through the new signature
changes nothing beyond quadrature-tolerance-sized floating point noise, the same noise any
double reconstruction through `__init__` introduces regardless of this change -- not
re-ported, since `from_identity`'s own docstring already warns against this for files that
don't need re-fitting).

## Consequences

- All 28 `erecoil_fits/*_Cf.json` files change identity/hash again (new `sha256`, new
  coefficients, ER's `a`/`b` single-element, neither band carries a `TurnOn` term anymore
  -- ER's `valid_min` derived from `BAND_DISCRIM`'s own radius projected onto ER's line,
  NR's `valid_min` found by `correct_nr_threshold_turnon`'s peak search) -- any
  already-built normalization table, `box_ranges_ER.json`/`box_ranges_NR.json`, or
  `boxsearch` result computed against any earlier coefficients is now stale. Re-running
  `boxsearch`/the floor-search against these new fits remains an explicit **separate
  follow-up**, not part of this change (includes the `413_ER_Cf` pilot table built earlier
  this session at `ep_min=5.5, eq_min=3.5`, already superseded multiple times and now
  superseded again).
- Final refit quality: ER chi2/dof 0.88-1.27, ksp 0.80-1.00 across all 14 (426, this ADR's
  own recurring hardest case, is now at 0.80); NR chi2/dof 0.83-1.25, ksp 0.25-0.98 across
  all 14. No detector in either band below the conventional ksp=0.05 threshold.
  `adr/0025`'s independent structural-unusualness flag for 413/426 still applies
  unchanged (that flag concerns non-monotonic resolution-window safety near `valid_min`,
  not fit quality).
- All 14 of Ba's own `erecoil_fits/*_ER_Ba.json` also change (normalization domain fix,
  same as ER/NR Cf), with 402/405/413 additionally moving to `n_terms=1`. No dedicated
  visualization notebook exists for Ba's own refit (unlike `cf_refit_fits_vs_data_all14
  .ipynb`'s ER/NR Cf coverage) -- checked directly via chi2/dof and ksp instead: 402
  0.99/0.99, 405 1.14/0.10, 413 1.39/0.37, all 14 otherwise unchanged in shape (chi2/dof
  0.88-1.65, ksp 0.00-1.00 -- 424/425/426/432 sit below the conventional 0.05 threshold,
  pre-existing from `adr/0020`, not introduced by this change; confirmed directly
  against this session's own starting coefficients).
- `fit_turn_on`/`turn_on_window`/`turn_on_width_floor` (added to
  `fit_sum_of_exponentials_plus_bump` for ER's own investigation) and the new
  `fit_turn_on=False` option on `fit_turnon_times_sum_of_exponentials` all remain in
  `erecoil_fit.py` -- generically useful, already tested -- even though neither Cf band's
  own production refit uses a `TurnOn` term anymore.
- The pre-cap single-outlier-event question (413: one event at 4.7 sigma in a slice of 145;
  426: one event at 3.0 sigma in a slice of 877, both inside `CLEAN_NSIG=6.0`) was
  investigated and, per an explicit decision, left uncut -- unaffected by either this cap
  or the turn-on term, since both events are well under 300 keV.
