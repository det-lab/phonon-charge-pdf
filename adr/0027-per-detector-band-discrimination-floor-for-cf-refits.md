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

## Consequences

- All 28 `erecoil_fits/*_Cf.json` files change identity/hash again (new `sha256`, new
  coefficients, ER's `a`/`b` now single-element) -- any already-built normalization table,
  `box_ranges_ER.json`/`box_ranges_NR.json`, or `boxsearch` result computed against either
  the old or the per-detector-cut-only coefficients is now stale. Re-running
  `boxsearch`/the floor-search against these new fits remains an explicit **separate
  follow-up**, not part of this change (includes the `413_ER_Cf` pilot table built earlier
  this session at `ep_min=5.5, eq_min=3.5`, already superseded once by the per-detector cut
  and now superseded again).
- Under the 300 keV cap, most detectors' ER refit quality improved markedly (ER chi2/dof
  0.91-2.12, ksp mostly 0.28-0.999 across the 14; NR chi2/dof 0.84-1.19, ksp 0.45-0.997,
  essentially unchanged from before the cap as expected). **426 improved substantially**
  (ksp 0.034 -> 0.329, no longer an outlier). **413 improved but remains the one detector
  below the conventional ksp=0.05 threshold** (0.0055 -> 0.020): visually, its fit tracks the
  real data closely across the full [0,300] range (reviewed directly in the updated
  notebook, not assumed from the number alone), consistent with this session's established
  finding that at n=20k+ events the KS test is sensitive to a real-but-tiny
  (~1%-of-CDF-scale), large-n-driven residual rather than a meaningful shape failure.
  413/426's single several-sigma outlier event (see below) and `adr/0025`'s independent
  structural-unusualness flag both still apply unchanged.
- The pre-cap single-outlier-event question (413: one event at 4.7 sigma in a slice of 145;
  426: one event at 3.0 sigma in a slice of 877, both inside `CLEAN_NSIG=6.0`) was
  investigated and, per an explicit decision, left uncut -- unaffected by this cap, since
  both events are well under 300 keV.
