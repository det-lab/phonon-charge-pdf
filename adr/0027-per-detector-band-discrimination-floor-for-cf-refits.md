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

## Consequences

- All 28 `erecoil_fits/*_Cf.json` files change identity/hash (new `sha256`, new
  coefficients) -- any already-built normalization table, `box_ranges_ER.json`/
  `box_ranges_NR.json`, or `boxsearch` result computed against the old coefficients is now
  stale. Re-running `boxsearch`/the floor-search against these new fits is an explicit
  **separate follow-up**, not part of this change (includes the `413_ER_Cf` pilot table
  built this session at `ep_min=5.5, eq_min=3.5`, now superseded).
- Most detectors' refit quality stayed comparable to `adr/0019`'s own baseline (ER chi2/dof
  1.00-1.97, KSp mostly 0.15-0.99 across the 14; NR chi2/dof 0.84-1.19, KSp 0.32-0.97).
  **413 and 426's ER refits are the exception**: ksp dropped to 0.0055/0.0335
  respectively (413 was 0.419 before this change; 426 was already low, 0.012, so not a new
  regression there). Investigated directly rather than accepted at face value: plotting the
  empirical-vs-model CDF for both shows them essentially overlapping everywhere (max
  deviation ~1% of the CDF, for both); at n=25-35k events, the KS test's critical value at
  p=0.05 is itself only ~0.7-0.9%, so a real-but-tiny shape mismatch is enough to fail
  formally without being a practically meaningful degradation. Separately, both detectors
  also each have a single real event sitting several sigma off the ER band's own trend (413:
  4.7 sigma in a slice of 145; 426: 3.0 sigma in a slice of 877) -- both comfortably inside
  the already-established `CLEAN_NSIG=6.0` per-slice tolerance (`band_mode_outliers`), so
  not cut: a bespoke tighter threshold for just these two points would be fitting the
  investigation's own two known cases, not a principled general rule. These two detectors
  were already independently flagged as structurally unusual in `adr/0025` (non-monotonic
  resolution-window safety near their own `valid_min`) -- consistent with a real, if not yet
  fully understood, detector-specific peculiarity, not a new concern introduced by this
  change.
