# Generating simulated events

If you want simulated `(Ep, Eq)` detector events — to validate a fit
pipeline end to end, or to feed a downstream analysis — use `generate_events` (`fraction_ER=0.0`/`1.0`
for a pure-NR/pure-ER sample). It has **no Fortran dependency**: it's pure Python/numpy, so it
works in any environment this package is installed into, container or not.

```python
import phonon_charge_pdf as pdf
from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

events = pdf.generate_events(
    target_size=20_000, fraction_ER=0.6, seed=8,
    ep_range=(2.5, 350.0), eq_range=(0.75, 200.0),
    k=0.18, Z=32.0, F0_NR=0.122, F0_ER=0.2, eps=3.0e-3, V=3.0,
    p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151,
    PErecoil_NR=CF252_BIEXPONENTIAL_NR, PErecoil_ER=CF252_BIEXPONENTIAL_ER,
)
Ep, Eq = events["EP"].to_numpy(), events["EQ"].to_numpy()
```

`target_size` events are returned, cropped to `ep_range x eq_range` (your
real analysis ROI, the same box `Ppq_compiled` would be normalized over); the ER/NR split is
`Binomial(target_size, fraction_ER)`, so `fraction_ER=1.0`/`0.0` give deterministic pure-ER/pure-NR
samples and anything in between carries the same sampling fluctuation a real dataset would.
The returned `DataFrame` has columns `EP, EQ, ERECOIL, N, is_ER, seed, is_bkg` — `ERECOIL`
is the latent true recoil energy `Erecoil` (named to avoid reading as `is_ER`, a different
thing: "is this event an electron recoil?"). `is_bkg` is always `False` here; it exists
only so these rows can be concatenated directly with a separate zero-charge/surface-background
generator that produces the same columns (e.g. a KDE-based one kept in a downstream
analysis repo, out of scope for this library).

The same generative model this draws from — `Erecoil ~ PErecoil_NR`/`PErecoil_ER`, `N | Erecoil ~ TruncNormal`,
`(Ep, Eq) | Erecoil, N ~ Normal` — is what `Ppq_NR`/`Ppq_ER` are obtained by marginalizing
analytically over `N` and numerically over `Erecoil`; `test/python/test_chisquare_{nr,er}_simulator.py`
checks that events from this module land on the Fortran `Ppq_NR`/`Ppq_ER`, which is a real
physics check since this module never touches `Ppq_NR`/`Ppq_ER` itself. See
[Verification and validation](testing.md).

`generate_events_NR`/`generate_events_ER` (the single-species generators `generate_events`
itself is built on) are deliberately **not** exported: they have no ROI cropping of their
own, which is a real footgun if you reach for them directly (e.g. passing one as a
chi-square `sampler_func` silently produces inflated chi2 — see
[Testing goodness of fit](goodness-of-fit.md) and `run_chisquare_test`'s own docstring).
`generate_events(fraction_ER=0.0`/`1.0)` does everything they do, correctly cropped, with the
same columns. They're still importable directly from `phonon_charge_pdf.event_generator`
if you genuinely want the uncropped full physical model (e.g. studying the spectrum
itself, not a detector's cut of it) — see their docstrings there.

The resolution/yield functions this is built on -- `Y`, `Nbar_NR`, `Nbar_ER`, `sigp`, `sigq`,
`PErecoil_NR`, `PErecoil_ER` -- are also public, for analyzers who want one of them directly rather
than through `generate_events`; see the
[API reference](api/index.md#phonon_charge_pdf.Y) for the full list.

## Generating events from a table instead of a fit

`PErecoil_NR`/`PErecoil_ER` above don't have to be a `PErecoilFit` -- `generate_events`
also accepts an `erecoil_table.PErecoilTable`: a tabulated, PCHIP-interpolated spectrum,
built either from real calibration data (`PErecoilTable.from_hdf5`, the same HDF5 format
`erecoil_tables/*.h5` already uses, written by `save_erecoil_table`) or, for a quick
illustration with no file on disk, from an existing fit:

```python
from phonon_charge_pdf.erecoil_table import PErecoilTable

# A "fake" table -- illustrative, not real calibration data: built by
# evaluating CF252_BIEXPONENTIAL_NR (the same fit used above) onto a fine
# grid, the same route event_generator.py's own sampling takes when a
# real table is loaded from erecoil_tables/*.h5. grid_max=500 (well past
# this example's own ep_range/eq_range below): CF252_BIEXPONENTIAL_NR's
# own erecoil_max=1e5 is chosen only for normalization-integral accuracy
# (see its own definition's comment), and from_fit's default grid_max
# spreads n_grid points over that whole range, starving the
# actually-populated region -- PErecoilTable.from_fit's own docstring
# covers this.
fake_table_NR = PErecoilTable.from_fit(CF252_BIEXPONENTIAL_NR, grid_max=500.0)

table_events = pdf.generate_events(
    target_size=20_000, fraction_ER=0.0, seed=8,
    ep_range=(2.5, 350.0), eq_range=(0.75, 200.0),
    k=0.18, Z=32.0, F0_NR=0.122, F0_ER=0.2, eps=3.0e-3, V=3.0,
    p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151,
    PErecoil_NR=fake_table_NR, PErecoil_ER=CF252_BIEXPONENTIAL_ER,
)
```

A real detector's table loads the same way: `PErecoilTable.from_hdf5("erecoil_tables/X17_NR.h5")`
-- same `<detector>_<band>_<short source tag>.h5` naming convention `erecoil_fit.load_fit`'s
own registry uses for fits (see the [API reference](api/index.md#phonon_charge_pdf.erecoil_table.PErecoilTable)
for `from_hdf5`'s expected schema). This repo's own `erecoil_tables/` directory is not
public -- it held real per-detector calibration data -- so there's no bundled example to
point at directly; `PErecoilTable.from_fit` above is the one that actually runs as shown.

**A table only works here, though -- not for `Ppq_compiled`.** `generate_events` samples
directly from the table's own interpolated density (inverse-CDF, `PErecoilTable.sample`),
which just needs a density value at a point, nothing about its shape elsewhere.
`Ppq_compiled`'s normalization integral is different: it's a Fortran quadrature whose
per-mode integration window is sized from the resolution model, and that window narrows
most exactly where the resolution's `p10 -> p0` edge pins `sigp` to its floor `p0`
uniformly across the *whole* energy range (see [The resolution model](resolution-model.md)).
A globally smooth, analytic `PErecoilFit` costs that narrow window nothing -- it has no
local structure at any scale for a narrow window to expose. A table, even a perfectly
accurate, noise-free one, does have real local structure (at its own knot spacing), and
that becomes numerically significant once the window narrows past it, reintroducing a
parameter-dependent precision floor the closed form doesn't have (adr/0012 -- measured
~8e-4 relative residual at the degenerate edge for a real tabulated spectrum, versus
~1e-12 for an analytic fit, isolated cleanly to the PErecoil representation). So it isn't
quite that the PDF "can't vary on the scale of the resolution" -- a smooth fit varies at
every scale just fine. The actual restriction is narrower and stricter: `Ppq_compiled`
needs something with **no local/piecewise structure at any scale**, because the
quadrature's window can get arbitrarily narrow near that one degenerate edge. It enforces
this by only ever accepting a `PErecoilFit` for `PErecoil_fit_NR`/`PErecoil_fit_ER`, never
a `PErecoilTable` -- see [Two ways to use this](two-ways.md) and adr/0012 for the full
investigation.

## Worked example: a Ba-133 calibration line

Before fitting real detector data against a new or changed model, it's worth validating the
whole pipeline against simulated data with a known answer. Two simulations are useful for
that, together: data that looks like a real Ba-133 calibration run (a peak at the 10.37 keV
line, [adr/0022](decision-records.md), over a flat background of random coincidences), and
a broader simulation spanning the full NR+ER bands, closer to what real physics data looks
like.

```python
import phonon_charge_pdf as pdf
from phonon_charge_pdf import params
from phonon_charge_pdf.erecoil_fit import (PErecoilFit, TurnOff, DeltaLine,
                                           CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER)

p = params.load_params("python/params/example_ba133_calib_line.toml")  # see "Parameter files"

# An exact delta line at 10.37 keV (DeltaLine, adr/0018) plus a flat,
# low background (random coincidences) -- what a real Ba-133
# calibration run looks like close up. generate_events' sampling
# (PErecoilFit.sample()) handles a DeltaLine directly: it draws which
# share of events come from the line (Binomial(n, weight) -- weight is
# already this fit's own normalized line probability) and returns
# exactly its energy for those, delegating only the continuum's share to
# the usual grid-evaluated table. (Before this, sample() silently
# dropped the line's entire probability mass, since a Dirac delta has
# no pointwise density value for the table-building grid evaluation to
# pick up -- issue #70, fixed alongside this worked example.) floor!=0
# requires a turn-off (TurnOff, adr/0018); cutoff=2*erecoil_max,
# width=0.1*erecoil_max keeps nearly all the generated events within
# [0, erecoil_max] (the same convention this module's own fit_*
# functions use for their own turn-offs). amplitudes/decay_lengths: a
# single, deliberately negligible exponential term (1e-30 amplitude)
# instead of the empty arrays the pure flat-plus-line case would
# otherwise need.
calibration_ER = PErecoilFit(
    [1e-30], [10.0], 1.0e-3,
    erecoil_max=40.0, valid_min=0.0, valid_max=40.0,
    terms=[TurnOff(80.0, 4.0), DeltaLine(10.37, 0.2)],
    calibration_source="Ba-133 (simulated)",
    source="docs worked example -- not a real detector fit",
)

# The calibration-line analysis uses its own, narrower ROI -- not the
# full shared ep_range/eq_range below (that's for the broader, full-band
# simulation): a real calibration run is restricted to a window around
# its own line, not the whole detector range.
calib_ep_range = (2.5, 50.0)
calib_eq_range = (0.75, 25.0)
p_calib = dict(p, ep_range=calib_ep_range, eq_range=calib_eq_range)

calib_events = pdf.generate_events(
    target_size=20_000, fraction_ER=1.0, seed=8,
    PErecoil_NR=CF252_BIEXPONENTIAL_NR, PErecoil_ER=calibration_ER,
    **p_calib,
)

# The broader sanity check: both bands, across the full shared ROI.
full_band_events = pdf.generate_events(
    target_size=20_000, fraction_ER=0.6, seed=9,
    PErecoil_NR=CF252_BIEXPONENTIAL_NR, PErecoil_ER=CF252_BIEXPONENTIAL_ER,
    **p,
)
```

Both get fit the same way — in the full 2D `(Ep, Eq)` plane, with the existing
`Ppq_compiled` machinery — not by collapsing to separate 1D `Ep`/`Eq` marginal histograms
fit against some other, `N`/`Erecoil`-based resolution function: a 1D fit's own best-fit
`sigp`/`sigq` wouldn't exactly match the 2D fit's, since the full model's resolution is
evaluated point by point inside the `N`/`Erecoil` integral (see
[The resolution model](resolution-model.md)), not the single effective value a 1D marginal
fit would recover. See [Fitting](fitting.md#worked-example-fitting-the-ba-133-calibration-line-simulation)
for both of these simulations fit end to end.
