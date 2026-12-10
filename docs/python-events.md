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
from phonon_charge_pdf.erecoil_fit import PErecoilFit, CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

p = params.load_params("python/params/example_ba133_calib_line.toml")  # see "Parameter files"

# A narrow Gaussian line at 10.37 keV (adr/0020) plus a flat, low
# background (random coincidences) -- what a real Ba-133 calibration run
# looks like close up. A Gaussian line here, not an exact delta (e_line/
# w_line, adr/0018): generate_events' sampling (PErecoilFit.sample() via
# erecoil_table.PErecoilTable.from_fit) builds its draw table by
# evaluating this fit pointwise on a grid, which structurally can't
# represent a Dirac delta's mass -- e_line/w_line is correctly handled on
# the Ppq_compiled likelihood side (adr/0018's own dedicated delta
# integration) but is currently silently dropped by generate_events, a
# known gap, not something to rely on here. gauss_sigma=0.15 keV is
# already far narrower than the detector's own resolution at this energy
# (p10/q10 ~ 0.27-0.49 keV), so it reads as an exact line once smeared --
# narrower still (e.g. 0.01) makes Ppq_compiled's quadrature unable to
# resolve the peak (GLConvergenceError, adr/0009); a real analysis this
# narrow needs a precomputed table instead of raw quadrature. C!=0
# requires a turn-off (x0_off/w0_off, adr/0018); x0_off=2*erecoil_max,
# w0_off=0.1*erecoil_max keeps nearly all the generated events within
# [0, erecoil_max] (the same convention this module's own fit_*
# functions use for their own turn-offs). a/b: a single, deliberately
# negligible exponential term (1e-30 amplitude) instead of the empty
# arrays the pure flat-plus-line case would otherwise need -- sample()
# assumes at least one exponential term exists.
calibration_ER = PErecoilFit(
    a=[1e-30], b=[10.0], C=1.0e-3,
    erecoil_max=40.0, valid_min=0.0, valid_max=40.0,
    x0_off=80.0, w0_off=4.0,
    gauss_amplitude=1.0, gauss_mu=10.37, gauss_sigma=0.15,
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
