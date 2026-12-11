# Fitting

**If you want normalized PDF values or a likelihood** — a fit, an MCMC, anything beyond
generating or describing simulated events — `Ppq_compiled` is the one entrypoint. It
always needs the compiled Fortran library; see [Two ways to use this](two-ways.md) for
how to get it (pip install, a published container, or
[building from source](building-from-source.md)). See the
[API reference](api/index.md#phonon_charge_pdf.Ppq_compiled) for the full method list.

The script below (1) defines the data range, (2) builds the probability distribution for a
dataset, (3) defines the likelihood function, and finally (4) finds the optimal parameters.
[MCMC](mcmc.md) builds on the exact same setup (region, table, box, prior), just sampled
with emcee instead of optimized.

```python
import numpy as np
import scipy.optimize
from scipy.stats import norm
import phonon_charge_pdf as pdf
from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

# 1. Define your region: your analysis ROI in keV -- the same (Ep, Eq) window
# your data is already cut to. 2.5-350 / 0.75-200 is this project's region;
# use YOUR actual cut, not this one, unless it happens to match.
ep_range = (2.5, 350.0)
eq_range = (0.75, 200.0)

# 2. Build fit_pdf: the probability distribution bound to your region and data,
# from a precomputed table (see "Computing new normalization tables") -- an
# optimizer loop or MCMC needs one; quadrature alone (norm_epsrel=/
# norm_epsabs=, no table) costs ~1 second/call, fine for a handful of
# evaluations but not a loop. A table needs prior_bounds too -- see "The
# parameter box" below.
BOUNDS = {"V": (2.7, 3.3), "p0": (0.0129, 0.1155), "p10": (0.3, 0.6),
          "q0": (0.0475, 0.4), "q10": (0.2, 0.4),
          "k": (0.13, 0.22), "F0_NR": (1e-5, 1.0)}

fit_pdf = pdf.Ppq_compiled(ep_range, eq_range, ep_data, eq_data,  # ep_data/eq_data: your measured events, keV
                      PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER,
                      Ppq_table_NR="NR_ep2.5-350_eq0.75-200",
                      prior_bounds=BOUNDS)                  # fails now, not partway into the fit

# 3. The likelihood function: the log of fit_pdf's normalized densities, summed
# over all events, plus a Gaussian prior on p0/q0 (often needed for
# convergence -- see below). p10 >= p0/q10 >= q0 is enforced before fit_pdf ever
# evaluates a violating point.

Z, EPS = 32.0, 3.0e-3           # fixed detector/material constants, not fit parameters here

# Gaussian prior on p0/q0, e.g. centered on a previous best fit -- see
# "A note about terminology" for why this makes it a MAP fit, not a plain MLE
# fit. Replace with YOUR own prior, not these specific numbers.
P0_MEAN, P0_SIGMA = 0.0642, 0.01
Q0_MEAN, Q0_SIGMA = 0.2372, 0.02

# theta's one and only ordering, defined once -- everything below (unpack,
# theta0, bounds) reads from this instead of each repeating "k, F0, V, p0,
# p10, q0, q10" by hand and risking one getting out of sync with the rest.
PARAM_NAMES = ("k", "F0_NR", "V", "p0", "p10", "q0", "q10")

def unpack(theta):
    p = dict(zip(PARAM_NAMES, theta))
    p["Z"], p["eps"] = Z, EPS
    return p

def loglike(p):
    # Ppq_normalized_densities_NR takes the same flat dict p already is --
    # it picks k, Z, F0_NR, eps, V, p0, p10, q0, q10 itself and ignores the
    # rest, so there's no rename to keep in sync (adr/0006).
    normalized = fit_pdf.Ppq_normalized_densities_NR(p)
    return np.sum(np.log(normalized))

def neg_log_posterior(theta):
    p = unpack(theta)
    if p["p10"] < p["p0"] or p["q10"] < p["q0"]:
        return np.inf                              # never evaluates fit_pdf
    log_prior = (norm.logpdf(p["p0"], loc=P0_MEAN, scale=P0_SIGMA)
                 + norm.logpdf(p["q0"], loc=Q0_MEAN, scale=Q0_SIGMA))
    return -(log_prior + loglike(p))

# 4. Check the starting guess is inside the box, then optimize -- bounds
# from BOUNDS (or the dp/dq substitution below). Powell (derivative-free)
# tolerates the hard np.inf above; see "The likelihood function" below if
# you want a gradient-based method instead.
theta0 = [0.18, 0.122, 3.0, 0.06421907, 0.48998486, 0.23718488, 0.27093151]  # PARAM_NAMES order

fit_pdf.check_points(unpack(theta0))         # a clear error for a bad start, instead of
                                              # whatever exception the optimizer's first
                                              # call happens to surface

bounds = [BOUNDS[name] for name in PARAM_NAMES]
result = scipy.optimize.minimize(neg_log_posterior, theta0, method="Powell", bounds=bounds)
```

If you also want `Ppq_normalized_densities_ER` (no `k`/`Z` — `Y=1` there — also
`Ppq_integral_ER` if you want the normalization on its own, e.g. to check it's finite and
nonzero before trusting a fit) on the same `fit_pdf`, pass `Ppq_table_ER=` too and add
`F0_ER` to `BOUNDS` — same shape, just the other band's table/bound. Build `fit_pdf` once,
outside the fit loop; call its methods once per step, inside.

A mixture model (one dataset, per-event fractional NR/ER band membership — e.g. Cf-252's
anti-coincidence spectrum, mostly NR with a small ER leakage fraction) sums each band's
*normalized density*, weighted by that fraction, inside the one `np.log(...)` — not two
separate `loglike` terms added together (that's the joint-fit case below, for two
*independent* datasets):

```python
def loglike_mixture(p):
    # p["efrac"]: this dataset's ER fraction -- an analysis-only parameter,
    # not a Ppq_* keyword; Ppq_normalized_densities_NR/ER ignore it (adr/0006).
    nr = fit_pdf.Ppq_normalized_densities_NR(p)
    er = fit_pdf.Ppq_normalized_densities_ER(p)
    mixed = (1 - p["efrac"]) * nr + p["efrac"] * er
    return np.sum(np.log(mixed))
```

For a joint fit across both bands (independent NR/ER datasets, each with its own
`fit_pdf` — e.g. Cf-252's mixture above plus a separate Ba-133 ER calibration), sum each
dataset's own log-likelihood instead: `loglike_cf(p) + loglike_ba(p)`, each built the same
way `loglike`/`loglike_mixture` above are. See
[`nrFanoII_paper2022/MCMC_demo/model.py`](https://github.com/villano-lab/nrFanoII_paper2022/tree/master/MCMC_demo)
for a complete worked version of both.

## The parameter box (step 2)

The region is the box the normalization integral is computed over — it has to be your real
analysis ROI, not an arbitrary wide range, or the normalization (and so the likelihood) is
wrong.

!!! warning "A new ROI or a wider parameter range means rebuilding your tables"
    A table only covers the exact region and parameter box it was built for — this trips
    people up often enough to call out up front:

    - **New ROI:** if your region doesn't match the one a table was built for exactly,
      `Ppq_compiled` raises `WindowMismatchError` at construction (a catchable `ValueError`,
      unlike `OutOfBoxError`/`PriorNotCoveredError` below) rather than silently normalizing
      wrong — naming the table, both windows, and the rebuild command that covers the
      requested one, checking every table given before raising so a joint NR+ER fit learns
      about both mismatches at once, not one rerun at a time:

      ```
      WindowMismatchError: the NR table tables/norm_NR_ep4-40_eq1-30.h5 was built for a different fit window:
        table:     ep_range=(4.0, 40.0), eq_range=(1.0, 30.0)
        requested: ep_range=(2.5, 350.0), eq_range=(0.75, 200.0)
      A table only normalizes the window it was built for. Use a table built for this window, or build one with:
        sbatch table_building/slurm/build_table.job NR 2.5 350 0.75 200
      ```
    - **Parameter range:** a fit that keeps landing on a `BOUNDS` edge is being limited by
      the box, not the data (see "The likelihood function" below) — widen it with `BOX=`.

    Either way, see [Computing new normalization tables](normalization-tables.md) for
    building a new one.

A table covers a fixed box of parameters and never extrapolates, so every fit — with a
table or without — has to **keep every parameter inside the box, with `p10 >= p0` and
`q10 >= q0`**. Without a table, the Fortran side's own check for this is a fatal
`error stop`; with a table, the same violation kills the process the same way, via
`OutOfBoxError` (adr/0017: uncatchable, not a Python exception a bare `except:` can
swallow and retry past) — either way, never let the optimizer evaluate a violating point
in the first place. [MCMC](mcmc.md) enforces the identical rules, just through
`log_prior` instead of inline in the objective.

Without a table (quadrature instead), `Ppq_integral_NR`/`_ER` can also raise
`GLConvergenceError` (adr/0009-convergence-errors-in-likelihoods.md) — unlike
`OutOfBoxError`, an ordinary, catchable exception, but `neg_log_posterior` should still
never catch it: `except GLConvergenceError: return np.inf` would make a numerical failure
look like a bad parameter choice to the optimizer, which can stop early or steer away from
a genuinely good fit for no physical reason. Let it propagate instead — it stops the fit
with the full parameter set and tolerances in the message, reproducible from the log alone
— and fix it with a looser `norm_epsrel`/`norm_epsabs` or a table, never a silent `inf`.
[MCMC](mcmc.md#walkthrough) says more about this, including under MPI.

`BOUNDS` is `{name: (lo, hi)}` in physical units, flat — the same convention
`generate_events()` already uses for its `F0_NR`/`F0_ER` keyword arguments: `F0` is the one
parameter that genuinely differs per band, so it's two separate keys, `F0_NR`/`F0_ER`
(`k` needs no suffix; it's unambiguously NR-only). `Z` and `eps` are fixed inside a table;
pass them as their fixed values or leave them out.

- `Ppq_compiled(..., prior_bounds=BOUNDS)` checks `BOUNDS` against every table given, at
  construction, and kills the process with `PriorNotCoveredError` if it reaches outside
  one — listing each short axis and the `BOX=` rebuild command that would cover it.
- `check_points(points)` checks a set of points — a fit's starting guess, or MCMC's
  starting walkers — against the box the same way, before a slow run gets the chance to
  hit one outside it.
- At run time, a query outside the box kills the process with `OutOfBoxError` naming the
  axis, the value, the box and the table file. Once the setup checks above pass, that
  means a bug or a NaN, not a parameter choice.
- `table_bounds()` reports the widest bounds every given table actually covers, in this
  same flat shape (`F0_NR`/`F0_ER` per band; shared parameters intersected if more than one
  table is given) — useful for sanity-checking `BOUNDS` you chose for other reasons, not
  for choosing `BOUNDS` in the first place: pick your parameter ranges from what's
  physically reasonable for your analysis, not by copying a table's box.

`check_points` is more clearly worth it for a **multi-start fit** (several candidate
starting points, to avoid a local minimum): it validates all of them in one call, before
any optimizer run begins.

```python
candidate_thetas = [                          # PARAM_NAMES order, as always
    [0.18, 0.122, 3.0, 0.02, 0.35, 0.10, 0.25],
    [0.18, 0.122, 3.0, 0.05, 0.40, 0.15, 0.30],
    [0.18, 0.122, 3.0, 0.08, 0.45, 0.20, 0.30],
]
# {param: array of 3}, built from candidate_thetas directly instead of
# retyping the same 3 values under each name a second time
starts = {name: np.array(vals) for name, vals in zip(PARAM_NAMES, zip(*candidate_thetas))}
fit_pdf.check_points(starts)                 # all 3 candidates checked in one call

results = [scipy.optimize.minimize(neg_log_posterior, theta0, method="Powell", bounds=bounds)
           for theta0 in candidate_thetas]
best = min(results, key=lambda r: r.fun)
```

## The likelihood function (step 3)

Box bounds alone cannot express `p10 >= p0`/`q10 >= q0`: `p10` and `q10` each have their own
independent range in `BOUNDS` above, so a corner like `p10=0.3, p0=0.1` is reachable even
though it violates the ordering. `neg_log_posterior` above checks the ordering directly with
a hard `np.inf`, which works for a derivative-free method (Powell) but gives a gradient-based
one (L-BFGS-B) nothing to climb away from once it lands there. Fit `dp = p10 - p0` and
`dq = q10 - q0` instead of `p10`/`q10` directly — bounding `dp`/`dq` at `>= 0` makes the
ordering structurally impossible to violate, so `neg_log_posterior`'s `np.inf` branch is no
longer needed:

```python
PARAM_NAMES_DP = ("k", "F0_NR", "V", "p0", "dp", "q0", "dq")

def unpack_dp(theta):
    p = dict(zip(PARAM_NAMES_DP, theta))
    p["p10"] = p["p0"] + p.pop("dp")
    p["q10"] = p["q0"] + p.pop("dq")
    p["Z"], p["eps"] = Z, EPS
    return p

def neg_log_posterior_dp(theta):
    p = unpack_dp(theta)
    log_prior = (norm.logpdf(p["p0"], loc=P0_MEAN, scale=P0_SIGMA)
                 + norm.logpdf(p["q0"], loc=Q0_MEAN, scale=Q0_SIGMA))
    return -(log_prior + loglike(p))

dp_lo, dp_hi = fit_pdf.Ppq_table_NR.box["dp"]     # 0.18-0.59 by default
dq_lo, dq_hi = fit_pdf.Ppq_table_NR.box["dq"]     # 0-0.353 by default
bounds_for_dp = dict(BOUNDS, dp=(dp_lo, dp_hi), dq=(dq_lo, dq_hi))
bounds_dp = [bounds_for_dp[name] for name in PARAM_NAMES_DP]

# dp0, dq0: p10 - p0 and q10 - q0 at theta0 above
theta0_dp = [0.18, 0.122, 3.0, 0.06421907, 0.42576579, 0.23718488, 0.03374663]

result = scipy.optimize.minimize(neg_log_posterior_dp, theta0_dp, bounds=bounds_dp)
```

A fit that ends on a `dp`/`dq`/`BOUNDS` edge is being limited by the box, not the data:
widen it with `BOX=` and rebuild the tables.

A plain log-likelihood objective (drop `log_prior` above, keep just `-loglike(p)`) frequently
fails to converge on this model, so this project's fits always include the Gaussian term.
It has to be consistent with `BOUNDS`: one centered near, or wide enough to put real weight
past, the table's edge is fighting the box instead of regularizing the fit.

## A note about terminology

By Bayes' rule, P(θ | data) ∝ P(data | θ) × P(θ) — posterior ∝ likelihood × prior.
Maximizing `log_prior + loglike(p)` together, as `neg_log_posterior` does, maximizes
that posterior instead of the likelihood alone: that's exactly what "maximum a
posteriori" (MAP) means. There's no mathematical difference between "a penalty term
added to help convergence" and "a prior".

## Worked example: fitting the Ba-133 calibration-line simulation

Continuing [the two simulations built in "Generating simulated events"](python-events.md#worked-example-a-ba-133-calibration-line)
(`calib_events`, `calibration_ER`, `calib_ep_range`/`calib_eq_range`, and `full_band_events`,
all built from the same `python/params/example_ba133_calib_line.toml`) — fit both the same
way, in the full 2D `(Ep, Eq)` plane, as a pipeline validation: known-truth simulated data
in, recovered parameters that should land back on the file's own values out.

All four resolution parameters (`p0, p10, q0, q10`) float, but `p0`/`q0` (the resolution
*floor*, at Erecoil = 0) get a Gaussian prior rather than a hard fix: a single calibration
line mostly constrains the resolution *at that line* (`p10`/`q10`), the same way a real
analysis gets `p0`/`q0` tightly from a separate "randoms" dataset (zero-energy noise
triggers) and feeds that in as a prior, not from the calibration line fit itself — exactly
the MAP pattern [above](#the-likelihood-function-step-3) (`P0_MEAN`/`P0_SIGMA`):

```python
import numpy as np
import scipy.optimize
from scipy.stats import norm
import phonon_charge_pdf as pdf
from phonon_charge_pdf import params
from phonon_charge_pdf.erecoil_fit import CF252_BIEXPONENTIAL_NR

p = params.load_params("python/params/example_ba133_calib_line.toml")
ep_data, eq_data = calib_events["EP"].to_numpy(), calib_events["EQ"].to_numpy()

# No Ppq_table_* here -- quadrature only, fine for a one-off validation fit
# like this one (see "The parameter box" above for a table instead, for a
# fit loop or MCMC that calls this many times); norm_epsrel/norm_epsabs
# are required without one. calib_ep_range/calib_eq_range -- the same
# narrower ROI the calibration simulation itself used, not the full
# shared ep_range/eq_range.
fit_pdf = pdf.Ppq_compiled(calib_ep_range, calib_eq_range, ep_data, eq_data,
                      PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=calibration_ER,
                      norm_epsrel=1e-4, norm_epsabs=1e-10)

# p0/q0's prior: centered on this file's own (true) values, with a tight
# sigma standing in for a real "randoms" measurement's own uncertainty.
P0_MEAN, P0_SIGMA = p["p0"], 0.002
Q0_MEAN, Q0_SIGMA = p["q0"], 0.01

PARAM_NAMES = ("p0", "p10", "q0", "q10")
FIXED = {name: p[name] for name in ("k", "Z", "F0_ER", "eps", "V")}

def unpack(theta):
    return dict(zip(PARAM_NAMES, theta), **FIXED)

def neg_log_posterior(theta):
    pt = unpack(theta)
    if pt["p10"] < pt["p0"] or pt["q10"] < pt["q0"]:
        return np.inf
    log_prior = (norm.logpdf(pt["p0"], loc=P0_MEAN, scale=P0_SIGMA)
                 + norm.logpdf(pt["q0"], loc=Q0_MEAN, scale=Q0_SIGMA))
    loglike = np.sum(np.log(fit_pdf.Ppq_normalized_densities_ER(pt)))
    return -(log_prior + loglike)

BOUNDS = {"p0": (0.0129, 0.1155), "p10": (0.3, 0.6),
          "q0": (0.0475, 0.4), "q10": (0.2, 0.4)}
theta0 = [p[name] for name in PARAM_NAMES]   # start at the file's own (true) values
fit_pdf.check_points(unpack(theta0))
bounds = [BOUNDS[name] for name in PARAM_NAMES]
result = scipy.optimize.minimize(neg_log_posterior, theta0, method="Powell", bounds=bounds)
# result.x should land back close to theta0 -- that's the actual check here,
# not any particular fitted value. With 20,000 simulated events this lands
# within ~1% on p0/p10/q10 and ~4% on q0 -- ordinary statistical scatter
# for this sample size, not a sign of a problem.
```

The broader `full_band_events` fit exercises the exact same machinery
(`loglike`/`loglike_mixture` from the main walkthrough above) across the whole box instead
of just the calibration line, with all of `k, F0_NR, F0_ER, V, p0, p10, q0, q10` free —
again comparing recovered values against `p`'s own, rather than against real data, since
what's being validated here is the pipeline, not a physics result.

Both are fit directly in the full `(Ep, Eq)` plane deliberately — not by collapsing to
separate 1D `Ep`/`Eq` marginal histograms and fitting those against some other,
`N`/`Erecoil`-based resolution function. A 1D marginal fit's own best-fit `sigp`/`sigq`
wouldn't exactly match this 2D fit's: the full model's resolution is evaluated inside the
`N`/`Erecoil` integral at each point, not collapsed to the single effective value a 1D fit
would recover (see [The resolution model](resolution-model.md)) — approximately right, but
formally a different quantity, for no accuracy gained since this project's existing
machinery already fits the full 2D plane directly.
