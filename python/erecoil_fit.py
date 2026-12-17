"""phonon_charge_pdf.erecoil_fit: a smooth, globally-analytic true-recoil-
energy spectrum (PErecoil) -- a sum of exponentials plus a constant floor,
fit to real calibration data -- for the compiled Fortran quadrature path.

Why a fit, not a table (adr/0012-perecoil-handles-register-a-fit-not-a-
table.md): a PCHIP-interpolated or smoothed table (erecoil_table.py) can
describe real calibration data perfectly and *still* make the
Gauss-Legendre region integral untrustworthy in part of the parameter
space. The quadrature's precision floor turned out to depend on how much
local structure the integrand carries -- genuine or just counting noise --
not on how well the representation describes the data; it got
measurably worse specifically near the phonon resolution model's
degenerate edge (p10 -> p0), where the integration window narrows and the
spectrum's own local shape starts to dominate. A function with no local
structure at any scale is immune to this, the same way the existing
closed-form biexponential always has been -- which is what every
supported family in this module is, by construction.

erecoil_table.PErecoilTable stays the right tool for simulation
(event_generator.py's sampling) and as the thing to check a fit against
(check_fit_against_events below) -- just not for the integration path,
which is the only thing this module's PErecoilFit feeds.

A small, curated set of families (FAMILY_FORMULAS), deliberately not an
arbitrary user-specified function (also adr/0012 -- an open-ended
expression language has the same problem a table does: nothing about it
guarantees the smoothness the quadrature actually needs, and it would
undo ADR 0001's point in evaluating it from Fortran besides):

    sum_of_exponentials_plus_const:
        density(Erecoil) = sum(a[i] * exp(-Erecoil / b[i]) for i in range(len(a))) + C

    turnon_times_sum_of_exponentials_plus_const (adr/0016):
        density(Erecoil) = (0.5*(1 + erf((Erecoil-x_on)/w_on))) *
                           (sum(a[i] * exp(-Erecoil / b[i]) for i in range(len(a))) + C)

Two more pieces compose orthogonally with either family above (adr/0018),
rather than being new family strings of their own -- `family` still means
exactly what it meant before (whether the rising turn-on is present); the
two pieces below are independent, optional additions on top:

    a turn-off on the constant floor C (TurnOff: cutoff, width): multiplies C
    alone by 0.5*(1 - erf((Erecoil-x0_off)/w0_off)) -- the same erf-based
    step used for the rising turn-on, falling instead of rising. A
    non-zero C with no turn-off is never registered (PErecoilFit's own
    constructor enforces this): an unconditionally flat floor is exactly
    the never-decays case adr/0013's Cf ER step-floor investigation found
    -- the compiled quadrature's adaptive window expansion would chase it
    indefinitely. C == 0 needs no turn-off (a zero term contributes
    nothing regardless), so every existing fit with C == 0 is unaffected.

    a single monoenergetic line (DeltaLine: energy, weight): NOT an ordinary density
    term -- a true Dirac delta at a known, fixed energy (e.g. a nuclear
    transition line), never fit, never run through the usual Erecoil-
    integration machinery. Its weight w_line (already-normalized, a
    probability mass) is added directly to the compiled Ppq_NR/ER's own
    per-point and region evaluations via an exact collapse (see
    adr/0018's own derivation and src/Ppq_fort_s.f90's PpqCondN): because
    integral[P(Ep,Eq|Erecoil) * w*delta(Erecoil-e_line) dErecoil] =
    w*P(Ep,Eq|Erecoil=e_line) exactly, no approximation needed. A fit's
    __call__ (continuous density only) does not evaluate the delta --
    there is no finite density value for it -- but check_fit_against_events
    does account for its CDF jump at e_line (added as a point mass to an
    otherwise-continuous CDF; see that function's own docstring for the
    resulting caveat on kstest's p-value).

    an erf-windowed "bump" (Bump: amplitude, onset, offset,
    edge_width, decay_1, decay_2, decay_mix; adr/0019):
    a genuinely continuous, localized feature -- unlike the delta line
    above, run through the ordinary quadrature machinery, not an exact
    collapse -- added on top of either family's own base shape, outside
    any turn-on/turn-off gating:

        bump(Erecoil) = bump_amplitude
                      * (erf((Erecoil-bump_onset)/bump_edge_width)
                         - erf((Erecoil-bump_offset)/bump_edge_width))
                      * (bump_decay_mix * exp(-(Erecoil-bump_offset)/bump_decay_1)
                         + (1-bump_decay_mix) * exp(-(Erecoil-bump_offset)/bump_decay_2))

    Ported from Cf-252 ER's own bump+step-floor family
    (nrFanoII_paper2022/Cf_ER_Bump_Fitting_amy.ipynb): that detector's
    recoil spectrum needs this in addition to the plain exponentials+floor
    shape, and a plain third exponential term was tried and rejected
    (worse for one detector, no decay length consistent across all of
    them). All seven travel together, required together -- see
    PErecoilFit's own docstring for their validation.

    a Gaussian line (GaussLine: amplitude, mu, sigma; adr/0020):
    a second, genuinely continuous localized feature -- a REAL resolution-
    broadened gamma line, not the bump's own erf-windowed double-decay
    shape and not the e_line/w_line delta's exact collapse -- added on
    top of either family's own base shape (plus the bump, if present),
    same as the bump outside any turn-on/turn-off gating:

        gauss_line(Erecoil) = gauss_amplitude
                             * exp(-0.5 * ((Erecoil-gauss_mu)/gauss_sigma)**2)

    Ported from Ba-133 ER's own bump+line family
    (nrFanoII_paper2022/Ba_ER_Bump_and_Line_Fitting_amy.ipynb): 4 of that
    source's 14 detectors show a real, resolvable 350-390 keV line
    structure (consistent with extract_erecoil_tables_ba.py's own
    documented Ba-133 gamma line list) that the bump+floor shape alone
    cannot represent; the other 10 detectors have no need for one at
    all -- gauss_amplitude absent (None) there, the same "a group of
    params is either all present or all absent" convention the bump and
    e_line/w_line already use, not a value forced to 0 on every fit
    uniformly. All three travel together, required together -- see
    PErecoilFit's own docstring for their validation.

Every piece except the bump and the Gaussian line is globally smooth by
construction (erf included -- smooth and bounded everywhere); the bump
and the Gaussian line are smooth too, just not closed-form once combined
with the rest (numeric quadrature, like the turn-on/turn-off pieces).
Only the delta line is handled by exact collapse, specifically because
it is not smooth -- never by letting a caller supply an arbitrary
expression. Add a new curated piece (and a matching Fortran registration
field) if a detector's real spectrum genuinely needs one.

Each PErecoilFit also carries its own valid_min/valid_max (adr/0016): the
range it's actually trustworthy over, separate from erecoil_max (the
normalization bound) and separate from where the underlying family stays
merely smooth (everywhere, for every family here). Evaluating outside
that range raises normgrid.OutOfBoxError rather than silently returning
a number -- see PErecoilFit.__call__ and adr/0016 for why. The same two
numbers also protect a direct Fortran caller once registered
(PErecoil_fit_register/PErecoil_turnon_fit_register): Ppq_NR/ER return a
quiet NaN instead, the same convention this library already uses for a
failed Gauss-Legendre doubling.
"""

import hashlib
import json
import os
import sys

import collections

import numpy as np
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.special import erf
from scipy.stats import kstest, norm

KstestResult = collections.namedtuple("KstestResult", ["statistic", "pvalue"])

__all__ = ["PErecoilFit", "TurnOn", "TurnOff", "DeltaLine", "Bump", "GaussLine",
          "fit_sum_of_exponentials", "fit_turnon_times_sum_of_exponentials",
          "fit_turnoff_const_plus_delta", "fit_sum_of_exponentials_plus_bump",
          "check_fit_against_events", "FAMILY_FORMULAS", "list_fits", "load_fit",
          "CF252_BIEXPONENTIAL_NR", "CF252_BIEXPONENTIAL_ER"]

_PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
_CLI_DIR = os.path.join(_PYTHON_DIR, "cli")
_ERECOIL_FITS_DIR = os.path.join(_PYTHON_DIR, "erecoil_fits")
sys.path.insert(0, _PYTHON_DIR)
import Ppq_py as ppq

# One entry per supported family, written once and reused verbatim by
# every fit of that family's own perecoil_identity() -- documentation
# embedded in data, never evaluated back (see this module's own
# docstring and adr/0012 for why not an eval-able expression).
FAMILY_FORMULAS = {
    "sum_of_exponentials_plus_const":
        "density(Erecoil) = sum(a[i] * exp(-Erecoil / b[i]) for i in range(len(a))) + C",
    "turnon_times_sum_of_exponentials_plus_const":
        "density(Erecoil) = (0.5*(1 + erf((Erecoil - x_on) / w_on))) * "
        "(sum(a[i] * exp(-Erecoil / b[i]) for i in range(len(a))) + C)",
}


class TurnOn:
    """A smooth, erf-based rising step (adr/0016) modeling a detector's
    own near-threshold trigger/ionization efficiency ramping up, rather
    than discarding that data and replacing it with a backward
    extrapolation of the above-threshold decline. Its presence in a
    PErecoilFit's own `terms` is what distinguishes the
    turnon_times_sum_of_exponentials_plus_const family from the plain
    sum_of_exponentials_plus_const one -- `family` is derived from this,
    not given separately (see PErecoilFit.family)."""

    def __init__(self, threshold, width):
        if not width > 0:
            raise ValueError(f"TurnOn width must be > 0, got {width!r}")
        self.threshold = float(threshold)
        self.width = float(width)


class TurnOff:
    """An optional erf-based falling step (adr/0018) gating the constant
    floor alone -- required whenever the floor is non-zero (a flat floor
    with no cutoff would make the compiled quadrature's adaptive window
    expand indefinitely chasing it, adr/0013)."""

    def __init__(self, cutoff, width):
        if not width > 0:
            raise ValueError(f"TurnOff width must be > 0, got {width!r}")
        self.cutoff = float(cutoff)
        self.width = float(width)


class DeltaLine:
    """A single monoenergetic line (adr/0018) -- NOT an ordinary density
    term: a true Dirac delta at a known, fixed energy, never fit, never
    evaluated by PErecoilFit.__call__ (a delta has no pointwise density
    value) -- see this module's own docstring for how it's instead
    folded into the compiled quadrature by exact collapse. `weight` is
    the line's raw (pre-normalization) probability mass at construction
    time; PErecoilFit.__init__ folds it into the fit's own normalization
    integral alongside the continuous part, same as every other term."""

    def __init__(self, energy, weight):
        if not weight > 0:
            raise ValueError(f"DeltaLine weight must be > 0, got {weight!r}")
        self.energy = float(energy)
        self.weight = float(weight)


class Bump:
    """An optional erf-windowed two-exponential "bump" term (adr/0019,
    ported from Cf-252 ER's own bump+step-floor family) -- see this
    module's own docstring for the formula. Added on top of either
    family's own base shape, OUTSIDE any turn-on/turn-off gating: a bump
    models a feature at its own fixed energy, physically independent of
    a near-threshold trigger-efficiency ramp or a far-edge floor cutoff.
    `amplitude` is raw (pre-normalization) at construction time, folded
    into the fit's own normalization integral like every other term;
    `offset` must be > `onset` (the window's falling edge must come
    after its rising edge); `decay_mix` is a mixing fraction between
    `decay_1` and `decay_2`, so must fall in [0, 1]."""

    def __init__(self, amplitude, onset, offset, edge_width, decay_1, decay_2, decay_mix):
        if not amplitude > 0:
            raise ValueError(f"Bump amplitude must be > 0, got {amplitude!r}")
        if not offset > onset:
            raise ValueError(f"Bump offset ({offset!r}) must be > onset ({onset!r})")
        if not edge_width > 0:
            raise ValueError(f"Bump edge_width must be > 0, got {edge_width!r}")
        if not decay_1 > 0:
            raise ValueError(f"Bump decay_1 must be > 0, got {decay_1!r}")
        if not decay_2 > 0:
            raise ValueError(f"Bump decay_2 must be > 0, got {decay_2!r}")
        if not 0.0 <= decay_mix <= 1.0:
            raise ValueError(f"Bump decay_mix must be in [0, 1], got {decay_mix!r}")
        self.amplitude = float(amplitude)
        self.onset = float(onset)
        self.offset = float(offset)
        self.edge_width = float(edge_width)
        self.decay_1 = float(decay_1)
        self.decay_2 = float(decay_2)
        self.decay_mix = float(decay_mix)

    def density(self, x):
        return _density_bump(x, self.amplitude, self.onset, self.offset, self.edge_width,
                             self.decay_1, self.decay_2, self.decay_mix)


class GaussLine:
    """An optional Gaussian line term (adr/0020, ported from Ba-133 ER's
    own bump+line family) -- see this module's own docstring for the
    formula. Added on top of either family's own base shape (plus the
    bump, if present), OUTSIDE any turn-on/turn-off gating: a real
    resolution-broadened gamma line at its own fixed energy, physically
    independent of a near-threshold trigger-efficiency ramp or a
    far-edge floor cutoff -- the same reasoning Bump's own docstring
    gives for the bump. `amplitude` is raw (pre-normalization) at
    construction time, folded into the fit's own normalization integral
    like every other term."""

    def __init__(self, amplitude, mu, sigma):
        if not amplitude > 0:
            raise ValueError(f"GaussLine amplitude must be > 0, got {amplitude!r}")
        if not sigma > 0:
            raise ValueError(f"GaussLine sigma must be > 0, got {sigma!r}")
        self.amplitude = float(amplitude)
        self.mu = float(mu)
        self.sigma = float(sigma)

    def density(self, x):
        return _density_gauss_line(x, self.amplitude, self.mu, self.sigma)


def _base_density(x, amplitudes, decay_lengths, floor, x_on=None, w_on=None, x0_off=None, w0_off=None):
    """The exponential terms plus the constant floor, optionally gated
    by a turn-off (x0_off/w0_off, adr/0018) on the floor alone and/or an
    overall turn-on (x_on/w_on, adr/0016) -- merges what were previously
    two separate functions (_density/_density_turnon) into one, since a
    PErecoilFit's own turn-on and turn-off are independent, orthogonal
    optional pieces rather than two different "families" to dispatch
    between at this level."""
    x = np.asarray(x, dtype=float)
    floor_term = floor
    if x0_off is not None:
        floor_term = floor_term * 0.5 * (1.0 - erf((x - x0_off) / w0_off))
    base = sum(ai * np.exp(-x / bi) for ai, bi in zip(amplitudes, decay_lengths)) + floor_term
    if x_on is not None:
        base = base * 0.5 * (1.0 + erf((x - x_on) / w_on))
    return base


def _antiderivative(x, amplitudes, decay_lengths, floor):
    """Exact antiderivative of _base_density when there is no turn-on and
    no turn-off -- used both to normalize a fit (integrate
    [0, erecoil_max]) and to build a conditional CDF for
    check_fit_against_events below. Closed-form, so only valid for the
    plain sum-of-exponentials-plus-floor shape with neither gate present
    (a turn-on or turn-off present has no closed-form antiderivative --
    erf times a sum of exponentials, or erf times the floor -- and is
    normalized/CDF'd numerically instead, see _raw_integral)."""
    x = np.asarray(x, dtype=float)
    return sum(-ai * bi * np.exp(-x / bi) for ai, bi in zip(amplitudes, decay_lengths)) + floor * x


def _density_bump(x, amplitude, onset, offset, edge_width, decay_1, decay_2, decay_mix):
    """density(x) for a Bump term -- see this module's own docstring for
    the formula. Always called with real values (never a "not present"
    sentinel): absence is represented by a Bump simply not being among a
    PErecoilFit's extra terms, not by any argument here being None."""
    x = np.asarray(x, dtype=float)
    window = erf((x - onset) / edge_width) - erf((x - offset) / edge_width)
    decay = (decay_mix * np.exp(-(x - offset) / decay_1)
            + (1.0 - decay_mix) * np.exp(-(x - offset) / decay_2))
    return amplitude * window * decay


def _density_gauss_line(x, amplitude, mu, sigma):
    """density(x) for a GaussLine term -- see this module's own docstring
    for the formula. Always called with real values, same convention as
    _density_bump above."""
    x = np.asarray(x, dtype=float)
    return amplitude * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _raw_integral(lo, hi, amplitudes, decay_lengths, floor, x_on=None, w_on=None,
                  x0_off=None, w0_off=None, extra_terms=()):
    """Integral of the (unnormalized) raw density over [lo, hi]: the
    closed-form antiderivative only when neither a turn-on/turn-off nor
    any extra (additive) term is present, numeric quadrature otherwise
    (no closed form exists for erf times a sum of exponentials, erf
    times the floor, or any of Bump/GaussLine's own shapes). Shared by
    PErecoilFit's own normalization (__init__, against the raw
    amplitudes/floor/extra-term amplitudes before dividing by it) and
    check_fit_against_events (against a fit's already-normalized
    values, to build its CDF) -- NOT by a delta line's own weight, which
    never has a density value to integrate: check_fit_against_events
    adds that weight to the CDF itself, as a point mass, rather than
    through this function (see its own docstring)."""
    if x_on is not None or x0_off is not None or extra_terms:
        def integrand(t):
            val = _base_density(t, amplitudes, decay_lengths, floor, x_on, w_on, x0_off, w0_off)
            for term in extra_terms:
                val = val + term.density(t)
            return val
        val, _ = quad(integrand, lo, hi, limit=200)
        return val
    return float(_antiderivative(hi, amplitudes, decay_lengths, floor)
                - _antiderivative(lo, amplitudes, decay_lengths, floor))


class PErecoilFit:
    """A true-recoil-energy PDF: one of this module's small, curated set of
    families (see FAMILY_FORMULAS and this module's own docstring for why
    that's deliberate, not a limitation, and why only a curated set).
    Call with a single Erecoil (keV):

        fit = fit_sum_of_exponentials(erecoil, counts, raw_n_per_bin)
        fit(12.3)

    Parameters
    ----------
    amplitudes : array_like
        Raw (pre-normalization) amplitude of each exponential term.
    decay_lengths : array_like
        Decay length (keV) of each exponential term. Must be positive,
        same length as `amplitudes`.
    floor : float
        Raw (pre-normalization) amplitude of the constant floor term.
        Zero if there is no floor.
    erecoil_max : float
        Upper bound of the Erecoil range `amplitudes`/`floor` (and any
        other raw amplitude below) were normalized against. See Notes.
    erecoil_min : float, optional
        Lower bound of that same normalization range. Default `valid_min`
        (adr/0027's seventh refinement) -- independent of it in principle,
        exactly the way `valid_max` defaults to, but is independent of,
        `erecoil_max`: normalization and evaluation-trust are separate
        concerns that happen to coincide in every fit shipped so far.
        See Notes.
    terms : sequence of TurnOn, TurnOff, DeltaLine, Bump, GaussLine, optional
        Independent, orthogonal optional pieces composed on top of the
        base exponentials-plus-floor shape (adr/0018) -- at most one of
        each kind. `TurnOn`'s presence is what selects the
        turnon_times_sum_of_exponentials_plus_const family (see
        `family` below); the others compose with either family. See
        Notes for how each kind is folded into normalization.
    valid_min : float, optional
        Lower bound of the range this fit is trusted over. Default 0.0.
    valid_max : float, optional
        Upper bound of the range this fit is trusted over. Default
        `erecoil_max`.
    detector : str, optional
        Which physical detector this fit describes. Not used in evaluation.
    band : str, optional
        Which band ("NR" or "ER") this fit describes. Not used in evaluation.
    calibration_source : str, optional
        What calibration data/line this fit was derived from (e.g.
        "Ba-133 (simulated)" or "Cf-252"). Not used in evaluation.
    source : str, optional
        Free-text note on how/where this particular fit object was
        produced (e.g. "docs worked example"). Not used in evaluation.
    chi2_dof : optional
        Fit-quality metadata, not used in evaluation.
    is_closed_form : bool, optional
        Internal flag, only ever `True` for `CF252_BIEXPONENTIAL_NR`/`ER`
        below. See Notes.

    Notes
    -----
    Unlike erecoil_table.PErecoilTable, this stays defined -- and smooth --
    for every Erecoil >= 0: no erecoil_range, nothing to clip a Fortran
    search window to (adr/0012). That smoothness is unconditional and has
    nothing to do with where this is *trustworthy* to evaluate -- see
    valid_min/valid_max below (adr/0016). The Erecoil < 0 convention below
    matches PErecoilTable/PErecoil_NR/ER's own for consistency, not
    because anything would otherwise go wrong there.

    Normalized to integrate to 1 over [erecoil_min, erecoil_max]
    (adr/0027's seventh refinement; erecoil_min defaults to valid_min --
    see below -- so in every fit shipped so far this is the same thing as
    [valid_min, erecoil_max], but the two are independent parameters, the
    same way valid_max is independent of, while defaulting to,
    erecoil_max) -- required explicitly at construction, since a nonzero
    constant floor makes the density's integral over the full
    [erecoil_min, infinity) diverge; there is no domain-free normalization
    for this family the way there is for the closed form's own two bare
    (already-normalized) exponentials. erecoil_max/erecoil_min do not
    bound where this may be *evaluated* in principle (the underlying
    family stays smooth well past either edge) -- only what range the
    stored amplitudes/floor were scaled against.

    valid_min/valid_max (default 0.0/erecoil_max) mark the range this fit
    is actually trustworthy over -- not a statement about smoothness, but
    about whether it was ever checked against real data there. Calling
    this fit outside [valid_min, valid_max] raises normgrid.OutOfBoxError
    rather than silently returning a number (adr/0016): the same
    mechanism erecoil_table.PErecoilTable.__call__ already uses for a
    table's own range. The same two numbers also cross into Fortran once
    this fit is registered (fortran_params below, or directly via
    PErecoil_fit_register) -- a direct Fortran caller gets the identical
    guard (a quiet NaN in place of a raised exception, Fortran having no
    exceptions, but the same "don't trust this" signal). erecoil_min
    defaulting to valid_min (rather than 0) matters whenever a caller
    excludes a substantial, untrustworthy near-zero region without a term
    that itself suppresses density there (adr/0027's NR fix: the bare
    sum_of_exponentials_plus_const family, extrapolated back to 0, can
    assign most of its own mass to the very region valid_min exists to
    exclude -- normalizing from 0 would then starve the trusted region of
    amplitude to compensate for mass nothing ever measured or claimed was
    there). It is a no-op when valid_min is 0 or small relative to the
    fit's own decay lengths (every pre-adr/0027-sixth-refinement fit, and
    still true of ER's/Ba's own valid_min-exclusion fits, which shift by
    only a couple percent under this convention). The defaults preserve
    this family's historical behavior (smooth and trustworthy by
    construction from 0 to erecoil_max); a narrower valid region is for a
    caller who has separately established that only part of that range
    is actually good -- e.g. a fit trained on a truncated subset of its
    own data, where erecoil_max itself should typically be narrowed to
    match rather than left at a wider default.

    `TurnOff` (adr/0018): gates `floor` alone (see this module's own
    docstring) -- required whenever `floor` != 0 (a flat floor with no
    cutoff is never allowed to be registered; `floor` == 0 needs none,
    since a zero term contributes nothing regardless of what multiplies
    it).

    `DeltaLine` (adr/0018): its `energy` is a known, fixed energy (never
    fit) and must fall within [valid_min, valid_max] (checked here, at
    construction -- a plain ValueError, not adr/0016's runtime `error
    stop`, since `energy` is a deliberate choice made once, not an
    adaptively *located* mode that could land somewhere unexpected).
    `weight` is the line's own RAW (pre-normalization) weight, in the
    same units as the raw `amplitudes`/`floor` this constructor also
    takes -- it is folded into this fit's own normalization integral
    alongside the continuous part, so the stored `self.delta_line.weight`
    ends up as the line's properly-normalized probability mass,
    consistent with `self.amplitudes`/`self.floor`.

    `Bump` (adr/0019): see this module's own docstring for the formula
    and motivation. `amplitude` is the raw (pre-normalization)
    amplitude, folded into this fit's own normalization integral the
    same way the continuous part and a delta line's weight are --
    `self.bump.amplitude` ends up normalized. The rest are
    locations/widths/a mixing fraction, not amplitudes, so they cross
    through unnormalized (same treatment a turn-off/delta line's
    location already gets). Unlike the delta line, the bump is an
    ordinary smooth term evaluated by the same general quadrature
    machinery everything else here uses, not an exact collapse that
    needs its own location validated against [valid_min, valid_max].

    `GaussLine` (adr/0020): see this module's own docstring for the
    formula and motivation. `amplitude` is the raw (pre-normalization)
    amplitude, folded into this fit's own normalization integral the
    same way every other term's amplitude is -- `self.gauss_line.amplitude`
    ends up normalized. `mu`/`sigma` are a location/width, not an
    amplitude, so they cross through unnormalized; like the bump, `mu`
    is not fit-checked against [valid_min, valid_max] (an ordinary
    smooth term through the general quadrature machinery, not the delta
    line's exact collapse).
    """

    def __init__(self, amplitudes, decay_lengths, floor, *, erecoil_max, erecoil_min=None, terms=(),
                 valid_min=0.0, valid_max=None,
                 detector="", band="", calibration_source="", source="", chi2_dof=None,
                 is_closed_form=False):
        amplitudes = np.asarray(amplitudes, dtype=np.float64)
        decay_lengths = np.asarray(decay_lengths, dtype=np.float64)
        if amplitudes.ndim != 1 or amplitudes.shape != decay_lengths.shape:
            raise ValueError("amplitudes and decay_lengths must be 1-D arrays of the same length")
        if np.any(decay_lengths <= 0):
            raise ValueError("decay_lengths (keV) must be positive")

        turn_on = turn_off = delta_line = bump = gauss_line = None
        for term in terms:
            if isinstance(term, TurnOn):
                if turn_on is not None:
                    raise ValueError("terms must include at most one TurnOn")
                turn_on = term
            elif isinstance(term, TurnOff):
                if turn_off is not None:
                    raise ValueError("terms must include at most one TurnOff")
                turn_off = term
            elif isinstance(term, DeltaLine):
                if delta_line is not None:
                    raise ValueError("terms must include at most one DeltaLine")
                delta_line = term
            elif isinstance(term, Bump):
                if bump is not None:
                    raise ValueError("terms must include at most one Bump")
                bump = term
            elif isinstance(term, GaussLine):
                if gauss_line is not None:
                    raise ValueError("terms must include at most one GaussLine")
                gauss_line = term
            else:
                raise TypeError(f"unrecognized term {term!r}; must be one of TurnOn, TurnOff, "
                                "DeltaLine, Bump, GaussLine")

        if floor != 0 and turn_off is None:
            raise ValueError(
                f"floor={floor!r} is non-zero but no TurnOff was given -- an unconditionally "
                "flat floor would make the compiled quadrature's adaptive window expand "
                "indefinitely chasing it (adr/0013, adr/0018); floor == 0 needs no TurnOff "
                "since a zero term contributes nothing.")
        if not erecoil_max > 0:
            raise ValueError(f"erecoil_max must be > 0, got {erecoil_max!r}")
        if valid_max is None:
            valid_max = erecoil_max
        if not valid_min >= 0:
            raise ValueError(f"valid_min must be >= 0, got {valid_min!r}")
        if not valid_max > valid_min:
            raise ValueError(f"valid_max ({valid_max!r}) must be > valid_min ({valid_min!r})")
        if delta_line is not None and not (valid_min <= delta_line.energy <= valid_max):
            raise ValueError(f"DeltaLine.energy={delta_line.energy!r} must fall within "
                             f"[valid_min={valid_min!r}, valid_max={valid_max!r}]")
        if erecoil_min is None:
            erecoil_min = valid_min
        if not erecoil_min >= 0:
            raise ValueError(f"erecoil_min must be >= 0, got {erecoil_min!r}")

        x_on = turn_on.threshold if turn_on is not None else None
        w_on = turn_on.width if turn_on is not None else None
        x0_off = turn_off.cutoff if turn_off is not None else None
        w0_off = turn_off.width if turn_off is not None else None
        extra_terms = [t for t in (bump, gauss_line) if t is not None]
        raw_norm = _raw_integral(erecoil_min, erecoil_max, amplitudes, decay_lengths, floor,
                                 x_on, w_on, x0_off, w0_off, extra_terms)
        raw_norm += delta_line.weight if delta_line is not None else 0.0
        if not raw_norm > 0:
            raise ValueError(
                f"fit integrates to {raw_norm!r} over [{erecoil_min}, {erecoil_max}]; cannot normalize")

        self.amplitudes = amplitudes / raw_norm
        self.decay_lengths = decay_lengths
        self.floor = float(floor) / raw_norm
        self.turn_on = turn_on
        self.turn_off = turn_off
        self.delta_line = (DeltaLine(delta_line.energy, delta_line.weight / raw_norm)
                           if delta_line is not None else None)
        self.bump = (Bump(bump.amplitude / raw_norm, bump.onset, bump.offset, bump.edge_width,
                          bump.decay_1, bump.decay_2, bump.decay_mix) if bump is not None else None)
        self.gauss_line = (GaussLine(gauss_line.amplitude / raw_norm, gauss_line.mu, gauss_line.sigma)
                           if gauss_line is not None else None)
        self._extra_terms = [t for t in (self.bump, self.gauss_line) if t is not None]
        self.erecoil_max = float(erecoil_max)
        self.erecoil_min = float(erecoil_min)
        self.valid_min, self.valid_max = float(valid_min), float(valid_max)
        self.detector, self.band = detector, band
        self.calibration_source, self.source = calibration_source, source
        self.chi2_dof = chi2_dof
        # True only for CF252_BIEXPONENTIAL_NR/ER below: registering either
        # with Fortran gives a real handle (> 0, not 0) and costs nothing
        # extra numerically (eval_fit on these two terms computes exactly
        # the hardcoded closed form), but for normgrid's `perecoil`
        # provenance check (adr/0002) this needs to read as the SAME thing
        # a table built against the literal closed form recorded
        # ({"kind": "closed_form"}, no handle at all) -- they are the same
        # spectrum, just reached two different ways, and the check should
        # not see a difference that isn't physically there.
        self.is_closed_form = is_closed_form

    @property
    def family(self):
        """Which FAMILY_FORMULAS shape this fit uses -- derived from
        whether a TurnOn term is present, not stored independently: a
        family string that could disagree with the terms actually given
        was exactly the kind of redundant bookkeeping this module's own
        terms=[...] design (vs. the old family=/x_on=/w_on= keywords)
        removes."""
        return ("turnon_times_sum_of_exponentials_plus_const" if self.turn_on is not None
               else "sum_of_exponentials_plus_const")

    def __call__(self, Erecoil):
        """Evaluate the fit -- but first, for any Erecoil >= 0 outside
        [valid_min, valid_max], raise normgrid.OutOfBoxError rather than
        silently returning a number this fit was never checked against
        real data for (adr/0016). Mirrors erecoil_table.PErecoilTable's
        own call-time check (same tiny relative tolerance for float
        noise, same exception type); Erecoil < 0 keeps returning 0.0,
        matching that same convention."""
        Erecoil = np.asarray(Erecoil, dtype=float)
        tol = 1e-12 * (self.valid_max - self.valid_min)
        bad = (Erecoil >= 0.0) & ((Erecoil < self.valid_min - tol) | (Erecoil > self.valid_max + tol))
        if np.any(bad):
            sys.path.insert(0, _CLI_DIR)
            from normgrid import OutOfBoxError, fatal
            bad_vals = np.atleast_1d(Erecoil)[np.atleast_1d(bad)]
            source = f"{self.detector}/{self.band}" if self.detector or self.band else "(in memory)"
            fatal(OutOfBoxError(
                f"Erecoil={bad_vals!r} outside this fit's valid region "
                f"[{self.valid_min:.6g}, {self.valid_max:.6g}] for {source}\n  This fit was only "
                "ever checked against real data in that range (see valid_min/valid_max); "
                "evaluating outside it would trust an unchecked extrapolation, not a validated "
                "result. Restrict your query to the valid region, or build a fit that covers "
                "the range you actually need.",
                axis="Erecoil", value=bad_vals, box=(self.valid_min, self.valid_max), source=source))
        x_on = self.turn_on.threshold if self.turn_on is not None else None
        w_on = self.turn_on.width if self.turn_on is not None else None
        x0_off = self.turn_off.cutoff if self.turn_off is not None else None
        w0_off = self.turn_off.width if self.turn_off is not None else None
        raw = _base_density(Erecoil, self.amplitudes, self.decay_lengths, self.floor,
                            x_on, w_on, x0_off, w0_off)
        for term in self._extra_terms:
            raw = raw + term.density(Erecoil)
        return np.where(Erecoil < 0.0, 0.0, raw)

    def sample(self, n, rng):
        """n draws of Erecoil from this fit's own normalized density
        (adr/0011) -- no separate sampling math for the continuum part
        (delegates to erecoil_table.PErecoilTable.from_fit(self)), so a
        sampled continuum draw always matches what __call__/fortran_params
        already say this fit's density is. Lets generate_events() take the
        exact same PErecoilFit object Ppq_compiled registers (e.g.
        CF252_BIEXPONENTIAL_NR/ER below, or a real per-detector fit from
        load_fit()), rather than a second, independently-specified spectrum
        for "the same" detector/band.

        A DeltaLine (adr/0018) is handled separately, not through
        PErecoilTable.from_fit at all: a Dirac delta has no pointwise
        density value, so __call__ (which from_fit evaluates on a grid to
        build its sampling table) never includes it. Previously this
        meant sample() silently dropped the line's entire probability
        mass (issue #70): the Ppq_compiled likelihood side integrates a
        delta line correctly (its own dedicated delta handling), but
        generate_events's simulated data had no line in it at all. Fixed
        here by drawing which component each of the n events comes from
        first (Binomial(n, weight) -- the delta line's weight is already
        this fit's own normalized line probability, per __init__'s own
        docstring), returning exactly its energy for the line's share and
        delegating only the continuum's share to PErecoilTable.from_fit,
        then interleaving the two so nothing downstream sees an ordering
        artifact from how they were drawn.

        rng : numpy.random.Generator
        """
        if self.delta_line is None:
            return self._sample_continuum(n, rng)
        n_line = rng.binomial(n, self.delta_line.weight)
        n_continuum = n - n_line
        continuum = (self._sample_continuum(n_continuum, rng) if n_continuum > 0
                    else np.array([], dtype=np.float64))
        draws = np.concatenate([np.full(n_line, self.delta_line.energy), continuum])
        rng.shuffle(draws)
        return draws

    def _sample_continuum(self, n, rng):
        """The non-delta part of sample() above: n draws from this fit's
        own amplitudes/decay_lengths/floor/turn-off/bump/Gaussian-line
        terms (whatever's present), via
        erecoil_table.PErecoilTable.from_fit(self). Never called with a
        DeltaLine in mind -- the delta is handled by sample() itself,
        not here.

        Passes from_fit a grid_max tighter than valid_max when valid_max
        is set far past where this fit's density is actually non-
        negligible (CF252_BIEXPONENTIAL_NR/ER's erecoil_max=1e5 is the
        case this matters for): 40 decay lengths past the longest
        exponential term (exp(-40) ~ 4e-18, 0.0 if no exponential term is
        present -- amplitudes=[]/decay_lengths=[] is allowed, e.g. a pure
        flat-background-plus-delta-line fit), extended to cover a
        turn-off/bump/Gaussian-line feature's own position plus several
        widths if one is present, since those can sit well past the
        exponential terms' own scale -- never past valid_max itself."""
        from erecoil_table import PErecoilTable
        candidates = [40.0 * np.max(self.decay_lengths) if self.decay_lengths.size > 0 else 0.0]
        if self.turn_off is not None:
            candidates.append(self.turn_off.cutoff + 10.0 * self.turn_off.width)
        if self.bump is not None:
            candidates.append(self.bump.offset + 10.0 * self.bump.decay_2)
        if self.gauss_line is not None:
            candidates.append(self.gauss_line.mu + 10.0 * self.gauss_line.sigma)
        grid_max = max(candidates)
        return PErecoilTable.from_fit(self, grid_max=grid_max).sample(n, rng)

    @property
    def fortran_params(self):
        """(amplitudes, decay_lengths, floor, x_on, w_on, x0_off, w0_off,
        e_line, w_line, bump_amplitude, bump_onset, bump_offset,
        bump_edge_width, bump_decay_1, bump_decay_2, bump_decay_mix,
        gauss_amplitude, gauss_mu, gauss_sigma, valid_min, valid_max)
        ready for the generic PErecoil_fit_register (adr/0018, adr/0019,
        adr/0020) -- amplitudes/floor/a delta line's weight/a bump's
        amplitude/a Gaussian line's amplitude already normalized, so no
        extra normalization constant needs to cross into Fortran. A
        piece that isn't present on this fit (TurnOn, TurnOff, DeltaLine,
        Bump, or GaussLine) crosses as 0.0 for every one of its own
        fields -- PErecoil_fit_register's own sentinel convention (any
        width/weight <= 0 means "not present"), documented on that
        function itself, not a value anyone should read as a real
        location. The bump's own presence sentinel is its amplitude
        specifically (required > 0 when present, same as a delta line's
        weight) -- NOT decay_mix, which can legitimately be 0.0 on a
        present bump (fully weighted to decay_2); the Gaussian line's
        own presence sentinel is its amplitude (required > 0 when
        present, same convention). valid_min/valid_max (adr/0016) let a
        direct Fortran caller get the same out-of-range-evaluation
        guard PErecoilFit.__call__ already gives a Python one."""
        return (self.amplitudes, self.decay_lengths, self.floor,
                self.turn_on.threshold if self.turn_on else 0.0,
                self.turn_on.width if self.turn_on else 0.0,
                self.turn_off.cutoff if self.turn_off else 0.0,
                self.turn_off.width if self.turn_off else 0.0,
                self.delta_line.energy if self.delta_line else 0.0,
                self.delta_line.weight if self.delta_line else 0.0,
                self.bump.amplitude if self.bump else 0.0,
                self.bump.onset if self.bump else 0.0,
                self.bump.offset if self.bump else 0.0,
                self.bump.edge_width if self.bump else 0.0,
                self.bump.decay_1 if self.bump else 0.0,
                self.bump.decay_2 if self.bump else 0.0,
                self.bump.decay_mix if self.bump else 0.0,
                self.gauss_line.amplitude if self.gauss_line else 0.0,
                self.gauss_line.mu if self.gauss_line else 0.0,
                self.gauss_line.sigma if self.gauss_line else 0.0,
                self.valid_min, self.valid_max)

    @property
    def sha256(self):
        """sha256 of this fit's family and (already-normalized)
        amplitudes/decay_lengths/floor/TurnOn/TurnOff/DeltaLine/Bump/
        GaussLine fields -- used by normgrid's `perecoil` provenance
        check (adr/0002, extended for the "fit" kind by adr/0012) to
        tell whether a normalization table's assumed PErecoil fit
        matches a given PErecoilFit. Only kind/sha256 are compared for a
        match; two fits built from identical final coefficients hash
        identically regardless of detector/source, and two with
        genuinely different coefficients (including from different
        normalization ranges) don't."""
        h = hashlib.sha256()
        h.update(self.family.encode())
        h.update(self.amplitudes.tobytes())
        h.update(self.decay_lengths.tobytes())
        h.update(np.asarray(self.floor, dtype=np.float64).tobytes())
        if self.turn_on is not None:
            h.update(np.asarray([self.turn_on.threshold, self.turn_on.width], dtype=np.float64).tobytes())
        if self.turn_off is not None:
            h.update(np.asarray([self.turn_off.cutoff, self.turn_off.width], dtype=np.float64).tobytes())
        if self.delta_line is not None:
            h.update(np.asarray([self.delta_line.energy, self.delta_line.weight],
                                dtype=np.float64).tobytes())
        if self.bump is not None:
            h.update(np.asarray([self.bump.amplitude, self.bump.onset, self.bump.offset,
                                 self.bump.edge_width, self.bump.decay_1, self.bump.decay_2,
                                 self.bump.decay_mix], dtype=np.float64).tobytes())
        if self.gauss_line is not None:
            h.update(np.asarray([self.gauss_line.amplitude, self.gauss_line.mu, self.gauss_line.sigma],
                                dtype=np.float64).tobytes())
        return h.hexdigest()

    def perecoil_identity(self):
        """{"kind": "closed_form"} for CF252_BIEXPONENTIAL_NR/ER (see
        is_closed_form above); otherwise {"kind": "fit", "family",
        "formula", "a", "b", "C", "sha256", "detector",
        "calibration_source", "source"}, plus "x_on"/"w_on" for the
        turnon family, "x0_off"/"w0_off" if a turn-off is present
        (adr/0018), "e_line"/"w_line" if a delta line is present
        (adr/0018), the seven "bump_..." fields if a bump is present
        (adr/0019), and the three "gauss_..." fields if a Gaussian line
        is present (adr/0020) -- this fit's identity as normgrid's
        `perecoil` provenance tag records it, using the SAME on-disk key
        names this module's own Python interface used before the
        terms=[...]/human-readable-names refactor (so every existing
        python/erecoil_fits/*.json file, and its sha256, stays valid --
        this is purely a translation at the boundary, not a format
        change). `formula` is FAMILY_FORMULAS[self.family] verbatim:
        documentation for a human reading the HDF5 file directly, never
        read back or evaluated -- it describes the family's own base
        shape; the turn-off/delta/bump fields above are independent
        additions on top (see this module's own docstring)."""
        if self.is_closed_form:
            return {"kind": "closed_form"}
        identity = {"kind": "fit", "family": self.family, "formula": FAMILY_FORMULAS[self.family],
                   "a": self.amplitudes.tolist(), "b": self.decay_lengths.tolist(), "C": self.floor,
                   "sha256": self.sha256,
                   "detector": self.detector, "calibration_source": self.calibration_source,
                   "source": self.source, "valid_min": self.valid_min, "valid_max": self.valid_max}
        if self.turn_on is not None:
            identity["x_on"], identity["w_on"] = self.turn_on.threshold, self.turn_on.width
        if self.turn_off is not None:
            identity["x0_off"], identity["w0_off"] = self.turn_off.cutoff, self.turn_off.width
        if self.delta_line is not None:
            identity["e_line"], identity["w_line"] = self.delta_line.energy, self.delta_line.weight
        if self.bump is not None:
            identity["bump_amplitude"] = self.bump.amplitude
            identity["bump_onset"] = self.bump.onset
            identity["bump_offset"] = self.bump.offset
            identity["bump_edge_width"] = self.bump.edge_width
            identity["bump_decay_1"] = self.bump.decay_1
            identity["bump_decay_2"] = self.bump.decay_2
            identity["bump_decay_mix"] = self.bump.decay_mix
        if self.gauss_line is not None:
            identity["gauss_amplitude"] = self.gauss_line.amplitude
            identity["gauss_mu"] = self.gauss_line.mu
            identity["gauss_sigma"] = self.gauss_line.sigma
        return identity

    @classmethod
    def from_identity(cls, identity):
        """Reconstruct a PErecoilFit directly from a perecoil_identity()
        dict (or a load_fit()-style registry file's own superset of one --
        see that function) -- the already-normalized amplitudes/decay_lengths/
        floor/... shape, not the raw, not-yet-normalized shape the
        constructor itself expects. Reads the SAME on-disk key names
        (see perecoil_identity's own docstring) and builds this module's
        TurnOn/TurnOff/DeltaLine/Bump/GaussLine objects from them.

        This deliberately does NOT go through __init__: these numbers
        already integrate to 1 over whatever erecoil_max produced them
        (erecoil_max itself is never read again after __init__ returns,
        so it isn't reconstructed here -- valid_max stands in for it,
        harmlessly, if anything ever asks), so re-normalizing them through
        the constructor's own raw_norm division would silently perturb
        every coefficient by a quadrature-tolerance-sized amount and
        invalidate the sha256 recorded alongside them. Mirrors
        normgrid.py's own _erecoil_handle_for, which does the identical
        sha256-check-then-use-directly dance inline for a table spec's own
        embedded `perecoil` dict -- but returns a real PErecoilFit object
        here instead of a bare Fortran handle, so the same loaded fit can
        also be called directly, raise its own OutOfBoxError, or seed
        erecoil_table.PErecoilTable.from_fit for sampling.

        Raises ValueError if identity["sha256"] doesn't match what these
        fields actually hash to (a corrupted/hand-edited file) or if
        identity["kind"] isn't "fit"."""
        if identity.get("kind") != "fit":
            raise ValueError(f"from_identity expects a 'fit'-kind identity, got "
                             f"kind={identity.get('kind')!r}")
        self = cls.__new__(cls)
        family = identity["family"]
        is_turnon = family == "turnon_times_sum_of_exponentials_plus_const"
        has_turnoff = "x0_off" in identity
        has_delta = "e_line" in identity
        has_bump = "bump_amplitude" in identity
        has_gauss = "gauss_amplitude" in identity

        self.amplitudes = np.asarray(identity["a"], dtype=np.float64)
        self.decay_lengths = np.asarray(identity["b"], dtype=np.float64)
        self.floor = float(identity["C"])
        self.turn_on = TurnOn(identity["x_on"], identity["w_on"]) if is_turnon else None
        self.turn_off = (TurnOff(identity["x0_off"], identity["w0_off"]) if has_turnoff else None)
        self.delta_line = (DeltaLine(identity["e_line"], identity["w_line"]) if has_delta else None)
        self.bump = (Bump(identity["bump_amplitude"], identity["bump_onset"], identity["bump_offset"],
                          identity["bump_edge_width"], identity["bump_decay_1"],
                          identity["bump_decay_2"], identity["bump_decay_mix"])
                    if has_bump else None)
        self.gauss_line = (GaussLine(identity["gauss_amplitude"], identity["gauss_mu"],
                                     identity["gauss_sigma"])
                           if has_gauss else None)
        self._extra_terms = [t for t in (self.bump, self.gauss_line) if t is not None]
        self.valid_min, self.valid_max = float(identity["valid_min"]), float(identity["valid_max"])
        self.erecoil_max = self.valid_max
        self.erecoil_min = self.valid_min
        self.detector = identity.get("detector", "")
        self.band = identity.get("band", "")
        self.calibration_source = identity.get("calibration_source", "")
        self.source = identity.get("source", "")
        self.chi2_dof = identity.get("chi2_dof")
        self.is_closed_form = False

        if self.sha256 != identity["sha256"]:
            raise ValueError(
                f"this identity's own fields hash to sha256={self.sha256}, but it records "
                f"sha256={identity['sha256']!r} -- the file was corrupted or hand-edited; "
                "regenerate it from the fit that produced it")
        return self


def list_fits():
    """The registry names load_fit() accepts: every <detector>_<band>_
    <short source tag> stem under this project's own committed
    python/erecoil_fits/*.json (e.g. "432_ER_Ba"), sorted."""
    return sorted(name[:-len(".json")] for name in os.listdir(_ERECOIL_FITS_DIR)
                 if name.endswith(".json"))


def load_fit(name_or_path):
    """Load a PErecoilFit by registry name (resolved against this
    project's own committed python/erecoil_fits/<name>.json, e.g.
    load_fit("432_ER_Ba") -- same <detector>_<band>_<short source tag>
    naming convention erecoil_tables/ already uses; see list_fits() for
    the available names) or an explicit path to any JSON file in the
    same perecoil_identity()-plus-band shape.

    One name, one file, one PErecoilFit either way -- usable directly for
    integration (fit.fortran_params -> PErecoil_fit_register) and, via
    erecoil_table.PErecoilTable.from_fit(fit), for sampling too, so both
    paths are guaranteed to draw from the exact same registered
    coefficients rather than two independently-specified sources for
    "the same" detector/band."""
    path = name_or_path
    if not os.path.isfile(path):
        candidate = os.path.join(_ERECOIL_FITS_DIR, f"{name_or_path}.json")
        if not os.path.isfile(candidate):
            raise FileNotFoundError(
                f"no such PErecoil fit {name_or_path!r}: not a file, and no {candidate!r} "
                "in the registry")
        path = candidate
    with open(path) as f:
        identity = json.load(f)
    return PErecoilFit.from_identity(identity)


# The library's own closed-form biexponentials (src/Ppq_fort_s.f90's
# PErecoil_NR_impl/ER_impl, Ppq_py.py's PErecoil_NR/ER -- the one canonical
# copy of these numbers, per adr/0011), exported by name so a caller can
# pass them explicitly instead of a band's PErecoil argument silently
# defaulting to them (adr/0011-recoil-spectrum-always-explicit.md: "nobody
# chooses the closed form; it's what you get by saying nothing").
# Ordinary PErecoilFit instances -- registering one costs nothing extra
# (eval_fit on these two terms computes exactly the hardcoded closed form,
# to floating-point precision) and needs no sampling support. The one thing
# that does need to know about them specifically: is_closed_form=True, so
# perecoil_identity() reads as {"kind": "closed_form"} -- the same identity
# a table built against the literal closed form already records -- rather
# than {"kind": "fit", ...}, which would otherwise make normgrid's
# provenance check (adr/0002) see a mismatch between two things that are
# actually the same spectrum. erecoil_max=1e5 keV is many thousands of
# decay lengths past ppq._PGd (ER's longest, 279.6 keV) -- the
# normalization integral below it differs from the true [0, infinity)
# integral by a wildly negligible amount.
CF252_BIEXPONENTIAL_NR = PErecoilFit([ppq._PNa / ppq._PNb, (1.0 - ppq._PNa) / ppq._PNd], [ppq._PNb, ppq._PNd], 0.0,
                                     erecoil_max=1e5, calibration_source="Cf-252", is_closed_form=True)
CF252_BIEXPONENTIAL_ER = PErecoilFit([ppq._PGa / ppq._PGb, (1.0 - ppq._PGa) / ppq._PGd], [ppq._PGb, ppq._PGd], 0.0,
                                     erecoil_max=1e5, calibration_source="Cf-252", is_closed_form=True)


def _default_turnoff_at_edge(erecoil_max):
    """A turn-off (x0_off, w0_off) every fitting function below attaches
    to its own returned PErecoilFit, regardless of whether its own
    fitted C happens to land on exactly 0.0 -- real calibration data
    essentially never does (adr/0018), and a fitted C that lands on some
    small-but-nonzero value with no cutoff is exactly the never-decays
    case adr/0013's Cf ER step-floor investigation found. Centered two
    erecoil_max past the fit's own range, with a width a tenth of
    erecoil_max: at erecoil_max itself (the edge of the only range any
    of these fitting functions actually fit against) the step is
    ~10 widths from its own center, i.e. 1 - erf(10) ~ 1e-45 away from
    its unperturbed value -- a real, finite cutoff, but one that leaves
    every existing fit's own behavior within [0, erecoil_max]
    numerically indistinguishable from having none."""
    return 2.0 * erecoil_max, 0.1 * erecoil_max


def fit_sum_of_exponentials(erecoil, counts, raw_n_per_bin, *, n_terms=2, detector="", band="",
                            calibration_source="", source="", n_restarts=30, rng=None):
    """Weighted least-squares fit of a sum-of-exponentials-plus-constant.

    Fits ``density(Erecoil) = sum(a[i]*exp(-Erecoil/b[i])) + C`` to
    ``(erecoil, counts)``.

    Parameters
    ----------
    erecoil : array_like
        Bin centers, keV.
    counts : array_like
        Bin density (count/bin-width, e.g. from an equal-count/quantile
        histogram) at each `erecoil` point -- not itself a Poisson count.
    raw_n_per_bin : array_like
        The actual raw event count behind each bin (not density), same
        shape as `erecoil`/`counts`. Must be positive everywhere. Pass
        the real per-bin value, not an assumed constant, even though an
        equal-count binning convention makes it approximately so by
        construction. Used to weight the fit by the true per-bin
        uncertainty, ``counts * (1/sqrt(raw_n_per_bin))`` -- not
        ``1/sqrt(counts)``, the wrong error model for a density (it
        varies the wrong way with bin width/position); getting this wrong
        made every functional family tried look inadequate until it was
        fixed, see adr/0012's own investigation history.
    n_terms : int, optional
        Number of exponential terms. Default 2.
    detector : str, optional
        Which physical detector this fit describes, passed through to
        the returned `PErecoilFit`.
    band : str, optional
        Which band ("NR" or "ER") this fit describes, passed through to
        the returned `PErecoilFit`.
    calibration_source : str, optional
        What calibration data/line this fit was derived from, passed
        through to the returned `PErecoilFit`.
    source : str, optional
        Free-text note on how/where this particular fit object was
        produced, passed through to the returned `PErecoilFit`.
    n_restarts : int, optional
        Number of random multi-start fit attempts. Default 30. See Notes.
    rng : numpy.random.Generator, optional
        Default: a new `numpy.random.default_rng()` each call.

    Returns
    -------
    erecoil_fit.PErecoilFit
        `erecoil_max` = ``erecoil.max()``; `chi2_dof` recorded for
        inspection -- check it, or better, `check_fit_against_events` with
        the real unbinned events, before trusting the fit.

    Raises
    ------
    ValueError
        If `erecoil`/`counts`/`raw_n_per_bin` don't share a shape, or if
        `raw_n_per_bin` isn't positive everywhere.
    RuntimeError
        If no restart converges to a fit that stays positive on a dense
        grid across the full range.

    Notes
    -----
    Random multi-start rather than one fixed initial guess: a sum of
    exponentials is a classically ill-conditioned nonlinear fit
    (components trade off against each other, and a
    one-term-collapses-to-a-constant degeneracy is easy to land on from a
    bad start) -- see adr/0012 for a worked example of exactly that
    failure mode.

    Fits in a reparametrized space -- a[i] and C carried as squared values,
    b[i] as exp(log_b[i]) -- rather than the raw a/b/C curve_fit sees
    externally. Without this, plain unconstrained curve_fit can (and did,
    found while checking this function against Cf's own ER-band data) land
    on two failure modes that still pass the old "pred > 0 at every bin
    center" check: two large, nearly-canceling same-decay-length terms
    (e.g. a ~= [-2.16, +2.16], b ~= [112.8, 113.4]), and a decay length so
    long it's a disguised constant canceling against a negative C. Both are
    invisible at the sparse bin centers but can cross zero between them --
    checked here on a dense 2000-point grid across the full
    [erecoil.min(), erecoil.max()] range, not just the bins. Squaring
    (not logging) the amplitudes specifically -- rather than reusing the
    log trick for everything -- lets a[i] or C reach zero smoothly if the
    data wants a term to drop out, instead of needing an unbounded log
    excursion to get there.
    """
    erecoil = np.asarray(erecoil, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    raw_n_per_bin = np.asarray(raw_n_per_bin, dtype=np.float64)
    if not (erecoil.shape == counts.shape == raw_n_per_bin.shape):
        raise ValueError("erecoil, counts, raw_n_per_bin must be the same shape")
    if np.any(raw_n_per_bin <= 0):
        raise ValueError("raw_n_per_bin must be positive everywhere (a bin with no real events "
                         "behind it has no basis for a weight)")
    sigma_abs = counts / np.sqrt(raw_n_per_bin)
    rng = np.random.default_rng() if rng is None else rng
    scale, erange = float(counts.max()), float(erecoil.max() - erecoil.min())
    xs_dense = np.linspace(erecoil.min(), erecoil.max(), 2000)

    def model_hybrid(x, *params):
        p_a = np.asarray(params[:n_terms])
        log_b = np.asarray(params[n_terms:2 * n_terms])
        p_C = params[-1]
        return _base_density(x, p_a ** 2, np.exp(log_b), p_C ** 2)

    best = None
    for _ in range(n_restarts):
        a0 = rng.uniform(0.1, 1.0, n_terms) * scale
        b0 = rng.uniform(0.05, 1.0, n_terms) * erange
        C0 = rng.uniform(0.0, 0.1) * scale
        p0 = [*np.sqrt(a0), *np.log(b0), np.sqrt(C0)]
        try:
            popt, _ = curve_fit(model_hybrid, erecoil, counts, p0=p0,
                                sigma=sigma_abs, absolute_sigma=True, method="lm", maxfev=20000)
        except Exception:
            continue
        pred_dense = model_hybrid(xs_dense, *popt)
        if np.any(~np.isfinite(pred_dense)) or np.any(pred_dense <= 0):
            continue
        pred = model_hybrid(erecoil, *popt)
        chi2 = float(np.sum(((pred - counts) / sigma_abs) ** 2))
        if best is None or chi2 < best[0]:
            best = (chi2, popt)
    if best is None:
        raise RuntimeError(f"fit_sum_of_exponentials: no successful fit in {n_restarts} restarts "
                           f"(n_terms={n_terms}) -- try more restarts or fewer terms")
    chi2, popt = best
    p_a, log_b, p_C = popt[:n_terms], popt[n_terms:2 * n_terms], popt[-1]
    a, b, C = p_a ** 2, np.exp(log_b), p_C ** 2
    dof = len(erecoil) - len(popt)
    x0_off, w0_off = _default_turnoff_at_edge(float(erecoil.max()))
    return PErecoilFit(a, b, C, erecoil_max=float(erecoil.max()), terms=[TurnOff(x0_off, w0_off)],
                       detector=detector, band=band, calibration_source=calibration_source, source=source,
                       chi2_dof=chi2 / dof if dof > 0 else float("nan"))


def _popt_distance(p1, p2):
    p1, p2 = np.asarray(p1), np.asarray(p2)
    return np.linalg.norm((p1 - p2) / (np.abs(p1) + np.abs(p2) + 1e-9))


def fit_turnon_times_sum_of_exponentials(erecoil, counts, raw_n_per_bin, erecoil_events, *,
                                         n_terms=2, fit_turn_on=True, valid_min=0.0, detector="",
                                         band="", calibration_source="", source="", n_restarts=150,
                                         n_seeds=10, n_candidates=5, rng=None):
    """Weighted least-squares fit of a turn-on times sum-of-exponentials.

    Fits the `turnon_times_sum_of_exponentials_plus_const` family -- a
    smooth rising step (modeling a detector's own near-threshold
    trigger/ionization efficiency ramping up) times the plain family's own
    sum-of-exponentials-plus-floor shape::

        density(Erecoil) = (0.5*(1 + erf((Erecoil-x_on)/w_on))) *
                           (sum(a[i]*exp(-Erecoil/b[i])) + C)

    Parameters
    ----------
    erecoil : array_like
        Bin centers, keV. Unlike `fit_sum_of_exponentials`, should include
        the near-threshold bins that family's own production pipeline
        discards -- this family is meant to describe that region
        directly, not extrapolate past it.
    counts : array_like
        Bin density at each `erecoil` point. See `fit_sum_of_exponentials`.
    raw_n_per_bin : array_like
        Raw event count behind each bin. See `fit_sum_of_exponentials`.
    erecoil_events : array_like
        The real, unbinned events (not a histogram) this fit is checked
        against during model selection -- see Notes.
    n_terms : int, optional
        Number of exponential terms. Default 2.
    fit_turn_on : bool, optional
        Default True (this family's own name/original purpose). Set
        False to fit the plain `sum_of_exponentials_plus_const` family
        instead -- no `x_on`/`w_on` at all, not even fixed ones -- for a
        detector/cut combination where the near-threshold region is
        known to be dominated by non-physical noise (confirmed via
        direct investigation, not a hardware trigger-efficiency ramp at
        all) rather than a describable turn-on shape; pair with a
        `valid_min` passed in directly (e.g. by locating where the real
        data begins, the same way Ba's own near-threshold handling
        does) rather than asking this family to curve-fit a shape that
        isn't really there.
    valid_min : float, optional
        Lower bound of the range this fit is trustworthy over, passed
        straight through to the returned `PErecoilFit` -- which also
        normalizes over `[valid_min, erecoil_max]` (adr/0027's sixth
        refinement), so this must be the real exclusion boundary at
        construction time, not patched in afterward by mutating
        `.valid_min` on the returned object (that would leave the
        normalization computed against the wrong, wider domain). Default
        0.0 (this family's own historical behavior: trustworthy from 0).
    detector : str, optional
        Which physical detector this fit describes, passed through to
        the returned `PErecoilFit`.
    band : str, optional
        Which band ("NR" or "ER") this fit describes, passed through to
        the returned `PErecoilFit`.
    calibration_source : str, optional
        What calibration data/line this fit was derived from, passed
        through to the returned `PErecoilFit`.
    source : str, optional
        Free-text note on how/where this particular fit object was
        produced, passed through to the returned `PErecoilFit`.
    n_restarts : int, optional
        Fit attempts per rng seed. Default 150.
    n_seeds : int, optional
        Number of independent rng seeds. Default 10. See Notes.
    n_candidates : int, optional
        Number of distinct local optima (deduplicated by relative
        distance in parameter space, see Notes) to collect from
        `candidates` before stopping the search for more and selecting
        among them by Kolmogorov-Smirnov p-value. Default 5.
    rng : numpy.random.Generator, optional
        Default: a new `numpy.random.default_rng()` each call.

    Returns
    -------
    erecoil_fit.PErecoilFit
        Carries a `TurnOn` term (so `family` reads as
        `"turnon_times_sum_of_exponentials_plus_const"`) unless
        `fit_turn_on=False` (then `"sum_of_exponentials_plus_const"`,
        no `TurnOn` term at all). `erecoil_max` = ``erecoil.max()``;
        `chi2_dof` recorded for inspection -- check it, or better,
        `check_fit_against_events` with the real unbinned events, before
        trusting the fit.

    Raises
    ------
    ValueError
        If `erecoil`/`counts`/`raw_n_per_bin` don't share a shape, or if
        `raw_n_per_bin` isn't positive everywhere.
    RuntimeError
        If no restart across any seed converges to a fit that stays
        positive on a dense grid across the full range.

    Notes
    -----
    Fitting procedure mirrors `fit_sum_of_exponentials` (reparametrized
    space: a[i]/C carried as squared values, b[i] as exp(log_b[i]); x_on
    free, w_on as exp(log_w_on) since it must be positive) plus two
    refinements this family specifically needed when first tried on real
    Cf-252 NR data (see the nrFanoII_paper2022 PErecoil_Fit_vs_Data.ipynb
    notebook's own investigation): many independent rng seeds, not one
    seed's many restarts (a single seed's restarts can miss the real
    optimum); and selecting among the best few *distinct* local optima
    (deduplicated by relative distance in parameter space) by a
    Kolmogorov-Smirnov check against the real unbinned events
    (erecoil_events), not by chi2 alone -- the same selection-blind-spot
    fix adr/0012's own fit_sum_of_exponentials investigation found
    necessary for a sum of exponentials, which applies identically here.
    """
    erecoil = np.asarray(erecoil, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    raw_n_per_bin = np.asarray(raw_n_per_bin, dtype=np.float64)
    if not (erecoil.shape == counts.shape == raw_n_per_bin.shape):
        raise ValueError("erecoil, counts, raw_n_per_bin must be the same shape")
    if np.any(raw_n_per_bin <= 0):
        raise ValueError("raw_n_per_bin must be positive everywhere (a bin with no real events "
                         "behind it has no basis for a weight)")
    sigma_abs = counts / np.sqrt(raw_n_per_bin)
    rng = np.random.default_rng() if rng is None else rng
    scale, erange = float(counts.max()), float(erecoil.max() - erecoil.min())
    xs_dense = np.linspace(erecoil.min(), erecoil.max(), 3000)

    def model_hybrid(x, *params):
        p_a = np.asarray(params[:n_terms])
        log_b = np.asarray(params[n_terms:2 * n_terms])
        if fit_turn_on:
            p_C, x_on, log_w_on = params[-3], params[-2], params[-1]
            return _base_density(x, p_a ** 2, np.exp(log_b), p_C ** 2, x_on=x_on, w_on=np.exp(log_w_on))
        p_C = params[-1]
        return _base_density(x, p_a ** 2, np.exp(log_b), p_C ** 2)

    candidates = []
    for seed_offset in range(n_seeds):
        seed_rng = np.random.default_rng(rng.integers(0, 2**32 - 1)) if n_seeds > 1 else rng
        for _ in range(n_restarts):
            a0 = seed_rng.uniform(0.1, 1.0, n_terms) * scale
            b0 = seed_rng.uniform(0.05, 1.0, n_terms) * erange
            C0 = seed_rng.uniform(0.0, 0.1) * scale
            p0 = [*np.sqrt(a0), *np.log(b0), np.sqrt(C0)]
            if fit_turn_on:
                x_on0 = seed_rng.uniform(erecoil.min(), erecoil.min() + 0.1 * erange + 1.0)
                w_on0 = seed_rng.uniform(0.01, 0.2) * erange + 0.1
                p0 += [x_on0, np.log(w_on0)]
            try:
                popt, _ = curve_fit(model_hybrid, erecoil, counts, p0=p0, sigma=sigma_abs,
                                   absolute_sigma=True, method="lm", maxfev=30000)
            except Exception:
                continue
            pred_dense = model_hybrid(xs_dense, *popt)
            if np.any(~np.isfinite(pred_dense)) or np.any(pred_dense <= 0):
                continue
            pred = model_hybrid(erecoil, *popt)
            chi2 = float(np.sum(((pred - counts) / sigma_abs) ** 2))
            candidates.append((chi2, popt))
    if not candidates:
        raise RuntimeError(f"fit_turnon_times_sum_of_exponentials: no successful fit in "
                           f"{n_seeds}x{n_restarts} restarts (n_terms={n_terms})")
    candidates.sort(key=lambda c: c[0])

    def unpack(popt):
        p_a, log_b = popt[:n_terms], popt[n_terms:2 * n_terms]
        if fit_turn_on:
            p_C, x_on, log_w_on = popt[-3], popt[-2], popt[-1]
            return p_a ** 2, np.exp(log_b), p_C ** 2, x_on, np.exp(log_w_on)
        p_C = popt[-1]
        return p_a ** 2, np.exp(log_b), p_C ** 2, None, None

    events = np.asarray(erecoil_events, dtype=np.float64)
    e_lo, e_hi = float(events.min()), float(events.max())

    def ksp_of(popt):
        a, b, C, x_on, w_on = unpack(popt)
        total = _raw_integral(e_lo, e_hi, a, b, C, x_on=x_on, w_on=w_on)

        def cdf(x):
            x = np.clip(np.atleast_1d(x), e_lo, e_hi)
            return np.array([_raw_integral(e_lo, xx, a, b, C, x_on=x_on, w_on=w_on)
                             for xx in x]) / total

        return kstest(events, cdf).pvalue

    distinct = []
    for chi2, popt in candidates:
        if all(_popt_distance(popt, dp) > 0.3 for _, dp in distinct):
            distinct.append((chi2, popt))
        if len(distinct) >= n_candidates:
            break
    best_chi2, best_popt = max(distinct, key=lambda cp: ksp_of(cp[1]))
    a, b, C, x_on, w_on = unpack(best_popt)
    dof = len(erecoil) - len(best_popt)
    x0_off, w0_off = _default_turnoff_at_edge(float(erecoil.max()))
    terms = [TurnOff(x0_off, w0_off)]
    if fit_turn_on:
        terms.insert(0, TurnOn(float(x_on), float(w_on)))
    return PErecoilFit(a, b, C, erecoil_max=float(erecoil.max()), valid_min=valid_min,
                       terms=terms, detector=detector, band=band,
                       calibration_source=calibration_source, source=source,
                       chi2_dof=best_chi2 / dof if dof > 0 else float("nan"))


def fit_turnoff_const_plus_delta(erecoil, counts, raw_n_per_bin, erecoil_bin_width, erecoil_events, *,
                                 e_line, detector="", band="", calibration_source="", source="",
                                 n_restarts=150, n_seeds=10, n_candidates=5, rng=None):
    """Weighted least-squares fit of a flat background with a mandatory
    turn-off, plus a single monoenergetic line fixed at e_line
    (adr/0018) -- the line is never fit ("fix Erecoil, don't model it");
    only the background's own C/x0_off/w0_off and the line's own raw
    weight are free:

        density(Erecoil) = C * 0.5*(1 - erf((Erecoil-x0_off)/w0_off))
                          + w_line * delta(Erecoil - e_line)

    Fit directly against the binned (erecoil, counts) the same way
    fit_sum_of_exponentials is (weighted least squares, counts *
    (1/sqrt(raw_n_per_bin)) -- see that function's own docstring for why
    that weighting, not 1/sqrt(counts)), with zero exponential terms
    (this family has none) plus one more term for the line's own
    contribution to whichever bin contains e_line: a delta's contribution
    to a finite-width bin's own count density is w_line_raw / bin_width,
    zero in every other bin -- the same exact collapse this family's own
    Fortran side uses (PpqCondN), here applied to one finite-width bin
    instead of the compiled quadrature's continuous (Ep, Eq) evaluation.
    erecoil_bin_width (each bin's width, same shape as erecoil/counts) is
    required to locate and weight it -- there is no way to do this from
    bin centers alone the way fit_sum_of_exponentials gets to.

    Fits in the same reparametrized space as fit_sum_of_exponentials (C
    and the line's own raw weight carried as squared values, so both
    reach 0 smoothly if the data wants them to; x0_off free; w0_off as
    exp(log_w0_off) since it must be positive), with the same two
    refinements fit_turnon_times_sum_of_exponentials needed: many
    independent rng seeds (n_seeds x n_restarts), and selecting among the
    best few *distinct* local optima (deduplicated by relative distance
    in parameter space) by a Kolmogorov-Smirnov check against the real
    unbinned events (erecoil_events) via check_fit_against_events, not by
    chi2 alone. This family used chi2-only selection until that function
    accounted for a delta's own CDF jump at e_line -- now that it does,
    there is no remaining reason to treat this family differently from
    the turn-on one.

    Returns a PErecoilFit (erecoil_max=erecoil.max(), valid_min=0.0,
    chi2_dof recorded for inspection against the continuous background
    alone -- the line's own contribution is not part of that residual,
    but check_fit_against_events on the full returned fit is, and is a
    better overall check for this reason)."""
    erecoil = np.asarray(erecoil, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    raw_n_per_bin = np.asarray(raw_n_per_bin, dtype=np.float64)
    erecoil_bin_width = np.asarray(erecoil_bin_width, dtype=np.float64)
    if not (erecoil.shape == counts.shape == raw_n_per_bin.shape == erecoil_bin_width.shape):
        raise ValueError("erecoil, counts, raw_n_per_bin, erecoil_bin_width must be the same shape")
    if np.any(raw_n_per_bin <= 0):
        raise ValueError("raw_n_per_bin must be positive everywhere (a bin with no real events "
                         "behind it has no basis for a weight)")
    if np.any(erecoil_bin_width <= 0):
        raise ValueError("erecoil_bin_width must be positive everywhere")
    sigma_abs = counts / np.sqrt(raw_n_per_bin)
    rng = np.random.default_rng() if rng is None else rng
    scale, erange = float(counts.max()), float(erecoil.max() - erecoil.min())

    in_line_bin = np.abs(erecoil - e_line) <= 0.5 * erecoil_bin_width
    if not np.any(in_line_bin):
        raise ValueError(f"e_line={e_line!r} falls inside no bin of erecoil (given its own "
                         "erecoil_bin_width) -- cannot fit the line's own weight against data "
                         "that never sampled it")
    line_indicator = np.where(in_line_bin, 1.0 / erecoil_bin_width, 0.0)

    def model(x, C_sq, x0_off, log_w0_off, wl_sq):
        C, w0_off, w_line_raw = C_sq ** 2, np.exp(log_w0_off), wl_sq ** 2
        step = 0.5 * (1.0 - erf((x - x0_off) / w0_off))
        return C * step + w_line_raw * line_indicator

    candidates = []
    for seed_offset in range(n_seeds):
        seed_rng = np.random.default_rng(rng.integers(0, 2**32 - 1)) if n_seeds > 1 else rng
        for _ in range(n_restarts):
            C0 = seed_rng.uniform(0.0, 1.0) * scale
            x0_off0 = seed_rng.uniform(erecoil.min(), erecoil.max())
            w0_off0 = seed_rng.uniform(0.01, 0.5) * erange + 1e-3
            wl0 = seed_rng.uniform(0.0, 1.0) * scale * np.mean(erecoil_bin_width)
            p0 = [np.sqrt(C0), x0_off0, np.log(w0_off0), np.sqrt(wl0)]
            try:
                popt, _ = curve_fit(model, erecoil, counts, p0=p0, sigma=sigma_abs,
                                   absolute_sigma=True, method="lm", maxfev=20000)
            except Exception:
                continue
            pred = model(erecoil, *popt)
            if np.any(~np.isfinite(pred)) or np.any(pred < 0):
                continue
            chi2 = float(np.sum(((pred - counts) / sigma_abs) ** 2))
            candidates.append((chi2, popt))
    if not candidates:
        raise RuntimeError(f"fit_turnoff_const_plus_delta: no successful fit in "
                           f"{n_seeds}x{n_restarts} restarts")
    candidates.sort(key=lambda c: c[0])

    def unpack(popt):
        C_sq, x0_off, log_w0_off, wl_sq = popt
        return C_sq ** 2, x0_off, np.exp(log_w0_off), wl_sq ** 2

    events = np.asarray(erecoil_events, dtype=np.float64)

    def ksp_of(popt):
        C, x0_off, w0_off, w_line_raw = unpack(popt)
        candidate_fit = PErecoilFit(np.array([]), np.array([]), C, erecoil_max=float(erecoil.max()),
                                    valid_min=0.0,
                                    terms=[TurnOff(float(x0_off), float(w0_off)),
                                           DeltaLine(float(e_line), float(w_line_raw))])
        return check_fit_against_events(candidate_fit, events).pvalue

    distinct = []
    for chi2, popt in candidates:
        if all(_popt_distance(popt, dp) > 0.3 for _, dp in distinct):
            distinct.append((chi2, popt))
        if len(distinct) >= n_candidates:
            break
    best_chi2, best_popt = max(distinct, key=lambda cp: ksp_of(cp[1]))
    C, x0_off, w0_off, w_line_raw = unpack(best_popt)
    dof = len(erecoil) - len(best_popt)
    return PErecoilFit(np.array([]), np.array([]), C, erecoil_max=float(erecoil.max()),
                       valid_min=0.0,
                       terms=[TurnOff(float(x0_off), float(w0_off)),
                              DeltaLine(float(e_line), float(w_line_raw))],
                       detector=detector, band=band, calibration_source=calibration_source,
                       source=source, chi2_dof=best_chi2 / dof if dof > 0 else float("nan"))


def fit_sum_of_exponentials_plus_bump(erecoil, counts, raw_n_per_bin, erecoil_events, *,
                                      n_terms=2, fit_gauss_line=False, gauss_mu_bounds=(330.0, 400.0),
                                      gauss_sigma_floor=3.0, fit_turn_on=False, turn_on_window=30.0,
                                      turn_on_width_floor=0.1, erecoil_max=None, valid_min=0.0,
                                      detector="", band="",
                                      calibration_source="", source="", n_restarts=150, n_seeds=10,
                                      n_candidates=5, rng=None):
    """Weighted least-squares fit of a sum of exponentials plus a
    step-gated floor plus an erf-windowed "bump" (adr/0019, ported from
    Cf-252 ER's own bump+step-floor family, nrFanoII_paper2022's
    Cf_ER_Bump_Fitting_amy.ipynb), optionally plus a Gaussian line
    (adr/0020, ported from Ba-133 ER's own bump+line family,
    nrFanoII_paper2022's Ba_ER_Bump_and_Line_Fitting_amy.ipynb), optionally
    gated overall by a near-threshold turn-on (fit_turn_on=True, adr/0027's
    own follow-up: real Cf-252 ER data, fine-binned, shows the same sharp
    near-zero ramp-up `fit_turnon_times_sum_of_exponentials` already fits
    for NR -- `_base_density`'s x_on/w_on were already orthogonal/optional
    there, just never exercised by this family before):

        density(Erecoil) = turn_on(Erecoil) *
                           (sum(a[i]*exp(-Erecoil/b[i])) + C*step(Erecoil))
                          + bump(Erecoil) [+ gauss_line(Erecoil)]
        step(Erecoil) = 0.5*(1 - erf((Erecoil-x0_off)/w0_off))
        turn_on(Erecoil) = 0.5*(1 + erf((Erecoil-x_on)/w_on))  [if fit_turn_on]

    Matching `PErecoilFit.__call__`'s own convention (and
    `fit_turnon_times_sum_of_exponentials`'s), the turn-on gates only the
    exponential-terms-plus-floor base, not bump/gauss_line -- harmless in
    practice since x_on sits within the first few keV, well before the
    bump's own onset, where the turn-on is already saturated near 1.
    x_on/w_on are both bounded, via a logistic transform (same pattern as
    gauss_mu's own bounds), into [erecoil.min(), erecoil.min()+turn_on_window]
    -- found necessary, not a precaution: an unconstrained x_on/w_on is
    degenerate with Bump's own 7 free parameters (which are flexible enough
    to mimic a broad rise on their own), and `curve_fit`'s method="lm" has
    no bounds support, so for 3 of 4 detectors first tried, the optimizer
    parked the "turn-on" at x_on=90-160 keV, aliasing with the bump's own
    region instead of describing the actual near-threshold deficit this
    was meant to capture. turn_on_window=30.0 keV is generous relative to
    the scale already seen for the one detector that converged correctly
    unconstrained (x_on=3.3 keV) and for NR's own turn-on (adr/0016:
    x_on 3.4-8.8 keV), while staying well short of where Bump's own onset
    typically sits (usually 50+ keV) -- not a free hyperparameter tuned
    to any one detector's result. turn_on_width_floor=0.1 keV discards a
    candidate whose w_on numerically collapses toward 0 outright (same
    purpose, same place in the restart loop, as gauss_sigma_floor below) --
    a near-zero w_on turns the smooth erf ramp into a near-step, which
    matches a binned chi2 about as well as the real few-keV ramp (wide
    equal-count bins average over either shape similarly) while
    catastrophically failing a KS check against the real, unbinned events
    (found directly: one detector converged to w_on=0.009 keV with
    ksp~1e-23, against every other fitted w_on landing in 0.3-5.0 keV).

    x0_off/w0_off are NOT fit here. By default (erecoil_max=None,
    Cf-252 ER's own case), fixed at erecoil's own max (the equal-count
    histogram's last bin center, NOT erecoil_events' own usually-larger
    true maximum) and 0.05*that, matching that notebook's own convention
    exactly: the detector's own real data edge is a genuine, physically-
    motivated cutoff there, not _default_turnoff_at_edge's far-out
    placement meant only to make an otherwise-unconstrained C numerically
    inert. Passing erecoil_max explicitly (Ba-133 ER's own case, where
    production evaluates out to erecoil_max=450 keV even though the real
    data itself stops well short of that -- extrapolating the fitted
    exponential shape, not extending any real physical cutoff) switches
    to _default_turnoff_at_edge(erecoil_max) instead: an inert placement,
    far past the caller's own chosen erecoil_max, that leaves the fitted
    shape unperturbed anywhere up to it -- there is no real turn-off in
    Ba's own data at all; x0_off/w0_off exist here only to satisfy
    PErecoilFit's own mandatory-turn-off rule for a nonzero C (adr/0018).
    erecoil_max, if given, must be >= the fitted data's own max (it
    widens the normalization range past the real data, never narrows it
    below what was actually fit). bump's own 7 parameters
    (see PErecoilFit's docstring) are fit, in a reparametrized space
    mirroring fit_turnon_times_sum_of_exponentials's own choices:
    amplitudes squared, decay lengths/edge width as exp(log(...)),
    bump_offset as bump_onset + exp(log_gap) (so the offset always stays
    past the onset), bump_decay_mix via a logistic transform (so it
    always stays in [0, 1]).

    A plain third exponential term in place of the bump was tried
    against real Cf-252 ER data and rejected (worse for one detector; no
    decay length consistent across detectors) -- see adr/0019.

    fit_gauss_line=True adds the Gaussian line's own three parameters to
    the same reparametrized fit: gauss_amplitude squared; gauss_mu via a
    logistic transform mapped into gauss_mu_bounds (so it always stays
    within the window a real, known gamma line is expected to fall in,
    matching Ba-133's own 350-390 keV line structure and the notebook's
    own MU_LO/MU_HI); gauss_sigma as exp(log_sigma_g). A candidate whose
    fitted gauss_sigma falls below gauss_sigma_floor is discarded outright
    (not merely penalized) -- the notebook's own SIGMA_G_FLOOR guard
    against a numerically-degenerate near-delta collapse masquerading as
    a real, resolution-broadened line.

    Same two refinements fit_turnon_times_sum_of_exponentials needed:
    many independent rng seeds (n_seeds x n_restarts), and selecting
    among the best few *distinct* local optima (deduplicated by relative
    distance in parameter space, _popt_distance) by a Kolmogorov-Smirnov
    check against the real unbinned events (erecoil_events) via
    check_fit_against_events, not by chi2 alone.

    Returns a PErecoilFit (erecoil_max=erecoil.max() by default, or the
    given erecoil_max override; valid_min=0.0, chi2_dof recorded for
    inspection -- check it, or better, check_fit_against_events with the
    real unbinned events, before trusting the fit)."""
    erecoil = np.asarray(erecoil, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    raw_n_per_bin = np.asarray(raw_n_per_bin, dtype=np.float64)
    if not (erecoil.shape == counts.shape == raw_n_per_bin.shape):
        raise ValueError("erecoil, counts, raw_n_per_bin must be the same shape")
    if np.any(raw_n_per_bin <= 0):
        raise ValueError("raw_n_per_bin must be positive everywhere (a bin with no real events "
                         "behind it has no basis for a weight)")
    sigma_abs = counts / np.sqrt(raw_n_per_bin)
    rng = np.random.default_rng() if rng is None else rng
    scale, erange = float(counts.max()), float(erecoil.max() - erecoil.min())
    xs_dense = np.linspace(erecoil.min(), erecoil.max(), 3000)
    mu_lo, mu_hi = gauss_mu_bounds

    events = np.asarray(erecoil_events, dtype=np.float64)
    data_max = float(erecoil.max())
    if erecoil_max is None:
        # The notebook's own validated convention is centers.max()
        # (erecoil's own max, the equal-count histogram's last bin
        # center) -- NOT erecoil_events.max() (the real events' own true
        # maximum, always >= the last bin's center): x0/w0 feed directly
        # into chi2/KSp, so matching this exactly, not just
        # approximately, is what makes a real refit here comparable to
        # the notebook's own already-measured numbers (adr/0019).
        x0_off_fixed = data_max
        w0_off_fixed = 0.05 * x0_off_fixed
        erecoil_max_final = data_max
    else:
        if erecoil_max < data_max:
            raise ValueError(f"erecoil_max={erecoil_max!r} must be >= the fitted data's own "
                             f"max ({data_max!r})")
        x0_off_fixed, w0_off_fixed = _default_turnoff_at_edge(float(erecoil_max))
        erecoil_max_final = float(erecoil_max)

    def unpack_bump(params):
        p_a, log_b = np.asarray(params[:n_terms]), np.asarray(params[n_terms:2 * n_terms])
        p_C = params[2 * n_terms]
        p_bump_amp = params[2 * n_terms + 1]
        bump_onset = params[2 * n_terms + 2]
        log_gap = params[2 * n_terms + 3]
        log_edge_width = params[2 * n_terms + 4]
        log_decay_1 = params[2 * n_terms + 5]
        log_decay_2 = params[2 * n_terms + 6]
        logit_mix = params[2 * n_terms + 7]
        bump_offset = bump_onset + np.exp(log_gap)
        bump_decay_mix = 1.0 / (1.0 + np.exp(-logit_mix))
        return (p_a ** 2, np.exp(log_b), p_C ** 2, p_bump_amp ** 2, bump_onset, bump_offset,
                np.exp(log_edge_width), np.exp(log_decay_1), np.exp(log_decay_2), bump_decay_mix)

    def unpack_gauss(params):
        p_gauss_amp, logit_mu, log_sigma_g = params[-3], params[-2], params[-1]
        mu = mu_lo + (mu_hi - mu_lo) / (1.0 + np.exp(-logit_mu))
        return p_gauss_amp ** 2, mu, np.exp(log_sigma_g)

    turn_on_lo = float(erecoil.min())

    def unpack_turn_on(params):
        # Slotted right after the bump's own 8 params (indices 2*n_terms .. +7)
        # -- positive indices, same convention as unpack_bump -- so it never
        # collides with unpack_gauss's own params[-3:], which stays valid
        # regardless of how many params sit before it. x_on/w_on both bounded
        # into [turn_on_lo, turn_on_lo+turn_on_window] via a logistic transform
        # (see this function's own docstring for why: otherwise degenerate
        # with Bump).
        if not fit_turn_on:
            return None, None
        logit_x_on, logit_w_on = params[2 * n_terms + 8], params[2 * n_terms + 9]
        x_on = turn_on_lo + turn_on_window / (1.0 + np.exp(-logit_x_on))
        w_on = turn_on_window / (1.0 + np.exp(-logit_w_on))
        return x_on, w_on

    def unpack(popt):
        bump_vals = unpack_bump(popt)
        turn_on_vals = unpack_turn_on(popt)
        gauss_vals = unpack_gauss(popt) if fit_gauss_line else (None, None, None)
        return bump_vals + turn_on_vals + gauss_vals

    def model_hybrid(x, *params):
        a, b, C, bump_amp, bump_onset, bump_offset, edge_width, decay_1, decay_2, mix = unpack_bump(params)
        x_on, w_on = unpack_turn_on(params)
        base = _base_density(x, a, b, C, x_on=x_on, w_on=w_on, x0_off=x0_off_fixed, w0_off=w0_off_fixed)
        bump = _density_bump(x, bump_amp, bump_onset, bump_offset, edge_width, decay_1, decay_2, mix)
        total = base + bump
        if fit_gauss_line:
            gauss_amp, mu, sigma_g = unpack_gauss(params)
            total = total + _density_gauss_line(x, gauss_amp, mu, sigma_g)
        return total

    candidates = []
    for seed_offset in range(n_seeds):
        seed_rng = np.random.default_rng(rng.integers(0, 2**32 - 1)) if n_seeds > 1 else rng
        for _ in range(n_restarts):
            a0 = seed_rng.uniform(0.1, 1.0, n_terms) * scale
            b0 = seed_rng.uniform(0.05, 1.0, n_terms) * erange
            C0 = seed_rng.uniform(0.0, 0.1) * scale
            bump_amp0 = seed_rng.uniform(0.05, 1.0) * scale
            bump_onset0 = seed_rng.uniform(erecoil.min(), erecoil.min() + 0.8 * erange)
            gap0 = seed_rng.uniform(0.01, 0.3) * erange + 1e-3
            edge_width0 = seed_rng.uniform(0.005, 0.1) * erange + 1e-3
            decay1_0 = seed_rng.uniform(0.01, 1.0) * erange + 1e-3
            decay2_0 = seed_rng.uniform(0.01, 1.0) * erange + 1e-3
            mix0 = seed_rng.uniform(-2.0, 2.0)
            p0 = [*np.sqrt(a0), *np.log(b0), np.sqrt(C0), np.sqrt(bump_amp0), bump_onset0,
                 np.log(gap0), np.log(edge_width0), np.log(decay1_0), np.log(decay2_0), mix0]
            if fit_turn_on:
                # Same bounded-logistic convention as gauss_mu below, into
                # [turn_on_lo, turn_on_lo+turn_on_window] for both x_on and w_on
                # (see unpack_turn_on). Initial guess favors the low end of the
                # window (near the data's own edge), matching
                # fit_turnon_times_sum_of_exponentials's own initial-guess scale.
                x_on_frac0 = seed_rng.uniform(0.01, 0.3)
                w_on_frac0 = seed_rng.uniform(0.02, 0.3)
                p0 += [np.log(x_on_frac0 / (1.0 - x_on_frac0)),
                      np.log(w_on_frac0 / (1.0 - w_on_frac0))]
            if fit_gauss_line:
                mu0 = seed_rng.uniform(mu_lo + 0.3 * (mu_hi - mu_lo), mu_hi - 0.1 * (mu_hi - mu_lo))
                frac0 = (mu0 - mu_lo) / (mu_hi - mu_lo)
                sigma_g0 = seed_rng.uniform(5.0, 25.0)
                gauss_amp0 = seed_rng.uniform(0.02, 0.3) * scale
                p0 += [np.sqrt(gauss_amp0), np.log(frac0 / (1.0 - frac0)), np.log(sigma_g0)]
            try:
                popt, _ = curve_fit(model_hybrid, erecoil, counts, p0=p0, sigma=sigma_abs,
                                   absolute_sigma=True, method="lm", maxfev=30000)
            except Exception:
                continue
            if fit_gauss_line and unpack_gauss(popt)[2] < gauss_sigma_floor:
                continue
            if fit_turn_on and unpack_turn_on(popt)[1] < turn_on_width_floor:
                # Same degenerate-collapse failure mode gauss_sigma_floor guards
                # against: w_on numerically collapsing toward 0 turns the smooth
                # erf ramp into a near-step, matching the binned chi2 about as
                # well (a sharp step and a few-keV ramp both average out
                # similarly over wide equal-count bins) while catastrophically
                # failing the real, unbinned KS check (ksp ~1e-23 seen directly
                # for one detector before this guard was added, every other
                # fitted w_on in 0.3-5.0 keV).
                continue
            if np.any(unpack_bump(popt)[1] <= 0):
                # log_b underflowing to a decay length of exactly 0.0 (float64
                # underflow, not a real optimum) still passes the pred_dense
                # check below when its amplitude is comparably tiny -- but
                # PErecoilFit's own constructor rejects it outright, and
                # ksp_of (below) constructs one for every distinct candidate,
                # not just the best. Caught here, at the same place as every
                # other degenerate-candidate check, rather than there.
                continue
            pred_dense = model_hybrid(xs_dense, *popt)
            if np.any(~np.isfinite(pred_dense)) or np.any(pred_dense <= 0):
                continue
            pred = model_hybrid(erecoil, *popt)
            chi2 = float(np.sum(((pred - counts) / sigma_abs) ** 2))
            candidates.append((chi2, popt))
    if not candidates:
        raise RuntimeError(f"fit_sum_of_exponentials_plus_bump: no successful fit in "
                           f"{n_seeds}x{n_restarts} restarts (n_terms={n_terms}, "
                           f"fit_gauss_line={fit_gauss_line}, fit_turn_on={fit_turn_on})")
    candidates.sort(key=lambda c: c[0])

    def terms_of(bump_amp, bump_onset, bump_offset, edge_width, decay_1, decay_2, mix,
                x_on, w_on, gauss_amp, gauss_mu, gauss_sigma):
        terms = [TurnOff(x0_off_fixed, w0_off_fixed),
                Bump(float(bump_amp), float(bump_onset), float(bump_offset), float(edge_width),
                     float(decay_1), float(decay_2), float(mix))]
        if x_on is not None:
            terms.append(TurnOn(float(x_on), float(w_on)))
        if gauss_amp is not None:
            terms.append(GaussLine(float(gauss_amp), float(gauss_mu), float(gauss_sigma)))
        return terms

    def ksp_of(popt):
        a, b, C, bump_amp, bump_onset, bump_offset, edge_width, decay_1, decay_2, mix, \
            x_on, w_on, gauss_amp, gauss_mu, gauss_sigma = unpack(popt)
        candidate_fit = PErecoilFit(a, b, C, erecoil_max=erecoil_max_final, valid_min=valid_min,
                                    terms=terms_of(bump_amp, bump_onset, bump_offset, edge_width,
                                                  decay_1, decay_2, mix, x_on, w_on, gauss_amp,
                                                  gauss_mu, gauss_sigma))
        return check_fit_against_events(candidate_fit, events).pvalue

    distinct = []
    for chi2, popt in candidates:
        if all(_popt_distance(popt, dp) > 0.3 for _, dp in distinct):
            distinct.append((chi2, popt))
        if len(distinct) >= n_candidates:
            break
    best_chi2, best_popt = max(distinct, key=lambda cp: ksp_of(cp[1]))
    a, b, C, bump_amp, bump_onset, bump_offset, edge_width, decay_1, decay_2, mix, \
        x_on, w_on, gauss_amp, gauss_mu, gauss_sigma = unpack(best_popt)
    dof = len(erecoil) - len(best_popt)
    return PErecoilFit(a, b, C, erecoil_max=erecoil_max_final, valid_min=valid_min,
                       terms=terms_of(bump_amp, bump_onset, bump_offset, edge_width,
                                     decay_1, decay_2, mix, x_on, w_on, gauss_amp, gauss_mu,
                                     gauss_sigma),
                       detector=detector, band=band, calibration_source=calibration_source, source=source,
                       chi2_dof=best_chi2 / dof if dof > 0 else float("nan"))


def check_fit_against_events(fit, erecoil_events):
    """Kolmogorov-Smirnov test of fit's own shape against real, unbinned
    Erecoil events.

    See adr/0012 for why this check exists and matters before trusting a
    fit for integration.

    Parameters
    ----------
    fit : erecoil_fit.PErecoilFit
        The fit to check.
    erecoil_events : array_like
        The real calibration events themselves, or a synthetic sample
        drawn from the fuller, noisier
        `erecoil_table.PErecoilTable.sample()` it was meant to summarize.
        See Notes for the assumption this makes when `fit` has a delta
        line.

    Returns
    -------
    scipy.stats.KstestResult or similar
        ``(statistic, pvalue)``, restricted to
        ``[min(erecoil_events), max(erecoil_events)]`` (the fit's
        conditional shape there; this is independent of fit's own
        normalization range). A small p-value (e.g. < 0.05) means `fit`
        is NOT a statistically adequate description of those events. See
        Notes for how this is computed when `fit` has a delta line.

    Notes
    -----
    A fit with no delta line goes through the classical one-sample KS
    test unchanged.

    A fit WITH a delta line (e_line/w_line, adr/0018) does NOT run the
    classical two-sided KS test against the full mixed CDF: a point mass
    in the model, compared against a sample that itself concentrates at
    or very near e_line (exactly, for a self-consistent synthetic sample
    drawn from the same delta assumption; or within whatever numerical
    tolerance applies), makes scipy's classical dminus/dplus statistic
    report AT LEAST the line's own full weight regardless of how good
    the fit otherwise is. This is not a cosmetic tie-handling nuance --
    verified by a direct sorted-rank derivation: at the first rank i0+1
    of a tied block exactly at e_line, dminus = F(e_line) - i0/N, and
    F(e_line) already includes the jump (F evaluated with Erecoil >=
    e_line counting as "past" it) while i0/N tracks the empirical CDF
    just BEFORE the block -- so dminus == the jump height, w_line/total,
    exactly, independent of whether the fit is otherwise correct. The
    classical KS test's continuity assumption breaks down specifically
    at a matching atom, not approximately.

    So for a delta-carrying fit this splits into two independent checks
    instead of one combined statistic, the standard way to validate a
    point-mass component without a continuity-based test:
      1. A classical KS test of the CONTINUOUS background's own shape,
         using only events farther than a tiny epsilon from e_line (both
         model and data are genuinely continuous there, so the test is
         valid again).
      2. A binomial z-test of whether the observed fraction of events
         within that epsilon of e_line matches the model's own predicted
         fraction, w_line / (continuum_total + w_line).
    Returns whichever check has the smaller p-value (the worse of the
    two), paired with that check's own statistic -- not an attempt to
    combine them into one new statistic.

    This assumes erecoil_events, when checking a delta-carrying fit,
    are themselves (or a synthetic stand-in for) TRUE Erecoil values
    consistent with the delta's own zero-width assumption -- e.g.
    erecoil_table.PErecoilTable.sample()-style truth draws -- not a
    resolution-smeared per-event RECONSTRUCTED Erecoil estimate (which
    a true line's own detector-resolution smearing would spread
    continuously around e_line in reality). Checking a delta-carrying
    fit against genuinely smeared reconstructed events is not addressed
    here: the epsilon window around e_line would then catch few or none
    of those events, and the excluded continuous-shape check would see
    the smeared bump as an ordinary (and possibly misfit-looking)
    feature of the continuum instead."""
    events = np.asarray(erecoil_events, dtype=np.float64)
    lo, hi = float(events.min()), float(events.max())
    line_in_range = fit.delta_line is not None and lo <= fit.delta_line.energy <= hi

    x_on = fit.turn_on.threshold if fit.turn_on is not None else None
    w_on = fit.turn_on.width if fit.turn_on is not None else None
    x0_off = fit.turn_off.cutoff if fit.turn_off is not None else None
    w0_off = fit.turn_off.width if fit.turn_off is not None else None

    continuum_total = _raw_integral(lo, hi, fit.amplitudes, fit.decay_lengths, fit.floor,
                                    x_on, w_on, x0_off, w0_off, fit._extra_terms)

    def cdf_continuum(x):
        x = np.clip(np.atleast_1d(x), lo, hi)
        return np.array([_raw_integral(lo, xx, fit.amplitudes, fit.decay_lengths, fit.floor,
                                       x_on, w_on, x0_off, w0_off, fit._extra_terms)
                         for xx in x]) / continuum_total

    if not line_in_range:
        return kstest(events, cdf_continuum)

    eps = 1e-9 * max(hi - lo, 1.0)
    at_line = np.abs(events - fit.delta_line.energy) <= eps
    n_line, n_total = int(np.sum(at_line)), len(events)
    p_line_expected = fit.delta_line.weight / (continuum_total + fit.delta_line.weight)
    se = np.sqrt(n_total * p_line_expected * (1.0 - p_line_expected))
    z = (n_line - n_total * p_line_expected) / se if se > 0 else 0.0
    line_result = KstestResult(abs(z), 2.0 * norm.sf(abs(z)))

    # cdf_continuum is still normalized over the full [lo, hi] (the
    # continuum's own mass inside the infinitesimal eps window is
    # negligible either way) -- only the empirical sample being tested
    # against it excludes the line's own events.
    continuum_result = kstest(events[~at_line], cdf_continuum)

    return min(line_result, continuum_result, key=lambda r: r.pvalue)
