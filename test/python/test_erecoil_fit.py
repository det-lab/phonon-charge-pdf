"""
Tests for python/erecoil_fit.py's fit_sum_of_exponentials: no Fortran needed,
pure Python/numpy/scipy. Specifically regression-tests the positivity bug
found while checking this function against Cf-252's own real ER-band data
(2026-11): plain curve_fit, checked only at the bin centers, could land on
two failure modes invisible there but visible on a dense grid between them
-- two large, nearly-canceling same-decay-length terms, and a decay length
so long it's a disguised constant canceling against a negative C. Both are
now structurally impossible (a/C carried as squared values, b as exp(log_b)
-- see fit_sum_of_exponentials' own docstring).

Run from the repository root:  python test/python/test_erecoil_fit.py
"""

import json
import os
import subprocess
import sys
import warnings

import numpy as np
from scipy.special import erf

# A multi-restart fit deliberately explores parameter combinations that
# overflow/divide-by-zero in intermediate math -- rejected downstream by the
# dense positivity check (fit_sum_of_exponentials/fit_turnon_...'s own
# docstrings), not a sign anything here is wrong.
warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
from erecoil_fit import (fit_sum_of_exponentials, fit_turnon_times_sum_of_exponentials,
                         fit_turnoff_const_plus_delta, fit_sum_of_exponentials_plus_bump,
                         check_fit_against_events, PErecoilFit, load_fit, _density, _density_bump,
                         _density_gauss_line, CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER)
from erecoil_table import PErecoilTable

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def synthetic_density(xs, a, b, C, rng, rel_noise=0.05):
    true = sum(ai * np.exp(-xs / bi) for ai, bi in zip(a, b)) + C
    noisy = true * (1 + rng.normal(0, rel_noise, size=xs.shape))
    return np.clip(noisy, 1e-9, None)


# A clean, well-separated two-decay-length case: the fit should recover
# parameters close to the truth, not just *a* low chi2.
rng = np.random.default_rng(1)
xs = np.linspace(0.5, 300, 150)
a_true, b_true, C_true = [50.0, 20.0], [15.0, 80.0], 0.5
density = synthetic_density(xs, a_true, b_true, C_true, rng)
raw_n = np.full_like(xs, 200.0)

fit = fit_sum_of_exponentials(xs, density, raw_n, n_terms=2, rng=np.random.default_rng(7), n_restarts=40)
check("recovers decay lengths close to the truth (within 15%)",
     all(abs(sorted(fit.b)[i] - sorted(b_true)[i]) / sorted(b_true)[i] < 0.15 for i in range(2)),
     detail=f"fit.b={fit.b}")
check("fit amplitudes are non-negative", np.all(fit.a >= 0), detail=f"fit.a={fit.a}")
check("fit floor is non-negative", fit.C >= 0, detail=f"fit.C={fit.C}")
check("chi2_dof is a reasonable value for noisy synthetic data", 0.2 < fit.chi2_dof < 3.0,
     detail=f"chi2_dof={fit.chi2_dof}")

# The actual regression test: density must stay positive on a dense grid,
# including well past the fit's own data range -- not just at the sparse
# bin centers the old (buggy) acceptance check looked at. This checks the
# raw family function directly (_density, bypassing __call__'s valid-region
# check below) -- it's a statement about the underlying closed form's
# unconditional smoothness (what the compiled Fortran quadrature needs,
# adr/0012), independent of where PErecoilFit.__call__ considers this fit
# *trustworthy* to evaluate (adr/0016).
xs_dense = np.linspace(0, 10 * xs.max(), 20000)
vals = _density(xs_dense, fit.a, fit.b, fit.C)
check("density is positive everywhere on a dense grid, including past erecoil_max",
     np.all(vals >= 0), detail=f"min={vals.min()}")

# A harder case, closer to what actually triggered the bug: two decay
# lengths close enough together that an unconstrained fit has an easy
# near-cancellation escape hatch available (a1 ~= -a2, b1 ~= b2).
rng2 = np.random.default_rng(3)
a_true2, b_true2, C_true2 = [30.0, 25.0], [60.0, 90.0], 0.1
density2 = synthetic_density(xs, a_true2, b_true2, C_true2, rng2)
fit2 = fit_sum_of_exponentials(xs, density2, raw_n, n_terms=2, rng=np.random.default_rng(11), n_restarts=40)
check("close-decay-length case: amplitudes still non-negative", np.all(fit2.a >= 0), detail=f"fit2.a={fit2.a}")
xs_dense2 = np.linspace(0, 10 * xs.max(), 20000)
vals2 = _density(xs_dense2, fit2.a, fit2.b, fit2.C)
check("close-decay-length case: stays positive densely", np.all(vals2 >= 0), detail=f"min={vals2.min()}")

# check_fit_against_events: a fit checked against events drawn from its
# own shape should look statistically consistent (large p-value), not
# flagged as a bad description of itself.
rng3 = np.random.default_rng(5)
n_events = 20000
# Inverse-CDF sample from the fit's own normalized density via rejection
# sampling (simple and exact enough for a self-consistency smoke test).
lo, hi = 0.0, fit.erecoil_max
xs_grid = np.linspace(lo, hi, 20000)
pdf_grid = fit(xs_grid)
cdf_grid = np.cumsum(pdf_grid)
cdf_grid /= cdf_grid[-1]
u = rng3.random(n_events)
events = np.interp(u, cdf_grid, xs_grid)
ks = check_fit_against_events(fit, events)
check("check_fit_against_events: self-consistent sample passes (p > 0.01)", ks.pvalue > 0.01,
     detail=f"p={ks.pvalue}")

# --- valid-region hard failure (adr/0016), now uncatchable (adr/0017) ---
# OutOfBoxError's raise site in PErecoilFit.__call__ became a fatal() call
# (os._exit(), not a catchable exception) -- testing it means a subprocess,
# the same way test_erecoil_table_fortran.py already tests Fortran's own
# error stop. from_identity rebuilds the exact fit (no renormalization)
# from its perecoil_identity() JSON, so the child sees the identical object.


def _run_in_subprocess(code, timeout=60):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


def _eval_in_subprocess(identity, erecoil):
    code = f"""
import sys, json
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
from erecoil_fit import PErecoilFit
fit = PErecoilFit.from_identity(json.loads({json.dumps(identity)!r}))
fit({erecoil!r})
print("REACHED_THE_END")
"""
    return _run_in_subprocess(code)


# Default valid region is [0, erecoil_max] -- unchanged historical behavior:
# evaluating within it works exactly as before.
identity = fit.perecoil_identity()
proc = _eval_in_subprocess(identity, fit.erecoil_max * 0.5)
check("default valid region: evaluating well inside [0, erecoil_max] doesn't raise",
     proc.returncode == 0 and "REACHED_THE_END" in proc.stdout,
     detail=f"returncode={proc.returncode!r} stderr={proc.stderr[-300:]!r}")

proc = _eval_in_subprocess(identity, fit.erecoil_max + 1.0)
check("default valid region: evaluating past erecoil_max kills the process (adr/0017)",
     proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
     detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

check("negative Erecoil still returns 0.0, not a raise", float(fit(-5.0)) == 0.0)

# An explicit, narrower valid region (the Ba-436/445-style case: a fit
# trained on a truncated subset of its own data). C is non-zero (scaled
# from fit.C, itself non-zero), so adr/0018 requires a turn-off here too
# -- placed well past erecoil_max, same "negligible within the fit's own
# range" convention as _default_turnoff_at_edge.
narrow_fit = PErecoilFit(fit.a * (fit.erecoil_max / 100.0), fit.b, fit.C * (fit.erecoil_max / 100.0),
                         erecoil_max=100.0, valid_min=10.0, valid_max=90.0,
                         x0_off=200.0, w0_off=10.0)
narrow_identity = narrow_fit.perecoil_identity()

proc = _eval_in_subprocess(narrow_identity, 50.0)
check("narrow valid region: evaluating inside [valid_min, valid_max] doesn't raise",
     proc.returncode == 0 and "REACHED_THE_END" in proc.stdout,
     detail=f"returncode={proc.returncode!r} stderr={proc.stderr[-300:]!r}")

proc = _eval_in_subprocess(narrow_identity, 95.0)
check("narrow valid region: evaluating just outside valid_max kills the process",
     proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
     detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")
check("the fatal message carries valid_min/valid_max and the value that fell outside",
     "[10, 90]" in proc.stderr and "95" in proc.stderr,
     detail=f"stderr={proc.stderr[-300:]!r}")

proc = _eval_in_subprocess(narrow_identity, 5.0)
check("narrow valid region: evaluating just outside valid_min kills the process",
     proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
     detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

check("valid_max must be > valid_min at construction",
     _raises(lambda: PErecoilFit([1.0], [10.0], 0.0, erecoil_max=100.0, valid_min=50.0, valid_max=50.0)))

# --- the turnon_times_sum_of_exponentials_plus_const family (adr/0016) ---

rng4 = np.random.default_rng(13)
x_on_true, w_on_true = 6.0, 3.0


def synthetic_turnon_density(xs, a, b, C, x_on, w_on, rng, rel_noise=0.05):
    from scipy.special import erf
    turnon = 0.5 * (1.0 + erf((xs - x_on) / w_on))
    true = turnon * (sum(ai * np.exp(-xs / bi) for ai, bi in zip(a, b)) + C)
    noisy = true * (1 + rng.normal(0, rel_noise, size=xs.shape))
    return np.clip(noisy, 1e-9, None)


xs_turnon = np.linspace(0.1, 250.0, 200)
a_on_true, b_on_true, C_on_true = [40.0, 15.0], [20.0, 90.0], 0.3
density_turnon = synthetic_turnon_density(xs_turnon, a_on_true, b_on_true, C_on_true,
                                          x_on_true, w_on_true, rng4)
raw_n_turnon = np.full_like(xs_turnon, 300.0)

# events drawn via rejection sampling from the true turnon shape, for the KS check below
rng5 = np.random.default_rng(17)
n_events_on = 20000
xs_grid_on = np.linspace(0.0, 250.0, 20000)
pdf_grid_on = synthetic_turnon_density(xs_grid_on, a_on_true, b_on_true, C_on_true,
                                       x_on_true, w_on_true, np.random.default_rng(0), rel_noise=0.0)
cdf_grid_on = np.cumsum(pdf_grid_on)
cdf_grid_on /= cdf_grid_on[-1]
u_on = rng5.random(n_events_on)
events_on = np.interp(u_on, cdf_grid_on, xs_grid_on)

fit_on = fit_turnon_times_sum_of_exponentials(xs_turnon, density_turnon, raw_n_turnon, events_on,
                                              n_restarts=40, n_seeds=3,
                                              rng=np.random.default_rng(23))
check("turnon fit recovers x_on close to the truth (within 50%)",
     abs(fit_on.x_on - x_on_true) / x_on_true < 0.5, detail=f"x_on={fit_on.x_on}")
check("turnon fit recovers w_on close to the truth (within 50%)",
     abs(fit_on.w_on - w_on_true) / w_on_true < 0.5, detail=f"w_on={fit_on.w_on}")
check("turnon fit amplitudes are non-negative", np.all(fit_on.a >= 0), detail=f"a={fit_on.a}")
check("turnon fit's default valid_min is 0.0 (modeled from threshold, not discarded)",
     fit_on.valid_min == 0.0)

ks_on = check_fit_against_events(fit_on, events_on)
check("turnon family: check_fit_against_events on a self-consistent sample passes (p > 0.01)",
     ks_on.pvalue > 0.01, detail=f"p={ks_on.pvalue}")

check("fit_sum_of_exponentials attaches a default turn-off at the edge (adr/0018)",
     fit.x0_off is not None and fit.w0_off is not None)
check("fit_turnon_times_sum_of_exponentials attaches a default turn-off at the edge too",
     fit_on.x0_off is not None and fit_on.w0_off is not None)

# --- adr/0018: the mandatory turn-off guardrail, and the delta line ---

check("a non-zero C with no turn-off is rejected at construction",
     _raises(lambda: PErecoilFit([1.0], [10.0], 1.0, erecoil_max=100.0)))
check("C == 0 needs no turn-off (unaffected by the guardrail above)",
     not _raises(lambda: PErecoilFit([1.0], [10.0], 0.0, erecoil_max=100.0)))
check("x0_off and w0_off must be given together",
     _raises(lambda: PErecoilFit([1.0], [10.0], 1.0, erecoil_max=100.0, x0_off=50.0)))
check("e_line and w_line must be given together",
     _raises(lambda: PErecoilFit([1.0], [10.0], 0.0, erecoil_max=100.0, e_line=50.0)))
check("e_line outside [valid_min, valid_max] is rejected at construction",
     _raises(lambda: PErecoilFit([1.0], [10.0], 0.0, erecoil_max=100.0,
                                 e_line=150.0, w_line=1.0)))

fit_delta_direct = PErecoilFit(np.array([]), np.array([]), 2.0, erecoil_max=100.0,
                               x0_off=90.0, w0_off=5.0, e_line=50.0, w_line=8.0)
check("a delta line's normalized weight is a plausible fraction of the raw weight 8.0",
     0.0 < fit_delta_direct.w_line < 8.0, detail=f"w_line={fit_delta_direct.w_line}")
check("__call__ evaluates only the continuous part (no density value for the delta)",
     fit_delta_direct(50.0) == _density(np.asarray(50.0), fit_delta_direct.a, fit_delta_direct.b,
                                       fit_delta_direct.C, fit_delta_direct.x0_off, fit_delta_direct.w0_off))

# --- fit_turnoff_const_plus_delta: a flat background with a turn-off,
# plus a line fixed at a known energy, fit against synthetic data ---

rng6 = np.random.default_rng(29)
W_LINE_TRUE, C_TRUE, X0_OFF_TRUE, W0_OFF_TRUE = 300.0, 4.0, 90.0, 8.0
xs_bg = np.linspace(0.5, 100.0, 60)
bin_width = np.full_like(xs_bg, xs_bg[1] - xs_bg[0])
bg_true = C_TRUE * 0.5 * (1.0 - erf((xs_bg - X0_OFF_TRUE) / W0_OFF_TRUE))
line_bin = np.argmin(np.abs(xs_bg - 40.0))
# The events' own line mass below must sit at EXACTLY this bin center,
# not the nominal 40.0 target -- check_fit_against_events places the
# model's CDF jump at fit.e_line (a bin center), and a delta's location
# mismatch of even a fraction of a keV against the events' own point
# mass produces a KS statistic on the order of the line's whole
# probability mass, not a small residual (this cost a real debugging
# session -- do not reintroduce the mismatch).
E_LINE_TRUE = xs_bg[line_bin]
counts_bg = bg_true.copy()
counts_bg[line_bin] += W_LINE_TRUE / bin_width[line_bin]
counts_bg = np.clip(counts_bg * (1 + rng6.normal(0, 0.03, size=xs_bg.shape)), 1e-9, None)
raw_n_bg = np.full_like(xs_bg, 500.0)

# events drawn via inverse-CDF sampling from the TRUE background shape,
# plus a line_frac fraction placed EXACTLY at E_LINE_TRUE -- a true delta
# line's own self-consistency check needs an exact atom (matching the
# zero-width assumption the model itself makes), not a resolution-smeared
# stand-in: check_fit_against_events (adr/0018) handles this by splitting
# into a continuum-only KS check plus a binomial check of the line's own
# weight, specifically BECAUSE the classical two-sided KS statistic
# cannot be applied to the combined CDF when the sample has an exact
# atom at the model's own jump location (see that function's docstring
# for the derivation -- not a tie-handling nuance, a real breakdown of
# its continuity assumption).
n_events_td = 20000
xs_grid_td = np.linspace(0.0, 100.0, 20000)
bg_grid_td = C_TRUE * 0.5 * (1.0 - erf((xs_grid_td - X0_OFF_TRUE) / W0_OFF_TRUE))
bg_raw_integral_td = np.trapz(bg_grid_td, xs_grid_td)
line_frac_td = W_LINE_TRUE / (bg_raw_integral_td + W_LINE_TRUE)
cdf_grid_td = np.cumsum(bg_grid_td)
cdf_grid_td /= cdf_grid_td[-1]
rng7 = np.random.default_rng(37)
is_line_td = rng7.random(n_events_td) < line_frac_td
events_td = np.where(is_line_td, E_LINE_TRUE,
                     np.interp(rng7.random(n_events_td), cdf_grid_td, xs_grid_td))

fit_td = fit_turnoff_const_plus_delta(xs_bg, counts_bg, raw_n_bg, bin_width, events_td,
                                      e_line=xs_bg[line_bin], n_restarts=20, n_seeds=5,
                                      rng=np.random.default_rng(31))
check("fit_turnoff_const_plus_delta recovers a positive C",
     fit_td.C >= 0, detail=f"C={fit_td.C}")
check("fit_turnoff_const_plus_delta recovers a positive line weight",
     fit_td.w_line > 0, detail=f"w_line={fit_td.w_line}")
check("fit_turnoff_const_plus_delta's e_line matches the bin it was given",
     fit_td.e_line == xs_bg[line_bin])
ks_td = check_fit_against_events(fit_td, events_td)
check("fit_turnoff_const_plus_delta: check_fit_against_events on a self-consistent sample passes (p > 0.01)",
     ks_td.pvalue > 0.01, detail=f"p={ks_td.pvalue}")

# check_fit_against_events's delta split (adr/0018) actually detects a
# mismatch in EITHER half, not just a happy path that always passes.
# Built from the same RAW generating parameters as events_td itself
# (not fit_td's own already-normalized fields -- feeding those back
# into a fresh PErecoilFit would renormalize them a second time).
wrong_line_weight = PErecoilFit(np.array([]), np.array([]), C_TRUE, erecoil_max=100.0,
                                valid_min=0.0, x0_off=X0_OFF_TRUE, w0_off=W0_OFF_TRUE,
                                e_line=E_LINE_TRUE, w_line=1.0)
ks_wrong_weight = check_fit_against_events(wrong_line_weight, events_td)
check("check_fit_against_events rejects a delta fit whose line weight is wrong (p < 0.01)",
     ks_wrong_weight.pvalue < 0.01, detail=f"p={ks_wrong_weight.pvalue}")

wrong_continuum = PErecoilFit(np.array([]), np.array([]), C_TRUE, erecoil_max=100.0,
                              valid_min=0.0, x0_off=20.0, w0_off=W0_OFF_TRUE,
                              e_line=E_LINE_TRUE, w_line=W_LINE_TRUE)
ks_wrong_continuum = check_fit_against_events(wrong_continuum, events_td)
check("check_fit_against_events rejects a delta fit whose continuum shape is wrong (p < 0.01)",
     ks_wrong_continuum.pvalue < 0.01, detail=f"p={ks_wrong_continuum.pvalue}")

# ---- PErecoilFit.sample() on a fit with e_line/w_line (issue #70): the
# line previously contributed zero probability mass to sample()'s own
# output, silently, even though it's correctly weighted in the PDF
# (__call__/check_fit_against_events above). Round-trip self-consistency
# is the actual regression guard: sample from fit_td, then check fit_td's
# own check_fit_against_events (the same delta-vs-continuum KS split used
# above) validates that sample -- exactly the property issue #70 broke. ----
sampled_td = fit_td.sample(20000, np.random.default_rng(41))
line_frac_sampled = float(np.mean(sampled_td == fit_td.e_line))
check("PErecoilFit.sample() draws a nonzero fraction exactly at e_line",
     line_frac_sampled > 0, detail=f"frac={line_frac_sampled}")
check("PErecoilFit.sample()'s line fraction matches w_line within sampling noise",
     abs(line_frac_sampled - fit_td.w_line) < 5.0 * np.sqrt(fit_td.w_line * (1 - fit_td.w_line) / 20000),
     detail=f"got={line_frac_sampled} want={fit_td.w_line}")
ks_sampled_td = check_fit_against_events(fit_td, sampled_td)
check("PErecoilFit.sample() on a fit with e_line is self-consistent with its own PDF (p > 0.01)",
     ks_sampled_td.pvalue > 0.01, detail=f"p={ks_sampled_td.pvalue}")

# A pure delta-plus-flat-background fit (no exponential term at all --
# a=[]/b=[]) used to crash sample() outright (np.max on a zero-size
# array); the fix above guards it as 0.0 since there's no exponential
# term's own scale to measure a grid from.
pure_delta_bg = PErecoilFit(np.array([]), np.array([]), 1.0, erecoil_max=100.0,
                           x0_off=200.0, w0_off=10.0, e_line=50.0, w_line=1.0)
sampled_pure = pure_delta_bg.sample(100, np.random.default_rng(43))
check("PErecoilFit.sample() works with no exponential term (a=[], b=[])",
     len(sampled_pure) == 100)

# --- bump term (adr/0019, ported from Cf-252 ER's own bump+step-floor
# family) -- construction/validation, then a full fit against synthetic
# data generated from a known truth.
bump_fit = PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                       x0_off=90.0, w0_off=5.0,
                       bump_amplitude=2.0, bump_onset=40.0, bump_offset=45.0,
                       bump_edge_width=1.0, bump_decay_1=5.0, bump_decay_2=20.0, bump_decay_mix=0.3)
check("a bump-carrying fit is positive on a dense grid",
     bool(np.all(bump_fit(np.linspace(0.0, 100.0, 2000)) > 0)))
check("bump fields must all be given together",
     _raises(lambda: PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                                 x0_off=90.0, w0_off=5.0, bump_amplitude=2.0)))
check("bump_offset must be > bump_onset",
     _raises(lambda: PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                                 x0_off=90.0, w0_off=5.0,
                                 bump_amplitude=2.0, bump_onset=40.0, bump_offset=35.0,
                                 bump_edge_width=1.0, bump_decay_1=5.0, bump_decay_2=20.0,
                                 bump_decay_mix=0.3)))
check("bump_decay_mix must fall in [0, 1]",
     _raises(lambda: PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                                 x0_off=90.0, w0_off=5.0,
                                 bump_amplitude=2.0, bump_onset=40.0, bump_offset=45.0,
                                 bump_edge_width=1.0, bump_decay_1=5.0, bump_decay_2=20.0,
                                 bump_decay_mix=1.5)))
check("a fit with no bump has bump_amplitude None (absence sentinel)",
     fit_td.bump_amplitude is None)

rng8 = np.random.default_rng(23)
A1_BUMP, B1_BUMP, A2_BUMP, B2_BUMP, C_BUMP = 3.0, 8.0, 0.8, 40.0, 0.15
X0_BUMP, W0_BUMP = 95.0, 0.05 * 95.0
AMP_BUMP, ONSET_BUMP, OFFSET_BUMP, W_BUMP, D1_BUMP, D2_BUMP, MIX_BUMP = (
    0.6, 55.0, 62.0, 1.5, 8.0, 25.0, 0.4)


def _truth_bump(x):
    base = _density(x, [A1_BUMP, A2_BUMP], [B1_BUMP, B2_BUMP], C_BUMP, X0_BUMP, W0_BUMP)
    bump = _density_bump(x, AMP_BUMP, ONSET_BUMP, OFFSET_BUMP, W_BUMP, D1_BUMP, D2_BUMP, MIX_BUMP)
    return base + bump


xs_bump = np.linspace(0.5, 95.0, 70)
raw_n_bump = np.full_like(xs_bump, 800.0)
counts_bump = np.clip(_truth_bump(xs_bump) * (1 + rng8.normal(0, 0.02, size=xs_bump.shape)), 1e-9, None)

rng9 = np.random.default_rng(31)
n_events_bump = 30000
xs_grid_bump = np.linspace(0.0, 100.0, 40000)
cdf_grid_bump = np.cumsum(np.clip(_truth_bump(xs_grid_bump), 0, None))
cdf_grid_bump /= cdf_grid_bump[-1]
events_bump = np.interp(rng9.random(n_events_bump), cdf_grid_bump, xs_grid_bump)

fit_bump = fit_sum_of_exponentials_plus_bump(xs_bump, counts_bump, raw_n_bump, events_bump,
                                             n_restarts=25, n_seeds=6, rng=np.random.default_rng(7))
check("fit_sum_of_exponentials_plus_bump recovers bump_onset within 20%",
     abs(fit_bump.bump_onset - ONSET_BUMP) < 0.2 * ONSET_BUMP,
     detail=f"got {fit_bump.bump_onset}, true {ONSET_BUMP}")
check("fit_sum_of_exponentials_plus_bump recovers bump_offset within 20%",
     abs(fit_bump.bump_offset - OFFSET_BUMP) < 0.2 * OFFSET_BUMP,
     detail=f"got {fit_bump.bump_offset}, true {OFFSET_BUMP}")
check("fit_sum_of_exponentials_plus_bump's x0_off matches erecoil's own max (bin centers, "
     "the notebook's own convention -- not erecoil_events' own, usually-larger max)",
     fit_bump.x0_off == float(xs_bump.max()))
ks_bump = check_fit_against_events(fit_bump, events_bump)
check("fit_sum_of_exponentials_plus_bump: check_fit_against_events on a self-consistent "
     "sample passes (p > 0.01)", ks_bump.pvalue > 0.01, detail=f"p={ks_bump.pvalue}")

# --- Gaussian line (adr/0020, ported from Ba-133 ER's own bump+line
# family) -- construction/validation, then a full fit (bump + Gaussian
# line together) against synthetic data generated from a known truth.
gauss_fit = PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                        x0_off=90.0, w0_off=5.0,
                        bump_amplitude=2.0, bump_onset=40.0, bump_offset=45.0,
                        bump_edge_width=1.0, bump_decay_1=5.0, bump_decay_2=20.0, bump_decay_mix=0.3,
                        gauss_amplitude=1.0, gauss_mu=70.0, gauss_sigma=3.0)
check("a gauss-line-carrying fit is positive on a dense grid",
     bool(np.all(gauss_fit(np.linspace(0.0, 100.0, 2000)) > 0)))
check("gauss fields must all be given together",
     _raises(lambda: PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                                 x0_off=90.0, w0_off=5.0, gauss_amplitude=1.0, gauss_mu=70.0)))
check("gauss_sigma must be > 0",
     _raises(lambda: PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=100.0,
                                 x0_off=90.0, w0_off=5.0,
                                 gauss_amplitude=1.0, gauss_mu=70.0, gauss_sigma=-1.0)))
check("a fit with no gauss line has gauss_amplitude None (absence sentinel)",
     fit_td.gauss_amplitude is None)

rng10 = np.random.default_rng(41)
GAMP, GMU, GSIGMA = 0.5, 65.0, 6.0


def _truth_gauss(x):
    return _truth_bump(x) + _density_gauss_line(x, GAMP, GMU, GSIGMA)


xs_gauss = np.linspace(0.5, 95.0, 90)
raw_n_gauss = np.full_like(xs_gauss, 1200.0)
counts_gauss = np.clip(_truth_gauss(xs_gauss) * (1 + rng10.normal(0, 0.02, size=xs_gauss.shape)), 1e-9, None)

rng11 = np.random.default_rng(43)
n_events_gauss = 40000
xs_grid_gauss = np.linspace(0.0, 100.0, 40000)
cdf_grid_gauss = np.cumsum(np.clip(_truth_gauss(xs_grid_gauss), 0, None))
cdf_grid_gauss /= cdf_grid_gauss[-1]
events_gauss = np.interp(rng11.random(n_events_gauss), cdf_grid_gauss, xs_grid_gauss)

fit_gauss = fit_sum_of_exponentials_plus_bump(xs_gauss, counts_gauss, raw_n_gauss, events_gauss,
                                              fit_gauss_line=True, gauss_mu_bounds=(55.0, 80.0),
                                              n_restarts=25, n_seeds=6, rng=np.random.default_rng(13))
check("fit_sum_of_exponentials_plus_bump(fit_gauss_line=True) recovers gauss_mu within 10%",
     abs(fit_gauss.gauss_mu - GMU) < 0.1 * GMU, detail=f"got {fit_gauss.gauss_mu}, true {GMU}")
check("fit_sum_of_exponentials_plus_bump(fit_gauss_line=True) recovers gauss_sigma within 30%",
     abs(fit_gauss.gauss_sigma - GSIGMA) < 0.3 * GSIGMA,
     detail=f"got {fit_gauss.gauss_sigma}, true {GSIGMA}")
ks_gauss = check_fit_against_events(fit_gauss, events_gauss)
check("fit_sum_of_exponentials_plus_bump(fit_gauss_line=True): check_fit_against_events on a "
     "self-consistent sample passes (p > 0.01)", ks_gauss.pvalue > 0.01, detail=f"p={ks_gauss.pvalue}")

# --- load_fit / PErecoilFit.from_identity / PErecoilTable.from_fit: the
# registry that lets a user pick a real, already-fitted detector by name
# for both integration and sampling (see python/erecoil_fits/).
fit_registry = load_fit("432_ER_Ba")
check("load_fit resolves a registry name to the right detector/band/source",
     (fit_registry.detector, fit_registry.band, fit_registry.calibration_source)
     == ("432", "ER", "Ba-133"))
check("load_fit's reconstructed fit keeps its own Gaussian line (adr/0020)",
     fit_registry.gauss_amplitude is not None and fit_registry.gauss_mu is not None)
fit_by_path = load_fit(os.path.join(REPO_ROOT, "python", "erecoil_fits", "432_ER_Ba.json"))
check("load_fit by explicit path matches load_fit by registry name (same sha256)",
     fit_by_path.sha256 == fit_registry.sha256)
check("load_fit raises FileNotFoundError for an unknown name",
     _raises(lambda: load_fit("not_a_real_detector"), exc=FileNotFoundError))

fit_nr = load_fit("402_NR_Cf")
check("load_fit resolves an NR turn-on-family registry entry too (adr/0016)",
     (fit_nr.detector, fit_nr.band, fit_nr.calibration_source, fit_nr.family)
     == ("402", "NR", "Cf-252", "turnon_times_sum_of_exponentials_plus_const"))
check("load_fit's reconstructed NR fit keeps its own x_on/w_on",
     fit_nr.x_on is not None and fit_nr.w_on is not None)

with open(os.path.join(REPO_ROOT, "python", "erecoil_fits", "432_ER_Ba.json")) as _f:
    _identity_432 = json.load(_f)
check("from_identity rejects a kind other than 'fit'",
     _raises(lambda: PErecoilFit.from_identity({**_identity_432, "kind": "closed_form"})))
_tampered = dict(_identity_432)
_tampered["C"] = _tampered["C"] + 1.0
check("from_identity rejects an identity whose fields don't hash to its own sha256",
     _raises(lambda: PErecoilFit.from_identity(_tampered)))

table_from_fit = PErecoilTable.from_fit(fit_registry, n_grid=500)
check("PErecoilTable.from_fit's erecoil_range matches the fit's own valid region",
     table_from_fit.erecoil_range == (fit_registry.valid_min, fit_registry.valid_max))
samples_from_fit = table_from_fit.sample(2000, np.random.default_rng(0))
check("PErecoilTable.from_fit's samples fall within the fit's own valid region",
     bool(np.all((samples_from_fit >= fit_registry.valid_min)
                & (samples_from_fit <= fit_registry.valid_max))))

# ---- PErecoilFit.sample() (adr/0011): delegates to PErecoilTable.from_fit,
# so it should agree with calling that directly -- for a curated fit, whose
# valid_max is already a reasonable sampling range, so sample()'s own
# grid_max tightening (see its docstring) is a no-op here. ----
direct = fit_registry.sample(2000, np.random.default_rng(1))
via_table = PErecoilTable.from_fit(fit_registry).sample(2000, np.random.default_rng(1))
check("PErecoilFit.sample() (a curated fit) matches PErecoilTable.from_fit(fit).sample() "
     "for the same rng state",
     np.array_equal(direct, via_table))

# ---- PErecoilFit.sample() on CF252_BIEXPONENTIAL_NR/ER: valid_max=1e5 is
# only reasonable for the *normalization* integral (adr/0011), so these two
# specifically exercise sample()'s grid_max tightening against an
# independent, exact reference -- plain np.random draws from the same
# mixture-of-exponentials these fits are built from (Ppq_py._PNa/_PNb/_PNd,
# _PGa/_PGb/_PGd). A regression guard for the real bug this uncovered: a
# fixed *linear* grid over [0, 1e5] starves a biexponential's sharp near-
# zero structure of resolution so badly that the interpolant's own PCHIP
# slope computation divides by zero across the resulting dead stretch,
# silently corrupting every sampled Erecoil (caught by
# test_chisquare_simulator_nr.py/_er.py's end-to-end physics check, not by
# this file, before this regression guard was added). ----
import Ppq_py as _ppq
from scipy.stats import ks_2samp
for fit, a, b, d, label in [(CF252_BIEXPONENTIAL_NR, _ppq._PNa, _ppq._PNb, _ppq._PNd, "CF252_BIEXPONENTIAL_NR"),
                            (CF252_BIEXPONENTIAL_ER, _ppq._PGa, _ppq._PGb, _ppq._PGd, "CF252_BIEXPONENTIAL_ER")]:
    rng = np.random.default_rng(2)
    is_fast = rng.random(50000) < a
    reference = np.where(is_fast, rng.exponential(b, 50000), rng.exponential(d, 50000))
    sampled = fit.sample(50000, np.random.default_rng(2))
    pvalue = ks_2samp(reference, sampled).pvalue
    check(f"PErecoilFit.sample() ({label}) matches the exact analytic biexponential (KS p={pvalue:.3f})",
         pvalue > 0.01)

# ---- PErecoilTable.perecoil_identity() (adr/0011): round-trips through its
# own sha256 the same way PErecoilFit's already does. ----
table_a = PErecoilTable.from_fit(CF252_BIEXPONENTIAL_ER, n_grid=200)
table_b = PErecoilTable.from_fit(CF252_BIEXPONENTIAL_ER, n_grid=200)
identity_a = table_a.perecoil_identity()
identity_b = table_b.perecoil_identity()
check("PErecoilTable.perecoil_identity() kind is 'table'", identity_a["kind"] == "table")
check("PErecoilTable.perecoil_identity(): two tables built from the same fit/grid hash identically",
     identity_a["sha256"] == identity_b["sha256"])
table_c = PErecoilTable.from_fit(CF252_BIEXPONENTIAL_ER, n_grid=201)
check("PErecoilTable.perecoil_identity(): a different grid hashes differently",
     identity_a["sha256"] != table_c.perecoil_identity()["sha256"])

# ---- Regression guard, generalized from issue #70's exact mistake:
# _raw_density is called positionally with ~19 arguments at exactly one
# call site (PErecoilFit.__call__), so a composable term added to
# __init__/fortran_params/perecoil_identity but never threaded into that
# one call silently has zero effect on the evaluated density -- exactly
# how e_line/w_line's mass went missing from sample() (issue #70; that
# term is a deliberate, documented EXCEPTION to this guard, checked
# separately below, since a delta has no pointwise density __call__
# could even represent). Doubling a term's own amplitude can't be
# checked by comparing __call__ at one point directly: raw_norm, and so
# every stored coefficient's scale, shifts too whenever ANY raw
# amplitude changes. Checked instead as a RATIO against a reference
# point far from every special feature -- that ratio only moves if the
# term's own shape actually reaches __call__, not just the shared
# rescale every amplitude change causes (if a term were dropped from
# _raw_density's call the way e_line/w_line was from sample()'s, this
# ratio would stay exactly constant as that term's amplitude changes,
# since both the probe and the reference point would still be pure
# continuum, rescaled by the same factor). ----
from scipy.integrate import quad
_regr_base = dict(a=[0.3], b=[20.0], C=0.5, erecoil_max=100.0,
                  x0_off=90.0, w0_off=5.0,
                  bump_amplitude=1.0, bump_onset=30.0, bump_offset=35.0,
                  bump_edge_width=1.0, bump_decay_1=5.0, bump_decay_2=5.0,
                  bump_decay_mix=0.5,
                  gauss_amplitude=1.0, gauss_mu=60.0, gauss_sigma=2.0)
_regr_reference_point = 1.0  # deep in the plain exponential tail, far from every add-on feature

def _regr_build(**overrides):
    kwargs = dict(_regr_base)
    kwargs.update(overrides)
    return PErecoilFit(**kwargs)

def _regr_ratio(fit, probe):
    return fit(probe) / fit(_regr_reference_point)

for _label, _probe, _amp_name, _amp_lo, _amp_hi in [
        ("bump", 32.0, "bump_amplitude", 1.0, 3.0),
        ("gauss", 60.0, "gauss_amplitude", 1.0, 3.0)]:
    _fit_lo = _regr_build(**{_amp_name: _amp_lo})
    _fit_hi = _regr_build(**{_amp_name: _amp_hi})
    _r_lo, _r_hi = _regr_ratio(_fit_lo, _probe), _regr_ratio(_fit_hi, _probe)
    check(f"__call__ reflects a change to the {_label} term's own amplitude "
         "(issue #70 regression guard, generalized)",
         _r_hi > _r_lo * 1.1, detail=f"ratio at amplitude {_amp_lo}: {_r_lo!r}, at {_amp_hi}: {_r_hi!r}")

# The deliberate exception: __call__'s own integral over [valid_min, valid_max]
# must equal (1 - w_line), not 1, since __call__ structurally excludes the
# delta's own point mass -- not a bug to "fix" the way issue #70 was, but a
# property worth pinning explicitly so it isn't mistaken for one again.
_fit_with_line = _regr_build(e_line=10.0, w_line=5.0)
_continuum_integral, _ = quad(_fit_with_line, 0.0, 100.0, limit=200)
check("__call__ deliberately excludes e_line/w_line's own mass from its integral",
     abs(_continuum_integral - (1.0 - _fit_with_line.w_line)) < 1e-6,
     detail=f"integral={_continuum_integral!r}, 1-w_line={1.0 - _fit_with_line.w_line!r}")

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
