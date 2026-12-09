"""
adr/0018-composable-perecoil-terms-and-delta-line.md's own empirical
question, and the record of answering it: does a region integral
(Ppq_region_NR/ER) correctly capture a registered fit's delta line, or
does it need a dedicated region-integral routine beyond the per-point
exact collapse integrate_Ppq already does?

Originally run BEFORE full_region_pass/delta_region_pass existed, against
a version of gl_region_pass whose inner loop called integrate_Ppq
(continuum + delta together) -- measured ~2-3% disagreement against the
independent reference below, confirming the plain continuum machinery
alone does not resolve the delta's own narrow (Ep,Eq) peak. Re-run again
after adding full_region_pass/delta_region_pass (and switching
gl_region_pass's own inner loop to integrate_Ppq_continuous, so the
delta is counted exactly once, not twice) -- now agrees with the
independent reference to ~1e-15 (machine precision). Kept as a runnable
artifact of both measurements, not just the final passing one: this
script run against the CURRENT code is expected to pass, confirming the
fix still holds, not re-deriving whether a fix was needed in the first
place (that question is already answered, in the Decision section).

Method: isolate the delta's own contribution two independent ways and
compare.
  (a) Ppq_region_NR on a delta-carrying handle, minus Ppq_region_NR on
      an otherwise-identical handle with w_line=0 (continuous part
      only, same already-normalized a/b/C -- NOT a separately
      constructed/renormalized PErecoilFit, which would also change the
      continuum's own scale and confound this comparison) -- both via
      the compiled Fortran Ppq_region_NR, already validated by
      test_erecoil_table_fortran.py for the continuous part alone and,
      separately, for the delta's own per-point exact collapse. The
      difference is whatever the region integral actually attributes to
      the delta.
  (b) A direct 2D numerical integral (scipy.dblquad) of
      w_line * pq_N_integral(e_line, Ep, Eq, ...) over the same box --
      Ppq_py.py's own independent Python implementation of the exact
      per-point collapse PpqCondN/integrate_Ppq use, never touching
      gl_region_pass/full_region_pass at all.

Run where the compiled library is built:

    LD_LIBRARY_PATH=lib python adr/0018_delta_region_integral_measurement.py
"""
import os
import sys

import numpy as np
from scipy.integrate import dblquad

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "internal"))

from erecoil_fit import PErecoilFit
from Ppq_py import Y, pq_N_integral, Nbar_NR
from _Ppq_fort_bindings import PErecoil_fit_register, Ppq_region_NR

PARAMS = dict(k=0.18, Z=32.0, F0=0.122, eps=3e-3, V=3.0,
              p0=0.06421907, p10=0.48998486, q0=0.06421907, q10=0.48998486)
E_LINE = 25.0
W_LINE = 0.3  # raw, pre-normalization

fit_with_delta = PErecoilFit(np.array([0.5]), np.array([10.0]), 1.0, erecoil_max=400.0,
                             x0_off=380.0, w0_off=10.0, e_line=E_LINE, w_line=W_LINE,
                             detector="TEST", band="NR")

# NOT a fresh PErecoilFit([.5],[10.],1.0, ...) with no e_line/w_line: that
# would renormalize its OWN a/b/C against a *different* raw integral (no
# w_line_raw in the denominator), making it a differently-scaled
# continuum, not "the same continuum with the delta switched off" -- the
# comparison below needs the latter, so this reuses fit_with_delta's own
# already-normalized fortran_params verbatim, only zeroing w_line.
params_no_delta = list(fit_with_delta.fortran_params)
params_no_delta[8] = 0.0  # w_line
assert fit_with_delta.fortran_params[8] == fit_with_delta.w_line  # guards the index above

handle_with_delta = PErecoil_fit_register(*fit_with_delta.fortran_params)
handle_no_delta = PErecoil_fit_register(*params_no_delta)

# Deterministic (Ep0, Eq0) for the line, same mapping build_ridge_table
# uses in Fortran (src/Ppq_fort_s.f90).
y0 = Y(E_LINE, k=PARAMS["k"], Z=PARAMS["Z"])
EQ0 = y0 * E_LINE
EP0 = E_LINE * (1.0 + y0 * PARAMS["V"] / (1000.0 * PARAMS["eps"]))
print(f"line's own deterministic (Ep0, Eq0) = ({EP0:.4f}, {EQ0:.4f})")

nbar_at_line = Nbar_NR(E_LINE, k=PARAMS["k"], Z=PARAMS["Z"], eps=PARAMS["eps"])


def python_delta_box_integral(ep_min, ep_max, eq_min, eq_max):
    """fit_with_delta.w_line * integral of pq_N_integral(E_LINE, Ep, Eq, ...)
    over the box -- the exact collapse's own contribution, computed
    independently of gl_region_pass."""
    val, _ = dblquad(
        lambda eq, ep: pq_N_integral(E_LINE, ep, eq, nbar_at_line, PARAMS["F0"],
                                     eps=PARAMS["eps"], V=PARAMS["V"],
                                     p0=PARAMS["p0"], p10=PARAMS["p10"],
                                     q0=PARAMS["q0"], q10=PARAMS["q10"]),
        ep_min, ep_max, eq_min, eq_max, epsabs=1e-14, epsrel=1e-8)
    return fit_with_delta.w_line * val


EPSREL = 1e-5
BOXES = {
    "centered on the line, generous margin": (EP0 - 5.0, EP0 + 5.0, EQ0 - 2.0, EQ0 + 2.0),
    "line near one edge of the box": (EP0 - 0.5, EP0 + 9.0, EQ0 - 0.3, EQ0 + 3.5),
    "box spans many likely outer-node spacings (wide in Ep)": (max(0.1, EP0 - 50.0), EP0 + 50.0,
                                                                EQ0 - 2.0, EQ0 + 2.0),
    "box misses the line entirely": (EP0 + 20.0, EP0 + 40.0, EQ0 + 10.0, EQ0 + 20.0),
}

print(f"\n{'box':<48} {'(a) fortran diff':>18} {'(b) python ref':>18} {'rel diff':>10}")
worst_rel = 0.0
for name, (ep_min, ep_max, eq_min, eq_max) in BOXES.items():
    region_with = Ppq_region_NR(ep_min, ep_max, eq_min, eq_max, epsrel=EPSREL, epsabs=1e-14,
                                table_handle=handle_with_delta, **PARAMS)
    region_without = Ppq_region_NR(ep_min, ep_max, eq_min, eq_max, epsrel=EPSREL, epsabs=1e-14,
                                   table_handle=handle_no_delta, **PARAMS)
    fortran_delta_contribution = region_with - region_without
    python_ref = python_delta_box_integral(ep_min, ep_max, eq_min, eq_max)
    # A relative comparison is meaningless once python_ref itself is
    # indistinguishable from the box missing the line entirely (~1e-300
    # floor below) -- fall back to a plain absolute difference there,
    # since "both ~0" is the only thing worth checking in that regime.
    if abs(python_ref) < 1e-12:
        rel = abs(fortran_delta_contribution - python_ref)
    else:
        rel = abs(fortran_delta_contribution - python_ref) / abs(python_ref)
    worst_rel = max(worst_rel, rel)
    print(f"{name:<48} {fortran_delta_contribution:>18.6e} {python_ref:>18.6e} {rel:>10.2e}")

print(f"\nworst disagreement (relative where python_ref is non-negligible, else absolute) "
     f"across all boxes: {worst_rel:.2e}")
if worst_rel <= 10 * EPSREL:
    print("RESULT: Ppq_region_NR/ER's region integral agrees with the independent Python "
         "reference to within ~epsrel on every box -- the delta's own contribution (via "
         "full_region_pass/delta_region_pass, adr/0018) is being correctly captured.")
else:
    print("RESULT: Ppq_region_NR/ER's region integral does NOT agree with the independent "
         "Python reference (disagreement well above epsrel) -- the delta's own contribution "
         "is NOT being correctly captured; see adr/0018's own Decision section (originally "
         "measured this way for the plain continuum-only machinery, before full_region_pass/ "
         "delta_region_pass existed -- if this branch is hit now, something has regressed).")
