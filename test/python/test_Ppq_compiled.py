"""
Tests for Ppq_compiled's own core behavior, independent of normalization
tables (see test_Ppq_fort_tables.py for those, and test_region_integral.py
for the GLConvergenceError-through-Ppq_compiled check): rejecting data
outside the region (adr/0004-reject-data-outside-region.md) and accepting
the flat params dict alongside the existing per-band keywords for the
density/integral methods (adr/0006-one-flat-parameter-dict.md).  Uses
quadrature (no Ppq_table_NR/ER), so importing Ppq_fort loads the Fortran
library -- run it where that is built (e.g. in the container):

    LD_LIBRARY_PATH=lib python test/python/test_Ppq_compiled.py
"""

import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
from Ppq_fort import Ppq_compiled
from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

CF252_KW = dict(PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def error_of(exc, fn):
    try:
        fn()
    except exc as e:
        return str(e)
    return None


# Same region as test_region_integral.py's "MCMC target region".
EP_RANGE, EQ_RANGE = (2.0, 200.0), (4.0, 100.0)
TOL = dict(norm_epsrel=1e-4, norm_epsabs=1e-10)

NR_PARAMS = dict(k=0.18, Z=32.0, F0=0.122, eps=3.0e-3, V=3.0,
                  p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151)
ER_PARAMS = dict(F0=0.122, eps=3.0e-3, V=3.0,
                  p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151)
# The flat form (adr/0006): F0_NR/F0_ER instead of a bare F0, plus an
# analysis-only key (efrac, a mixture fraction) neither band's method knows
# about -- both NR's and ER's methods must ignore it.
FLAT_PARAMS = dict({p: ER_PARAMS[p] for p in ER_PARAMS if p != "F0"},
                   k=0.18, Z=32.0, F0_NR=0.122, F0_ER=0.122, efrac=0.1)

make = lambda ep_data, eq_data, **kw: Ppq_compiled(EP_RANGE, EQ_RANGE, ep_data, eq_data,
                                                    **CF252_KW, **TOL, **kw)

# ---- adr/0004: reject data outside the region ----

make([10.0, EP_RANGE[0], EP_RANGE[1]], [5.0, EQ_RANGE[0], EQ_RANGE[1]])
check("data on the closed boundary (ep/eq min and max) is accepted", True)

msg = error_of(ValueError, lambda: make([EP_RANGE[0] - 1.0], [5.0]))
check("ep below ep_min is rejected, with the count and extreme value",
      msg is not None and "1 of 1 ep value(s)" in msg and "below ep_min" in msg
      and str(EP_RANGE[0] - 1.0) in msg)

msg = error_of(ValueError, lambda: make([10.0, EP_RANGE[1] + 5.0], [5.0, 5.0]))
check("ep above ep_max is rejected, naming the side and most extreme value",
      msg is not None and "above ep_max" in msg and str(EP_RANGE[1] + 5.0) in msg)

msg = error_of(ValueError, lambda: make([10.0], [EQ_RANGE[0] - 1.0]))
check("eq below eq_min is rejected", msg is not None and "1 of 1 eq value(s)" in msg
      and "below eq_min" in msg)

msg = error_of(ValueError, lambda: make([10.0], [float("nan")]))
check("NaN eq_data is rejected as not finite", msg is not None and "not finite" in msg)

msg = error_of(ValueError, lambda: make([10.0], [float("inf")]))
check("infinite eq_data is rejected as not finite", msg is not None and "not finite" in msg)

msg = error_of(ValueError, lambda: make([EP_RANGE[0] - 1.0, EP_RANGE[1] + 1.0], [5.0, 5.0]))
check("ep both below min and above max across events reports both sides",
      msg is not None and "below ep_min" in msg and "above ep_max" in msg)

# ---- adr/0006: flat params dict alongside the existing per-band keywords ----

fit_pdf = make([10.0], [5.0])

integral_kw = fit_pdf.Ppq_integral_NR(**NR_PARAMS)
integral_dict = fit_pdf.Ppq_integral_NR(FLAT_PARAMS)
check("Ppq_integral_NR: flat dict matches the keyword form",
      np.isclose(integral_kw, integral_dict), f"{integral_kw!r} vs {integral_dict!r}")

dens_kw = fit_pdf.Ppq_normalized_densities_NR(**NR_PARAMS)
dens_dict = fit_pdf.Ppq_normalized_densities_NR(FLAT_PARAMS)
check("Ppq_normalized_densities_NR: flat dict matches the keyword form",
      np.allclose(dens_kw, dens_dict))

integral_er_kw = fit_pdf.Ppq_integral_ER(**ER_PARAMS)
integral_er_dict = fit_pdf.Ppq_integral_ER(FLAT_PARAMS)
check("Ppq_integral_ER: flat dict (with k/Z/F0_NR/efrac also present) matches the keyword form",
      np.isclose(integral_er_kw, integral_er_dict))

dens_er_kw = fit_pdf.Ppq_normalized_densities_ER(**ER_PARAMS)
dens_er_dict = fit_pdf.Ppq_normalized_densities_ER(FLAT_PARAMS)
check("Ppq_normalized_densities_ER: flat dict matches the keyword form",
      np.allclose(dens_er_kw, dens_er_dict))

missing_v = {p: v for p, v in FLAT_PARAMS.items() if p != "V"}
msg = error_of(KeyError, lambda: fit_pdf.Ppq_integral_NR(missing_v))
check("flat dict missing a required key (V) raises KeyError naming it", msg is not None and "'V'" in msg)

msg = error_of(ValueError, lambda: fit_pdf.Ppq_integral_NR(dict(FLAT_PARAMS, F0=0.122)))
check("a bare F0 in the flat dict is rejected as ambiguous", msg is not None and "ambiguous" in msg)

msg = error_of(TypeError, lambda: fit_pdf.Ppq_integral_NR(FLAT_PARAMS, V=3.0))
check("passing both a dict and keywords together is rejected", msg is not None)

msg = error_of(TypeError, lambda: fit_pdf.Ppq_integral_NR(**dict(NR_PARAMS, bogus=1.0)))
check("an unexpected keyword in the plain keyword form is still rejected",
      msg is not None and "bogus" in msg)

missing_k = {p: v for p, v in NR_PARAMS.items() if p != "k"}
msg = error_of(KeyError, lambda: fit_pdf.Ppq_integral_NR(**missing_k))
check("a missing required keyword in the plain keyword form raises KeyError naming it",
      msg is not None and "'k'" in msg)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
