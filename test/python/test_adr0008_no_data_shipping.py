"""
Tests for adr/0008-no-per-call-data-shipping.md:

1. Ppq_compiled/Ppq_densities refuse to be pickled (fail loudly, not slowly).
2. (docs/mcmc.md, "Running in parallel" -- not testable here.)
3. With n_workers > 1, the cost ordering and thread pool for a Ppq_compiled's
   own (fixed) ep_data/eq_data are computed once, at construction, and reused
   across repeated likelihood evaluations.
4. Constructing Ppq_compiled/Ppq_densities from a script's top level while
   that script is being re-imported as "__mp_main__" (the unguarded-script
   multiprocessing mistake) warns.

Needs the compiled Fortran library -- run it where that is built (e.g. in
the container):

    LD_LIBRARY_PATH=lib python test/python/test_adr0008_no_data_shipping.py
"""

import os
import pickle
import sys
import warnings

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "internal"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
from Ppq_fort import Ppq_compiled
from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER
from _Ppq_fort_bindings import Ppq_densities, warn_if_built_inside_mp_worker

CF252_KW = dict(PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)
EP_RANGE, EQ_RANGE = (2.0, 200.0), (4.0, 100.0)
TOL = dict(norm_epsrel=1e-4, norm_epsabs=1e-10)
NR_PARAMS = dict(k=0.18, Z=32.0, F0=0.122, eps=3.0e-3, V=3.0,
                  p0=0.06421907, p10=0.48998486, q0=0.23718488, q10=0.27093151)

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


# A dataset large enough to exceed the pool's own n <= 16 bypass.
rng = np.random.default_rng(0)
N_EVENTS = 200
EP_DATA = rng.uniform(*EP_RANGE, N_EVENTS)
EQ_DATA = rng.uniform(*EQ_RANGE, N_EVENTS)

# ---- item 1: refuses to be pickled ----

fit_pdf = Ppq_compiled(EP_RANGE, EQ_RANGE, EP_DATA, EQ_DATA, **CF252_KW, **TOL, n_workers=1)

try:
    pickle.dumps(fit_pdf)
    check("Ppq_compiled.pickle.dumps raises TypeError", False, "pickling succeeded")
except TypeError as e:
    check("Ppq_compiled.pickle.dumps raises TypeError", True)
    check("...message tells the user what to do instead",
          "don't pass it to a pool" in str(e) and "mcmc.md" in str(e), str(e))
except Exception as e:
    check("Ppq_compiled.pickle.dumps raises TypeError", False, f"wrong exception: {e!r}")

densities = Ppq_densities(EP_RANGE, EQ_RANGE, **CF252_KW)
try:
    pickle.dumps(densities)
    check("Ppq_densities.pickle.dumps raises TypeError", False, "pickling succeeded")
except TypeError as e:
    check("Ppq_densities.pickle.dumps raises TypeError", True)
except Exception as e:
    check("Ppq_densities.pickle.dumps raises TypeError", False, f"wrong exception: {e!r}")

# ---- item 3: cost ordering / thread pool computed once, reused ----

fit_pdf_mt = Ppq_compiled(EP_RANGE, EQ_RANGE, EP_DATA, EQ_DATA, **CF252_KW, **TOL, n_workers=4)
check("n_workers > 1 with > 16 events precomputes chunks/pool at construction",
      fit_pdf_mt._density_chunks is not None and fit_pdf_mt._density_pool is not None)

pool_before = fit_pdf_mt._density_pool
chunks_before = fit_pdf_mt._density_chunks
r1 = fit_pdf_mt.Ppq_normalized_densities_NR(**NR_PARAMS)
r2 = fit_pdf_mt.Ppq_normalized_densities_NR(**NR_PARAMS)
check("the same ThreadPoolExecutor is reused across calls, not rebuilt",
      fit_pdf_mt._density_pool is pool_before and fit_pdf_mt._density_chunks is chunks_before)
check("results are identical across repeated calls using the cached pool/chunks",
      np.allclose(r1, r2, equal_nan=True))

# Cross-check against the n_workers=1 (no pool) path on the same data/params.
r_serial = fit_pdf.Ppq_normalized_densities_NR(**NR_PARAMS)
check("threaded-pool results match the serial (n_workers=1) path",
      np.allclose(r1, r_serial, rtol=1e-10, equal_nan=True))

fit_pdf_small = Ppq_compiled(EP_RANGE, EQ_RANGE, EP_DATA[:10], EQ_DATA[:10], **CF252_KW, **TOL,
                              n_workers=4)
check("n_workers > 1 with <= 16 events does not bother precomputing a pool",
      fit_pdf_small._density_chunks is None and fit_pdf_small._density_pool is None)

# ---- item 4: warns when built from a script's top level inside a worker ----


def _fake_init():
    """Stands in for the one real frame (Ppq_compiled.__init__ or
    Ppq_densities.__init__) warn_if_built_inside_mp_worker expects between
    itself and the frame it starts walking from -- see its own
    sys._getframe(2)."""
    warn_if_built_inside_mp_worker("Ppq_compiled")


def _simulate_module_level_in(module_name):
    """Runs _fake_init() as if called from module-level code of a module
    named module_name -- without actually spawning a multiprocessing
    worker."""
    code = compile("_fake_init()\n", "<simulated>", "exec")
    exec(code, {"__name__": module_name, "_fake_init": _fake_init})


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _simulate_module_level_in("__mp_main__")
    check("warns when 'built' at module level of a __mp_main__-named module",
          len(caught) == 1 and issubclass(caught[0].category, RuntimeWarning)
          and "multiprocessing worker" in str(caught[0].message))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _simulate_module_level_in("__main__")
    check("does not warn for __main__ (plain script, or an MPI rank)", len(caught) == 0)


def _call_from_a_function():
    """Plays __init__'s role directly, one frame above the helper -- same
    depth convention as the real call sites."""
    warn_if_built_inside_mp_worker("Ppq_compiled")


def _call_a_function_from_a_function():
    """Plays a pool initializer's role: a function (not module-level
    code) calling what would be Ppq_compiled(...)."""
    _call_from_a_function()


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _call_a_function_from_a_function()
    check("does not warn when called from a function frame (e.g. a pool initializer)",
          len(caught) == 0)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    Ppq_densities(EP_RANGE, EQ_RANGE, **CF252_KW)
    check("a normal Ppq_densities construction (this test file, __main__/no name) warns nothing",
          len(caught) == 0)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
