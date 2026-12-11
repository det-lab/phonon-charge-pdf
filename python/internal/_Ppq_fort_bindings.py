"""
Private: low-level ctypes bindings to the compiled Fortran
phonon_charge_pdf library (lib/libphonon_charge_pdf.so).

Leading underscore means what it usually does for everything else in this
module -- not a public API, no stability promise.  make_Ppq_densities_NR/
make_Ppq_densities_ER and Ppq_densities are the exceptions: they're
re-exported as public API (phonon_charge_pdf.goodness_of_fit.
make_Ppq_densities_NR/ER and ...Ppq_densities) for that module's own
pdf_func and for anyone else who wants the raw band density at arbitrary
points, optionally against a tabulated PErecoil (Ppq_densities -- see its
own docstring).  If you're doing a fit or MCMC instead, use Ppq_compiled in
python/Ppq_fort.py; that is the one intended entrypoint there.  Ppq_compiled
combines the pieces here (a density over the full physical plane and a
separate region-normalization integral) correctly, raises instead of
extrapolating when a precomputed table is used, and is what the rest of
this file's docstrings assume you already have if you're reading them.
Everything else here (Ppq_region_NR/ER, the ctypes setup) exists for
Ppq_compiled, python/cli/normgrid.py, python/goodness_of_fit.py, and the
test suite to build on. GLConvergenceError (also re-exported from
goodness_of_fit) is the one other public-ish name: the catchable
exception Ppq_region_NR/ER raise when their Gauss-Legendre doubling
can't certify the requested epsrel/epsabs, in place of the uncatchable
Fortran `error stop` that used to kill the whole process on this.

make_Ppq_densities_NR / make_Ppq_densities_ER build vectorized
pdf_func(Ep_flat, Eq_flat) -> values_flat callables.  These are genuine
probability densities -- just over the full physical (Ep, Eq) plane, not
yet renormalized to any one analysis region.  Dividing by
Ppq_region_NR/Ppq_region_ER's integral over your region renormalizes
(conditions) the density onto that region -- a much smaller box -- which
is what a likelihood over data already cropped to it needs.

All physics parameters are required keyword arguments — there are no
defaults, so the caller must specify the model fully.

The shared library evaluates points sequentially (~3-25 ms per point,
scaling with max(Ep, Eq) because the internal Erecoil integration range grows
with energy).  Since ctypes releases the GIL during foreign calls, this
wrapper parallelizes large requests by splitting them into chunks and
dispatching Ppq_vector_NR calls across a thread pool.  Points are
interleaved across chunks after sorting by max(Ep, Eq) so each chunk
carries a similar share of expensive (high-energy) points.
"""

import ctypes
import math
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# python/internal/ is two levels below the repo root now (it used to be one).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REPO_LIB_DIR = os.path.join(_REPO_ROOT, "lib")
_PYTHON_DIR = os.path.join(_REPO_ROOT, "python")
# fpm/the OS linker name this .dylib on macOS and .so everywhere else fpm
# supports (Linux); there's no third platform to worry about.
_LIB_NAME = "libphonon_charge_pdf.dylib" if sys.platform == "darwin" else "libphonon_charge_pdf.so"

_DOUBLE_ARR = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

_api = None


def _candidate_libs():
    """Where to look for libphonon_charge_pdf.so, in order.

    1. _REPO_LIB_DIR -- today's convention: running out of a git checkout
       with `fpm build`'s output at the repo root's lib/. This still makes
       sense once this file is relocated (e.g. pip-installed into
       site-packages): the path just won't exist there, and the next
       candidate is tried.
    2. A bare library name, so the OS's own loader searches
       LD_LIBRARY_PATH (Linux) / DYLD_LIBRARY_PATH (macOS) / rpath -- what
       a container or a pip install outside any git checkout is expected
       to rely on, same as every other shared library on the system.
    """
    return [os.path.join(_REPO_LIB_DIR, _LIB_NAME), _LIB_NAME]


def _load_library():
    """Load libphonon_charge_pdf.so, trying each of _candidate_libs() in turn.

    On Linux, the library's own RUNPATH ($ORIGIN, adr/0007) finds its
    dependencies (libassert.so, libjulienne.so) right next to itself in
    lib/, so LD_LIBRARY_PATH no longer needs to be set for that. On macOS,
    adr/0007 doesn't apply yet (a separate item -- Mach-O's equivalent is
    @loader_path, not $ORIGIN), so DYLD_LIBRARY_PATH is still required
    there: DYLD_LIBRARY_PATH=lib python your_script.py
    (LD_LIBRARY_PATH/DYLD_LIBRARY_PATH is also how the bare-name candidate
    below finds the library itself, not just its dependencies, when
    there's no repo checkout to find lib/ in.)
    """
    global _api
    if _api is not None:
        return _api

    errors = []
    for candidate in _candidate_libs():
        try:
            _api = ctypes.CDLL(candidate)
            break
        except OSError as e:
            errors.append(f"  {candidate}: {e}")
    else:
        tried = "\n".join(errors)
        raise RuntimeError(
            f"Could not load {_LIB_NAME}. Tried:\n{tried}\n"
            f"Set LD_LIBRARY_PATH (or DYLD_LIBRARY_PATH on macOS) to the directory "
            f"containing it before Python starts, "
            f"e.g.: LD_LIBRARY_PATH=lib python your_script.py"
        )

    # table_handle (see PErecoil_fit_register below): 0 for the
    # closed-form spectrum, or a handle from registering a tabulated one
    # -- an explicit argument of every real evaluation call, not ambient
    # state (adr/0003-per-instance-perecoil-tables.md).
    _api.Ppq_vector_NR.argtypes = [
        _DOUBLE_ARR, _DOUBLE_ARR, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int,                                                       # table_handle
        _DOUBLE_ARR,
    ]
    _api.Ppq_vector_NR.restype = None

    _api.Ppq_vector_ER.argtypes = [
        _DOUBLE_ARR, _DOUBLE_ARR, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,                                                       # table_handle
        _DOUBLE_ARR,
    ]
    _api.Ppq_vector_ER.restype = None

    _api.PpqFort_version.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    _api.PpqFort_version.restype = None

    _api.PpqFort_set_threads.argtypes = [ctypes.c_int]
    _api.PpqFort_set_threads.restype = None

    _api.PpqFort_get_threads.argtypes = [ctypes.POINTER(ctypes.c_int)]
    _api.PpqFort_get_threads.restype = None

    _api.Ppq_region_NR.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # ep_min, ep_max, eq_min, eq_max
        ctypes.c_double, ctypes.c_double,                                    # epsrel, epsabs
        ctypes.c_double, ctypes.c_double, ctypes.c_double,                   # k, Z, F0
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # eps, V, p0, p10
        ctypes.c_double, ctypes.c_double,                                    # q0, q10
        ctypes.c_int,                                                        # table_handle
    ]
    _api.Ppq_region_NR.restype = ctypes.c_double

    _api.Ppq_region_ER.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # ep_min, ep_max, eq_min, eq_max
        ctypes.c_double, ctypes.c_double,                                    # epsrel, epsabs
        ctypes.c_double,                                                     # F0
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # eps, V, p0, p10
        ctypes.c_double, ctypes.c_double,                                    # q0, q10
        ctypes.c_int,                                                        # table_handle
    ]
    _api.Ppq_region_ER.restype = ctypes.c_double

    # Subroutines (not functions -- see Ppq_fort_m.f90's comment on why):
    # res and error_estimate both come back via the two trailing
    # ctypes.POINTER(c_double) out-arguments, restype=None, same pattern
    # as PpqFort_version.
    _api.Ppq_region_NR_with_error.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # ep_min, ep_max, eq_min, eq_max
        ctypes.c_double, ctypes.c_double,                                    # epsrel, epsabs
        ctypes.c_double, ctypes.c_double, ctypes.c_double,                   # k, Z, F0
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # eps, V, p0, p10
        ctypes.c_double, ctypes.c_double,                                    # q0, q10
        ctypes.c_int,                                                        # table_handle
        ctypes.POINTER(ctypes.c_double),                                    # res (out)
        ctypes.POINTER(ctypes.c_double),                                    # error_estimate (out)
    ]
    _api.Ppq_region_NR_with_error.restype = None

    _api.Ppq_region_ER_with_error.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # ep_min, ep_max, eq_min, eq_max
        ctypes.c_double, ctypes.c_double,                                    # epsrel, epsabs
        ctypes.c_double,                                                     # F0
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # eps, V, p0, p10
        ctypes.c_double, ctypes.c_double,                                    # q0, q10
        ctypes.c_int,                                                        # table_handle
        ctypes.POINTER(ctypes.c_double),                                    # res (out)
        ctypes.POINTER(ctypes.c_double),                                    # error_estimate (out)
    ]
    _api.Ppq_region_ER_with_error.restype = None

    # The only state-mutating entry point -- see PErecoil_fit_register
    # below and adr/0003-per-instance-perecoil-tables.md,
    # adr/0012-perecoil-handles-register-a-fit-not-a-table.md. One
    # generic entry point for every curated combination (adr/0018),
    # replacing the separate plain/turnon registration functions adr/0016
    # introduced.
    _api.PErecoil_fit_register.argtypes = [
        _DOUBLE_ARR, _DOUBLE_ARR, ctypes.c_int, ctypes.c_double,          # a, b, n, C
        ctypes.c_double, ctypes.c_double,                                 # x_on, w_on
        ctypes.c_double, ctypes.c_double,                                 # x0_off, w0_off
        ctypes.c_double, ctypes.c_double,                                 # e_line, w_line
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # bump_amplitude,
                                                                           # bump_onset, bump_offset,
                                                                           # bump_edge_width
        ctypes.c_double, ctypes.c_double, ctypes.c_double,                # bump_decay_1,
                                                                           # bump_decay_2, bump_decay_mix
        ctypes.c_double, ctypes.c_double, ctypes.c_double,                # gauss_amplitude,
                                                                           # gauss_mu, gauss_sigma
        ctypes.c_double, ctypes.c_double,                                 # valid_min, valid_max
    ]
    _api.PErecoil_fit_register.restype = ctypes.c_int

    return _api


def version():
    """Return (major, minor, patch) reported by the loaded shared library."""
    api = _load_library()
    major, minor, patch = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    api.PpqFort_version(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(patch))
    return (major.value, minor.value, patch.value)


def set_threads(n):
    """adr/0005-openmp-is-the-thread-layer.md: set the number of OpenMP
    threads every do concurrent loop runs with, in this process, from now
    on -- the efficient way to use more than one core (OMP_NUM_THREADS
    does the same thing, but only if set before OpenMP starts its
    threads, i.e. before the first evaluation; this works at any point).
    A no-op under a build with no OpenMP (gfortran -- see
    "Building from source"); there pass n_workers > 1 to Ppq_compiled/
    make_Ppq_densities_NR/ER instead, with OMP_NUM_THREADS=1."""
    api = _load_library()
    api.PpqFort_set_threads(n)


def get_threads():
    """The thread count set_threads (or OMP_NUM_THREADS, or the OpenMP
    runtime's own default) currently governs do concurrent loops with, in
    this process -- 1 under a build with no OpenMP (gfortran)."""
    api = _load_library()
    n = ctypes.c_int()
    api.PpqFort_get_threads(ctypes.byref(n))
    return n.value


def make_Ppq_densities_NR(*, k, Z, F0, eps, V, p0, p10, q0, q10, table_handle=0, n_workers=1,
                           _chunks=None, _pool=None):
    """Build pdf_func(Ep_flat, Eq_flat) -> values_flat for the NR band.

    Backed by the Fortran Ppq_NR (nuclear recoil band PDF). A genuine
    probability density, just over the full physical (Ep, Eq) plane
    rather than your analysis region -- a much bigger box. Divide by
    Ppq_region_NR's integral over your region to renormalize (condition)
    it onto that region, which is what a likelihood over cropped data
    needs. For a fit or MCMC, use Ppq_compiled (python/Ppq_fort.py)
    instead, which does that for you.

    Parameters
    ----------
    k, Z : float
        Lindhard ionization yield calibration constant and target atomic
        number. Required.
    F0 : float
        Fano factor (constant). Required.
    eps : float
        Energy per e/h pair, keV. Required.
    V : float
        Bias voltage, V. Required.
    p0, p10 : float
        Phonon resolution parameters. Required.
    q0, q10 : float
        Charge resolution parameters. Required.
    table_handle : int, optional
        0 (default) for the closed-form PErecoil_NR spectrum, or a handle
        from PErecoil_fit_register for a fitted one -- an explicit
        argument of every call, not ambient state (see
        adr/0003-per-instance-perecoil-tables.md). Ppq_densities passes
        its own stored handle here automatically; nothing outside this
        module and Ppq_fort.py should need to pass one directly.
    n_workers : int or None, optional
        Python threads splitting large requests into chunks, on top of the
        library's own OpenMP threading inside each chunk (adr/0005).
        Default 1: an ifx or flang build already parallelizes each call
        over the events with OpenMP (OMP_NUM_THREADS; nearly linear, ~100x
        on 128 cores), and extra Python threads on top only add overhead
        -- each one starts its own OpenMP team, so a higher default used
        to oversubscribe the machine (os.cpu_count() threads x
        OMP_NUM_THREADS each; measured 20x slower than OpenMP alone on a
        128-core node, and enough to abort with "OMP: Error #34" at the
        per-user thread limit). A gfortran build has no OpenMP
        parallelism (`do concurrent` runs serially -- see "Building from
        source"), so there pass n_workers > 1 (with OMP_NUM_THREADS=1)
        for any parallelism at all. None means os.cpu_count(), for
        callers who opt in. Requests of <= 16 points bypass the pool
        (e.g. scalar calls from scipy quadrature).
    _chunks, _pool : optional
        Internal, not for direct use. Ppq_compiled passes its own
        cost_sorted_chunks(...)/ThreadPoolExecutor, precomputed once at
        construction for its fixed ep_data/eq_data (adr/0008 item 3),
        instead of letting every call here rebuild and tear both down.

    Returns
    -------
    callable
        ``pdf_func(Ep_flat, Eq_flat) -> values_flat``. Invalid physics
        parameters (e.g. p10 < p0) surface as NaN in the returned array
        rather than being silently zeroed -- Ppq_NR's own validation is
        limited (see Ppq_region_NR for the fuller guard a fit/MCMC's
        Ppq_compiled always runs behind this), so a NaN here is a sign
        the parameters themselves are wrong, not that the density is
        genuinely tiny.
    """
    api = _load_library()
    if n_workers is None:
        n_workers = os.cpu_count()
    scalars = (k, Z, F0, eps, V, p0, p10, q0, q10)

    def _eval_chunk(ep, eq, out):
        api.Ppq_vector_NR(ep, eq, ep.size, *scalars, table_handle, out)

    return _make_threaded_pdf(_eval_chunk, n_workers, chunks=_chunks, pool=_pool)


def make_Ppq_densities_ER(*, F0, eps, V, p0, p10, q0, q10, table_handle=0, n_workers=1,
                           _chunks=None, _pool=None):
    """Build pdf_func(Ep_flat, Eq_flat) -> values_flat for the ER band.

    Same as `make_Ppq_densities_NR` but for the Fortran Ppq_ER (gamma/ER
    band). The yield is fixed at Y = 1 internally, so `k` and `Z` are not
    taken. Also a full-plane density, not yet renormalized to a region --
    see that function's docstring, including for `table_handle`.

    Parameters
    ----------
    F0 : float
        Fano factor (constant). Required.
    eps : float
        Energy per e/h pair, keV. Required.
    V : float
        Bias voltage, V. Required.
    p0, p10 : float
        Phonon resolution parameters. Required.
    q0, q10 : float
        Charge resolution parameters. Required.
    table_handle : int, optional
        See `make_Ppq_densities_NR`.
    n_workers : int or None, optional
        See `make_Ppq_densities_NR`.
    _chunks, _pool : optional
        See `make_Ppq_densities_NR`.

    Returns
    -------
    callable
        ``pdf_func(Ep_flat, Eq_flat) -> values_flat``.
    """
    api = _load_library()
    if n_workers is None:
        n_workers = os.cpu_count()
    scalars = (F0, eps, V, p0, p10, q0, q10)

    def _eval_chunk(ep, eq, out):
        api.Ppq_vector_ER(ep, eq, ep.size, *scalars, table_handle, out)

    return _make_threaded_pdf(_eval_chunk, n_workers, chunks=_chunks, pool=_pool)


class GLConvergenceError(RuntimeError):
    """Ppq_region_NR/Ppq_region_ER's Gauss-Legendre doubling could not
    reach the requested epsrel/epsabs by order 256 -- the catchable
    equivalent of "never return an unverified number": the Fortran side
    (src/Ppq_fort_s.f90's region_integral_gl) returns NaN rather than
    error-stopping the whole process on this, specifically so a caller
    can catch this and retry with a looser tolerance instead of losing
    an entire MCMC run or table-building pass over one bad bin/grid
    point. See goodness_of_fit.make_region_integral_NR/ER for exactly
    that retry, and erecoil_table.PErecoilTable's own OutOfBoxError for
    the analogous catchable guard on the pure-Python path.

    error_estimate (float or None): the Gauss-Legendre doubling residual
    from the last attempt before giving up -- set only when raised by
    Ppq_region_NR_with_error/ER_with_error (None from the plain
    Ppq_region_NR/ER, which never compute it). "How close it got", not a
    bound on the true error -- see those functions' own docstrings."""

    def __init__(self, message, error_estimate=None):
        super().__init__(message)
        self.error_estimate = error_estimate


def Ppq_region_NR(ep_min, ep_max, eq_min, eq_max, *,
                 epsrel, epsabs,
                 k, Z, F0, eps, V, p0, p10, q0, q10, table_handle=0):
    """
    Integral of Ppq_NR over [ep_min,ep_max] x [eq_min,eq_max], computed
    entirely in Fortran (a single call, no per-point ctypes round trips)
    with a doubling-verified nested Gauss-Legendre quadrature (see
    Ppq_fort_s.f90's region_integral_gl) -- the ridge location/width is
    already known exactly (ridge_eq_and_width), so this needs far fewer
    points than a naive grid or generic adaptive cubature for the same
    accuracy, and is much faster than nested scipy.integrate.quad.

    epsrel/epsabs are required (no defaults): they set how tightly two
    successive doubled quadrature orders must agree before the result is
    trusted, and directly control the accuracy of a number that feeds a
    likelihood normalization. Raises GLConvergenceError (see that
    class's docstring), rather than returning an unverified number, if
    that isn't reached by the highest order (256).

    table_handle : int
        0 (default) for the closed-form PErecoil_NR spectrum, or a handle
        from PErecoil_fit_register -- see make_Ppq_densities_NR's own
        docstring.
    """
    api = _load_library()
    res = api.Ppq_region_NR(ep_min, ep_max, eq_min, eq_max,
                            epsrel, epsabs,
                            k, Z, F0, eps, V, p0, p10, q0, q10, table_handle)
    if math.isnan(res):
        raise GLConvergenceError(
            f"Ppq_region_NR: Gauss-Legendre doubling did not converge to epsrel={epsrel!r}, "
            f"epsabs={epsabs!r} by order 256 over Ep in [{ep_min},{ep_max}], "
            f"Eq in [{eq_min},{eq_max}], at k={k!r}, Z={Z!r}, F0={F0!r}, eps={eps!r}, V={V!r}, "
            f"p0={p0!r}, p10={p10!r}, q0={q0!r}, q10={q10!r} -- try a looser tolerance for "
            f"this region, or a table (adr/0009-convergence-errors-in-likelihoods.md).")
    return res


def Ppq_region_ER(ep_min, ep_max, eq_min, eq_max, *,
                 epsrel, epsabs,
                 F0, eps, V, p0, p10, q0, q10, table_handle=0):
    """Same as Ppq_region_NR but for Ppq_ER (electron-recoil band, Y=1)."""
    api = _load_library()
    res = api.Ppq_region_ER(ep_min, ep_max, eq_min, eq_max,
                            epsrel, epsabs,
                            F0, eps, V, p0, p10, q0, q10, table_handle)
    if math.isnan(res):
        raise GLConvergenceError(
            f"Ppq_region_ER: Gauss-Legendre doubling did not converge to epsrel={epsrel!r}, "
            f"epsabs={epsabs!r} by order 256 over Ep in [{ep_min},{ep_max}], "
            f"Eq in [{eq_min},{eq_max}], at F0={F0!r}, eps={eps!r}, V={V!r}, p0={p0!r}, "
            f"p10={p10!r}, q0={q0!r}, q10={q10!r} -- try a looser tolerance for this region, "
            f"or a table (adr/0009-convergence-errors-in-likelihoods.md).")
    return res


def Ppq_region_NR_with_error(ep_min, ep_max, eq_min, eq_max, *,
                             epsrel, epsabs,
                             k, Z, F0, eps, V, p0, p10, q0, q10, table_handle=0):
    """
    Same as Ppq_region_NR, plus the achieved Gauss-Legendre doubling
    residual: |result_2N - result_N| for whichever pair of successive
    orders (32/64, 64/128, 128/256) satisfied epsrel/epsabs -- a
    numerical convergence diagnostic in the same units as the returned
    value, NOT a statistical uncertainty on the PErecoil model itself (a
    tabulated PErecoil's own calibration-statistics uncertainty is a
    separate question this says nothing about -- see erecoil_fit.py).
    By design this should be far smaller than the epsrel/epsabs asked
    for; useful for confirming that numerical precision is negligible
    against some other uncertainty (e.g. a likelihood's statistical
    error), not normally expected to matter on its own.

    table_handle : int
        0 (default) for the closed-form PErecoil_NR spectrum, or a handle
        from PErecoil_fit_register -- see make_Ppq_densities_NR's own
        docstring.

    Returns
    -------
    (value, error_estimate) : both float.

    Raises GLConvergenceError exactly like Ppq_region_NR, but with
    error_estimate set on the exception (the 128/256 residual from the
    failing attempt) even on failure.
    """
    api = _load_library()
    res = ctypes.c_double()
    error_estimate = ctypes.c_double()
    api.Ppq_region_NR_with_error(ep_min, ep_max, eq_min, eq_max,
                                 epsrel, epsabs,
                                 k, Z, F0, eps, V, p0, p10, q0, q10, table_handle,
                                 ctypes.byref(res), ctypes.byref(error_estimate))
    if math.isnan(res.value):
        raise GLConvergenceError(
            f"Ppq_region_NR_with_error: Gauss-Legendre doubling did not converge to "
            f"epsrel={epsrel!r}, epsabs={epsabs!r} by order 256 over Ep in [{ep_min},{ep_max}], "
            f"Eq in [{eq_min},{eq_max}], at k={k!r}, Z={Z!r}, F0={F0!r}, eps={eps!r}, V={V!r}, "
            f"p0={p0!r}, p10={p10!r}, q0={q0!r}, q10={q10!r} (last residual: "
            f"{error_estimate.value!r}) -- try a looser tolerance for this region, or a table "
            f"(adr/0009-convergence-errors-in-likelihoods.md).",
            error_estimate=error_estimate.value)
    return res.value, error_estimate.value


def Ppq_region_ER_with_error(ep_min, ep_max, eq_min, eq_max, *,
                             epsrel, epsabs,
                             F0, eps, V, p0, p10, q0, q10, table_handle=0):
    """Same as Ppq_region_NR_with_error but for Ppq_ER (electron-recoil band, Y=1)."""
    api = _load_library()
    res = ctypes.c_double()
    error_estimate = ctypes.c_double()
    api.Ppq_region_ER_with_error(ep_min, ep_max, eq_min, eq_max,
                                 epsrel, epsabs,
                                 F0, eps, V, p0, p10, q0, q10, table_handle,
                                 ctypes.byref(res), ctypes.byref(error_estimate))
    if math.isnan(res.value):
        raise GLConvergenceError(
            f"Ppq_region_ER_with_error: Gauss-Legendre doubling did not converge to "
            f"epsrel={epsrel!r}, epsabs={epsabs!r} by order 256 over Ep in [{ep_min},{ep_max}], "
            f"Eq in [{eq_min},{eq_max}], at F0={F0!r}, eps={eps!r}, V={V!r}, p0={p0!r}, "
            f"p10={p10!r}, q0={q0!r}, q10={q10!r} (last residual: {error_estimate.value!r}) -- "
            f"try a looser tolerance for this region, or a table "
            f"(adr/0009-convergence-errors-in-likelihoods.md).",
            error_estimate=error_estimate.value)
    return res.value, error_estimate.value


def PErecoil_fit_register(a, b, C, x_on, w_on, x0_off, w0_off, e_line, w_line,
                          bump_amplitude, bump_onset, bump_offset, bump_edge_width,
                          bump_decay_1, bump_decay_2, bump_decay_mix,
                          gauss_amplitude, gauss_mu, gauss_sigma, valid_min, valid_max):
    """Register a fitted true-recoil-energy spectrum and return its
    handle -- see erecoil_fit.PErecoilFit.fortran_params for exactly this
    shape, and that module's own docstring for the convention
    (adr/0012-perecoil-handles-register-a-fit-not-a-table.md). One
    generic entry point for every curated combination (adr/0018,
    adr/0019, adr/0020), replacing the separate plain/turnon registration
    functions adr/0016 introduced: a, b (each exponential term's
    amplitude and decay length, same length -- 0 of them is fine); C (the
    constant floor); x_on/w_on (turn-on, adr/0016); x0_off/w0_off
    (turn-off, adr/0018); e_line/w_line (a monoenergetic line, adr/0018);
    bump_amplitude/bump_onset/bump_offset/bump_edge_width/bump_decay_1/
    bump_decay_2/bump_decay_mix (an erf-windowed two-exponential "bump",
    adr/0019); gauss_amplitude/gauss_mu/gauss_sigma (a Gaussian line,
    adr/0020). A piece that isn't present on a given fit crosses as 0.0 --
    PErecoil_fit_register's own Fortran-side sentinel convention (any
    width/weight <= 0 means "not present" -- the bump's own sentinel is
    bump_amplitude specifically, not bump_decay_mix, which can
    legitimately be 0.0 on a present bump; the Gaussian line's own
    sentinel is gauss_amplitude), not a real location anyone should read
    back out.
    valid_min/valid_max (adr/0016) are the Erecoil range this fit is
    trustworthy over -- pass (0.0, math.inf) for "valid everywhere this
    family stays smooth"; evaluating outside them (via Ppq_NR/ER,
    Ppq_vector_NR/ER, Ppq_region_NR/ER) returns a quiet NaN, protecting a
    direct Fortran caller the same way PErecoilFit.__call__ already
    protects a Python one. No silent default here either -- required,
    same "nobody chooses by saying nothing" reasoning as everything else
    in this module.
    Pass the returned handle to make_Ppq_densities_NR/ER,
    Ppq_region_NR/ER(_with_error), etc. to evaluate against this fit. The
    only state-mutating call -- see adr/0003-per-instance-perecoil-
    tables.md -- call once per fit a Ppq_compiled/Ppq_densities registers
    at construction; the handle it returns then works correctly for the
    rest of the process's lifetime, including interleaved with other
    instances' own handles."""
    api = _load_library()
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
    return api.PErecoil_fit_register(a, b, a.size, float(C), float(x_on), float(w_on),
                                     float(x0_off), float(w0_off), float(e_line), float(w_line),
                                     float(bump_amplitude), float(bump_onset), float(bump_offset),
                                     float(bump_edge_width), float(bump_decay_1), float(bump_decay_2),
                                     float(bump_decay_mix),
                                     float(gauss_amplitude), float(gauss_mu), float(gauss_sigma),
                                     float(valid_min), float(valid_max))


def _load_erecoil_fit(fit, band):
    """Register fit (PErecoil_fit_register) and return (fit, handle) --
    or (None, 0) if fit is None, meaning the closed form for this band.

    The registered function is unconditionally smooth for every
    Erecoil >= 0, with nothing for a Fortran search window to run off
    the edge of (adr/0012-perecoil-handles-register-a-fit-not-a-
    table.md) -- so there is still no construction-time *smoothness*
    check to make here, regardless of which pieces a fit uses (the one
    genuinely non-smooth piece, a delta line, is handled by exact
    collapse, never by evaluating it as an ordinary density -- see
    adr/0018). That is a separate thing from whether fit is
    *trustworthy* everywhere it's smooth: fit's own valid_min/valid_max
    (adr/0016) cross into Fortran right here, as two more registration
    arguments -- PErecoil_NR_impl/ER_impl return a quiet NaN for any
    Erecoil >= 0 outside them, directly inside Ppq_NR/ER's own compute
    path, not just in PErecoilFit.__call__'s Python-side check. This
    does NOT guard against the quadrature's own adaptive integration
    window pushing an analysis past a narrower valid_max while chasing a
    slowly-decaying tail (integrate_Ppq's window expansion is governed
    by the registered fit's own decay shape, not by any externally-
    knowable "requested Erecoil range") -- that would surface as NaN
    propagating into a region integral/density result instead, which
    Ppq_region_NR/ER's own NaN-convergence-failure path
    (GLConvergenceError) is already set up to catch."""
    if fit is None:
        return None, 0
    if getattr(fit, "band", "") and fit.band != band:
        raise ValueError(f"PErecoil_fit_{band}: fit's own metadata says band={fit.band!r}")
    handle = PErecoil_fit_register(*fit.fortran_params)
    return fit, handle


def warn_if_built_inside_mp_worker(class_name):
    """adr/0008 item 4: detect the mistake of constructing a Ppq_compiled/
    Ppq_densities at a script's top level when that script is being
    re-imported as "__mp_main__" by a multiprocessing worker -- every
    worker then re-runs the whole top level (reading data, loading
    tables, ...) instead of just the pool's initializer. Walks the full
    call stack, not just the immediate caller, so an indirect case (e.g.
    construction inside a helper function that is itself called from
    module level) is still caught. Fires only for this mistake:
    construction inside a pool's initializer is a function frame (not
    "<module>"), and an MPI rank runs the whole script as "__main__", not
    "__mp_main__". Relies on CPython's own "__mp_main__" naming, stable
    since Python 3.4; if that ever changes, this just stops firing."""
    frame = sys._getframe(2)  # skip this frame and __init__'s own frame
    while frame is not None:
        if frame.f_code.co_name == "<module>" and frame.f_globals.get("__name__") == "__mp_main__":
            warnings.warn(
                f'{class_name} is being built by your script\'s top level inside a '
                "multiprocessing worker, so every worker re-runs your whole setup. "
                f'Put it under if __name__ == "__main__": and build {class_name} in '
                'the pool\'s initializer. See docs/mcmc.md, "Running in parallel".',
                RuntimeWarning, stacklevel=3)
            return
        frame = frame.f_back


class Ppq_densities:
    """Region- and (optionally) fit-bound NR/ER density evaluator,
    backed by the same fast multi-threaded Ppq_vector_NR/ER as
    make_Ppq_densities_NR/ER -- the lighter sibling of Ppq_compiled
    (python/Ppq_fort.py) for callers (goodness-of-fit/chi-square checks,
    debugging) that want the raw per-point density without Ppq_compiled's
    region-integral normalization, dataset binding, or prior-bounds
    machinery.

    ep_range, eq_range : (min, max) -- the analysis region. Required even
    though density_NR/density_ER evaluate at whatever points you hand
    them (not cropped to this box): every real caller already has a
    definite box in mind (a fit region, a debug bin, etc.).

    PErecoil_fit_NR, PErecoil_fit_ER : erecoil_fit.PErecoilFit
    Required, no default (adr/0011-recoil-spectrum-always-explicit.md),
    same as Ppq_compiled's identically-named parameter -- pass
    erecoil_fit.CF252_BIEXPONENTIAL_NR/_ER explicitly for the closed form,
    not by leaving this out. Required for both bands even if you only
    ever call density_NR or only density_ER on a given instance (this
    class has no fraction/mixing concept telling it ahead of time which
    band(s) you'll actually use). Registered once here, at construction
    (PErecoil_fit_register, via _load_erecoil_fit), and
    the resulting handle(s) stored (self.nr_table_handle/er_table_handle)
    and passed explicitly into every density_NR/density_ER call after
    that -- not ambient state, so two Ppq_densities (or Ppq_compiled)
    instances with different fits coexist in one process fine, under any
    concurrency pattern. See adr/0003-per-instance-perecoil-tables.md,
    adr/0012-perecoil-handles-register-a-fit-not-a-table.md.

    n_workers : int or None
        Passed straight through to make_Ppq_densities_NR/ER (see its own
        docstring for the OpenMP-vs-Python-threads tradeoff, adr/0005).
        Default 1.
    """

    def __init__(self, ep_range, eq_range, *,
                 PErecoil_fit_NR, PErecoil_fit_ER, n_workers=1):
        warn_if_built_inside_mp_worker("Ppq_densities")
        self.ep_min, self.ep_max = ep_range
        self.eq_min, self.eq_max = eq_range
        self.n_workers = n_workers
        self.PErecoil_fit_NR, self.nr_table_handle = _load_erecoil_fit(PErecoil_fit_NR, "NR")
        self.PErecoil_fit_ER, self.er_table_handle = _load_erecoil_fit(PErecoil_fit_ER, "ER")

    def __reduce__(self):
        """Never called directly -- pickle calls this automatically, the
        same way it would when a multiprocessing/MPI pool tries to ship
        this object to a worker. Same reasoning as
        Ppq_compiled.__reduce__ (python/Ppq_fort.py); see its docstring."""
        raise TypeError(
            "Ppq_densities holds the registered tables; don't pass it to a pool. "
            "Build one per worker process (initializer / every MPI rank), and give "
            "the pool a module-level function of theta only. "
            "See docs/mcmc.md, \"Running in parallel\".")

    def density_NR(self, ep_flat, eq_flat, *, k, Z, F0, eps, V, p0, p10, q0, q10):
        return make_Ppq_densities_NR(k=k, Z=Z, F0=F0, eps=eps, V=V, p0=p0, p10=p10,
                                     q0=q0, q10=q10, table_handle=self.nr_table_handle,
                                     n_workers=self.n_workers)(ep_flat, eq_flat)

    def density_ER(self, ep_flat, eq_flat, *, F0, eps, V, p0, p10, q0, q10):
        return make_Ppq_densities_ER(F0=F0, eps=eps, V=V, p0=p0, p10=p10,
                                     q0=q0, q10=q10, table_handle=self.er_table_handle,
                                     n_workers=self.n_workers)(ep_flat, eq_flat)


def cost_sorted_chunks(ep, eq, n_workers):
    """Index arrays splitting ep/eq into up to n_workers*4 chunks. Cost per
    point scales with max(Ep, Eq): sort by cost and deal points
    round-robin so every chunk gets a balanced mix."""
    order = np.argsort(-np.maximum(ep, eq), kind="stable")
    n_chunks = min(n_workers * 4, ep.size)
    return [order[i::n_chunks] for i in range(n_chunks)]


def _run_chunks(eval_chunk, ep, eq, out, chunks, pool):
    def run(idx):
        ep_c = np.ascontiguousarray(ep[idx])
        eq_c = np.ascontiguousarray(eq[idx])
        out_c = np.empty(idx.size, dtype=np.float64)
        eval_chunk(ep_c, eq_c, out_c)
        out[idx] = out_c

    list(pool.map(run, chunks))


def _make_threaded_pdf(eval_chunk, n_workers, *, chunks=None, pool=None):
    """chunks/pool: precomputed by the caller and reused across calls
    (adr/0008 item 3 -- Ppq_compiled's ep_data/eq_data are fixed for its
    lifetime, so it pays cost_sorted_chunks and a persistent
    ThreadPoolExecutor once, at construction, rather than every
    likelihood evaluation). None (every other caller, whose points vary
    call to call) means compute and tear both down fresh, as before."""
    def pdf(ep_flat, eq_flat):
        ep = np.ascontiguousarray(np.asarray(ep_flat, dtype=np.float64).ravel())
        eq = np.ascontiguousarray(np.asarray(eq_flat, dtype=np.float64).ravel())
        n = ep.size
        out = np.empty(n, dtype=np.float64)

        if n <= 16 or n_workers <= 1:
            eval_chunk(ep, eq, out)
        elif pool is not None:
            _run_chunks(eval_chunk, ep, eq, out, chunks, pool)
        else:
            my_chunks = cost_sorted_chunks(ep, eq, n_workers)
            with ThreadPoolExecutor(max_workers=n_workers) as my_pool:
                _run_chunks(eval_chunk, ep, eq, out, my_chunks, my_pool)

        return out

    return pdf
