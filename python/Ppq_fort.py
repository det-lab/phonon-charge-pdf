"""
Ppq_compiled is the one intended entrypoint for using this library in a fit or
MCMC -- if you want normalized PDF values or a likelihood, start here:

    from Ppq_fort import Ppq_compiled
    from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER
    likelihood = Ppq_compiled(ep_range, eq_range, ep_data, eq_data,
                 PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER,
                 norm_epsrel=1e-4, norm_epsabs=1e-10)
    normalized = likelihood.Ppq_normalized_densities_NR(k=k, Z=Z, F0=F0, eps=eps, V=V,
                                             p0=p0, p10=p10, q0=q0, q10=q10)

Ppq_compiled always needs the compiled Fortran library (a table only replaces the
normalization integral, never the per-event PDF evaluation), so
construction eagerly loads it and raises immediately if it can't be found,
rather than succeeding and failing on the first likelihood call instead.

See docs/fitting.md for the full walkthrough and docs/mcmc.md for precomputed
tables for MCMC.  If you instead
want to generate simulated (Ep, Eq) events -- e.g. to validate a fit
pipeline or feed a downstream analysis -- see event_generator.py
(python/event_generator.py), a second, independent entrypoint with no
Fortran dependency.  Ppq_py.py (python/Ppq_py.py) is a third, public
entrypoint: the pure-Python reference implementation event_generator.py
and this module are themselves checked against -- see its own module
docstring.  Everything else under python/ -- python/internal/
_Ppq_fort_bindings.py (raw PDF evaluation over the full physical (Ep, Eq)
plane, not yet renormalized to any one analysis region) and python/cli/
normgrid.py (table machinery) -- is either what Ppq_compiled/event_generator.py
are built from or infrastructure for maintaining this library, not a
fourth way to use it.

Ppq_compiled: the fixed context for one fit/MCMC run -- an (Ep, Eq) region, the
observed dataset, and the normalization-integral's convergence tolerance
-- exposing, per parameter point, the density at the bound dataset (a
genuine probability density, just over the full physical plane rather
than your region -- a much bigger box), the region's normalization
integral (the probability mass inside your region), and their ratio
(the density renormalized to -- conditioned on -- your region, which is
what a likelihood over cropped data needs), for both the NR (Ppq_NR)
and ER (Ppq_ER) bands.

All physics parameters (k, Z, F0, eps, V, p0, p10, q0, q10) are passed
fresh to every method call rather than bound at construction: those are
what an MCMC step actually varies, while the region, dataset, and
tolerance don't change across a run.

Built entirely on the already-validated primitives in _Ppq_fort_bindings.py --
Ppq_region_NR/Ppq_region_ER (-> the Fortran symbols of the same name, a
doubling-verified nested Gauss-Legendre quadrature) and
make_Ppq_densities_NR/make_Ppq_densities_ER (-> Fortran
Ppq_vector_NR/Ppq_vector_ER) -- no new Fortran code and no new numerics.

For MCMC, pass precomputed normalization tables (python/cli/normgrid.py,
built once on a batch system) as Ppq_table_NR/Ppq_table_ER: the integral then
costs tens of microseconds instead of ~2 s, and raises rather than ever
extrapolating outside the table's parameter box.  A table is a file path or
a registered name (python/cli/normtables.py fetches and caches it).

At MCMC setup, pass the prior's hard bounds as prior_bounds so a prior that
reaches outside a table fails at construction, with the box to rebuild the
table with, rather than hours into the run; check the starting walker
positions with check_points.  table_bounds() gives a prior box the tables
cover.  In log_prob, reject points outside the prior before calling the
likelihood:

    def log_prob(theta):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf          # never reaches the table
        return lp + log_likelihood(theta)
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# _Ppq_fort_bindings.py and normgrid.py/normtables.py are no longer siblings
# of this file -- they live in internal/ and cli/ respectively.
_PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
_INTERNAL_DIR = os.path.join(_PYTHON_DIR, "internal")
_CLI_DIR = os.path.join(_PYTHON_DIR, "cli")

sys.path.insert(0, _INTERNAL_DIR)
from _Ppq_fort_bindings import (make_Ppq_densities_ER, make_Ppq_densities_NR,
                                 Ppq_region_ER, Ppq_region_NR, version as _fort_version,
                                 _load_erecoil_fit, cost_sorted_chunks,
                                 warn_if_built_inside_mp_worker,
                                 set_threads, get_threads)  # noqa: F401 -- re-exported, see __init__.py


class Ppq_compiled:
    """
    Requires the compiled Fortran library, usually by running inside a
    published container -- see the "Two ways to use this" page.

    Parameters
    ----------
    ep_range : (float, float)
        The Ep region the PDF is normalized over. A scalar pair at this
        boundary (not a tuple) only below the C ABI, in
        python/internal/_Ppq_fort_bindings.py and the Fortran bind(c)
        interface itself -- ctypes/bind(c) only marshal simple scalars,
        not tuples, across that boundary.
    eq_range : (float, float)
        Same as `ep_range` above, for the Eq axis.
    ep_data : array_like
        The fixed observed Ep dataset this fit is evaluated against.
        Every event must already be inside ep_range x eq_range (closed
        edges) and finite -- construction raises ValueError naming the
        count, side, and most extreme violating value otherwise, rather
        than silently normalizing a density over events it was never
        meant to cover (adr/0004-reject-data-outside-region.md). Cut
        your data to the region yourself first; this never does it for
        you.
    eq_data : array_like
        Same as `ep_data` above, for the Eq axis.
    norm_epsrel : float or None
        Relative convergence tolerance for the normalization integral's
        doubling-verified quadrature (see Ppq_region_NR's doc comment in
        src/Ppq_fort_m.f90) -- unrelated to the size of ep_data/eq_data,
        hence the norm_ prefix.  Required for any band without a table.
    norm_epsabs : float or None
        Same as `norm_epsrel` above, but the absolute-tolerance
        counterpart.
    Ppq_table_NR : path, normgrid.NormInterpolator, or None
        Precomputed normalization table for the NR band (built by
        python/cli/normgrid.py for exactly this region), or a name registered in
        python/cli/table_registry.json.  If given, Ppq_integral_NR
        interpolates it instead of running the quadrature.  The table
        records which PErecoil spectrum it was built with (normgrid's
        `perecoil`); construction raises ValueError if that doesn't
        match this band's own PErecoil_fit_NR (or its absence), rather
        than silently normalizing a fitted-spectrum density with a
        closed-form integral or vice versa
        (adr/0002-normalization-tables-record-perecoil.md).
    Ppq_table_ER : path, normgrid.NormInterpolator, or None
        Same as `Ppq_table_NR` above, for the ER band.
    PErecoil_fit_NR : erecoil_fit.PErecoilFit
        Required, no default: the true-recoil-energy spectrum for that
        band, same as every other physics parameter here (e.g. k/Z are
        still required for an ER-only fit) -- pass
        erecoil_fit.CF252_BIEXPONENTIAL_NR/_ER explicitly for the
        library's own closed form, not by leaving this out
        (adr/0011-recoil-spectrum-always-explicit.md: "nobody chooses the
        closed form; it's what you get by saying nothing" was the bug this
        closes). For real calibration data, a sum of exponentials plus a
        constant fit to it with erecoil_fit.fit_sum_of_exponentials --
        never a table (erecoil_table.py, which stays the right tool for
        simulation and for checking a fit against the real data it
        summarizes, just not for this): adr/0012-perecoil-handles-
        register-a-fit-not-a-table.md found that even a noise-free table
        makes the quadrature's region integral untrustworthy in part of
        the parameter space, which this family is immune to by
        construction (globally smooth, no local structure at any scale,
        the same property the closed form has -- CF252_BIEXPONENTIAL_NR/ER
        are ordinary instances of it, registering one costs nothing extra).
        If the fit's own metadata says a band, it must match this
        keyword's band. Registered once, at construction, into a handle
        this instance stores and passes explicitly on every call after
        that (adr/0003-per-instance-perecoil-tables.md) -- not ambient
        state, so a second Ppq_compiled or _Ppq_fort_bindings.Ppq_densities,
        with or without the same PErecoil_fit_NR/ER, coexists fine in the
        same process, including evaluated alternately (a joint Cf + Ba
        fit, say). Named PErecoil_FIT_NR/ER, not the bare PErecoil_NR/ER
        event_generator.generate_events() takes -- deliberately: that
        asymmetry in the name itself signals the asymmetry in what's
        accepted. generate_events() can sample from either a PErecoilFit
        or an erecoil_table.PErecoilTable (sampling has no precision-floor
        issue); this constructor never can, for the adr/0012 reason above.
        A single bare name on both would wrongly imply they take the same
        thing.
    PErecoil_fit_ER : erecoil_fit.PErecoilFit
        Same as `PErecoil_fit_NR` above, for the ER band.
    prior_bounds : dict or None
        The MCMC prior's hard bounds, {param: (lo, hi)} for k (NR), V, p0,
        p10, q0, q10 (Z/eps may be given as their fixed values), flat --
        same convention as generate_events()'s F0_NR/F0_ER keyword
        arguments, since F0 is the one parameter that genuinely differs
        per band:
            {"V": (2.7, 3.3), ..., "k": (0.13, 0.22),
             "F0_NR": (1e-5, 1), "F0_ER": (0.01, 0.4)}
        Checked against every table given, assuming the prior also enforces
        p10 >= p0 and q10 >= q0; raises normgrid.PriorNotCoveredError if it
        reaches outside one.
    n_workers : int or None
        Python threads used for large batched Ppq_vector_NR/Ppq_vector_ER
        calls, on top of the library's own OpenMP threads (OMP_NUM_THREADS).
        Default 1: OpenMP alone is the efficient choice for an ifx or flang
        build (adr/0005-openmp-is-the-thread-layer.md); pass more only for
        a gfortran build, which has no OpenMP parallelism (`do concurrent`
        runs serially there -- see "Building from source"), with
        OMP_NUM_THREADS=1. None means os.cpu_count(), for callers who opt
        in. See goodness_of_fit.make_Ppq_densities_NR.
    """

    def __init__(self, ep_range, eq_range, ep_data, eq_data, *,
                 PErecoil_fit_NR, PErecoil_fit_ER,
                 norm_epsrel=None, norm_epsabs=None,
                 Ppq_table_NR=None, Ppq_table_ER=None, prior_bounds=None,
                 n_workers=1):
        warn_if_built_inside_mp_worker("Ppq_compiled")
        # A table only ever replaces the normalization integral, never the
        # per-event PDF evaluation (_Ppq_densities_NR/_Ppq_densities_ER always need
        # Ppq_vector_NR/Ppq_vector_ER) -- so every Ppq_compiled needs the compiled
        # library eventually. Load it now and raise here, with the clear
        # LD_LIBRARY_PATH message from _load_library(), rather than
        # succeeding silently and failing on the first likelihood call
        # deep into a fit or MCMC run.
        _fort_version()
        self.ep_min, self.ep_max = ep_range
        self.eq_min, self.eq_max = eq_range
        self.ep_data = np.ascontiguousarray(np.asarray(ep_data, dtype=np.float64))
        self.eq_data = np.ascontiguousarray(np.asarray(eq_data, dtype=np.float64))
        self._check_region(ep_range, eq_range)
        self.norm_epsrel = norm_epsrel
        self.norm_epsabs = norm_epsabs
        self.n_workers = n_workers
        # adr/0008 item 3: ep_data/eq_data are fixed for this instance's
        # lifetime, so the cost ordering and thread pool _Ppq_densities_NR/ER
        # need (when n_workers > 1) are paid once here, not on every
        # likelihood evaluation. Never explicitly shut down: this pool's
        # lifetime matches the instance's, and its worker threads don't
        # block process exit.
        self._density_chunks = None
        self._density_pool = None
        if self.n_workers > 1 and self.ep_data.size > 16:
            self._density_chunks = cost_sorted_chunks(self.ep_data, self.eq_data, self.n_workers)
            self._density_pool = ThreadPoolExecutor(max_workers=self.n_workers)
        self.Ppq_table_NR = self._load_table(Ppq_table_NR, "NR")
        self.Ppq_table_ER = self._load_table(Ppq_table_ER, "ER")
        self._check_windows((self.ep_min, self.ep_max), (self.eq_min, self.eq_max), prior_bounds)
        self.PErecoil_fit_NR, self.nr_table_handle = _load_erecoil_fit(PErecoil_fit_NR, "NR")
        self.PErecoil_fit_ER, self.er_table_handle = _load_erecoil_fit(PErecoil_fit_ER, "ER")
        self._check_perecoil("NR", self.Ppq_table_NR, self.PErecoil_fit_NR)
        self._check_perecoil("ER", self.Ppq_table_ER, self.PErecoil_fit_ER)
        if prior_bounds is not None:
            if not self._tables():
                raise ValueError("prior_bounds is checked against the tables; no table was given")
            for t in self._tables():
                t.check_prior(self._band_view(prior_bounds, t.band))

    def _tables(self):
        return [t for t in (self.Ppq_table_NR, self.Ppq_table_ER) if t is not None]

    def __reduce__(self):
        """Never called directly -- pickle calls this automatically whenever
        something tries to serialize this object, which is exactly what a
        multiprocessing/MPI pool does to every argument it sends to a
        worker. Overridden to fail loudly instead of silently succeeding
        (adr/0008 item 1): Ppq_compiled holds the dataset and normalization
        tables, so passing it (or a bound method, or anything with it in
        args=) to a pool would pickle and ship all of that with every
        single walker evaluation -- the documented pattern (docs/mcmc.md,
        "Running in parallel") builds one per worker process instead, and
        pools only theta."""
        raise TypeError(
            "Ppq_compiled holds the dataset and tables; don't pass it to a pool. "
            "Build one per worker process (initializer / every MPI rank), and give "
            "the pool a module-level function of theta only. "
            "See docs/mcmc.md, \"Running in parallel\".")

    def _check_region(self, ep_range, eq_range):
        """Raise ValueError (adr/0004) unless every (ep, eq) event is finite
        and inside ep_range x eq_range -- the box the density is normalized
        over, so an event outside it has no meaningful "normalized density"
        at all, and including it would bias a likelihood with no visible
        sign. Closed edges: a value exactly at ep_min/ep_max/eq_min/eq_max
        is accepted (the density is defined there) -- a loader that cuts
        with strict inequalities stays valid. Never cuts the data itself:
        silently dropping events would change the dataset behind the
        caller's back."""
        ep, eq = self.ep_data, self.eq_data
        problems = []
        ep_finite, eq_finite = np.isfinite(ep), np.isfinite(eq)
        if not np.all(ep_finite):
            problems.append(f"{int(np.sum(~ep_finite))} of {ep.size} ep_data value(s) are not finite")
        if not np.all(eq_finite):
            problems.append(f"{int(np.sum(~eq_finite))} of {eq.size} eq_data value(s) are not finite")
        finite = ep_finite & eq_finite
        for axis, data, bound, label, cmp, extreme in (
                ("ep", ep, self.ep_min, "below ep_min", np.less, np.min),
                ("ep", ep, self.ep_max, "above ep_max", np.greater, np.max),
                ("eq", eq, self.eq_min, "below eq_min", np.less, np.min),
                ("eq", eq, self.eq_max, "above eq_max", np.greater, np.max)):
            bad = finite & cmp(data, bound)
            n = int(np.sum(bad))
            if n:
                problems.append(f"{n} of {data.size} {axis} value(s) are {label} ({bound!r}); "
                                 f"most extreme: {float(extreme(data[bad]))!r}")
        if problems:
            raise ValueError(
                "Ppq_compiled: data is not entirely inside ep_range x eq_range, so its "
                "\"normalized density\" there would be a finite number with no meaning "
                "(adr/0004-reject-data-outside-region.md) -- " + "; ".join(problems) +
                ". Cut the data to the region first, e.g. "
                "inside = (ep_data >= ep_min) & (ep_data <= ep_max) & "
                "(eq_data >= eq_min) & (eq_data <= eq_max).")

    @staticmethod
    def _check_perecoil(band, norm_table, perecoil_fit):
        """Raise ValueError unless norm_table's recorded `perecoil`
        (adr/0002-normalization-tables-record-perecoil.md,
        adr/0012-perecoil-handles-register-a-fit-not-a-table.md) matches
        the PErecoil_fit_NR/ER this instance was actually given --
        otherwise the normalization integral and the density it divides
        would use different Erecoil spectra, with no error. Only `sha256`
        is compared for a "fit" kind (not detector/source), so a fit
        rebuilt with identical final coefficients still matches, and one
        with genuinely different coefficients correctly doesn't. No-op if
        norm_table is None (no table for this band -> the quadrature
        path, which always uses whatever PErecoil_fit_NR/ER this instance
        was given)."""
        if norm_table is None:
            return
        given = ({"kind": "closed_form"} if perecoil_fit is None
                 else perecoil_fit.perecoil_identity())
        recorded = norm_table.perecoil
        matches = (given["kind"] == recorded["kind"]
                   and (given["kind"] != "fit" or given["sha256"] == recorded["sha256"]))
        if not matches:
            raise ValueError(
                f"Ppq_table_{band}'s normalization was built with perecoil={recorded!r}, but this "
                f"Ppq_compiled was given PErecoil_fit_{band}'s perecoil={given!r} -- they must "
                "match, or the normalization integral and the density it divides would use "
                "different Erecoil spectra, silently (adr/0002-normalization-tables-record-"
                "perecoil.md). Pass the matching PErecoil_fit_NR/ER, or a normalization table "
                "built for this one.")

    @staticmethod
    def _band_view(d, band):
        """d with F0_NR/F0_ER resolved to this band's bare F0 (whichever is
        missing is simply dropped, same as the other band's F0); k dropped
        for ER."""
        v = {p: x for p, x in d.items() if p not in ("F0_NR", "F0_ER")}
        f0_key = f"F0_{band}"
        if f0_key in d:
            v["F0"] = d[f0_key]
        if band == "ER":
            v.pop("k", None)
        return v

    @staticmethod
    def _resolve_params(params, kwargs, band, required):
        """adr/0006: the density/integral methods below accept either a
        single flat params dict (band-suffixed F0_NR/F0_ER, like
        prior_bounds/check_points -- resolved via _band_view, extra keys
        including analysis-only ones like a mixture fraction are ignored)
        or this band's own keywords (unchanged) -- not both. A missing
        required key raises KeyError naming it, either way; a bare "F0" in
        the flat dict is rejected as ambiguous (which band is it for?)."""
        if params is not None:
            if kwargs:
                raise TypeError("pass either a single flat params dict or keyword arguments, not both")
            if "F0" in params:
                raise ValueError('a bare "F0" key in the flat params dict is ambiguous -- '
                                  "use F0_NR/F0_ER instead")
            resolved = Ppq_compiled._band_view(params, band)
            missing = [p for p in required if p not in resolved]
            if missing:
                raise KeyError(f"flat params dict is missing required key(s) for the {band} "
                                f"band: {missing}")
            return {p: resolved[p] for p in required}
        extra = set(kwargs) - set(required)
        if extra:
            raise TypeError(f"unexpected keyword argument(s) for the {band} band: {sorted(extra)}")
        missing = [p for p in required if p not in kwargs]
        if missing:
            raise KeyError(f"missing required keyword argument(s) for the {band} band: {missing}")
        return kwargs

    def check_points(self, points):
        """Check a set of points against every table's own coverage.

        Parameters
        ----------
        points : dict
            {param: array}, laid out like `prior_bounds` (flat, F0_NR/
            F0_ER instead of a bare F0) -- e.g. the starting walker
            positions.

        Raises
        ------
        normgrid.PriorNotCoveredError
            Unless every point is inside every table given.
        """
        for t in self._tables():
            t.check_points(self._band_view(points, t.band))

    def table_bounds(self):
        """A single flat prior box every given table covers.

        Returns
        -------
        dict
            {param: (lo, hi)}, same shape as `prior_bounds` -- pass
            straight back in as ``prior_bounds=table_bounds()``, no
            reshaping needed. F0_NR/F0_ER are each band's own box; a
            parameter the bands share (V, p0, p10, q0, q10) is
            intersected across every table given.

        Raises
        ------
        ValueError
            If no table was given, or if two tables' boxes for a shared
            parameter don't overlap at all.
        """
        tables = self._tables()
        if not tables:
            raise ValueError("no table was given")
        out = {}
        for t in tables:
            tb = t.table_bounds()                  # bare {param: (lo, hi)} for this band
            out[f"F0_{t.band}"] = tb["F0"]
            if t.band == "NR":
                out["k"] = tb["k"]
            for p in ("V", "p0", "p10", "q0", "q10"):
                lo, hi = tb[p]
                if p in out:
                    prev_lo, prev_hi = out[p]
                    lo, hi = max(lo, prev_lo), min(hi, prev_hi)
                    if lo > hi:
                        raise ValueError(f"{p}: NR/ER table boxes don't overlap "
                                         f"({(prev_lo, prev_hi)} vs {tb[p]})")
                out[p] = (lo, hi)
        return out

    def _load_table(self, table, band):
        if table is None:
            return None
        sys.path.insert(0, _CLI_DIR)
        import normgrid
        if not isinstance(table, normgrid.NormInterpolator):
            if not os.path.exists(str(table)):
                import normtables
                table = normtables.fetch(table)
            table = normgrid.NormInterpolator.from_hdf5(table)
        if table.band != band:
            raise ValueError(f"table is for the {table.band} band, expected {band}")
        return table

    def _check_windows(self, ep_range, eq_range, prior_bounds):
        """Raise one WindowMismatchError listing every table (NR, ER) built
        for a different fit window than requested, not just the first --
        otherwise the user fixes NR, reruns, and only then learns ER was
        wrong too. Folds prior_bounds into each table's own rebuild hint
        when given, so one rebuild command covers both the window and the
        prior for that band."""
        sys.path.insert(0, _CLI_DIR)
        import normgrid
        bad = [(band, t) for band, t in (("NR", self.Ppq_table_NR), ("ER", self.Ppq_table_ER))
               if t is not None and not t.window_matches(ep_range, eq_range)]
        if not bad:
            return

        def need_for(band, t):
            if prior_bounds is None:
                return None
            try:
                return t.required_box(self._band_view(prior_bounds, band))
            except Exception:
                return None

        if len(bad) == 1:
            band, t = bad[0]
            t.check_window(ep_range, eq_range, need=need_for(band, t))
            return
        lines = []
        for band, t in bad:
            cmd = t.rebuild_command(need_for(band, t), ep_range=ep_range, eq_range=eq_range)
            lines.append(f"{band} table {t.source or '(in memory)'}:\n"
                         f"    table:     ep_range={tuple(t.ep_range)}, eq_range={tuple(t.eq_range)}\n"
                         f"    requested: ep_range={tuple(ep_range)}, eq_range={tuple(eq_range)}\n"
                         f"    rebuild: {cmd}")
        msg = (f"{len(bad)} tables were built for a different fit window than requested:\n  "
              + "\n  ".join(lines))
        _, t0 = bad[0]
        raise normgrid.WindowMismatchError(msg, table_window=(tuple(t0.ep_range), tuple(t0.eq_range)),
                                           requested_window=(tuple(ep_range), tuple(eq_range)), source=t0.source)

    def _quadrature_tolerances(self):
        if self.norm_epsrel is None or self.norm_epsabs is None:
            raise ValueError("norm_epsrel and norm_epsabs are required to compute a normalization "
                             "integral without a precomputed table")
        return dict(epsrel=self.norm_epsrel, epsabs=self.norm_epsabs)

    # ---- NR (Ppq_NR) band ----

    _NR_PARAMS = ("k", "Z", "F0", "eps", "V", "p0", "p10", "q0", "q10")

    def Ppq_integral_NR(self, params=None, **kwargs):
        """Normalization: integral of Ppq_NR over this region.

        Parameters
        ----------
        params : dict, optional
            The flat params dict (adr/0006, F0_NR/F0_ER) -- or pass this
            band's own keywords (`k, Z, F0, eps, V, p0, p10, q0, q10`)
            directly as `**kwargs` instead. Not both.
        **kwargs
            This band's own keywords, if `params` isn't given.

        Returns
        -------
        float
        """
        p = self._resolve_params(params, kwargs, "NR", self._NR_PARAMS)
        if self.Ppq_table_NR is not None:
            return self.Ppq_table_NR(**p)
        return Ppq_region_NR(self.ep_min, self.ep_max, self.eq_min, self.eq_max,
                            **self._quadrature_tolerances(), **p,
                            table_handle=self.nr_table_handle)

    def _Ppq_densities_NR(self, *, k, Z, F0, eps, V, p0, p10, q0, q10):
        """The full-plane density (see goodness_of_fit.make_Ppq_densities_NR) at the bound
        dataset, not yet renormalized to this region. Private: nothing
        outside Ppq_normalized_densities_NR needs this on its own -- a
        fit/MCMC always divides by Ppq_integral_NR(...), never uses this
        alone."""
        pdf_func = make_Ppq_densities_NR(k=k, Z=Z, F0=F0, eps=eps, V=V, p0=p0, p10=p10,
                                               q0=q0, q10=q10, table_handle=self.nr_table_handle,
                                               n_workers=self.n_workers,
                                               _chunks=self._density_chunks, _pool=self._density_pool)
        return pdf_func(self.ep_data, self.eq_data)

    def Ppq_normalized_densities_NR(self, params=None, **kwargs):
        """The NR likelihood at the bound dataset: density / Ppq_integral_NR.

        Parameters
        ----------
        params : dict, optional
            The flat params dict (adr/0006) -- or pass this band's own
            keywords directly as `**kwargs` instead. Not both.
        **kwargs
            This band's own keywords, if `params` isn't given.

        Returns
        -------
        ndarray
            One normalized density value per `(ep_data, eq_data)` event.
        """
        p = self._resolve_params(params, kwargs, "NR", self._NR_PARAMS)
        return self._Ppq_densities_NR(**p) / self.Ppq_integral_NR(**p)

    # ---- ER (Ppq_ER) band ----

    _ER_PARAMS = ("F0", "eps", "V", "p0", "p10", "q0", "q10")

    def Ppq_integral_ER(self, params=None, **kwargs):
        """Normalization: integral of Ppq_ER over this region.

        Parameters
        ----------
        params : dict, optional
            The flat params dict (adr/0006, F0_NR/F0_ER) -- or pass this
            band's own keywords (`F0, eps, V, p0, p10, q0, q10`) directly
            as `**kwargs` instead. Not both.
        **kwargs
            This band's own keywords, if `params` isn't given.

        Returns
        -------
        float
        """
        p = self._resolve_params(params, kwargs, "ER", self._ER_PARAMS)
        if self.Ppq_table_ER is not None:
            return self.Ppq_table_ER(**p)
        return Ppq_region_ER(self.ep_min, self.ep_max, self.eq_min, self.eq_max,
                            **self._quadrature_tolerances(), **p,
                            table_handle=self.er_table_handle)

    def _Ppq_densities_ER(self, *, F0, eps, V, p0, p10, q0, q10):
        """The full-plane density (see goodness_of_fit.make_Ppq_densities_ER) at the bound
        dataset, not yet renormalized to this region. Private: nothing
        outside Ppq_normalized_densities_ER needs this on its own -- a
        fit/MCMC always divides by Ppq_integral_ER(...), never uses this
        alone."""
        pdf_func = make_Ppq_densities_ER(F0=F0, eps=eps, V=V, p0=p0, p10=p10,
                                               q0=q0, q10=q10, table_handle=self.er_table_handle,
                                               n_workers=self.n_workers,
                                               _chunks=self._density_chunks, _pool=self._density_pool)
        return pdf_func(self.ep_data, self.eq_data)

    def Ppq_normalized_densities_ER(self, params=None, **kwargs):
        """The ER likelihood at the bound dataset: density / Ppq_integral_ER.

        Parameters
        ----------
        params : dict, optional
            The flat params dict (adr/0006) -- or pass this band's own
            keywords directly as `**kwargs` instead. Not both.
        **kwargs
            This band's own keywords, if `params` isn't given.

        Returns
        -------
        ndarray
            One normalized density value per `(ep_data, eq_data)` event.
        """
        p = self._resolve_params(params, kwargs, "ER", self._ER_PARAMS)
        return self._Ppq_densities_ER(**p) / self.Ppq_integral_ER(**p)
