"""phonon_charge_pdf.erecoil_table: a tabulated true-recoil-energy spectrum
(PErecoil), PCHIP-interpolated, from counts at a set of Erecoil values --
for simulation and for checking a fitted spectrum against the real data it
summarizes. NOT used by the compiled Fortran quadrature path (Ppq_compiled,
_Ppq_fort_bindings.Ppq_densities, normgrid.py) -- that takes a smooth,
globally-analytic erecoil_fit.PErecoilFit instead (see that module's own
docstring and adr/0012-perecoil-handles-register-a-fit-not-a-table.md for
why: a table, even noise-free, was found to introduce a parameter-dependent
Gauss-Legendre precision floor the quadrature doesn't have for a smooth fit).

One file format only: HDF5, with detector/band/provenance metadata --
mirrors normgrid.py's own table format (format_version, band, etc.) rather
than a second, parallel bare-numbers text format. h5py is imported lazily
(_h5py() below, only from save_erecoil_table/PErecoilTable.from_hdf5), the
same way normgrid.py's own _h5py() is, so importing this module -- or using
PErecoilTable built from in-memory arrays -- never requires it; that keeps
Ppq_py.py's "pure numpy/scipy, no extra dependency" promise intact even
though this module's one real file format needs h5py to read or write.

Reuses normgrid.OutOfBoxError (python/cli/normgrid.py) rather than inventing a
parallel exception type: same "never extrapolate, raise on a query outside the
table" contract NormInterpolator already uses for the (Ep, Eq) normalization
tables, imported the same lazy way Ppq_fort.py does (so this module, like
Ppq_py.py, has no hard dependency on cli/ or the compiled library at import
time).

Validated against Ppq_py.PErecoil_NR/PErecoil_ER (see
test/python/test_erecoil_table.py). Used in two places: pq_given_Erecoil_NR/ER
and Ppq_inspect_NR/ER (Ppq_py.py, the pure-Python reference implementation)
take a required PErecoil argument (adr/0011 -- a PErecoilTable or
erecoil_fit.PErecoilFit, with a table's scan/integration windows clipped to
erecoil_range first -- see those functions' own docstrings), and
event_generator.generate_events() takes required PErecoil_NR/PErecoil_ER
(a PErecoilTable samples via this module's own sample() method, below; a
PErecoilFit via its own sample(), which delegates here) -- the same
simulated-events path erecoil_fit.check_fit_against_events compares a fit's
own shape against, real events or a synthetic draw from here alike.
"""

import os
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

_PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
_CLI_DIR = os.path.join(_PYTHON_DIR, "cli")

# Table format version: bump this if the HDF5 schema below ever changes
# incompatibly. A file newer than this code understands fails loudly at
# load time instead of being silently misread; there is no migration
# path for an older one either (same convention as normgrid.py's own
# TABLE_FORMAT_VERSION) -- rebuild it instead.
TABLE_FORMAT_VERSION = 1

__all__ = ["PErecoilTable", "save_erecoil_table"]


def _h5py():
    import h5py
    return h5py


def save_erecoil_table(path, erecoil, counts, *, detector, band, calibration_source="",
                       source_file="", provenance=""):
    """Write a PErecoilTable-compatible HDF5 file: erecoil/counts datasets
    plus format_version/detector/band/calibration_source/source_file/
    provenance/created attrs. The one writer for the one file format
    PErecoilTable.from_hdf5 reads -- used by test fixtures and any real
    per-detector extraction script alike, so there is exactly one schema
    to keep in sync, not two.

    detector : str
        Short identifier (e.g. "X17") -- becomes part of this table's own
        metadata, checked against what's expected wherever this is loaded
        for a specific detector/band.
    band : "NR" or "ER"
    calibration_source : str
        What produced the raw events this table was built from (e.g.
        "Cf-252", "Ba-133") -- structured, short, meant to be read back
        programmatically (unlike provenance below). A detector can have
        more than one table for the same band from different calibration
        sources (e.g. a Cf-252-derived and a Ba-133-derived ER table), so
        this -- not just detector/band -- is what keeps them apart; see
        this project's own filename convention,
        erecoil_tables/<detector>_<band>_<short source tag>.h5.
    source_file : str
        The raw input data file this table was built from (e.g.
        "Cf_ptqi_402.csv") -- so a reader can find the original data
        without parsing provenance's free text.
    provenance : str
        Free text: anything else about where this table's numbers came
        from (e.g. an NRFano notebook path/commit, the cut/estimator
        used) -- not checked by this code, but the only place this is
        recorded, so write something a future reader can trace back from.
    """
    h5py = _h5py()
    if band not in ("NR", "ER"):
        raise ValueError(f"band must be 'NR' or 'ER', got {band!r}")
    erecoil = np.asarray(erecoil, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    with h5py.File(path, "w") as f:
        f.create_dataset("erecoil", data=erecoil)
        f.create_dataset("counts", data=counts)
        f.attrs["format_version"] = TABLE_FORMAT_VERSION
        f.attrs["detector"] = detector
        f.attrs["band"] = band
        f.attrs["calibration_source"] = calibration_source
        f.attrs["source_file"] = source_file
        f.attrs["provenance"] = provenance
        f.attrs["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")


class PErecoilTable:
    """A true-recoil-energy PDF built from tabulated (Erecoil, counts).

    Monotone cubic (PCHIP) interpolated between the tabulated points and
    normalized to integrate to 1 over the table's own range. Call with a
    single Erecoil (keV):

        p_erecoil = PErecoilTable.from_hdf5("erecoil_tables/X17_NR.h5")
        p_erecoil(12.3)

    Parameters
    ----------
    erecoil : array_like
        Strictly increasing table of true recoil energies, keV. At least
        2 points.
    counts : array_like
        Non-negative counts/density at each `erecoil` point, same shape.
    detector : str, optional
        Which physical detector this table describes. Not used in evaluation.
    band : str, optional
        Which band ("NR" or "ER") this table describes. Not used in evaluation.
    calibration_source : str, optional
        What calibration data/line this table was derived from. Not
        used in evaluation.
    source_file : str, optional
        Path to the raw data file this table was built from. Not used
        in evaluation.
    provenance : str, optional
        Free-text note on how this table was produced (e.g. which
        script/command built it). Not used in evaluation.
    source : str, optional
        Human-readable label for this table, used in diagnostic/error
        messages (defaults to "(in memory)" if empty). Not used in
        evaluation.

    Notes
    -----
    Erecoil < 0 returns 0 -- matches PErecoil_NR/PErecoil_ER's own convention,
    since the integration/peak-scan machinery that calls this can transiently
    probe just below zero. Any other Erecoil outside the table's own range
    (erecoil_range) raises normgrid.OutOfBoxError rather than ever
    extrapolating: the table's range is data, not a modeling choice, so
    there's nothing honest to extrapolate with. A caller integrating over
    Erecoil (quad, a peak scan) must clip its window to erecoil_range first --
    this never extrapolates to make that unnecessary.
    """

    def __init__(self, erecoil, counts, *, detector="", band="", calibration_source="",
                 source_file="", provenance="", source=""):
        erecoil = np.asarray(erecoil, dtype=float)
        counts = np.asarray(counts, dtype=float)
        if erecoil.ndim != 1 or counts.shape != erecoil.shape:
            raise ValueError("erecoil and counts must be 1-D arrays of the same length")
        if erecoil.size < 2:
            raise ValueError("need at least 2 table points to interpolate")
        if np.any(np.diff(erecoil) <= 0):
            raise ValueError("erecoil must be strictly increasing (sort/dedupe first)")
        if np.any(counts < 0):
            raise ValueError("counts must be non-negative")
        self.detector = detector
        self.band = band
        self.calibration_source = calibration_source
        self.source_file = source_file
        self.provenance = provenance
        self.source = source
        self._lo, self._hi = float(erecoil[0]), float(erecoil[-1])
        self._interp = PchipInterpolator(erecoil, counts, extrapolate=False)
        # The exact integral of the piecewise cubic Hermite spline itself --
        # not scipy.integrate.quad, which can underestimate this badly: its
        # adaptive sampling can miss a feature much narrower than the table's
        # full range (e.g. PErecoil_ER's ~0.17 keV fast component against a
        # multi-hundred-keV table) before it ever decides it has converged.
        raw_norm = float(self._interp.integrate(self._lo, self._hi))
        if not raw_norm > 0:
            raise ValueError(f"table integrates to {raw_norm!r}; cannot normalize")
        self._norm = raw_norm

    @classmethod
    def from_hdf5(cls, path):
        """Build a PErecoilTable from an HDF5 file written by
        `save_erecoil_table`.

        Parameters
        ----------
        path : str or os.PathLike
            Path to the HDF5 file.

        Returns
        -------
        PErecoilTable

        Raises
        ------
        ValueError
            If the file's `format_version` is newer than this code reads.
        """
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            version = f.attrs.get("format_version", 1)
            if version > TABLE_FORMAT_VERSION:
                raise ValueError(f"{path}: table format_version={version}, this code reads "
                                 f"{TABLE_FORMAT_VERSION} or older -- update phonon_charge_pdf")
            erecoil = f["erecoil"][:]
            counts = f["counts"][:]
            detector = str(f.attrs.get("detector", ""))
            band = str(f.attrs.get("band", ""))
            calibration_source = str(f.attrs.get("calibration_source", ""))
            source_file = str(f.attrs.get("source_file", ""))
            provenance = str(f.attrs.get("provenance", ""))
        return cls(erecoil, counts, detector=detector, band=band, calibration_source=calibration_source,
                   source_file=source_file, provenance=provenance, source=str(path))

    @classmethod
    def from_fit(cls, fit, n_grid=2000, *, grid_max=None):
        """Build a PErecoilTable by evaluating a PErecoilFit on a fine grid.

        Evaluates over [valid_min, grid_max] -- by default its own
        [valid_min, valid_max], the exact same trusted region the fit
        itself already enforces on direct calls (OutOfBoxError outside
        it). Lets event_generator.py's sampling draw from the identical
        registered coefficients the Fortran integration path uses
        (fit.fortran_params), rather than a second, independently-
        specified source for "the same" detector/band.

        Parameters
        ----------
        fit : erecoil_fit.PErecoilFit or duck-typed equivalent
            Typically loaded via `erecoil_fit.load_fit`. Duck-typed
            (anything with `__call__`, `valid_min`, `valid_max`,
            `detector`, `band`, `calibration_source`, `source`) -- this
            module takes no import-time dependency on erecoil_fit for it.
        n_grid : int, optional
            Number of grid points. Default 2000.
        grid_max : float, optional
            Override the grid's upper edge to something tighter than
            `valid_max` (never looser -- the fit itself refuses a query
            past `valid_max`). See Notes.

        Returns
        -------
        PErecoilTable

        Notes
        -----
        `PErecoilFit.sample()` uses `grid_max`: `valid_max` can be set far
        past where a fit's density is non-negligible (e.g.
        CF252_BIEXPONENTIAL_NR/ER's erecoil_max=1e5, chosen only so the
        *normalization* integral is accurate -- see their own
        definition's comment), and spreading n_grid points evenly over a
        huge, mostly-empty tail starves the region that is actually
        populated of resolution.

        Log-spaced (geometric), not linear: a sum of exponentials can mix
        decay lengths that differ by orders of magnitude (e.g.
        CF252_BIEXPONENTIAL_ER's 0.17 keV and 279.6 keV terms -- a 1600x
        spread), and no single *linear* grid resolves both a sharp
        near-zero feature and a broad tail at once. Geometric spacing
        gives every decade of Erecoil the same share of n_grid regardless
        of its absolute scale. valid_min itself (usually 0.0, where
        geomspace can't start) is always included as its own first knot;
        the geometric part starts from a small, grid_max-relative epsilon
        rather than a fixed absolute one, so it still makes sense when
        grid_max is tightened by orders of magnitude from valid_max.
        (Linear spacing used to starve the populated region badly enough
        to make the interpolant's own PCHIP slope computation divide by
        zero across the dead stretch -- `overflow encountered in divide`
        -- corrupting the sampled distribution right where the density
        actually lives.)
        """
        lo = fit.valid_min
        hi = fit.valid_max if grid_max is None else min(grid_max, fit.valid_max)
        if lo <= 0:
            eps = hi * 1e-6
            grid = np.concatenate(([lo], np.geomspace(eps, hi, n_grid - 1)))
        else:
            grid = np.geomspace(lo, hi, n_grid)
        density = fit(grid)
        return cls(grid, density, detector=fit.detector, band=fit.band,
                  calibration_source=fit.calibration_source, source=fit.source)

    @classmethod
    def from_function(cls, pdf, erecoil_grid, *, detector="", band="", calibration_source="",
                      source=""):
        """Build a PErecoilTable by evaluating an arbitrary Python callable.

        For a spectrum shape that isn't one of erecoil_fit.py's curated
        families (e.g. a one-off synthetic study), so it's still usable
        anywhere a PErecoilTable is (`generate_events()`, Ppq_py.py's
        `PErecoil` argument) -- just never the compiled quadrature path
        (`Ppq_compiled` only takes a `PErecoilFit`, adr/0012).

        Parameters
        ----------
        pdf : callable
            Any Erecoil -> density function, not necessarily a
            `erecoil_fit.PErecoilFit`.
        erecoil_grid : array_like
            Grid to evaluate `pdf` on. Must be given explicitly (unlike
            `from_fit`, a plain function has no valid_min/valid_max of its
            own to derive one from) and should be fine enough to resolve
            the narrowest feature `pdf` has.
        detector : str, optional
            Which physical detector this table describes. Not used in evaluation.
        band : str, optional
            Which band ("NR" or "ER") this table describes. Not used in evaluation.
        calibration_source : str, optional
            What calibration data/line this table was derived from. Not
            used in evaluation.
        source : str, optional
            Human-readable label for this table, used in diagnostic/error
            messages (defaults to "(in memory)" if empty). Not used in
            evaluation.

        Returns
        -------
        PErecoilTable
        """
        erecoil_grid = np.asarray(erecoil_grid, dtype=float)
        density = np.asarray([pdf(e) for e in erecoil_grid], dtype=float)
        return cls(erecoil_grid, density, detector=detector, band=band,
                  calibration_source=calibration_source, source=source)

    @property
    def erecoil_range(self):
        """The table's own Erecoil range.

        Returns
        -------
        tuple of float
            ``(lo, hi)`` in keV -- what a caller's integration window must
            be clipped to before this is ever called.
        """
        return self._lo, self._hi

    def perecoil_identity(self):
        """This table's identity, for normgrid's `perecoil` provenance tag.

        The table analog of `erecoil_fit.PErecoilFit.perecoil_identity()`
        (adr/0002's `perecoil` provenance tag, extended here per adr/0011
        so `generate_events()` can record a band's spectrum identity the
        same way regardless of whether a `PErecoilFit` or a
        `PErecoilTable` was passed). `sha256` is over the table's own knot
        values (erecoil, counts), the data that actually defines this
        table's density -- not detector/band/source, which are metadata,
        not the spectrum itself.

        Returns
        -------
        dict
            ``kind`` (always ``"table"``), ``detector``, ``band``,
            ``calibration_source``, ``source``, ``erecoil_range``,
            ``sha256``.
        """
        import hashlib
        x = self._interp.x
        counts = self._interp(x)
        h = hashlib.sha256()
        h.update(np.asarray(x, dtype=np.float64).tobytes())
        h.update(np.asarray(counts, dtype=np.float64).tobytes())
        return {"kind": "table", "detector": self.detector, "band": self.band,
               "calibration_source": self.calibration_source, "source": self.source,
               "erecoil_range": self.erecoil_range, "sha256": h.hexdigest()}

    def sample(self, n, rng):
        """Draw Erecoil samples from this table's own normalized density.

        By inverse-CDF sampling against the exact antiderivative of the
        same piecewise-cubic interpolant `__call__` evaluates -- not a
        histogram approximation, and not restricted to the table's own
        breakpoints.

        Parameters
        ----------
        n : int
            Number of draws.
        rng : numpy.random.Generator

        Returns
        -------
        ndarray
            `n` draws of Erecoil, keV.
        """
        antideriv = self._interp.antiderivative()
        x = self._interp.x
        cdf = (antideriv(x) - antideriv(self._lo)) / self._norm
        cdf = np.clip(cdf, 0.0, 1.0)
        cdf[0], cdf[-1] = 0.0, 1.0
        # Flat stretches (zero density) make consecutive cdf values equal,
        # which the inverse's own strictly-increasing-x requirement below
        # can't take -- keep only the first of each run. The dropped knots
        # sit under a zero-density interval anyway, so the inverse CDF
        # never actually needs to resolve a point inside one.
        keep = np.concatenate(([True], np.diff(cdf) > 0))
        inverse_cdf = PchipInterpolator(cdf[keep], x[keep], extrapolate=False)
        return inverse_cdf(rng.random(n))

    def __call__(self, Erecoil):
        """Evaluate the table's interpolated, normalized density.

        Parameters
        ----------
        Erecoil : float
            True recoil energy, keV. Must fall within `erecoil_range`
            (Erecoil < 0 returns 0.0 instead -- see Notes on the class).

        Returns
        -------
        float
            Probability density, 1/keV.

        Raises
        ------
        normgrid.OutOfBoxError
            If Erecoil >= 0 falls outside `erecoil_range`.
        """
        Erecoil = float(Erecoil)
        if Erecoil < 0:
            return 0.0
        sys.path.insert(0, _CLI_DIR)
        from normgrid import OutOfBoxError, fatal
        tol = 1e-12 * (self._hi - self._lo)
        if not (self._lo - tol <= Erecoil <= self._hi + tol):
            fatal(OutOfBoxError(
                f"Erecoil={Erecoil!r} outside the range [{self._lo:.6g}, {self._hi:.6g}] of the "
                f"PErecoil table {self.source or '(in memory)'}\n  The table covers only the "
                "recoil-energy range it was built from, so a query past it means the integration "
                "window wasn't clipped to erecoil_range before quad/the peak scan ran, or a NaN/bug.",
                axis="Erecoil", value=Erecoil, box=(self._lo, self._hi), source=self.source))
        clipped = min(max(Erecoil, self._lo), self._hi)
        return float(self._interp(clipped)) / self._norm
