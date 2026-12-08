"""
Tests for python/erecoil_table.py: build a PErecoilTable from an HDF5
fixture table sampled from Ppq_py.PErecoil_NR's own closed-form
biexponential (so a correct PCHIP interpolant + normalization should
reproduce it closely), then check the edge behavior that formula can't
exercise: a query past the table's range kills the process (normgrid.fatal,
adr/0017 -- never extrapolates, and never a catchable exception either),
checked via a subprocess the same way test_erecoil_table_fortran.py already
tests Fortran's own error stop, while a slightly negative Erecoil -- the
one case the
integration/peak-scan machinery is allowed to probe -- still returns 0,
matching PErecoil_NR/PErecoil_ER's own convention. Also checks the HDF5
round trip (save_erecoil_table -> from_hdf5) preserves its detector/band/
provenance metadata. Also checks sample() against the table's own CDF
(deciles, via a chi-square goodness-of-fit test).

Needs h5py. No Fortran needed.

Run from the repository root:  python test/python/test_erecoil_table.py
"""

import os
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
import Ppq_py as ppq
from erecoil_table import PErecoilTable, save_erecoil_table

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def write_exponential_like_fixture(path, pdf_func, erecoil_max, *, detector, band, n=3000):
    """Write an HDF5 fixture sampling pdf_func (PErecoil_NR or PErecoil_ER)
    on [0, erecoil_max] -- a stand-in for a real tabulated spectrum, shaped
    like the current closed form so a correct table pipeline should
    reproduce it. Log-spaced (plus an explicit point at 0): PErecoil_ER's
    fast component decays on a ~0.17 keV scale, orders of magnitude finer
    than erecoil_max, so a linear grid badly under-resolves it near 0 --
    this is a property of the fixture's sampling, not of PErecoilTable
    itself."""
    erecoil = np.concatenate(([0.0], np.geomspace(1.0e-3, erecoil_max, n - 1)))
    counts = pdf_func(erecoil)
    save_erecoil_table(path, erecoil, counts, detector=detector, band=band,
                        calibration_source="synthetic", source_file="(none, sampled from Ppq_py)",
                        provenance="synthetic fixture, sampled from Ppq_py's own formula")


tmp_dir = tempfile.mkdtemp()
nr_path = os.path.join(tmp_dir, "TEST_NR.h5")
er_path = os.path.join(tmp_dir, "TEST_ER.h5")
write_exponential_like_fixture(nr_path, ppq.PErecoil_NR, erecoil_max=200.0, detector="TEST", band="NR")
write_exponential_like_fixture(er_path, ppq.PErecoil_ER, erecoil_max=2000.0, detector="TEST", band="ER")

# ---- HDF5 round trip: metadata preserved ----

p_nr = PErecoilTable.from_hdf5(nr_path)
p_er = PErecoilTable.from_hdf5(er_path)

check("from_hdf5: detector round-trips", p_nr.detector == "TEST")
check("from_hdf5: band round-trips", p_nr.band == "NR")
check("from_hdf5: calibration_source round-trips", p_nr.calibration_source == "synthetic")
check("from_hdf5: source_file round-trips", p_nr.source_file == "(none, sampled from Ppq_py)")
check("from_hdf5: provenance round-trips", "synthetic fixture" in p_nr.provenance)
check("from_hdf5: source is the file path", p_nr.source == nr_path)

# ---- PErecoilTable reproduces PErecoil_NR/PErecoil_ER ----

lo, hi = p_nr.erecoil_range
check("erecoil_range: lo is 0", lo == 0.0, f"lo={lo!r}")
check("erecoil_range: hi matches fixture", np.isclose(hi, 200.0), f"hi={hi!r}")

# PErecoil_NR/ER are already normalized closed forms; the table, built from
# samples of that same closed form, should come out close to it pointwise
# once its own normalization is applied.
probe_points = [0.0, 0.5, 3.0, 10.0, 50.0, 150.0]
for e in probe_points:
    want = float(ppq.PErecoil_NR(e))
    got = p_nr(e)
    check(f"PErecoilTable(NR) matches PErecoil_NR at Erecoil={e}",
          np.isclose(got, want, rtol=5e-3), f"got={got!r} want={want!r}")

probe_points_er = [0.0, 0.1, 1.0, 10.0, 100.0, 1500.0]
for e in probe_points_er:
    want = float(ppq.PErecoil_ER(e))
    got = p_er(e)
    check(f"PErecoilTable(ER) matches PErecoil_ER at Erecoil={e}",
          np.isclose(got, want, rtol=5e-3), f"got={got!r} want={want!r}")

# ---- normalization ----

from scipy.integrate import quad
integral, _ = quad(p_nr, 0.0, hi, limit=200)
check("PErecoilTable(NR) integrates to ~1 over its own range", np.isclose(integral, 1.0, atol=1e-3),
      f"integral={integral!r}")

# ---- sample(): inverse-CDF draws match the table's own CDF ----

rng = np.random.default_rng(1234)
n_sample = 20_000
samples = p_nr.sample(n_sample, rng)
check("sample(): returns the requested count", len(samples) == n_sample)
check("sample(): all draws are finite", np.all(np.isfinite(samples)))
check("sample(): all draws are within erecoil_range", bool(np.all((samples >= lo) & (samples <= hi))))

# Deciles of the table's own CDF (9 interior quad integrals, not one per
# sample): a correct inverse-CDF sampler should put ~10% of draws in each
# decile bin -- checked with a chi-square goodness-of-fit test rather than
# np.isclose on each count, since Poisson scatter at n_sample/10 ~ 2000
# means a single bin landing a bit off is expected, not a bug.
from scipy.optimize import brentq
from scipy.stats import chisquare


def _cdf_nr(x):
    return quad(p_nr, lo, x, limit=200)[0]


decile_edges = ([lo] + [brentq(lambda x, q=q: _cdf_nr(x) - q, lo, hi, xtol=1e-6)
                        for q in np.linspace(0.1, 0.9, 9)] + [hi])
decile_counts, _ = np.histogram(samples, bins=decile_edges)
chi2_stat, chi2_p = chisquare(decile_counts, f_exp=np.full(10, n_sample / 10))
check("sample(): deciles of the table's own CDF are ~uniformly populated",
      chi2_p > 0.01, f"counts={decile_counts.tolist()} chi2_p={chi2_p!r}")

# ---- edge behavior: negative Erecoil is 0 (not an error), past the table raises ----

check("Erecoil < 0 returns 0.0, not an error", p_nr(-0.5) == 0.0)

# OutOfBoxError's raise site in PErecoilTable.__call__ became a fatal() call
# (os._exit(), not a catchable exception, adr/0017) -- testing it means a
# subprocess, the same way test_erecoil_table_fortran.py already tests
# Fortran's own error stop. nr_path still exists on disk (tmp_dir isn't
# cleaned up until the process exits), so the child just re-opens it.
import subprocess


def _run_in_subprocess(code, timeout=60):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


def _eval_in_subprocess(path, erecoil):
    code = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
from erecoil_table import PErecoilTable
p = PErecoilTable.from_hdf5({path!r})
p({erecoil!r})
print("REACHED_THE_END")
"""
    return _run_in_subprocess(code)


proc = _eval_in_subprocess(nr_path, hi + 1.0)
check("Erecoil just past the high edge kills the process (adr/0017)",
     proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
     detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

proc = _eval_in_subprocess(nr_path, 1.0e6)
check("Erecoil far past the high edge kills the process (adr/0017)",
     proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
     detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

check("Erecoil exactly at the edges does not raise",
      not raises(Exception, lambda: (p_nr(lo), p_nr(hi))))

# ---- construction-time validation ----

check("non-increasing erecoil is rejected", raises(ValueError, lambda: PErecoilTable([1.0, 1.0, 2.0], [1.0, 1.0, 1.0])))
check("negative counts are rejected", raises(ValueError, lambda: PErecoilTable([0.0, 1.0, 2.0], [1.0, -1.0, 1.0])))
check("too few points are rejected", raises(ValueError, lambda: PErecoilTable([0.0], [1.0])))
check("save_erecoil_table rejects an unknown band",
      raises(ValueError, lambda: save_erecoil_table(
          os.path.join(tmp_dir, "bad.h5"), [0.0, 1.0], [1.0, 1.0], detector="TEST", band="XX")))

if failures:
    print(f"\n{len(failures)} FAILURE(S): {failures}")
    sys.exit(1)
print("\nAll tests passed.")
