"""
Tests for erecoil_table.PErecoilTable and erecoil_fit.PErecoilFit wired into
Ppq_py.py's integration path (pq_given_Erecoil_NR/ER's PErecoil argument,
Ppq_inspect_NR/ER's own PErecoil, and integrate_inspect's erecoil_bounds): a
table/fit covering the full range a point needs should reproduce the
closed-form PErecoil_NR/PErecoil_ER result closely (a table) or run cleanly
(a fit, whose own shape differs from the closed form), and a table/fit too
narrow for the point being evaluated (erecoil_range, or a fit's valid_min/
valid_max, adr/0016) should kill the process (normgrid.fatal, adr/0017)
rather than silently return a truncated value.

Needs h5py. No Fortran needed.

Run from the repository root:  python test/python/test_erecoil_table_integration.py
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
import Ppq_py as ppq
from erecoil_fit import PErecoilFit
from erecoil_table import PErecoilTable, save_erecoil_table

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def write_exponential_like_fixture(path, pdf_func, erecoil_max, *, band, n=3000):
    """See test_erecoil_table.py's identical helper for why log-spaced."""
    erecoil = np.concatenate(([0.0], np.geomspace(1.0e-3, erecoil_max, n - 1)))
    counts = pdf_func(erecoil)
    save_erecoil_table(path, erecoil, counts, detector="TEST", band=band, provenance="integration test fixture")


tmp_dir = tempfile.mkdtemp()

# Typical CDMS-like parameters, matching test_PpqFort.py's values.
PARAMS = dict(k=0.18, Z=32.0, F0=0.122, eps=3e-3, V=3.0,
              p0=0.06421907, p10=0.48998486, q0=0.06421907, q10=0.48998486)
Ep, Eq = 30.0, 10.0
ERECOIL_STEP = 0.05

# ---- NR: a table covering the band's real support reproduces the closed form ----

nr_full_path = os.path.join(tmp_dir, "erecoil_table_NR_full.h5")
write_exponential_like_fixture(nr_full_path, ppq.PErecoil_NR, erecoil_max=200.0, band="NR")
p_nr_full = PErecoilTable.from_hdf5(nr_full_path)

baseline = ppq.Ppq_inspect_NR(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=ppq.PErecoil_NR, **PARAMS)["value"]
tabulated = ppq.Ppq_inspect_NR(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=p_nr_full, **PARAMS)["value"]
check("Ppq_inspect_NR with a full-range table matches the closed form",
      np.isclose(tabulated, baseline, rtol=1e-2),
      f"baseline={baseline!r} tabulated={tabulated!r}")

# ---- NR: a table too narrow for this (Ep, Eq) raises, instead of truncating silently ----

nr_narrow_path = os.path.join(tmp_dir, "erecoil_table_NR_narrow.h5")
write_exponential_like_fixture(nr_narrow_path, ppq.PErecoil_NR, erecoil_max=2.0, band="NR")
p_nr_narrow = PErecoilTable.from_hdf5(nr_narrow_path)

# OutOfBoxError's raise site (inside Ppq_py.py's Ppq_inspect_NR/ER) became a
# fatal() call (os._exit(), not a catchable exception, adr/0017) -- testing
# it means a subprocess, the same way test_erecoil_table_fortran.py already
# tests Fortran's own error stop. The narrow-table HDF5 fixtures still exist
# on disk (tmp_dir isn't cleaned up until this process exits).


def _run_in_subprocess(code, timeout=60):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


_NR_NARROW_SCRIPT = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import Ppq_py as ppq
from erecoil_table import PErecoilTable
p_nr_narrow = PErecoilTable.from_hdf5({nr_narrow_path!r})
ppq.Ppq_inspect_NR({Ep!r}, {Eq!r}, erecoil_step={ERECOIL_STEP!r}, PErecoil=p_nr_narrow, **{PARAMS!r})
print("REACHED_THE_END")
"""

proc = _run_in_subprocess(_NR_NARROW_SCRIPT)
check("Ppq_inspect_NR with a too-narrow table kills the process (adr/0017)",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
      f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

# ---- ER: same two checks ----

ER_PARAMS = dict(F0=0.122, eps=3e-3, V=3.0,
                  p0=0.06421907, p10=0.48998486, q0=0.06421907, q10=0.48998486)

er_full_path = os.path.join(tmp_dir, "erecoil_table_ER_full.h5")
write_exponential_like_fixture(er_full_path, ppq.PErecoil_ER, erecoil_max=2000.0, band="ER")
p_er_full = PErecoilTable.from_hdf5(er_full_path)

baseline_er = ppq.Ppq_inspect_ER(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=ppq.PErecoil_ER, **ER_PARAMS)["value"]
tabulated_er = ppq.Ppq_inspect_ER(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=p_er_full, **ER_PARAMS)["value"]
check("Ppq_inspect_ER with a full-range table matches the closed form",
      np.isclose(tabulated_er, baseline_er, rtol=1e-2),
      f"baseline={baseline_er!r} tabulated={tabulated_er!r}")

er_narrow_path = os.path.join(tmp_dir, "erecoil_table_ER_narrow.h5")
write_exponential_like_fixture(er_narrow_path, ppq.PErecoil_ER, erecoil_max=2.0, band="ER")
p_er_narrow = PErecoilTable.from_hdf5(er_narrow_path)

_ER_NARROW_SCRIPT = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import Ppq_py as ppq
from erecoil_table import PErecoilTable
p_er_narrow = PErecoilTable.from_hdf5({er_narrow_path!r})
ppq.Ppq_inspect_ER({Ep!r}, {Eq!r}, erecoil_step={ERECOIL_STEP!r}, PErecoil=p_er_narrow, **{ER_PARAMS!r})
print("REACHED_THE_END")
"""

proc = _run_in_subprocess(_ER_NARROW_SCRIPT)
check("Ppq_inspect_ER with a too-narrow table kills the process (adr/0017)",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
      f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

# ---- PErecoilFit's valid_min/valid_max (adr/0016), not just a table's
# erecoil_range: Ppq_inspect_NR/ER must clip to it the same way ----
#
# (Ep, Eq) = (30, 10)'s own resolution-driven Erecoil peak lands at
# ~25.3 keV for NR, ~14.3 keV for ER (PARAMS/ER_PARAMS below) -- confirmed
# directly from Ppq_inspect_NR/ER(PErecoil=PErecoil_NR/ER)'s own
# "peaks"[0]["Erecoil_peak"]. A fit whose valid_min sits comfortably below
# that must evaluate cleanly; one whose valid_min sits comfortably above it
# must kill the process (fatal/os._exit, adr/0017) instead of either
# silently evaluating the fit outside its trusted range or crashing on a
# bare, less diagnosable OutOfBoxError from inside the scan.

FIT_A, FIT_B, FIT_C = [0.5, 0.5], [8.0, 25.0], 0.0  # arbitrary but smooth/positive everywhere

fit_nr_full = PErecoilFit(FIT_A, FIT_B, FIT_C, erecoil_max=400.0, detector="TEST", band="NR")
got_fit_nr = ppq.Ppq_inspect_NR(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=fit_nr_full, **PARAMS)["value"]
check("Ppq_inspect_NR with a fit whose valid range comfortably covers the peak runs cleanly",
      np.isfinite(got_fit_nr) and got_fit_nr > 0, f"got={got_fit_nr!r}")

_NR_FIT_NARROW_SCRIPT = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import Ppq_py as ppq
from erecoil_fit import PErecoilFit
fit = PErecoilFit({FIT_A!r}, {FIT_B!r}, {FIT_C!r}, erecoil_max=400.0, detector="TEST", band="NR",
                  valid_min=50.0, valid_max=400.0)
ppq.Ppq_inspect_NR({Ep!r}, {Eq!r}, erecoil_step={ERECOIL_STEP!r}, PErecoil=fit, **{PARAMS!r})
print("REACHED_THE_END")
"""

proc = _run_in_subprocess(_NR_FIT_NARROW_SCRIPT)
check("Ppq_inspect_NR with a fit whose valid_min sits above the peak kills the process (adr/0017)",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
      f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

fit_er_full = PErecoilFit(FIT_A, FIT_B, FIT_C, erecoil_max=400.0, detector="TEST", band="ER")
got_fit_er = ppq.Ppq_inspect_ER(Ep, Eq, erecoil_step=ERECOIL_STEP, PErecoil=fit_er_full, **ER_PARAMS)["value"]
check("Ppq_inspect_ER with a fit whose valid range comfortably covers the peak runs cleanly",
      np.isfinite(got_fit_er) and got_fit_er > 0, f"got={got_fit_er!r}")

_ER_FIT_NARROW_SCRIPT = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import Ppq_py as ppq
from erecoil_fit import PErecoilFit
fit = PErecoilFit({FIT_A!r}, {FIT_B!r}, {FIT_C!r}, erecoil_max=400.0, detector="TEST", band="ER",
                  valid_min=30.0, valid_max=400.0)
ppq.Ppq_inspect_ER({Ep!r}, {Eq!r}, erecoil_step={ERECOIL_STEP!r}, PErecoil=fit, **{ER_PARAMS!r})
print("REACHED_THE_END")
"""

proc = _run_in_subprocess(_ER_FIT_NARROW_SCRIPT)
check("Ppq_inspect_ER with a fit whose valid_min sits above the peak kills the process (adr/0017)",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
      f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")

if failures:
    print(f"\n{len(failures)} FAILURE(S): {failures}")
    sys.exit(1)
print("\nAll tests passed.")
