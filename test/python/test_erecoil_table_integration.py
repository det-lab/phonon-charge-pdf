"""
Tests for erecoil_table.PErecoilTable wired into Ppq_py.py's integration path
(pq_given_Erecoil_NR/ER's PErecoil argument, Ppq_inspect_NR/ER's own
PErecoil, and integrate_inspect's erecoil_bounds): a table covering the full
range a point needs should reproduce the closed-form PErecoil_NR/PErecoil_ER
result closely, and a table too narrow for the point being evaluated should
kill the process (normgrid.fatal, adr/0017) rather than silently return a
truncated value.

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

if failures:
    print(f"\n{len(failures)} FAILURE(S): {failures}")
    sys.exit(1)
print("\nAll tests passed.")
