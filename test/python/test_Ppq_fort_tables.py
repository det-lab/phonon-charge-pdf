"""
Tests for Ppq_compiled's MCMC setup checks with normalization tables: prior_bounds
(flat, F0_NR/F0_ER for the one band-specific parameter), check_points,
table_bounds, and table names that are neither files nor registered.  Small
in-memory tables stand in for
real ones, so no data files are needed -- but importing Ppq_fort loads the
Fortran library, so run it where that is built (e.g. in the container):

    LD_LIBRARY_PATH=lib python test/python/test_Ppq_fort_tables.py
"""

import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
import normgrid as ng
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


EP_RANGE, EQ_RANGE = (2.5, 350.0), (0.75, 200.0)


def fake_table(band):
    """A 2-node-per-axis table over the band's default box (values are
    irrelevant here; only the box and metadata are checked)."""
    axes = ng.BAND_AXES[band]
    box = ng.default_box(band)
    nodes = {a: ng.chebyshev_lobatto(*box[a], 2) for a in axes}
    return ng.NormInterpolator(axes, nodes, np.ones([2] * len(axes)), band=band,
                               ep_range=EP_RANGE, eq_range=EQ_RANGE,
                               fixed=ng._base_spec("grid", band, EP_RANGE, EQ_RANGE, ng.DEFAULT_FIXED, box, 1e-7, 1e-13,
                                                   {"kind": "closed_form"})["fixed"])


nr, er = fake_table("NR"), fake_table("ER")
make = lambda **kw: Ppq_compiled(EP_RANGE, EQ_RANGE, [10.0], [5.0], Ppq_table_NR=nr, Ppq_table_ER=er, **CF252_KW, **kw)

shared = dict(V=(2.7, 3.3), p0=(0.2 * ng.P0_MEAN, 1.8 * ng.P0_MEAN), p10=(0.3, 0.6),
              q0=(0.2 * ng.Q0_MEAN, 1.8 * ng.Q0_MEAN), q10=(0.2, 0.4))
prior = dict(shared, k=(0.13, 0.22), F0_NR=(1e-5, 1.0), F0_ER=(0.15, 0.3))

make(prior_bounds=prior)
check("design prior with band-specific F0_NR/F0_ER passes both tables", True)

# PriorNotCoveredError's raise sites (check_prior, check_points) call
# fatal() -- os._exit(), not a catchable exception (adr/0017, already
# shipped before this file's own last edit) -- so testing them means a
# subprocess, the same way test_erecoil_table.py/test_erecoil_table_fortran.py
# already test other fatal() call sites. _SETUP re-derives this file's own
# fixtures (fake_table, make, shared, prior) fresh in the child process,
# since objects built in this process (e.g. the in-memory NormInterpolators)
# aren't picklable across a subprocess boundary.
import subprocess

_SETUP = f"""
import sys
sys.path.insert(0, {os.path.join(REPO_ROOT, "python")!r})
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import numpy as np
import normgrid as ng
from Ppq_fort import Ppq_compiled
from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER

CF252_KW = dict(PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)
EP_RANGE, EQ_RANGE = {EP_RANGE!r}, {EQ_RANGE!r}
er_f0_lo, er_f0_hi = ng.default_box("ER")["F0"]

def fake_table(band):
    axes = ng.BAND_AXES[band]
    box = ng.default_box(band)
    nodes = {{a: ng.chebyshev_lobatto(*box[a], 2) for a in axes}}
    return ng.NormInterpolator(axes, nodes, np.ones([2] * len(axes)), band=band,
                               ep_range=EP_RANGE, eq_range=EQ_RANGE,
                               fixed=ng._base_spec("grid", band, EP_RANGE, EQ_RANGE, ng.DEFAULT_FIXED, box, 1e-7, 1e-13,
                                                   {{"kind": "closed_form"}})["fixed"])

nr, er = fake_table("NR"), fake_table("ER")
make = lambda **kw: Ppq_compiled(EP_RANGE, EQ_RANGE, [10.0], [5.0], Ppq_table_NR=nr, Ppq_table_ER=er, **CF252_KW, **kw)

shared = dict(V=(2.7, 3.3), p0=(0.2 * ng.P0_MEAN, 1.8 * ng.P0_MEAN), p10=(0.3, 0.6),
              q0=(0.2 * ng.Q0_MEAN, 1.8 * ng.Q0_MEAN), q10=(0.2, 0.4))
prior = dict(shared, k=(0.13, 0.22), F0_NR=(1e-5, 1.0), F0_ER=(0.15, 0.3))
"""


def _run_fatal_check(trigger_code, timeout=60):
    return subprocess.run([sys.executable, "-c", _SETUP + trigger_code],
                          capture_output=True, text=True, timeout=timeout)


def _check_fatal(name, proc, *required_substrings):
    ok = (proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout
          and "PriorNotCoveredError" in proc.stderr
          and all(s in proc.stderr for s in required_substrings))
    check(name, ok, detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")


proc = _run_fatal_check('make(prior_bounds=dict(prior, F0_ER=(er_f0_lo / 2, 0.3)))\nprint("REACHED_THE_END")\n')
_check_fatal("ER F0 below the ER box fails, naming the ER table (adr/0017)", proc, "ER table", "F0")

proc = _run_fatal_check('make(prior_bounds=dict(prior, V=(2.5, 4.0)))\nprint("REACHED_THE_END")\n')
_check_fatal("shared V too wide fails (adr/0017)", proc, "V: prior reaches")

check("prior_bounds without a table is an error",
      error_of(ValueError, lambda: Ppq_compiled(EP_RANGE, EQ_RANGE, [10.0], [5.0], prior_bounds=prior, **CF252_KW)) is not None)

pdf = make()
tb = pdf.table_bounds()
check("table_bounds: flat dict with F0_NR/F0_ER", "k" in tb and "F0_NR" in tb and "F0_ER" in tb
      and np.allclose(tb["F0_ER"], ng.default_box("ER")["F0"]))
make(prior_bounds=tb)
check("table_bounds used directly as prior_bounds passes (no reshaping)", True)

rng = np.random.default_rng(1)
n = 32
walkers = {p: rng.uniform(*shared[p], n) for p in ("V", "p0")}
# shared["q0"] = (0.2, 1.8) * Q0_MEAN is the *design prior*'s range; the table's
# actual q0 box is narrower (capped at max q10 = 0.4, see table_bounds() above),
# so draw q0 from there directly rather than from shared["q0"] and clamping --
# clamping against q10 doesn't help when the q0 draw itself already exceeds 0.4.
# tb["q0"] is already the NR/ER intersection, so this is inside both tables' boxes.
walkers["q0"] = rng.uniform(*tb["q0"], n)
walkers["p10"] = rng.uniform(0.3, 0.6, n)
walkers["q10"] = np.maximum(rng.uniform(0.2, 0.4, n), walkers["q0"])
walkers["k"] = rng.uniform(0.13, 0.22, n)
walkers["F0_NR"] = rng.uniform(1e-5, 1.0, n)
walkers["F0_ER"] = rng.uniform(0.15, 0.3, n)
pdf.check_points(walkers)
check("walkers inside both tables pass", True)

proc = _run_fatal_check("""
pdf = make()
tb = pdf.table_bounds()
rng = np.random.default_rng(1)
n = 32
walkers = {p: rng.uniform(*shared[p], n) for p in ("V", "p0")}
walkers["q0"] = rng.uniform(*tb["q0"], n)
walkers["p10"] = rng.uniform(0.3, 0.6, n)
walkers["q10"] = np.maximum(rng.uniform(0.2, 0.4, n), walkers["q0"])
walkers["k"] = rng.uniform(0.13, 0.22, n)
walkers["F0_NR"] = rng.uniform(1e-5, 1.0, n)
walkers["F0_ER"] = rng.uniform(0.15, 0.3, n)
walkers["F0_ER"][5] = er_f0_hi + 0.1
pdf.check_points(walkers)
print("REACHED_THE_END")
""")
_check_fatal("one walker outside the ER F0 range fails, naming it (adr/0017)", proc, "1 of 32", "point 5")

msg = error_of(KeyError, lambda: Ppq_compiled(EP_RANGE, EQ_RANGE, [10.0], [5.0], Ppq_table_NR="no_such_table", **CF252_KW))
check("a table that is neither a file nor registered: KeyError", msg is not None and "registered" in msg)

# ---- WindowMismatchError (issue #59): a catchable ValueError (not
# adr/0017's uncatchable kind -- rebuilding is a real fix), checked
# in-process directly, no subprocess needed.
BAD_RANGE = ((4.0, 40.0), (1.0, 30.0))

msg = error_of(ng.WindowMismatchError,
               lambda: Ppq_compiled(*BAD_RANGE, [10.0], [5.0], Ppq_table_NR=nr, **CF252_KW))
check("a single mismatched table raises WindowMismatchError, naming it and a rebuild command",
      msg is not None and "NR table" in msg
      and "sbatch table_building/slurm/build_table.job NR 4 40 1 30" in msg)
check("WindowMismatchError is also a ValueError (an existing except ValueError still catches it)",
      error_of(ValueError, lambda: Ppq_compiled(*BAD_RANGE, [10.0], [5.0], Ppq_table_NR=nr, **CF252_KW)) is not None)

msg2 = error_of(ng.WindowMismatchError,
                lambda: Ppq_compiled(*BAD_RANGE, [10.0], [5.0], Ppq_table_NR=nr, Ppq_table_ER=er, **CF252_KW))
check("both tables mismatched: one error listing both, not just the first", msg2 is not None
      and "NR table" in msg2 and "ER table" in msg2
      and msg2.count("sbatch table_building/slurm/build_table.job") == 2)

msg3 = error_of(ng.WindowMismatchError,
                lambda: Ppq_compiled(*BAD_RANGE, [10.0], [5.0], Ppq_table_NR=nr,
                                     prior_bounds=dict(prior, V=(2.5, 4.0)), **CF252_KW))
check("prior_bounds given too: the rebuild hint folds the prior's required box into BOX=",
      msg3 is not None and "V=2.5:4" in msg3 and "sbatch table_building/slurm/build_table.job NR 4 40 1 30" in msg3)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
