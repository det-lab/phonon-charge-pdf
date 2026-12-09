"""
Tests for adr/0005-openmp-is-the-thread-layer.md:

1. n_workers defaults to 1 (not os.cpu_count() via None) in Ppq_compiled,
   Ppq_densities, and make_Ppq_densities_NR/ER.
2. phonon_charge_pdf.set_threads(n)/get_threads() are thin wrappers over the
   new PpqFort_set_threads/get_threads bind(c) symbols: set_threads(2) makes
   get_threads() report 2.

Needs the compiled Fortran library -- run it where that is built (e.g. in
the container):

    LD_LIBRARY_PATH=lib python test/python/test_adr0005_openmp_threads.py
"""

import inspect
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "internal"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
from Ppq_fort import Ppq_compiled, set_threads, get_threads
from _Ppq_fort_bindings import Ppq_densities, make_Ppq_densities_NR, make_Ppq_densities_ER

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


def default_of(func, param):
    return inspect.signature(func).parameters[param].default


# ---- item 1: n_workers defaults to 1, not None/os.cpu_count() ----

check("Ppq_compiled.__init__ defaults n_workers=1",
      default_of(Ppq_compiled.__init__, "n_workers") == 1)
check("Ppq_densities.__init__ defaults n_workers=1",
      default_of(Ppq_densities.__init__, "n_workers") == 1)
check("make_Ppq_densities_NR defaults n_workers=1",
      default_of(make_Ppq_densities_NR, "n_workers") == 1)
check("make_Ppq_densities_ER defaults n_workers=1",
      default_of(make_Ppq_densities_ER, "n_workers") == 1)

# ---- item 2: set_threads(n) is read back by get_threads() ----

before = get_threads()
check("get_threads() returns a positive int before any set_threads call",
      isinstance(before, int) and before > 0, before)

set_threads(2)
check("set_threads(2); get_threads() == 2", get_threads() == 2, get_threads())

set_threads(1)
check("set_threads(1); get_threads() == 1", get_threads() == 1, get_threads())

# Also reachable as phonon_charge_pdf.set_threads/get_threads (adr/0005's
# exact named API) -- a separate process, against the real installed
# package (not this file's sys.path hack above), so as not to mix the two
# import styles' module-global state (_api, the loaded library handle) in
# one process.
result = subprocess.run(
    [sys.executable, "-c",
     "import phonon_charge_pdf as p\n"
     "assert hasattr(p, 'set_threads') and hasattr(p, 'get_threads')\n"
     "p.set_threads(3)\n"
     "assert p.get_threads() == 3, p.get_threads()\n"
     "print('OK')\n"],
    cwd=REPO_ROOT, capture_output=True, text=True,
    env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(REPO_ROOT, "lib")))
check("phonon_charge_pdf.set_threads/get_threads work via a real package import",
      result.returncode == 0 and "OK" in result.stdout, result.stderr[-300:])

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
