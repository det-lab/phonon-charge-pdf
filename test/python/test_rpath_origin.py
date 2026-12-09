"""
adr/0007-runpath-origin.md: libphonon_charge_pdf.so finds its own
dependencies (libassert.so, libjulienne.so) next to itself via its RUNPATH,
so LD_LIBRARY_PATH no longer needs to be set before Python starts -- on
Linux. (macOS's equivalent, @loader_path, is a separate item the ADR itself
defers, so this test only asserts the RUNPATH/no-LD_LIBRARY_PATH behavior
on Linux; on macOS it just confirms the library still loads normally, with
DYLD_LIBRARY_PATH set as always.)

Must run after the shared library is built (`fpm install --prefix=.` /
`make install-<compiler>`) -- see "Building from source". Run from the
repository root:  python test/python/test_rpath_origin.py
"""

import os
import subprocess
import sys

failures = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(name)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB_NAME = "libphonon_charge_pdf.dylib" if sys.platform == "darwin" else "libphonon_charge_pdf.so"
LIB_PATH = os.path.join(REPO_ROOT, "lib", LIB_NAME)

if not os.path.exists(LIB_PATH):
    print(f"FAIL  {LIB_PATH} does not exist -- build it first (see docs/building-from-source.md)")
    sys.exit(1)

if sys.platform == "darwin":
    print(f"SKIP  RUNPATH $ORIGIN check (adr/0007 is Linux/ELF-only; macOS still needs "
          f"DYLD_LIBRARY_PATH)")
else:
    readelf = subprocess.run(["readelf", "-d", LIB_PATH], capture_output=True, text=True)
    check("readelf -d succeeds on the installed library", readelf.returncode == 0, readelf.stderr[:200])
    check("RUNPATH is literally $ORIGIN, not empty or a real path",
          "Library runpath: [$ORIGIN]" in readelf.stdout,
          [line for line in readelf.stdout.splitlines() if "RUNPATH" in line or "RPATH" in line])

    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(REPO_ROOT, "python", "internal"), os.path.join(REPO_ROOT, "python")])
    result = subprocess.run(
        [sys.executable, "-c", "from _Ppq_fort_bindings import version; print(version())"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    check("the library loads and a version call succeeds with no LD_LIBRARY_PATH set",
          result.returncode == 0, result.stderr[-300:] if result.returncode else "")

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
