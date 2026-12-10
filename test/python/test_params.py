"""
Tests for python/params.py's load_params/save_params -- adr/0023. No Fortran,
no phonon_charge_pdf import needed: this module only touches TOML and a
plain dict, so these tests exercise it directly, the same way
test_erecoil_fit.py exercises erecoil_fit.py standalone.

Run from the repository root:  python test/python/test_params.py
"""

import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
import params as p

EXAMPLE = os.path.join(REPO_ROOT, "python", "params", "example_ba133_calib_line.toml")

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


# load_params on the real, committed example file -- every REQUIRED_KEYS
# entry present, ep_range/eq_range come back as tuples (not TOML's native
# list), ready to pass straight to generate_events(**params).
loaded = p.load_params(EXAMPLE)
check("load_params finds every required key",
      all(key in loaded for key in p.REQUIRED_KEYS))
check("load_params has no extra/typo'd keys beyond REQUIRED_KEYS",
      set(loaded.keys()) == set(p.REQUIRED_KEYS))
check("ep_range comes back as a tuple", isinstance(loaded["ep_range"], tuple),
      f"got {type(loaded['ep_range'])}")
check("ep_range/eq_range values round-trip", loaded["ep_range"] == (2.5, 350.0)
      and loaded["eq_range"] == (0.75, 200.0))
check("a scalar value round-trips", loaded["p10"] == 0.48998486)

# load_params on a file missing required keys: a loud, named ValueError --
# not a KeyError three calls downstream in generate_events/Ppq_compiled.
with tempfile.NamedTemporaryFile(suffix=".toml", mode="w", delete=False) as f:
    f.write("k = 0.18\nZ = 32.0\n")
    incomplete_path = f.name
try:
    raised = False
    try:
        p.load_params(incomplete_path)
    except ValueError as e:
        raised = "F0_NR" in str(e) and "ep_range" in str(e)
    check("load_params rejects an incomplete file by name", raised)
finally:
    os.unlink(incomplete_path)

# save_params enforces the same completeness contract on the way out, and
# round-trips exactly what load_params reads back in.
try:
    import tomli_w  # noqa: F401 -- only to skip this block if it's not installed
    have_tomli_w = True
except ModuleNotFoundError:
    have_tomli_w = False

if have_tomli_w:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "roundtrip.toml")
        p.save_params(loaded, out_path)
        reloaded = p.load_params(out_path)
        check("save_params -> load_params round-trips exactly", reloaded == loaded,
              f"got {reloaded}")

        incomplete = {"k": 0.18}
        raised = False
        try:
            p.save_params(incomplete, os.path.join(tmpdir, "bad.toml"))
        except ValueError as e:
            raised = "F0_NR" in str(e)
        check("save_params refuses an incomplete parameter set", raised)
else:
    print("SKIP  save_params tests (tomli_w not installed; pip install tomli_w or "
          "phonon-charge-pdf[params])")

if failures:
    print(f"\n{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("\nALL PASS")
