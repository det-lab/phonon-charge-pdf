"""
Tests for python/cli/normgrid.py that need no Fortran: node generation, index
<-> coordinate mapping, the physical-parameter mapping (p10 >= p0), the
tensor-Lagrange interpolant (exact for polynomials it can represent, exact at
nodes, never extrapolates), the crash-tolerant resumable worker (using the
cheap NORMGRID_FAKE evaluator), and the HDF5 round trip.  The real
Fortran-backed pipeline is exercised by hand; see the normgrid README section.

Run from the repository root:  python test/python/test_normgrid.py
"""

import itertools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
import normgrid as ng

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


def poly(c, degs):
    """A polynomial with a cross term in every axis, of degree degs[a]."""
    x = [c[a] for a in ng.BAND_AXES["NR"]]
    return (1.0 + 0.5 * x[0] ** degs[0] * x[1] ** degs[1] - 2.0 * x[2] ** degs[2]
            + 0.3 * x[3] ** degs[3] * x[4] ** degs[4] + x[5] ** degs[5] * x[6] ** degs[6])


# ---- nodes ----
n = ng.chebyshev_lobatto(2.0, 6.0, 5)
check("lobatto nodes: endpoints included, ascending", n[0] == 2.0 and n[-1] == 6.0 and np.all(np.diff(n) > 0))
check("lobatto n=1 is the midpoint", ng.chebyshev_lobatto(2.0, 6.0, 1)[0] == 4.0)
check("lobatto n=3 is [lo, mid, hi]", np.allclose(ng.chebyshev_lobatto(0, 1, 3), [0, 0.5, 1]))

# ---- specs / mapping ----
spec = ng.make_grid_spec("NR", dict(k=3, F0=4, V=2, p0=3, dp=2, q0=2, dq=3))
check("grid size", ng.n_points(spec) == 3 * 4 * 2 * 3 * 2 * 2 * 3)
seen = {tuple(sorted(ng.coords_at(spec, i).items())) for i in range(ng.n_points(spec))}
check("every grid index maps to a distinct point", len(seen) == ng.n_points(spec))
c0, c1 = ng.coords_at(spec, 0), ng.coords_at(spec, 1)
check("last axis varies fastest", c0["dq"] != c1["dq"] and all(c0[a] == c1[a] for a in ng.AXES[:-1]))
check("out-of-range index raises", raises(IndexError, lambda: ng.coords_at(spec, ng.n_points(spec))))
check("bad n_nodes rejected", raises(ValueError, lambda: ng.make_grid_spec("NR", dict(k=3))))

ok_p10 = all(ng.physical_params(spec, ng.coords_at(spec, i))["p10"] >= ng.physical_params(spec, ng.coords_at(spec, i))["p0"]
             for i in range(ng.n_points(spec)))
check("grid: p10 >= p0 at every point (rectangular box, no unphysical corners)", ok_p10)
ok_q10 = all(ng.physical_params(spec, ng.coords_at(spec, i))["q10"] >= ng.physical_params(spec, ng.coords_at(spec, i))["q0"]
             for i in range(ng.n_points(spec)))
check("grid: q10 >= q0 at every point", ok_q10)
rs = ng.make_random_spec("NR", 500, seed=7)
ps = [ng.physical_params(rs, ng.coords_at(rs, i)) for i in range(500)]
check("random: p10 within the prior range and >= p0", all(0.3 <= p["p10"] <= 0.6 and p["p10"] >= p["p0"] for p in ps))
check("random: q10 within the prior range and >= q0", all(0.2 <= p["q10"] <= 0.4 and p["q10"] >= p["q0"] for p in ps))
check("random points are reproducible per index", ng.coords_at(rs, 123) == ng.coords_at(rs, 123)
      and ng.coords_at(rs, 123) != ng.coords_at(rs, 124))
er = ng.make_grid_spec("ER", dict(F0=2, V=2, p0=2, dp=2, q0=2, dq=2))
check("ER spec has no k axis and no Z", "k" not in ng.axes_of(er) and "k" not in ng.physical_params(er, ng.coords_at(er, 0))
      and "Z" not in ng.physical_params(er, ng.coords_at(er, 0)))

# ---- interpolant ----
degs = (2, 3, 1, 2, 1, 1, 2)                       # nodes per axis = degree + 1
nodes = {a: ng.chebyshev_lobatto(*ng.DEFAULT_BOX[a], d + 1) for a, d in zip(ng.AXES, degs)}
grid = np.array([poly(dict(zip(ng.AXES, pt)), degs)
                 for pt in itertools.product(*[nodes[a] for a in ng.AXES])]).reshape([d + 1 for d in degs])
table = ng.NormInterpolator(ng.AXES, nodes, grid, band="NR", ep_range=ng.DEFAULT_EP_RANGE,
                            eq_range=ng.DEFAULT_EQ_RANGE, fixed=ng.DEFAULT_FIXED)
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(50):
    c = {a: rng.uniform(*ng.DEFAULT_BOX[a]) for a in ng.AXES}
    val = table(k=c["k"], F0=c["F0"], V=c["V"], p0=c["p0"], p10=c["p0"] + c["dp"], q0=c["q0"], q10=c["q0"] + c["dq"])
    worst = max(worst, abs(val - poly(c, degs)) / abs(poly(c, degs)))
check("interpolant reproduces a representable polynomial exactly", worst < 1e-12, f"worst rel err {worst:.1e}")
node_pt = {a: nodes[a][len(nodes[a]) // 2] for a in ng.AXES}
v = table(k=node_pt["k"], F0=node_pt["F0"], V=node_pt["V"], p0=node_pt["p0"],
          p10=node_pt["p0"] + node_pt["dp"], q0=node_pt["q0"], q10=node_pt["q0"] + node_pt["dq"])
check("exact at a node", abs(v - poly(node_pt, degs)) < 1e-13 * abs(v))
mid = dict(k=0.175, F0=1e-2, V=3.0, p0=0.064, p10=0.5, q0=0.2, q10=0.3)

# ---- check_window / WindowMismatchError (issue #59): same tolerance as
# the inline tuple comparison it replaces (np.allclose, rtol=0, atol=1e-12),
# a catchable ValueError (not adr/0017's uncatchable kind -- rebuilding the
# table is a real fix, not a structural mismatch), named table+windows, and
# a rebuild hint.
check("a matching window passes", table.check_window(table.ep_range, table.eq_range) is None)
check("4 matches 4.0 (atol, not exact equality)",
      table.check_window((float(table.ep_range[0]), table.ep_range[1]), table.eq_range) is None)
bad_ep, bad_eq = (3.0, 85.0), (2.0, 40.0)
exc = None
try:
    table.check_window(bad_ep, bad_eq)
except ng.WindowMismatchError as e:
    exc = e
check("a window mismatch raises WindowMismatchError, which is also a ValueError",
      exc is not None and isinstance(exc, ValueError))
check("WindowMismatchError carries both windows and the table's source",
      exc.table_window == (tuple(table.ep_range), tuple(table.eq_range))
      and exc.requested_window == (tuple(bad_ep), tuple(bad_eq)) and exc.source == table.source)
check("the message names the table, both windows, and a rebuild command",
      str(table.source or "(in memory)") in str(exc) and "ep_range=(3.0, 85.0)" in str(exc)
      and "eq_range=(2.0, 40.0)" in str(exc)
      and f"sbatch table_building/slurm/build_table.job {table.band} 3 85 2 40" in str(exc))
exc_no_hint = None
try:
    table.check_window(bad_ep, bad_eq, rebuild_hint=False)
except ng.WindowMismatchError as e:
    exc_no_hint = e
check("check_window(rebuild_hint=False) omits the command", exc_no_hint is not None and "sbatch" not in str(exc_no_hint))
cmd_win = table.rebuild_command({"V": (2.5, 4.0)}, ep_range=bad_ep, eq_range=bad_eq)
check("rebuild_command carries a custom box and the requested window together",
      'BOX="V=2.5:4"' in cmd_win and f"{table.band} 3 85 2 40" in cmd_win)

# OutOfBoxError's raise site in NormInterpolator.__call__/check_prior/
# check_points became a fatal() call (os._exit(), not a catchable
# exception, adr/0017) -- testing it means a subprocess, the same way
# test_erecoil_table_fortran.py already tests Fortran's own error stop.
# _TABLE_SETUP rebuilds the exact same deterministic polynomial fixture
# `table` (and `mid`) the parent process built above, so the child sees an
# identical object.
_TABLE_SETUP = f"""
import itertools
import sys
import numpy as np
sys.path.insert(0, {os.path.join(REPO_ROOT, "python", "cli")!r})
import normgrid as ng


def poly(c, degs):
    x = [c[a] for a in ng.BAND_AXES["NR"]]
    return (1.0 + 0.5 * x[0] ** degs[0] * x[1] ** degs[1] - 2.0 * x[2] ** degs[2]
            + 0.3 * x[3] ** degs[3] * x[4] ** degs[4] + x[5] ** degs[5] * x[6] ** degs[6])


degs = {degs!r}
nodes = {{a: ng.chebyshev_lobatto(*ng.DEFAULT_BOX[a], d + 1) for a, d in zip(ng.AXES, degs)}}
grid = np.array([poly(dict(zip(ng.AXES, pt)), degs)
                 for pt in itertools.product(*[nodes[a] for a in ng.AXES])]).reshape([d + 1 for d in degs])
table = ng.NormInterpolator(ng.AXES, nodes, grid, band="NR", ep_range=ng.DEFAULT_EP_RANGE,
                            eq_range=ng.DEFAULT_EQ_RANGE, fixed=ng.DEFAULT_FIXED)
mid = {mid!r}
"""


def _run_in_subprocess(code, timeout=60):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


def _table_call_subprocess(call_expr):
    return _run_in_subprocess(_TABLE_SETUP + f"\n{call_expr}\nprint('REACHED_THE_END')\n")


for name, override in [("k", "k=0.5"), ("V", "V=2.0"), ("F0 too large", "F0=10.0"), ("F0 <= 0", "F0=0.0"),
                       ("p10 < p0 (dp < 0)", "p10=0.05"), ("q10 < q0 (dq < 0)", "q10=0.15"),
                       ("NaN", "q0=float('nan')")]:
    proc = _table_call_subprocess(f"table(**dict(mid, {override}))")
    check(f"out of box kills the process ({name})",
         proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "OutOfBoxError" in proc.stderr,
         detail=f"returncode={proc.returncode!r} stdout={proc.stdout!r} stderr={proc.stderr[-300:]!r}")
check("NR table requires k", raises(ValueError, lambda: table(**{k: v for k, v in mid.items() if k != "k"})))
check("mismatched Z rejected", raises(ValueError, lambda: table(**mid, Z=40.0)))
check("matching Z/eps accepted", np.isfinite(table(**mid, Z=32.0, eps=3.0e-3)))

# ---- Ppq_compiled uses a table when given one ----
from Ppq_fort import Ppq_compiled
from erecoil_fit import CF252_BIEXPONENTIAL_NR, CF252_BIEXPONENTIAL_ER
ep_rng, eq_rng = ng.DEFAULT_EP_RANGE, ng.DEFAULT_EQ_RANGE
ep_d, eq_d = np.array([50.0, 60.0]), np.array([20.0, 25.0])
CF252_KW = dict(PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR, PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)
fit = Ppq_compiled(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_NR=table, **CF252_KW)
mid_full = dict(mid, Z=32.0, eps=3.0e-3)
check("Ppq_compiled.Ppq_integral_NR interpolates the table", fit.Ppq_integral_NR(**mid_full) == table(**mid, Z=32.0, eps=3.0e-3))
check("Ppq_compiled without table or tolerances refuses to guess",
      raises(ValueError, lambda: Ppq_compiled(ep_rng, eq_rng, ep_d, eq_d, **CF252_KW).Ppq_integral_NR(**mid_full)))
check("Ppq_compiled rejects a table built for a different region",
      raises(ValueError, lambda: Ppq_compiled((2.0, 100.0), (4.0, 100.0), ep_d, eq_d, Ppq_table_NR=table, **CF252_KW)))
check("Ppq_compiled rejects a table for the wrong band", raises(ValueError, lambda: Ppq_compiled(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_ER=table, **CF252_KW)))
check("Ppq_compiled requires PErecoil_fit_NR/ER explicitly (TypeError, not a silent closed-form default)",
      raises(TypeError, lambda: Ppq_compiled(ep_rng, eq_rng, ep_d, eq_d)))

# ---- worker: crash tolerance, resume, retry (fake evaluator) ----
os.environ["NORMGRID_FAKE"] = "1"
with tempfile.TemporaryDirectory() as d:
    er2 = ng.make_grid_spec("ER", dict(F0=2, V=2, p0=2, dp=2, q0=2, dq=2))     # 64 points
    sp, out = os.path.join(d, "spec.json"), os.path.join(d, "r.txt")
    ng.save_spec(er2, sp)
    os.environ["NORMGRID_FAKE_CRASH"] = "5"
    ok = ng.run_range(sp, 0, 64, out, quiet=True)
    res = ng.read_results(out)
    check("worker survives a crashing point and finishes the rest",
          (not ok) and len(res) == 64 and np.isnan(res[5][0]) and sum(np.isfinite(v[0]) for v in res.values()) == 63)
    ok2 = ng.run_range(sp, 0, 64, out, quiet=True)
    n_lines = sum(1 for _ in open(out))
    check("re-running is idempotent (no repeated work)", (not ok2) and n_lines == 64, f"{n_lines} lines")
    del os.environ["NORMGRID_FAKE_CRASH"]
    ok3 = ng.run_range(sp, 0, 64, out, retry_failed=True, quiet=True)
    check("--retry-failed recovers the failed point", ok3 and np.isfinite(ng.read_results(out)[5][0]))
    check("merge refuses missing points", raises(RuntimeError, lambda: ng.merge(sp, [os.path.join(d, "none.txt")], os.path.join(d, "x.h5"))))

    # ---- HDF5 round trip ----
    try:
        import h5py  # noqa: F401
        have_h5 = True
    except ImportError:
        have_h5 = False
        print("SKIP  HDF5 round trip (h5py not installed)")
    if have_h5:
        h5 = os.path.join(d, "t.h5")
        ng.merge(sp, [out], h5)
        t = ng.NormInterpolator.from_hdf5(h5)
        c = ng.coords_at(er2, 37)
        p = ng.physical_params(er2, c)
        v_direct = ng.read_results(out)[37][0]
        check("HDF5 table reproduces a stored grid point",
              abs(t(**{k: v for k, v in p.items() if k not in ("eps",)}, eps=p["eps"]) - v_direct) < 1e-12 * abs(v_direct))
        check("read_results carries the fake evaluator's error_estimate (exact, 0.0)",
              ng.read_results(out)[37][2] == 0.0)
        with h5py.File(h5, "r") as f5:
            check("merged table stores a per-point error_estimate dataset (all 0.0 for the fake evaluator)",
                  "error_estimate" in f5 and np.all(f5["error_estimate"][:] == 0.0))
        check("HDF5 table knows its band/ep_range/eq_range/fixed",
              t.band == "ER" and t.ep_range == tuple(ng.DEFAULT_EP_RANGE) and t.eq_range == tuple(ng.DEFAULT_EQ_RANGE))
        check("a table merged with no perecoil= defaults to closed_form", t.perecoil == {"kind": "closed_form"})

        # ---- adr/0002/0011: normalization tables record (and check) their PErecoil fit ----
        from erecoil_fit import PErecoilFit, TurnOff

        # C=0.1 is non-zero, so adr/0018 requires a turn-off (TurnOff)
        # -- same mandatory-cutoff guardrail test_erecoil_fit.py exercises
        # directly; here it's incidental to what this test actually checks
        # (perecoil_identity's own hashing), so a fixed, wide turn-off well
        # past erecoil_max is enough to satisfy it without changing anything
        # these assertions care about.
        pe_a = PErecoilFit([1.0], [40.0], 0.1, erecoil_max=400.0, terms=[TurnOff(400.0, 40.0)],
                           detector="X17", band="NR", source="fitA.json")
        pe_a_dup = PErecoilFit([1.0], [40.0], 0.1, erecoil_max=400.0, terms=[TurnOff(400.0, 40.0)],
                               detector="X17", band="NR", source="fitA_copy.json")
        pe_b = PErecoilFit([1.0], [25.0], 0.1, erecoil_max=400.0, terms=[TurnOff(400.0, 40.0)],
                           detector="X17", band="NR", source="fitB.json")
        id_a, id_a_dup, id_b = pe_a.perecoil_identity(), pe_a_dup.perecoil_identity(), pe_b.perecoil_identity()
        check("perecoil_identity: identical coefficients hash the same regardless of source",
              id_a["sha256"] == id_a_dup["sha256"])
        check("perecoil_identity: different decay length hashes differently",
              id_a["sha256"] != id_b["sha256"])
        check("perecoil_identity embeds the family/a/b/C",
              id_a["family"] == "sum_of_exponentials_plus_const" and id_a["a"] == pe_a.amplitudes.tolist()
              and id_a["b"] == pe_a.decay_lengths.tolist() and id_a["C"] == pe_a.floor)

        spec_pe = ng.make_grid_spec("NR", dict(k=2, F0=2, V=2, p0=2, dp=2, q0=2, dq=2), perecoil=id_a)
        check("spec carries the embedded perecoil entry",
              spec_pe["perecoil"]["kind"] == "fit" and spec_pe["perecoil"]["sha256"] == id_a["sha256"])
        sp_pe, out_pe = os.path.join(d, "spec_pe.json"), os.path.join(d, "r_pe.txt")
        ng.save_spec(spec_pe, sp_pe)
        ok_pe = ng.run_range(sp_pe, 0, ng.n_points(spec_pe), out_pe, quiet=True)
        check("fake-evaluator run succeeds against a perecoil spec (registers it once, no file needed)", ok_pe)
        h5_pe = os.path.join(d, "t_pe.h5")
        ng.merge(sp_pe, [out_pe], h5_pe)
        t_pe = ng.NormInterpolator.from_hdf5(h5_pe)
        check("merged table records the perecoil entry",
              t_pe.perecoil["kind"] == "fit" and t_pe.perecoil["sha256"] == id_a["sha256"])

        spec_cf = ng.make_grid_spec("NR", dict(k=2, F0=2, V=2, p0=2, dp=2, q0=2, dq=2))
        sp_cf, out_cf = os.path.join(d, "spec_cf.json"), os.path.join(d, "r_cf.txt")
        ng.save_spec(spec_cf, sp_cf)
        ng.run_range(sp_cf, 0, ng.n_points(spec_cf), out_cf, quiet=True)
        h5_cf = os.path.join(d, "t_cf.h5")
        ng.merge(sp_cf, [out_cf], h5_cf)
        t_cf = ng.NormInterpolator.from_hdf5(h5_cf)

        from Ppq_fort import Ppq_compiled as _Ppq_compiled_pe
        check("Ppq_compiled (a) accepts a norm table with its matching PErecoil fit",
              _Ppq_compiled_pe(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_NR=t_pe, PErecoil_fit_NR=pe_a,
                               PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER) is not None)
        check("Ppq_compiled (b) raises when the closed form is given for a norm table built with a real fit",
              raises(ValueError, lambda: _Ppq_compiled_pe(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_NR=t_pe,
                                                           PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR,
                                                           PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)))
        check("Ppq_compiled (c) raises when given a DIFFERENT PErecoil fit than the norm table was built with",
              raises(ValueError, lambda: _Ppq_compiled_pe(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_NR=t_pe,
                                                           PErecoil_fit_NR=pe_b,
                                                           PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER)))
        check("Ppq_compiled (d) still accepts a closed-form norm table with the closed form explicitly",
              _Ppq_compiled_pe(ep_rng, eq_rng, ep_d, eq_d, Ppq_table_NR=t_cf,
                               PErecoil_fit_NR=CF252_BIEXPONENTIAL_NR,
                               PErecoil_fit_ER=CF252_BIEXPONENTIAL_ER) is not None)

        # ---- a pre-adr/0002 table (no perecoil recorded) is a hard fail, no migration path ----
        old_h5 = os.path.join(d, "old_v2.h5")
        with h5py.File(h5_cf, "r") as src, h5py.File(old_h5, "w") as dst:
            for name in src:
                src.copy(name, dst)
            for k, v in src.attrs.items():
                if k not in ("format_version", "perecoil_json"):
                    dst.attrs[k] = v
            dst.attrs["format_version"] = 2
        check("from_hdf5 refuses a pre-adr/0002 table (below TABLE_FORMAT_VERSION)",
              raises(ValueError, lambda: ng.NormInterpolator.from_hdf5(old_h5)))
        check("no migrate_table escape hatch exists", not hasattr(ng, "migrate_table"))

        # ---- adr/0014: rebuild_command carries PERECOIL_FIT_JSON= for a fit-based
        # table, so the printed command rebuilds with the same spectrum instead of
        # silently falling back to the closed form (which Ppq_compiled._check_perecoil,
        # adr/0002, would then reject). Raw (pre-normalization) Cf-252 NR coefficients,
        # same numbers erecoil_fit.CF252_BIEXPONENTIAL_NR is built from.
        fit_json_path = os.path.join(d, "fitA.json")
        fit_json_contents = {"a": [0.53693208 / 6.41515782, (1.0 - 0.53693208) / 23.71789286],
                             "b": [6.41515782, 23.71789286], "C": 0.0, "erecoil_max": 1e5,
                             "detector": "test-det", "calibration_source": "Cf-252",
                             "source": "adr/0014 test fixture", "band": "NR"}
        with open(fit_json_path, "w") as f:
            json.dump(fit_json_contents, f)
        pe_fit = ng._perecoil_from_fit_json(fit_json_path)
        check("_perecoil_from_fit_json records fit_json_path and fit_json verbatim (adr/0014)",
              pe_fit["fit_json_path"] == fit_json_path and pe_fit["fit_json"] == fit_json_contents
              and pe_fit["kind"] == "fit")

        # ---- _perecoil_from_fit_json also accepts a registry/identity-shaped
        # file ("kind": "fit", e.g. this project's own committed
        # python/erecoil_fits/*.json) -- loaded via PErecoilFit.from_identity,
        # not the raw constructor, so the sha256 it carries is preserved
        # exactly rather than silently perturbed by re-normalization. ----
        registry_path = os.path.join(REPO_ROOT, "python", "erecoil_fits", "445_ER_Cf.json")
        with open(registry_path) as f:
            registry_contents = json.load(f)
        pe_registry = ng._perecoil_from_fit_json(registry_path)
        check("_perecoil_from_fit_json loads a registry-format file without a KeyError",
              pe_registry["kind"] == "fit" and pe_registry["detector"] == "445")
        check("_perecoil_from_fit_json preserves a registry file's own sha256 exactly",
              pe_registry["sha256"] == registry_contents["sha256"])
        check("_perecoil_from_fit_json preserves a registry file's own valid_min/valid_max",
              pe_registry["valid_min"] == registry_contents["valid_min"]
              and pe_registry["valid_max"] == registry_contents["valid_max"])

        spec_j = ng.make_grid_spec("NR", dict(k=2, F0=2, V=2, p0=2, dp=2, q0=2, dq=2), perecoil=pe_fit)
        sp_j, out_j = os.path.join(d, "spec_j.json"), os.path.join(d, "r_j.txt")
        ng.save_spec(spec_j, sp_j)
        ng.run_range(sp_j, 0, ng.n_points(spec_j), out_j, quiet=True)
        h5_j = os.path.join(d, "t_j.h5")
        ng.merge(sp_j, [out_j], h5_j)
        t_j = ng.NormInterpolator.from_hdf5(h5_j)

        cmd_j = t_j.rebuild_command({})
        check("rebuild_command carries PERECOIL_FIT_JSON= for a fit-based table, no warning",
              f"PERECOIL_FIT_JSON={fit_json_path}" in cmd_j and "WARNING" not in cmd_j and "NOTE" not in cmd_j)
        check("rebuild_command stays unchanged for a closed_form table", "PERECOIL_FIT_JSON" not in t_cf.rebuild_command({}))

        os.remove(fit_json_path)
        cmd_missing = t_j.rebuild_command({})
        check("rebuild_command warns when the recorded fit JSON is missing, with a recovery hint",
              "is missing" in cmd_missing and f"export-fit-json {h5_j}" in cmd_missing
              and f"PERECOIL_FIT_JSON={fit_json_path}" in cmd_missing)
        with open(fit_json_path, "w") as f:
            json.dump(fit_json_contents, f)

        tampered_path = os.path.join(d, "fitA_tampered.json")
        with open(tampered_path, "w") as f:
            json.dump({**fit_json_contents, "b": [7.0, 24.0]}, f)
        t_j.perecoil["fit_json_path"] = tampered_path
        cmd_tamper = t_j.rebuild_command({})
        check("rebuild_command warns when the recorded fit JSON's sha256 no longer matches",
              "different sha256" in cmd_tamper and "export-fit-json" in cmd_tamper)
        t_j.perecoil["fit_json_path"] = fit_json_path

        saved_path, saved_json = t_j.perecoil.pop("fit_json_path"), t_j.perecoil.pop("fit_json")
        cmd_legacy = t_j.rebuild_command({})
        check("rebuild_command gives a placeholder + note for a pre-adr/0014 fit table",
              "PERECOIL_FIT_JSON=<path-to-matching-fit.json>" in cmd_legacy and "adr/0014" in cmd_legacy
              and t_j.perecoil["detector"] in cmd_legacy)
        t_j.perecoil["fit_json_path"], t_j.perecoil["fit_json"] = saved_path, saved_json

        # ---- adr/0014: export-fit-json recovers a fit-based table's own build input ----
        exported_path = os.path.join(d, "exported.json")
        ng.export_fit_json(h5_j, exported_path)
        with open(exported_path) as f:
            exported = json.load(f)
        check("export_fit_json writes the table's own fit_json verbatim", exported == fit_json_contents)
        check("export_fit_json's output reconstructs a fit with the recorded sha256",
              ng._perecoil_from_fit_json(exported_path)["sha256"] == t_j.perecoil["sha256"])
        check("export_fit_json refuses a closed_form table",
              raises(ValueError, lambda: ng.export_fit_json(h5_cf, os.path.join(d, "x.json"))))

# ---- per-band default boxes ------------------------------------------------
grid_ER = ng.make_grid_spec("ER", ng.RECOMMENDED_NODES["ER"])
grid_NR = ng.make_grid_spec("NR", ng.RECOMMENDED_NODES["NR"])
check("ER default box narrows F0 to the ER override",
      grid_ER["box"]["F0"] == list(ng.PDF_BOX_OVERRIDES["ER"]["F0"]))
check("NR default box keeps F0 at DEFAULT_BOX's range",
      grid_NR["box"]["F0"] == list(ng.DEFAULT_BOX["F0"]))
check("other axes are the same in both bands",
      all(grid_ER["box"][a] == grid_NR["box"][a] for a in grid_ER["box"] if a != "F0"))
held_ER = ng.make_random_spec("ER", 40, seed=3)
er_f0_lo, er_f0_hi = ng.PDF_BOX_OVERRIDES["ER"]["F0"]
check("ER held-out points stay inside the ER F0 box",
      all(er_f0_lo <= ng.coords_at(held_ER, i)["F0"] <= er_f0_hi for i in range(40)))

# ---- out-of-box errors carry what is needed to act on them ----
proc = _table_call_subprocess("table(**dict(mid, V=3.9))")
lo, hi = table.box["V"]
check("the fatal message names the axis, value, box and query",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout and "V=3.9" in proc.stderr
      and f"[{lo:.6g}, {hi:.6g}]" in proc.stderr,
      detail=f"stderr={proc.stderr[-400:]!r}")
check("the fatal message says to check the prior at setup", "check_prior" in proc.stderr)

# ---- MCMC setup: prior vs the table's box ----
design = dict(k=(0.13, 0.22), F0=(1e-5, 1.0), V=(2.7, 3.3), p0=(0.2 * ng.P0_MEAN, 1.8 * ng.P0_MEAN),
              p10=(0.3, 0.6), q0=(0.2 * ng.Q0_MEAN, 1.8 * ng.Q0_MEAN), q10=(0.2, 0.4))
table.check_prior(design)
check("the prior the default box was designed from is covered (q0 above 0.4 is cut by q10 >= q0)", True)
req = table.required_box(design)
check("required box: q0 capped at max q10", req["q0"][1] == 0.4)
check("required box: dp = [p10_lo - p0_hi, p10_hi - p0_lo]",
      np.allclose(req["dp"], (0.3 - 1.8 * ng.P0_MEAN, 0.6 - 0.2 * ng.P0_MEAN)))
check("required box: dq starts at 0 when q10 and q0 overlap", req["dq"][0] == 0.0)
tb = table.table_bounds()
table.check_prior(tb)
check("table_bounds() is itself covered", True)
check("table_bounds() contains the design prior's p10/q10",
      tb["p10"][0] <= 0.3 and tb["p10"][1] >= 0.6 and tb["q10"][0] <= 0.2 and tb["q10"][1] >= 0.4)


# PriorNotCoveredError's raise sites became fatal() calls too (adr/0017)
# -- same subprocess approach as the OutOfBoxError cases above. design's
# own values are already resolved floats (no ng.P0_MEAN/ng.Q0_MEAN left to
# re-import), so a literal-safe repr() makes them a valid literal for the
# child -- plain repr() emits bare inf/nan text (one of the cases below
# needs an unbounded prior), which isn't parseable Python on its own.


def _literal(obj):
    if isinstance(obj, float) and not np.isfinite(obj):
        return f"float({repr(obj)!r})"
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{_literal(k)}: {_literal(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (tuple, list)):
        body = ", ".join(_literal(v) for v in obj)
        return f"({body},)" if isinstance(obj, tuple) and len(obj) == 1 else \
               (f"({body})" if isinstance(obj, tuple) else f"[{body}]")
    return repr(obj)


def _check_prior_subprocess(bounds):
    return _run_in_subprocess(_TABLE_SETUP + f"\ntable.check_prior({_literal(bounds)})\nprint('REACHED_THE_END')\n")


def _prior_error(bounds):
    """The fatal message's text if bounds kills the process, else None."""
    proc = _check_prior_subprocess(bounds)
    if proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout:
        return proc.stderr
    return None


msg = _prior_error(dict(design, V=(2.5, 4.0), q10=(0.2, 0.47)))
check("wide prior: every short axis is listed", msg is not None and "V: prior reaches" in msg and "dq: prior reaches" in msg
      and "k: prior" not in msg)
check("wide prior: q10 above 0.4 lifts the q0 cap, so q0 is short too", msg is not None and "q0: prior reaches" in msg)
check("wide prior: rebuild command with BOX rounded outward",
      msg is not None and 'BOX="V=2.5:4 q0=0.04743:0.427 dq=0:0.4226"' in msg and "sbatch table_building/slurm/build_table.job NR" in msg)
hint = msg.split("BOX=\"")[1].split("\"")[0] if msg else ""
wider = ng.parse_box(hint, "NR")
check("the suggested box covers the prior", wider["V"][0] <= 2.5 and wider["V"][1] >= 4.0
      and wider["dq"][1] >= 0.47 - 0.2 * ng.Q0_MEAN)
check("unbounded prior is an error of its own", "unbounded" in (_prior_error(dict(design, V=(2.7, float("inf")))) or ""))
check("missing parameter is an error", "k: no prior bounds" in (_prior_error({p: v for p, v in design.items() if p != "k"}) or ""))
check("a range for fixed Z is an error", "fixes Z" in (_prior_error(dict(design, Z=(30.0, 34.0))) or ""))
check("the fixed Z value itself is fine", _prior_error(dict(design, Z=32.0)) is None)
check("empty prior (q10 entirely below q0) is an error", "empty" in (_prior_error(dict(design, q0=(0.3, 0.4), q10=(0.1, 0.2))) or ""))

# starting points (e.g. an emcee walker ball)
walkers = {p: rng.uniform(*tb[p], 64) for p in table.params()}
walkers["p10"] = np.maximum(walkers["p10"], walkers["p0"])
walkers["q10"] = np.maximum(walkers["q10"], walkers["q0"])
table.check_points(walkers)
check("points inside the box pass", True)

# check_points' own PriorNotCoveredError site is fatal too -- a fresh
# walker ball (seed doesn't need to match the parent's `rng`, only that
# indices 3/7 land outside the table's V box the same way) built and
# checked entirely inside the child.
_CHECK_POINTS_SCRIPT = _TABLE_SETUP + """
tb = table.table_bounds()
rng2 = np.random.default_rng(99)
walkers = {p: rng2.uniform(*tb[p], 64) for p in table.params()}
walkers["p10"] = np.maximum(walkers["p10"], walkers["p0"])
walkers["q10"] = np.maximum(walkers["q10"], walkers["q0"])
walkers["V"][[3, 7]] = 3.5
table.check_points(walkers)
print("REACHED_THE_END")
"""
proc = _run_in_subprocess(_CHECK_POINTS_SCRIPT)
check("points outside: counted per axis, first one named, kills the process",
      proc.returncode != 0 and "REACHED_THE_END" not in proc.stdout
      and "2 of 64" in proc.stderr and "point 3" in proc.stderr,
      detail=f"stdout={proc.stdout!r} stderr={proc.stderr[-400:]!r}")

# box specs
check("parse_box replaces only the given axes", ng.parse_box("V=2.5:4", "ER")["V"] == (2.5, 4.0)
      and ng.parse_box("V=2.5:4", "ER")["F0"] == tuple(ng.PDF_BOX_OVERRIDES["ER"]["F0"]))
check("parse_box rejects an axis the band lacks", raises(ValueError, lambda: ng.parse_box("k=0.1:0.2", "ER")))
check("parse_box rejects LO >= HI", raises(ValueError, lambda: ng.parse_box("V=3:2", "NR")))
check("format_box_range rounds outward", ng.format_box_range(0.0474369, 0.4225631) == "0.04743:0.4226")
p10r, q10r = ng.x10_ranges(ng.default_box("NR"))
check("x10_ranges of the default box contain the design p10/q10", p10r[0] <= 0.3 and p10r[1] >= 0.6
      and q10r[0] <= 0.2 and q10r[1] >= 0.4)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
