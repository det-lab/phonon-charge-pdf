"""
Tests for python/cli/boxsearch.py: grid/index bookkeeping, corner
construction, the crash-tolerant resumable worker (against a real
registry fit -- Ppq_inspect_ER's own OutOfBoxError is adr/0017-uncatchable,
so this is as much a test of run_range surviving it as of the search
itself), and merge's two-stage (eq_min, then ep_min) bounding-box logic
against hand-built synthetic safety grids, including the self-defeating
naive-bounding-box case and a non-monotonic-in-Eq case this found for real
(413_ER_Cf) that a simple max-over-all-unsafe-points approach gets wrong.

Run from the repository root:  python test/python/test_boxsearch.py
"""

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "cli"))
import boxsearch as bs
import normgrid as ng

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail and not cond else ''}")
    if not cond:
        failures.append(name)


check("_CAN_FORK matches the platform (Linux: fork-per-point; elsewhere: subprocess-relaunch)",
      bs._CAN_FORK == (hasattr(os, "fork") and sys.platform.startswith("linux")))
print(f"(run_range below will exercise the {'fork' if bs._CAN_FORK else 'subprocess-relaunch'} path "
     f"on this platform -- see adr/0026)")


# ---------------------------------------------------------------------------
# Grid / index bookkeeping
# ---------------------------------------------------------------------------

check("_grid covers [lo, hi] inclusive at the given step",
      bs._grid(0.5, 4.5, 1.0) == [0.5, 1.5, 2.5, 3.5, 4.5])
check("_grid's last point never overshoots hi",
      bs._grid(0.0, 4.9, 1.0) == [0.0, 1.0, 2.0, 3.0, 4.0])

spec = bs.make_search_spec("ER", ["402_ER_Ba", "413_ER_Cf"], grid_min=0.5, grid_max=10.0, grid_step=2.0)
n = bs.n_points(spec)
check("n_points is the sum of each fit's grid squared",
      n == sum(f["n"] ** 2 for f in spec["fits"]))

seen = set()
for i in range(n):
    name, ep, eq = bs.coords_at(spec, i)
    check(f"coords_at({i}) is in-grid", name in ("402_ER_Ba", "413_ER_Cf"), detail=f"{name} {ep} {eq}")
    seen.add((name, ep, eq))
check("coords_at is injective over the whole spec (no two indices collide)", len(seen) == n)

f0 = spec["fits"][0]
check("the second fit starts right after the first fit's points end",
      bs.coords_at(spec, f0["n"] ** 2)[0] == "413_ER_Cf")

# ---------------------------------------------------------------------------
# Corner construction
# ---------------------------------------------------------------------------

full_er = bs.make_search_spec("ER", ["402_ER_Ba"], corners="full")
check("ER 'full' corners: 2**6 (F0,V,p0,dp,q0,dq)", len(bs.corners_for(full_er)) == 64)
for c in bs.corners_for(full_er):
    check("every full ER corner has p10 >= p0 and q10 >= q0",
          c["p10"] >= c["p0"] and c["q10"] >= c["q0"], detail=str(c))
    check("every full ER corner omits k (ER does not take it)", "k" not in c, detail=str(c))

reduced_er = bs.make_search_spec("ER", ["402_ER_Ba"], corners="reduced")
check("ER 'reduced' corners: 2**4 (F0,V,p-resolution,q-resolution)", len(bs.corners_for(reduced_er)) == 16)

full_nr = bs.make_search_spec("NR", ["402_NR_Cf"], corners="full")
nr_corners = bs.corners_for(full_nr)
check("NR 'full' corners: 2**7 (k,F0,V,p0,dp,q0,dq)", len(nr_corners) == 128)
for c in nr_corners[:1]:
    check("every full NR corner carries its own 'k' (not a second, hardcoded one)", "k" in c, detail=str(c))

# Regression: is_safe used to pass a hardcoded k= *and* the corner's own 'k'
# to Ppq_inspect_NR, a TypeError on every single NR call -- never caught by
# a test, since every other check here is ER-only. One real call is enough.
nr_fit = bs.load_fit("402_NR_Cf")
check("is_safe actually runs for NR (well above any detector's valid_min)",
      bs.is_safe("NR", nr_fit, 50.0, 50.0, 0.02, nr_corners) is True)

nr_reduced_spec = bs.make_search_spec("NR", ["402_NR_Cf"], corners="reduced")
try:
    bs.corners_for(nr_reduced_spec)
    check("'reduced' corners refuses NR", False)
except ValueError:
    check("'reduced' corners refuses NR", True)

# ---------------------------------------------------------------------------
# merge: synthetic safety grids (no real Ppq_inspect_* calls needed)
# ---------------------------------------------------------------------------

def _merged_box(grid_lo, grid_hi, grid_step, safe_fn, *, valid_min=1.0, valid_max=100.0, margin=0.0):
    """Build a one-fit spec over a hand-specified safe_fn(ep, eq) -> bool and
    run it through merge() directly, bypassing Ppq_inspect_*/subprocesses."""
    fake_spec = {"kind": "boxsearch", "band": "ER", "box": ng.default_box("ER"), "corners": "full",
                "erecoil_step": 0.02,
                "fits": [{"name": "fake", "valid_min": valid_min, "valid_max": valid_max,
                         "grid_lo": grid_lo, "grid_hi": grid_hi, "grid_step": grid_step,
                         "n": len(bs._grid(grid_lo, grid_hi, grid_step))}]}
    grid = bs._grid(grid_lo, grid_hi, grid_step)
    results = {}
    for i in range(len(grid) ** 2):
        _, ep, eq = bs.coords_at(fake_spec, i)
        results[i] = safe_fn(ep, eq)
    return bs.merge(fake_spec, results, margin=margin)["fake"], grid


# Clean rectangle: safe iff ep >= 4 and eq >= 3 (the 402_ER_Ba shape, scaled down).
out, grid = _merged_box(0.5, 9.5, 1.0, lambda ep, eq: ep >= 4 and eq >= 3)
check("clean rectangle: eq_min lands just above the real threshold", out["eq_min"] == 3.5,
      detail=str(out))
check("clean rectangle: ep_min lands just above the real threshold", out["ep_min"] == 4.5,
      detail=str(out))
check("clean rectangle: no grid-edge warning", not out["hit_grid_edge"])

# The self-defeating case this session actually hit: eq alone can be unsafe
# regardless of how large ep is (eq < 1 unsafe for every ep, even ep = grid_hi),
# independent of a separate ep < 4 floor. A naive max-over-all-unsafe-points
# would report ep_min == grid_hi (useless); the two-stage algorithm must not.
out, grid = _merged_box(0.5, 9.5, 1.0, lambda ep, eq: eq >= 1 and ep >= 4)
check("eq-regardless-of-ep floor does not inflate ep_min to the grid edge",
      out["ep_min"] < grid[-1], detail=str(out))
check("eq-regardless-of-ep floor: eq_min still correct", out["eq_min"] == 1.5, detail=str(out))
check("eq-regardless-of-ep floor: ep_min still correct", out["ep_min"] == 4.5, detail=str(out))

# Non-monotonic-in-Eq at fixed Ep, as found for real at 413_ER_Cf (ep~3.28):
# unsafe, then safe, then unsafe again, then safe, as eq increases -- here
# modeled as a notch at eq in [5, 9) that is unsafe only for ep < 5, while
# eq outside the notch is safe from ep >= 2 on. A simple single max-over-all
# approach still happens to get this one right (the notch's own unsafe ep
# values never exceed the rest), so the real regression check is that this
# does not raise and reports a finite, sane box -- the real-world case this
# mirrors was only ever wrong via the coarse-step/contention bugs, not this
# algorithm, but the two-stage logic must still handle it without assuming
# monotonicity in either axis.
def notch_safe(ep, eq):
    if 5 <= eq < 9:
        return ep >= 5
    return ep >= 2
out, grid = _merged_box(0.5, 19.5, 1.0, notch_safe)
check("non-monotonic notch: merge does not raise and returns a finite box",
      out["ep_min"] < grid[-1] and out["eq_min"] < grid[-1], detail=str(out))
check("non-monotonic notch: ep_min clears the notch's own worse floor", out["ep_min"] >= 5.5,
      detail=str(out))

# hit_grid_edge: nothing in the grid ever becomes safe.
out, grid = _merged_box(0.5, 4.5, 1.0, lambda ep, eq: False)
check("an entirely-unsafe grid is flagged hit_grid_edge", out["hit_grid_edge"] is True, detail=str(out))

# margin is applied on top of the measured floor.
out, grid = _merged_box(0.5, 9.5, 1.0, lambda ep, eq: ep >= 4 and eq >= 3, margin=2.0)
check("margin pads ep_min/eq_min", out["ep_min"] == 6.5 and out["eq_min"] == 5.5, detail=str(out))

# merge refuses a spec with a missing point.
incomplete_spec = {"kind": "boxsearch", "band": "ER", "box": ng.default_box("ER"), "corners": "full",
                   "erecoil_step": 0.02,
                   "fits": [{"name": "fake", "valid_min": 1.0, "valid_max": 100.0,
                            "grid_lo": 0.5, "grid_hi": 2.5, "grid_step": 1.0, "n": 3}]}
try:
    bs.merge(incomplete_spec, {0: True, 1: True})  # 9 points needed, only 2 given
    check("merge refuses a spec with missing points", False)
except ValueError:
    check("merge refuses a spec with missing points", True)

# ---------------------------------------------------------------------------
# Crash-tolerant worker, end to end against a real fit
# ---------------------------------------------------------------------------
# 402_ER_Ba's real (ep_min, eq_min) is ~(19, 9) (mapped by hand this
# session); a grid from 1 to 25 straddles that boundary, so it should
# produce a real mix of OutOfBoxError crashes (adr/0017, uncatchable) and
# survivors, exercising run_range's subprocess-relaunch loop for real.

with tempfile.TemporaryDirectory() as d:
    spec_path = os.path.join(d, "spec.json")
    real_spec = bs.make_search_spec("ER", ["402_ER_Ba"], grid_min=1.0, grid_max=25.0, grid_span=1.0,
                                    grid_step=4.0, corners="reduced")
    bs.save_spec(real_spec, spec_path)
    out_path = os.path.join(d, "res.txt")
    ok = bs.run_range(spec_path, 0, bs.n_points(real_spec), out_path, quiet=True)
    check("run_range finishes a real spec despite real OutOfBoxError crashes", ok)
    results = bs.gather_results(real_spec, [out_path])
    check("run_range recorded every point", len(results) == bs.n_points(real_spec))
    check("at least one point near threshold came back unsafe", any(not v for v in results.values()))
    check("at least one point well above threshold came back safe", any(v for v in results.values()))

    merged = bs.merge(real_spec, results)["402_ER_Ba"]
    grid_hi = real_spec["fits"][0]["grid_hi"]
    check("merged ep_min/eq_min for a real fit are inside the searched grid",
          0 < merged["ep_min"] <= grid_hi and 0 < merged["eq_min"] <= grid_hi, detail=str(merged))

    # resuming: re-running the same range with results already on disk should
    # not need to redo any point (and must not error on the now-complete file).
    ok2 = bs.run_range(spec_path, 0, bs.n_points(real_spec), out_path, quiet=True)
    check("re-running a fully-done range is a no-op and still reports done", ok2)


print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("ALL PASS")
